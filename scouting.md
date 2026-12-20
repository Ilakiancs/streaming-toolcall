# Problem scouting, 20 December 2026

Goal: a research problem with documented pain, testable on free hardware, with room for a new algorithm rather than a measurement study.

## Ranked short list

### 1. Correct-by-construction streaming tool-call parsing (top)

**Pain, documented.**
- CanIToolCall (Apache-2.0, github.com/redd34/canitoolcall), 17 Dec 2026 snapshot, 588 fixtures. Failures: vLLM 0.34.0 138, SGLang 1.0.0 152, llama.cpp 141, out of about 586, 556 and 529 supported. The 15 Nov triage found 35 engine bugs. One check is `stream_equals_nonstream`, replayed over 8 chunkings per fixture. Examples: multi-token deltas drop calls; `</tool_call>` inside a JSON string breaks every engine.
- vLLM issues on streaming tool parsers created since June 2026: 14 found, 11 still open. Examples: #63358 (Hermes streaming and non-streaming disagree), #69331, #61393 (wrong numbers when streaming), #60343 and #51697.
- SGLang #59766: the streaming detector re-parses the whole buffer on every chunk, taking about 9 s for a 16 KB argument.
- arXiv 2611.30624 (tool-call smuggling): a vLLM 0.32.0 streaming splice yields a path that no reading of the input contains.

**Prior art and gap.**
- Engines use one hand-written parser per model family, each with separate streaming logic.
- llama.cpp moved to PEG combinators (PR #17136, merged 3 Dec 2025). Its parser has a NEED_MORE_INPUT result and emits GBNF from the same object. But streaming re-parses the full prefix, unfinished output is healed with heuristics, and no test asserts that streamed output equals non-streamed output.
- CanIToolCall and llm-tool-parser-probe detect bugs but ship no reference parser.
- The smuggling paper's fix is to parse once, canonicalize and seal. It proposes no incremental parser with guarantees.
- vLLM structural tags constrain generation, but parsing stays per model.

**Idea.** Compile one declarative format spec (markers, argument JSON, free text) into two things: the constrained-decoding grammar, and a streaming parser with proven properties.
- Chunking invariance: output depends only on the concatenated text.
- Monotone deltas: emitted content is never retracted.
- Earliest emission: a character is released as soon as every continuation agrees on its role. This is the earliest-output, sequential-transducer idea applied to tool-call streams.
- Equality with non-streaming parsing.
- Linear time.

**Free-hardware test.** Everything runs on CPU: parsers are pure functions of text. The evaluation would cover CanIToolCall's fixtures, differential chunkings and adversarial marker-in-string cases, with a per-chunk latency and throughput comparison against the engines' parsers.

**Risks.**
- Engines may converge on structural-tag parsing soon.
- Earliest emission can delay output where markers are ambiguous; that has to be measured (delta latency in characters).
- Model formats are messy (Jinja templates, special tokens).

### 2. Counted regex repeats in grammar masks (dropped)
Found during the GPU gate: a `pattern` with `{1,255}` costs about 5.6 ms per fill in xgrammar 0.2.9. Upstream already tracks it (#1043), with fix PRs open (#1054, #1102) and more than ten related counted-repetition PRs. It is engineering already in progress.

### 3. Speculative decoding with grammar masks (dropped)
Serial k+1 mask fills are measurable (EPYC: 47 ms p99 at B=32). But the space is crowded: TensorRT-LLM's guided+speculative work, Grammar-as-a-Drafter (arXiv 2611.28349), FactorSpec (arXiv 2611.02297), and llama.cpp's rejection-sampling path. A fix would be a parallelization patch.

## First steps for 1
1. Reproduce the pain on CPU: run CanIToolCall's corpus against the vLLM, SGLang and llama.cpp parsers at pinned versions. Count `stream_equals_nonstream` failures, and the per-chunk cost on long arguments.
2. Classify the failures by cause: marker ambiguity, multi-token deltas, retraction, healing.
3. Only then design the spec language and the earliest-emission construction.

## Step 1 results, 20 December 2026

**Where the failures are** (`analysis/stream_failures.py` over CanIToolCall's 17 Dec snapshot, commit 6e43d2b, checksums verified; no CanIToolCall code was run). See `results/canitoolcall-2026-12-17-stream.txt`.

| engine | supported | wrong even non-streamed | streamed ≠ non-streamed | varies with chunking | streaming-only |
|---|---|---|---|---|---|
| vLLM 0.34.0 | 586 | 56 | 90 | 35 | 59 |
| SGLang 1.0.0 | 556 | 93 | 129 | 29 | 53 |
| llama.cpp a25c9865 | 529 | 99 | 47 | 0 | 2 |

- vLLM's streaming-only failures are mostly dropped calls (24) and differing arguments (20). They span 10 families, 31 of them in DeepSeek.
- They show up mostly when chunks hold several tokens (random groupings), but also with one-token chunks.

**Why llama.cpp is nearly clean.** `common_chat_session::feed` re-parses the whole accumulated output on every chunk (`common/chat.cpp`, commit 80d05b1e). Correctness by re-parse costs quadratic time. Measured with `bench/bench-stream-parse.cpp` on an M4 Pro, 4-byte chunks (`results/llamacpp-reparse-cost.txt`):

| format | 16 KB argument | 64 KB argument | per chunk at 64 KB |
|---|---|---|---|
| Qwen3-Coder XML | 0.25 s total | 3.9 s total | 0.46 ms |
| Hermes JSON | 0.08 s | 1.1 s | 0.11 ms |

**Python engines cannot afford the re-parse.**
- SGLang #59766 (open, 19 Dec 2026): `BaseFormatDetector` re-parses the whole buffer per chunk. That costs about 9.4 s of CPU for a 16 KB argument in qwen, llama3, mistral, trinity and hermes.
- vLLM fixes this one parser at a time with hand-written incremental scanners. #60882 (generic required-tool scanner) gained 11.6× at 4 KiB. #62203 (Kimi K3) went from 401 ms to 43 ms at 64 KiB.

**The tension.**
- Re-parsing is correct but quadratic: affordable in C++, not in Python.
- Hand-written incremental parsers are fast, but they are where the streaming-only bugs live.

A parser generated from one format spec would remove the trade-off, if it is incremental (linear), chunking-invariant by construction and emits as early as possible. That is the research claim to test next.

**Go for step 2.** The pain is documented on both axes, correctness and cost, and everything is testable on CPU. Next: classify vLLM's 59 streaming-only failures by mechanism, then design the spec and the earliest-emission construction.
