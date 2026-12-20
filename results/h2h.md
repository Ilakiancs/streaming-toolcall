# Head-to-head: streaming parser cost (2026-12-20)

**Setup.** Apple M4, macOS. Every engine runs under CPython 3.12.

| component | source |
|---|---|
| vLLM 0.34.0 | Linux aarch64 wheel, sha256 7d96231f…f405, unpacked (as CanIToolCall's scripts/engines/vllm.sh) |
| SGLang 1.0.0 | cp312 aarch64 wheel, sha256 c5578649…6d2 |
| earlystream | `eager` policy, commit 5714d0f + fixes |

- **Engine code.** The parser code in both wheels is byte-identical to the tagged source I read first.
- **Tokenizers.** Fixture-pinned: Qwen3-0.6B @c1899de, DeepSeek-V3.1 @c0781d0, DeepSeek-V3-0324 @e9b33ad.
- **Parsers.** vLLM `hermes`, `deepseek_v31`, `deepseek_v3`. SGLang `qwen` (the Qwen3 mapping), `deepseekv31`, `deepseekv3`, through `FunctionCallParser.parse_stream_chunk` and `parse_stream_end`.
- **Input.** A sentence of content, then one `write_file` call whose `content` argument is N KB of code-like text (quotes, backslashes, non-ASCII). It is tokenized once and replayed one token per delta, identically for every engine (`bench/h2h.py prepare`).
- **Timing.** Only the parser call is timed.
- **Correctness.** Every run reassembles exactly the ground-truth call (36/36).

## Total parser time for one call (seconds)

| format | KB | tokens | earlystream | vLLM | SGLang |
|---|---|---|---|---|---|
| Qwen3-Hermes | 1 | 486 | 0.0007 | 0.005 | 0.046 |
| | 4 | 1,843 | 0.003 | 0.024 | 0.645 |
| | 16 | 7,273 | 0.009 | 0.169 | 10.7 |
| | 64 | 28,991 | 0.036 | 1.70 | 258 |
| DeepSeek V3.1 | 1 | 529 | 0.0007 | 0.005 | 0.011 |
| | 4 | 2,028 | 0.002 | 0.042 | 0.130 |
| | 16 | 8,030 | 0.010 | 0.533 | 1.92 |
| | 64 | 32,034 | 0.038 | 7.98 | 29.8 |
| DeepSeek V3 | 1 | 535 | 0.0007 | 0.005 | 0.006 |
| | 4 | 2,034 | 0.002 | 0.040 | 0.073 |
| | 16 | 8,036 | 0.009 | 0.496 | 1.09 |
| | 64 | 32,040 | 0.037 | 7.35 | 17.2 |

## Per-token cost in the last 10% of the stream (µs, mean)

| format | KB | earlystream | vLLM | SGLang |
|---|---|---|---|---|
| Hermes | 1 / 16 / 64 | 1.8 / 1.4 / 1.4 | 11 / 35 / 100 | 165 / 2,908 / 21,006 |
| V3.1 | 1 / 16 / 64 | 1.9 / 1.4 / 1.4 | 12 / 121 / 472 | 33 / 446 / 1,760 |
| V3 | 1 / 16 / 64 | 1.8 / 1.4 / 1.4 | 12 / 112 / 431 | 19 / 255 / 1,014 |

## Reading

- **earlystream is flat.** Per-token cost is about 1.0 µs median and 1.4 µs late in the stream, so total time is linear.
- **vLLM and SGLang grow with output length.** Per-token cost grows linearly, so total time is quadratic. At 64 KB, earlystream is 47× (Hermes) to 210× (V3.1) faster than vLLM, and 460× to 7,000× faster than SGLang.
- **Matches the code.**
  - vLLM Hermes re-parses `current_text` on every delta (`find`, `is_complete_json`, regex).
  - vLLM DeepSeek counts marker ids over all of `previous_token_ids` and `current_token_ids`, and splits the text, on every delta.
  - SGLang re-runs `partial_json_loads` over the buffer and `json.dumps` on the partial arguments.
- **SGLang Hermes at 64 KB.** A late token costs 21 ms on average, and the worst single chunk took 257 ms. That is the same order as a GPU decode step, spent in Python per token per stream. Its 16 KB time (10.7 s) agrees with upstream issue #59766 (~9.4 s at 16 KB).
- **Emission.** Halfway through the 64 KB stream, earlystream, vLLM and SGLang V3.1/Hermes have all sent ~38K argument characters. SGLang `deepseekv3` has sent 0: it streams no V3 arguments until the call ends.

## Limits of this comparison

- **One input shape.** One long call, the case where quadratic re-parsing matters (agents writing files). For calls of 1 KB or less, every engine stays under 50 ms total. There the speedup is real (vLLM 7×, SGLang 15–65×) but small in absolute terms.
- **Where the parser runs is not measured.** I have not yet checked how parser time adds up across concurrent streams in each server: process layout, event loop, and number of API server processes. The total-time column is per stream.
- **Language.** All three run under CPython. earlystream has no C extension, and its per-character loop is the bottleneck if it were ever made faster.
- **Per-token deltas only.** Chunk-invariance correctness across engines is measured separately (CanIToolCall snapshot, step 1); this file is about cost.

## vLLM through its serving path (`vllm-serving`)

`OpenAIServingChat` calls `ChatStreamProcessor.step` → `Parser.parse_delta`. `StreamState.advance` builds
`previous_text + delta_text` and `previous_token_ids + delta_token_ids` as new objects on every delta, so the path
a server actually runs costs more than the bare tool parser timed above (all 12 runs correct):

| format | 1 KB | 4 KB | 16 KB | 64 KB | late-token µs at 64 KB |
|---|---|---|---|---|---|
| qwen3-hermes | 0.006 s | 0.030 s | 0.238 s | 2.686 s | 162 |
| deepseek-v31 | 0.006 s | 0.050 s | 0.635 s | 9.352 s | 548 |
| deepseek-v3 | 0.006 s | 0.046 s | 0.579 s | 8.779 s | 509 |

## Event-loop budget (a model from the measured costs, not a server measurement)

Both servers parse synchronously inside the async stream generator, with no executor:
`chat_completion_stream_generator` → `processor.step` (vLLM `serving.py:723`), and `_generate_chat_stream` →
`parse_stream_segments` (SGLang `serving_chat.py:3758`). So every stream on one API-server process shares that
process's single event-loop thread. If each stream decodes r tokens/s and a late token costs c to parse, the
loop spends S·r·c seconds per second on parsing, and parsing alone saturates it at S = 1/(r·c) streams. This
ignores detokenization, SSE encoding and everything else the loop does, so it is an upper bound.

Streams per API-server process that parsing alone saturates, late in a 64 KB call, at r = 50 tokens/s
(an illustrative decode rate):

| format | earlystream | vLLM (serving path) | SGLang |
|---|---|---|---|
| qwen3-hermes | 14,056 | 123 | 0.95 |
| deepseek-v31 | 14,041 | 36 | 11 |
| deepseek-v3 | 14,386 | 39 | 20 |

At 50 tokens/s, one SGLang Hermes stream that is 64 KB into a call needs more than the whole loop (S < 1), so
it alone would slow its own token delivery and every other stream on that process. vLLM's figure can be
multiplied by `--api-server-count`. Checking this in a running server under load is still to do.
