# Head-to-head: streaming parser cost (2026-12-20)

**Setup.** Apple M4, macOS. Every engine runs under CPython 3.12.

| component | source |
|---|---|
| vLLM 0.34.0 | Linux aarch64 wheel, sha256 7d96231f…f405, unpacked (as CanIToolCall's scripts/engines/vllm.sh) |
| SGLang 1.0.0 | cp312 aarch64 wheel, sha256 c5578649…6d2 |
| earlystream | `eager` policy, commit f4b096f + fixes |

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

## Qwen3 XML (Qwen3-Coder tokenizer @b2cff64; vLLM `qwen3_coder` via the serving path, SGLang `qwen3_coder`)

Same input shape: a `write_file` call with a raw N KB `content` value. All 12 runs correct.

| KB | earlystream total / late µs | vLLM total / late µs | SGLang total / late µs | arg chars sent at 50%: es / vLLM / SGLang |
|---|---|---|---|---|
| 1 | 0.002 s / 4.1 | 0.003 s / 9.8 | 0.001 s / 3.1 | 592 / 592 / 21 |
| 4 | 0.006 s / 3.8 | 0.010 s / 10.8 | 0.006 s / 5.4 | 2383 / 2383 / 21 |
| 16 | 0.024 s / 3.9 | 0.042 s / 10.9 | 0.055 s / 15.5 | 9528 / 9528 / 21 |
| 64 | 0.095 s / 3.9 | 0.168 s / 10.9 | 0.694 s / 52.2 | 38104 / 38104 / 21 |

**This changes the speed story.** vLLM's `qwen3_coder` runs on its newer `ParserEngine` (`vllm/parser/engine/`), which
skips re-conversion while a delta only extends an open value (`extend_open_value`). It is effectively linear: late
tokens cost 10.9 µs at 4 KB and at 64 KB. It is 1.8× slower than earlystream, with one 10.6 ms spike at 64 KB.
SGLang's detector grows mildly (52 µs late at 64 KB) and streams no part of a value until the value closes (21 characters
sent at the halfway point, all of it the `path` value). The quadratic cost above is therefore specific to vLLM's
older per-format parsers (Hermes, DeepSeek V3/V3.1) and to SGLang's JSON detectors. vLLM is moving formats onto the
engine (`*_engine_tool_parser.py`). earlystream's XML path costs ~3 µs per token, against ~1 µs for the JSON formats,
because each character is checked against 10 terminator strings.

## Correctness on the same fixtures (CanIToolCall snapshot 2026-12-17, `analysis/family_pass.py`)

A fixture passes when every check passes: non-streamed, every streamed strategy, stream = non-stream, split invariance.

```
engine                deepseek-v3   deepseek-v31     llama-json   qwen3-hermes      qwen3-xml      total
llamacpp-a25c9865       4/20           2/12          14/26          43/54          48/58       111/170
mlx_lm-0.32.2           0/20           0/12           0/26          52/54          48/58       100/170
ollama-7af39318         0/20          12/12           0/26          52/54          48/58       112/170
sglang-1.0.0           17/20           8/12          17/26          37/54          46/58       125/170
transformers-5.27.1      0/20           0/12           0/26           0/54          20/58        20/170
vllm-0.34.0             3/20           1/12          19/26          44/54          49/58       116/170
```

earlystream: 170/170 under both policies (`eval/conformance.py`). Zeros above are families that engine does not support.
**Caveat: earlystream's rules (for example the XML lookahead) were designed while the fixtures were visible, so
170/170 is partly fit to the test set.** The ground-truth fuzz uses an independent oracle, but that oracle encodes
the same spec. A held-out check against the engines' own parser test suites is still to do.

## GLM-4.7 and DSML V4.1 (2026-12-21)

Same harness (`bench/h2h.py`, `H2H_FORMATS=glm47,dsml-v41`, results `h2h-*-tags.jsonl`), M4, one `write_file` call
whose `content` is a raw string value of the given size. Tokenizers: GLM-4.7 @602d01e, DeepSeek-V4.1-Flash @dba1be0.
vLLM's parsers for both formats are ParserEngine adapters (`glm47`, `deepseek_v41`), so they run only through the
serving path (`vllm-serving`). `vllm-earlystream` is earlystream as a plugin in the same path.

| engine | GLM 1 KB | GLM 64 KB | DSML 1 KB | DSML 64 KB | max per-delta at 64 KB (GLM / DSML) |
|---|---|---|---|---|---|
| earlystream (standalone) | 0.0014 s | 0.077 s | 0.0014 s | 0.077 s | 0.18 / 0.17 ms |
| vLLM serving, own parser | 0.0027 s | 0.165 s | 0.0036 s | 0.218 s | 4.3 / 9.9 ms |
| vLLM serving, earlystream plugin | 0.0035 s | 0.231 s | 0.0038 s | 0.249 s | 0.20 / 0.17 ms |
| SGLang 1.0.0 | 0.0026 s | 0.339 s | 0.0049 s ✗ | 9.99 s ✗ | 0.34 / 2.0 ms |

* **vLLM's own GLM and DSML parsers beat the earlystream plugin on total time** (by 1.4× and 1.1× at 64 KB). Both are
  linear. The plugin's cost is mostly the wrapper (standalone earlystream is 2–3× faster than either); the plugin
  builds a `DeltaMessage` and merges deltas on every token. There is no speed claim against ParserEngine parsers.
  The one difference is the worst single delta: vLLM's grows with size (4–10 ms at 64 KB), earlystream's stays
  under 0.5 ms. That was not investigated further.
* SGLang's DSML detector is quadratic (median per-delta 9 → 339 µs from 1 to 64 KB, 10 s total at 64 KB). It also
  strips trailing whitespace from string values: at 1 KB and 64 KB the content ends in a space and SGLang drops it
  (✗). The CanIToolCall fixture `deepseek/v41-whitespace-string-value` checks this.
* All other runs returned the exact arguments.

Correctness on the fixtures, with GLM and DSML added (`results/engines-on-covered-fixtures.txt`): earlystream
281/281, vLLM 209/281, SGLang 209/281. The same fixtures-were-visible caveat applies.
