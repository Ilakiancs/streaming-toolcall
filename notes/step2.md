# Step 2: why streamed tool calls diverge, 20 December 2026

Data: CanIToolCall 17 Dec 2026 snapshot (commit 6e43d2b, checksums verified). "Streaming-only" means the non-streamed parse matches the expected output but some streamed chunking does not. Dumps: `analysis/vllm-stream-only.json` and `analysis/sglang-stream-only.json`. Heuristic classes: `analysis/classify.py`. Every vLLM case was checked by hand, and the six SGLang cases in "other".

| mechanism | vLLM 0.34 | SGLang 1.0 |
|---|---|---|
| M1 chunk-size assumption (markers expected in separate deltas) | 21 | 10 |
| M2 early commitment under ambiguity | 6 | 2 |
| M3 truncation semantics (incomplete call already announced) | 31 | 35 |
| M4 multi-call state (call boundaries or indices) | 0 | 3 |
| M5 recovery policy decided by the suffix (malformed, noise, framing) | 1 | 3 |
| total | 59 | 53 |

**M1, chunk-size assumption.** All of vLLM's M1 cases are DeepSeek V3 and V3.1. When a delta holds `<｜tool▁calls▁begin｜>` and `<｜tool▁call▁begin｜>` together, or the whole output, the call is silently dropped. These parsers branch on "the current delta contains marker X", so their state depends on chunk boundaries.

**M2, early commitment.**
- Llama JSON: streaming treats a leading `{` as the start of a call. Plain JSON answers are then lost or cut (`{"a": 1} is a dict` streams as `is a dict`).
- DeepSeek V3.1: a marker string inside a JSON argument is taken for a real marker (`got ['f']`).
- In both cases the role of the text is not yet decided when it is emitted.

**M3, truncation semantics.** 28 of the 31 vLLM M3 cases expect "no complete call, so no tool call". A streamer that sends a call's name or arguments before its close marker has already announced a call it cannot retract. Some of this is not a bug: eager argument streaming and "drop incomplete calls" are incompatible.

**M4, M5.** M4 is state-machine slips across parallel calls: Gemma 4 names concatenated, a Mistral second call leaking into content. M5 is cases where whole-output recovery decides afterwards that text is content (a malformed call, noise between markers, a Kimi response-only completion, a gpt-oss preamble).

**Reading.** A parser whose state is a function of the text prefix alone removes M1 and M4 by construction. One that emits only what every possible completion agrees on removes M2. M3 and M5 are not parser slips but conflicts between eager streaming and decisions taken at the end. The streaming semantics has to make that trade-off explicit, as a policy, and the construction should then give the earliest emission that policy allows.
