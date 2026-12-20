# Held-out evaluation on real model outputs (2026-12-21)

**Why.** earlystream's rules were written with CanIToolCall's fixtures visible, so passing them is partly fit.
These outputs were never seen while designing the parser.

**Data** (`generate.py`)
- **Models:** Qwen3-0.6B @c1899de (Hermes JSON format) and Qwen3.5-0.8B @2fc0636 (Qwen3 XML format). Weights sha256-verified, run on the M4 GPU (MPS) with transformers 5.22.
- **Prompts:** 22 synthetic prompts over 7 tools with typed parameters (string, enum, integer, number, boolean, object, array, string|null).
- **Sampling:** thinking on and off, 8 samples each, temperature 0.8, top-p 0.95, 448-token cap.
- **Output:** 352 outputs per model. Token ids and the generation prompt are kept.

**Checks** (`evaluate.py`)
- **earlystream, no oracle needed:** stream = non-stream under the model's own token deltas, per-character and 8 random chunkings; deltas append-only; every 4th prefix sound against the full parse and against truncation at that prefix; valid JSON arguments. Both policies.
- **Engine cross-check:** vLLM 0.34.0 (serving path, `hermes` / `qwen3_coder`) and SGLang 1.0.0 (`qwen` / `qwen3_coder`), non-streamed and per-token streamed, on the text after `</think>`, tool calls only.

## earlystream self-consistency (both policies, 704 outputs)

| format | outputs | with call markup | truncated | calls found |
|---|---|---|---|---|
| qwen3-hermes | 352 | 212 | 46 | 241 |
| qwen3-xml | 352 | 289 | 43 | 330 |

Failures summed over both formats and both policies:
- stream ≠ non-stream: 0
- non-monotone: 0
- unsound prefix: 0
- invalid arguments: 0

## Engines' own consistency (streamed result ≠ their own non-streamed result)

| format | vLLM | SGLang |
|---|---|---|
| qwen3-hermes | 27 / 352 | 24 / 352 |
| qwen3-xml | 27 / 352 | 29 / 352 |

## Non-streamed disagreements with earlystream, all triaged (`triage.py`, `triage.txt`)

```
qwen3-hermes  vllm      9  [engine] engine drops well-formed calls because another call is malformed or truncated
qwen3-xml     sglang    2  [judgment] empty value for a boolean: earlystream "", engine false
qwen3-xml     sglang   24  [engine] engine returns the unfinished (truncated) call
qwen3-xml     sglang    3  [earlystream (weaker)] model stopped (EOS) inside a value, no close tags: engine recovers, earlystream rejects cleanly
qwen3-xml     sglang    6  [judgment] string|null value `None`: earlystream null, engine "None" (template-dependent)
qwen3-xml     sglang    7  [ambiguous/engine] value contains tool-call markup (prompt p03); inline cases: engine cuts the value, line-aligned: ambiguous
qwen3-xml     vllm     24  [engine] engine returns the unfinished (truncated) call
qwen3-xml     vllm      3  [engine] model stopped (EOS) inside a value, no close tags: engine returns the call without the open value
qwen3-xml     vllm      6  [judgment] string|null value `None`: earlystream null, engine "None" (template-dependent)
qwen3-xml     vllm      7  [ambiguous/engine] value contains tool-call markup (prompt p03); inline cases: engine cuts the value, line-aligned: ambiguous
total 91 unclassified 0 []
```

Reading:
- **Engine wrong (60 of 91).**
  - vLLM's Hermes parser drops every call when one call is malformed (`"minute": 00`, a single-quoted string) or truncated.
  - Both engines return the unfinished call when output is cut inside it (CanIToolCall recovery contract rule 2 forbids this).
  - vLLM returns a call without its open value when the model stops mid-value.
- **earlystream weaker (3).** The model hit EOS inside a value with no close tags. SGLang recovers the value; earlystream rejects the call cleanly. A recover-at-stop policy (finish reason passed to `finish()`) would match SGLang and is not implemented.
- **Judgment calls (14).**
  - `None` for a string|null parameter: earlystream reads null. Qwen3.5's template renders null as `None`, per CanIToolCall's notes.
  - Empty value for a boolean: earlystream and vLLM give "", SGLang gives false.
- **Markup inside values (14, one prompt).** For inline markup (``value</parameter> in a code span``), both engines cut the value short, and earlystream keeps it. For line-aligned markup (a line `<parameter=name>` inside a fenced block), every parser, earlystream included, splits the value. The format cannot tell these apart.
- **Fixed after looking (not counted above).** earlystream coerced `00` for an integer schema to the string "00". It is now 0, which fixed 3 disagreements per engine. Fixtures and fuzz still pass, and the fuzz now renders leading zeros. `summary-before-coercion-fix.txt` keeps the earlier counts.
