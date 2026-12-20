"""Write heldout/README.md from summary.txt and triage.txt."""
import re
from pathlib import Path
H = Path(__file__).resolve().parent
summ = (H / 'summary.txt').read_text()


def g(fam, key):
    block = summ.split('== ' + fam)[1].split('==')[0]
    m = re.search(r'(\d+)\s+' + re.escape(key) + r'\n', block)
    return int(m.group(1)) if m else 0


rows = [(f, g(f, 'outputs'), g(f, 'with <tool_call>/<function='), g(f, 'truncated (length)'), g(f, 'earlystream calls'),
         g(f, 'vllm stream≠own nonstream'), g(f, 'sglang stream≠own nonstream')) for f in ('qwen3-hermes', 'qwen3-xml')]
bad = {k: sum(g(f, f'{p}: {k}') for f in ('qwen3-hermes', 'qwen3-xml') for p in ('strict', 'eager'))
       for k in ('stream≠nonstream', 'non-monotone', 'unsound prefix', 'invalid args')}
md = f"""# Held-out evaluation on real model outputs (2026-12-21)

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
""" + '\n'.join(f'| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} |' for r in rows) + f"""

Failures summed over both formats and both policies:
- stream ≠ non-stream: {bad['stream≠nonstream']}
- non-monotone: {bad['non-monotone']}
- unsound prefix: {bad['unsound prefix']}
- invalid arguments: {bad['invalid args']}

## Engines' own consistency (streamed result ≠ their own non-streamed result)

| format | vLLM | SGLang |
|---|---|---|
""" + '\n'.join(f'| {r[0]} | {r[5]} / {r[1]} | {r[6]} / {r[1]} |' for r in rows) + """

## Non-streamed disagreements with earlystream, all triaged (`triage.py`, `triage.txt`)

```
""" + (H / 'triage.txt').read_text().rstrip() + """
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
"""
(H / 'README.md').write_text(md)
print(md[md.index('## earlystream'):md.index('## Non-streamed')])
