# earlystream: correct-by-construction streaming tool-call parsing

A streaming parser for LLM tool calls, driven by a spec for each format. It reads the model's output one
character at a time, so the result cannot depend on how the output was split into chunks. It emits content and
arguments at the earliest point a stated policy allows, in linear time:

* `strict` follows CanIToolCall's recovery contract: a call exists once its own close marker arrives.
* `eager` commits the name early and streams the arguments, as OpenAI deltas do. A call that ends unfinished or
  malformed is flagged `complete=False` and never retracted.

Research prototype, not a release. Results so far are in `notes/prototype.md`.

## Formats

| spec | models | module |
|---|---|---|
| `HERMES` | Qwen3 / Hermes `<tool_call>{json}</tool_call>` | `earlystream/core.py`, `formats.py` |
| `DEEPSEEK_V3`, `DEEPSEEK_V31` | DeepSeek V3 / R1, V3.1 | `formats.py` |
| `LLAMA_JSON` | Llama bare JSON (held to end of stream) | `formats.py` |
| `QWEN3_XML` | Qwen3-Coder / Qwen3.5 `<function=…><parameter=…>` | `earlystream/xml.py` |
| `GLM` | GLM 4.5 / 4.6 (newline) and 4.7 / 5.x (compact) | `earlystream/tags.py` |
| `DSML_SPEC` | DeepSeek V3.2 / V4 / V4.1 DSML | `earlystream/tags.py` |

```python
from earlystream.formats import QWEN3_XML, make_stream
s = make_stream(QWEN3_XML, generation_prompt, policy='eager', tools=tools)
for chunk in chunks:
    delta = s.feed(chunk)     # content, reasoning and per-call name/argument deltas
s.finish()
s.msg                         # the final message
```

`earlystream/vllm_plugin.py` wraps it as a vLLM 0.34 tool parser (`--tool-parser-plugin`, format chosen with
`EARLYSTREAM_FORMAT`).

## Setup

The package uses only the Python standard library (run with CPython 3.12 and 3.15). The fixtures come from
[CanIToolCall](https://github.com/redd34/canitoolcall) (Apache-2.0). They are not redistributed here; fetch them
at the pinned commit:

```sh
git clone https://github.com/redd34/canitoolcall vendor/canitoolcall
git -C vendor/canitoolcall checkout 6e43d2b24f021ae9444ef61c1f87dd42e7f599e4
```

The vLLM / SGLang comparisons use their wheels unpacked into venvs under `.engines/` (ignored by git), as
CanIToolCall does.

## Checks

```sh
python3 -I eval/conformance.py strict      # every covered fixture, non-streamed + many chunkings
python3 -I eval/conformance.py eager
python3 -I eval/soundness.py strict        # every prefix is below the full parse and the truncated parse
python3 -I eval/fuzz.py 1000               # Hermes / DeepSeek / Llama ground-truth fuzz
python3 -I eval/fuzz_xml.py 1500           # Qwen3 XML, properties P1-P5
python3 -I eval/fuzz_tags.py 1500          # GLM and DSML, properties P1-P6
python3 -I eval/mutants.py                 # planted bugs must be caught
python3 -I eval/mutants_xml.py
python3 -I eval/mutants_tags.py
```

Current state (2026-12-21): 281/281 fixtures under both policies, 0 fuzz failures, every planted bug caught.
The rules were written with the fixtures visible. The held-out evaluation on 704 real model outputs is in
`heldout/README.md`.

## Layout

* `earlystream/`: the parser and the vLLM plugin
* `eval/`: conformance, soundness, fuzz and mutation checks
* `bench/`: cost and head-to-head benchmarks (`bench/h2h.py`, `results/h2h.md`), plus the in-server A/B in
  `bench/server/` (Kaggle notebook, AWS runner and plan)
* `heldout/`: held-out evaluation on Qwen3-0.6B and Qwen3.5-0.8B outputs
* `analysis/`: analysis of CanIToolCall's published engine results (data only)
* `results/`: measured outputs and write-ups
* `notes/`, `scouting.md`: research notes

## License

Not chosen yet.
