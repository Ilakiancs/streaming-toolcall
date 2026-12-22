# As Early as Possible, and No Earlier: Earliest Emission for Streaming Tool-Call Parsing

This repository contains the code, data and paper for a study of streaming tool-call parsing in LLM serving
engines. A streaming parser can show text that later tokens contradict, or hold text that is already decided. We
define the optimum, the *earliest* output after each prefix (what every completion of that prefix agrees on),
characterise which format features make it arbitrarily late for every parser, give a checker that certifies a
parser earliest prefix by prefix, and build **earlystream**, a parser certified earliest on every prefix of 6,581
test texts and 1,755 real model outputs. We then measure vLLM 0.34 and SGLang 1.0 against the bound, and repeat
the measurements on vLLM 0.35 and SGLang 1.0.1.

The paper is in [`paper/vldb/`](paper/vldb/) ([PDF](paper/vldb/main.pdf)) and is under submission. Code and data
are archived on Zenodo: [doi:10.5281/zenodo.25503637](https://doi.org/10.5281/zenodo.25503637).

## Main results

- **Theory.** Soundness against a parser's own batch result holds by construction, so earliness must be judged
  against a fixed reference. Bounded lookahead and per-character rendering give delay bounded by the marker
  length. Five features of current formats (the strict call policy, whitespace trimming, typed values with a string
  fallback, recovery rules, end-of-stream decisions) force unbounded delay, and memory linear in the payload, on
  every parser. A typed-value contract without the fallback makes every typed value stream and changes 2 of 1,408
  real outputs.
- **Engines.** On real outputs of Qwen3-0.6B, Qwen3.5-0.8B, GLM-4.6V-Flash, GLM-5.3 and DeepSeek V4.1 Flash, vLLM is
  within 0.2 tokens of the bound on average. SGLang shows Qwen3 XML values a mean of 58 tokens late and DeepSeek
  DSML calls only once they close; SGLang 1.0.0 also trims whitespace from DSML string values (72 of 290 finished
  outputs), which 1.0.1 fixes. Both engines report calls the model never finished as finished calls, and vLLM's
  DeepSeek parsers lose arguments of finished calls when several tokens arrive per delta.
- **Cost.** In vLLM on one H100 at 256 concurrent streams, earlystream raises throughput over vLLM's Hermes parser
  by 18.5%, 24.4% and 26.4% in three runs.

## Repository layout

| path | contents |
|---|---|
| `earlystream/` | the parser (standard library only) and its vLLM tool-parser plugin |
| `eval/` | the earliness checker, conformance, fuzzing, mutation, delay and memory checks |
| `bench/` | engine replays, the parser cost head-to-head, and the in-server A/B harness (`bench/server/`) |
| `heldout/` | generated model outputs with token ids, the scripts that produced them, and their evaluation |
| `analysis/` | analysis of engine results and the data behind the paper's figures |
| `results/` | every measured output referenced by the paper |
| `paper/vldb/` | LaTeX source of the paper (PVLDB template) |
| `paper/arxiv/` | `make.sh` builds the arXiv source bundle from `paper/vldb/` |
| `notes/` | research notes, in chronological order |

## Usage

```python
from earlystream.formats import QWEN3_XML, make_stream

s = make_stream(QWEN3_XML, generation_prompt, policy='eager', tools=tools)
for chunk in chunks:
    delta = s.feed(chunk)   # content, reasoning, and per-call name and argument deltas
s.finish()
message = s.msg
```

Supported formats: Hermes / Qwen3 (`HERMES`), Qwen3 XML (`QWEN3_XML`), DeepSeek V3 and V3.1 (`DEEPSEEK_V3`,
`DEEPSEEK_V31`), GLM 4.5–5.x (`GLM`), DeepSeek DSML V3.2–V4.1 (`DSML_SPEC`) and Llama 3 JSON (`LLAMA_JSON`), each
under a `strict` and an `eager` policy. `earlystream/vllm_plugin.py` registers the parser with vLLM 0.34 through
`--tool-parser-plugin`, with the format chosen by `EARLYSTREAM_FORMAT`.

## Setup

The parser and the checks on fixtures and random texts need only CPython 3.12 or later. The reference fixtures are those of
[CanIToolCall](https://github.com/redd34/canitoolcall) (Apache-2.0), fetched at the pinned commit:

```sh
git clone https://github.com/redd34/canitoolcall vendor/canitoolcall
git -C vendor/canitoolcall checkout 6e43d2b24f021ae9444ef61c1f87dd42e7f599e4
```

Engine comparisons run vLLM 0.34.0 and SGLang 1.0.0 from their wheels, each in a virtual environment under
`.engines/` with the dependencies pinned in `bench/requirements-{vllm,sglang}.txt`. `bench/fetch_engines.sh`
downloads and verifies the wheels and creates both environments (it needs [uv](https://github.com/astral-sh/uv)).
Scripts that read model outputs by token, including the certification of the generated outputs, need the model
tokenizers, and run with `.engines/venv-vllm/bin/python`; the pinned tokenizer revisions are downloaded from
Hugging Face on first use.

## Reproducing the paper

| paper | command | output |
|---|---|---|
| Table 1, delay of each feature | `python3 -I eval/delay_scaling.py fallback declared` | `results/delay-scaling.txt` |
| §3.2, bounded holdback check | `python3 -I eval/holdback_check.py` | `results/holdback-check.txt` |
| Prop. 3.3, memory witnesses | `python3 -I eval/memory_witness.py` | `results/memory-witness.txt` |
| Table 2, declared contract | `python3 -I eval/contract_impact.py`, `eval/declared_check.py` | `results/contract-impact.txt` |
| Table 3, value lengths | `python3 -I eval/typed_lengths.py` | `results/typed-lengths.md` |
| Table 4, mutants | `python3 -I eval/mutants_earliest.py`, `eval/mutants_declared.py` | `results/mutants-*.txt` |
| Table 5, certification | `eval/earliest.py strict` and `eager`; `eval/earliest_fuzz.py 300 777` and `600 4242`; `eval/earliest_heldout.py` (`HELDOUT_SET=qwen`, `glm`, `glm53`, `dsml`) | `results/earliest-*.txt` (seed 777 in `earliest-fuzz-777.txt`) |
| RQ1, held-out evaluation | `heldout/evaluate.py`, `heldout/triage.py`, `heldout/dsml_reference_check.py` | `heldout/README.md`, `results/dsml-reference-check.txt` |
| Table 6, Figure 2 | `bench/engines_earliest.py`, then `analysis/engines_earliest.py` and `analysis/delay_distribution.py` | `results/engines-earliest*.md` |
| RQ2, several tokens per delta | `bench/chunking.py reference`, `vllm`, `sglang` | `results/chunking-*.txt` |
| Table 7, unfinished calls | `python3 -I heldout/unfinished_calls.py` | `results/heldout-unfinished-calls.txt` |
| RQ4, parser cost | `bench/h2h.py` | `results/h2h.md` |
| RQ4, Figure 3 | `bench/server/modal_app.py`, `bench/server/analyze.py` | `results/server-ab-modal*/` |
| §6.1, vLLM 0.35.0 and SGLang 1.0.1 | the scripts above, with the newer wheels | `results/engines-latest/` |

Scripts that import an engine run with that engine's interpreter (`.engines/venv-vllm/bin/python` or
`.engines/venv-sglang/bin/python`); each script's docstring gives its exact invocation. The model outputs were
generated by `heldout/generate.py` (Qwen), `heldout/generate_glm_modal.py` (GLM-4.6V-Flash),
`heldout/generate_api_glm53.py` (GLM-5.3) and `heldout/generate_api_dsml.py` (DeepSeek), from synthetic prompts.
Held-out scripts take the set from `HELDOUT_SET` (`qwen`, `glm`, `glm53`, `dsml`).
The per-token engine states for GLM-5.3 (`results/engines-earliest-heldout-glm53-*.jsonl`, 195 MB each) are not in
the repository; `bench/engines_earliest.py --heldout` regenerates them in under a minute.

## License

Code and data are released under the [MIT License](LICENSE), except for the third-party material below.

### Third-party material

`paper/vldb/acmart.cls`, `pvldb.sty` and `ACM-Reference-Format.bst` are the unmodified PVLDB template files
(LaTeX Project Public License). Results derived from the CanIToolCall fixtures are distributed under the terms of
its Apache-2.0 license. The files in `heldout/` contain outputs of Qwen3-0.6B, Qwen3.5-0.8B, GLM-4.6V-Flash,
GLM-5.3 and DeepSeek V4.1 Flash; see each model's card for its license.

## Citation

If you use this code or data, please cite the paper (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{puvanendra2026earliest,
  author = {Ilakian Puvanendra},
  title  = {As Early as Possible, and No Earlier: Earliest Emission for Streaming Tool-Call Parsing},
  year   = {2026},
  note   = {Under submission},
  doi    = {10.5281/zenodo.25503637},
  url    = {https://github.com/Ilakiancs/earliest-emission}
}
```
