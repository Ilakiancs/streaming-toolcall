# Engines at their latest releases: vLLM 0.35.0 and SGLang 1.0.1 (22 Dec 2026)

The paper's engine measurements use vLLM 0.34.0 and SGLang 1.0.0. vLLM 0.35.0 (8 Dec 2026) and SGLang 1.0.1
(19 Dec 2026) came out while the paper was being written, so every engine replay was repeated with them: the
fixtures, the Qwen, GLM-4.6V-Flash, GLM-5.3 and DeepSeek V4.1 Flash outputs (`bench/engines_earliest.py`,
`heldout/evaluate.py`), the chunking check (`bench/chunking.py`), the unfinished-call counts and the DSML
reference check.

**Setup.** The 0.35.0 and 1.0.1 Linux aarch64 wheels were fetched from PyPI and verified against PyPI's sha256
(`c83a6cbd…` and `4f5c386b…`), unpacked, and put on the path of copies of the two engine environments in place of
the 0.34.0 and 1.0.0 sources. SGLang 1.0.1 adds one dependency, `meteorjson==3.13.0`, installed into its copy.

**vLLM 0.35.0: identical.** Every delay table, every streamed and non-streamed call on all held-out outputs, the
unfinished-call counts, the chunking check (30 inputs change, 15 without an unfinished call) and the DSML reference
check (289 of 290) are identical to 0.34.0. The DeepSeek V3 and V3.1 parsers whose results depend on the number
of tokens per delta are byte-identical in 0.35.0.

**SGLang 1.0.1: DSML whitespace fixed, DSML lateness unchanged.** 1.0.1 removes `strip_string_param_value` from
its DeepSeek V3.2 detector, from which the DSML detector inherits ("DeepSeek's reference parser preserves string
values verbatim"). It now returns the reference decoder's calls on all 290 finished DeepSeek outputs (1.0.0: 218),
and all 335 DSML calls on the generated outputs and 52 of 52 on the fixtures are correct. It still emits a DSML
invoke only once it has closed: with every call now counted, a value character appears a mean of 113 tokens after
the earliest parser shows it on the generated outputs (max 382), and the name a median of 38 tokens late. On the
fixtures the mean is 265 tokens. Every other format, the chunking check (27 inputs change: 24 with an unfinished
call, 3 GLM-5.3 outputs with call markup inside a value) and the unfinished-call counts are identical to 1.0.0.

| file | contents |
|---|---|
| `engines-earliest*.md` | delay tables, as in `results/` (SGLang rows from 1.0.1, vLLM rows from 0.35.0) |
| `dsml-reference-check.txt` | DSML calls against DeepSeek's reference decoder |
| `heldout-unfinished-calls.txt` | Table 7 counts |
| `chunking-*.txt` | several tokens per delta |
