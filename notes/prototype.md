# Prototype results (2026-12-20)

`earlystream/` is a char-at-a-time streaming parser driven by a format spec (`formats.py`): Qwen3-Hermes,
DeepSeek V3, DeepSeek V3.1, Llama JSON. The non-streaming parse is the same machine run over the whole text.
Two policies: `strict` (CanIToolCall's recovery contract: a call exists once its own close marker arrives) and
`eager` (name committed when complete, arguments streamed, a call that ends unfinished or malformed is flagged
`complete=False`, never retracted).

## Conformance: CanIToolCall fixtures (snapshot 6e43d2b, soft-v1 scoring reimplemented from checks.py)

112 fixtures in the four families (DeepSeek V3 20, V3.1 12, Hermes 54, Llama JSON 26). Each run non-streamed,
whole, per-character and 8 random 1–16 char chunkings (`eval/conformance.py`).

| policy | pass | fail | stream ≠ non-stream | non-monotone deltas |
|---|---|---|---|---|
| strict | 112 | 0 | 0 | 0 |
| eager (client drops flagged calls) | 112 | 0 | 0 | 0 |

Under eager, 12 fixtures commit a call early that is later flagged incomplete (10 truncated, 1 malformed, 1
truncated second parallel call). CanIToolCall counts any returned call as a fail, so eager conforms only for a
client that honours the flag. That is the policy trade-off, stated, not hidden.
Reference point (step 1): vLLM 0.34.0 fails 90 and SGLang 1.0.0 129 stream≠non-stream checks across all families.
Not apples to apples: they cover 30+ families, this covers 4.

## Properties (`eval/soundness.py`, `eval/fuzz.py`, `eval/mutants.py`)

* Fixture prefixes: 21,285 prefixes, 0 cases where S(p) is not ⊑ M(x) or ⊑ M(p), both policies.
* Generative fuzz with a ground-truth oracle (independent of the parser): adversarial argument strings (every
  family marker, escapes, partial markers, fences), partial markers in prose, reasoning, reordered Hermes keys,
  0–3 calls. 1,000 samples × 3 formats × 2 policies; properties P1 truth, P2 chunk invariance + append-only,
  P3 prefix soundness, P4 truncation at every marker boundary keeps exactly the closed calls, P5 a malformed
  call is dropped (strict) or flagged without marker text leaking (eager). 0 failures.
* Mutation check: 5 deliberate bugs (close marker inside strings, no holdback, early trailing whitespace,
  eager marker-prefix leak, held marker flushed into arguments) are all caught. The last one was a real bug the
  first fuzz missed, found because the mutant survived; fixed and P5 added.

## Cost (`bench/cost.py`, M4, CPython, 4-byte chunks, one long argument)

Per-chunk cost is flat in output length: p50 1.3–1.8 µs and last-10% mean 1.5–2.4 µs at 1, 4, 16, 64 and 256
KB. Total time is linear (Hermes strict 28 ms at 64 KB, 111 ms at 256 KB). The one expensive chunk is the call
close, which validates the body once (O(n), 0.3 ms at 64 KB). For comparison, the step-1 bench measured
llama.cpp's re-parse (C++) at 1.06 s total for 64 KB Hermes. Upstream reports for Python parsers: SGLang
#59766 ~9.4 s at 16 KB. Different code, inputs and machines, so these are orders of magnitude only. The same-machine head-to-head
is in `results/h2h.md`. At 64 KB, one call, per-token deltas: earlystream 0.04 s, vLLM 1.7–8.0 s, SGLang 17–258 s,
all correct.

## Emission delay (`eval/delay.py`; fraction of output consumed when the client first sees it)

CallDiff-style buffering shows every call at 1.0. On fixtures with expected calls:

| policy | name seen (median) | first argument byte | call complete | complete before end of stream |
|---|---|---|---|---|
| strict | 0.94 | 0.94 | 0.94 | 38 / 71 |
| eager | 0.46 | 0.54 | 0.94 | 38 / 72 |

Fixtures are short, so fractions are coarse. On a 256 KB argument, eager has sent 141,776 argument characters
by the time half the output is produced; strict and end-of-stream buffering have sent 0.

## Honest limits

* Formats are hand-written specs over a fixed set of body layouts, not yet compiled from chat templates.
  Chunk invariance is structural (state is a function of the prefix); correctness against the format is
  empirical (fixtures + fuzz), not proved.
* Llama JSON (bare `{...}`) is held to end of stream: trailing text could turn it into content, so no earlier
  emission is sound under the reference policy. This is the expected unstreamable case.
* `eager` streams arguments as raw JSON text (as OpenAI deltas do); it does not validate partial JSON beyond
  lexical state.
* Not yet: other families (XML-style Qwen3-Coder, GLM, Kimi, Mistral, DSML), an earliest-emission optimality
  argument per spec, in-engine integration, a concurrent-stream server measurement.

## Update (2026-12-21): Qwen3 XML, serving path, held-out caveat

* Qwen3 XML added (`earlystream/xml.py`): raw values, lookahead terminators, schema coercion, and string|null
  held only while the value is a prefix of null/None. 58/58 fixtures; fuzz (`eval/fuzz_xml.py`, 3,000 cases, P1–P5)
  0 failures; 5 mutants (`eval/mutants_xml.py`) all caught.
* All fixtures: 170/170 both policies, 34,839 prefixes sound. vLLM 0.34.0 116/170, SGLang 1.0.0 125/170 on the
  same fixtures (`results/engines-on-covered-fixtures.txt`).
* Head-to-head: vLLM's newer ParserEngine (qwen3_coder) is already linear, 1.8× slower than earlystream. The large
  speedups are against vLLM's older Hermes/DeepSeek parsers and SGLang's JSON detectors. See `results/h2h.md`.
* Rules were designed with the fixtures visible; the held-out evaluation (engine test suites) is next.
