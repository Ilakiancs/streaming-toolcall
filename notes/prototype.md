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

## Update (2026-12-21): GLM and DSML

* `earlystream/tags.py` adds GLM (4.5 newline, 4.7/5.x compact) and DeepSeek DSML (V3.2 `function_calls`, V4
  `tool_calls`, V4.1 leading-space tags, self-closing invoke). String values are raw; others are JSON, typed by
  schema (GLM) or `string="true|false"` (DSML). A value ends only at its own close tag. Recovery rule 1 is
  implemented by holding everything after a call close or next-parameter open inside a value: if the value's
  close follows (and no value open came between), the held text was text; otherwise the value ends at the marker.
  A nameless call is parsed in full (so markup in its values stays text) and dropped at its close; a call with
  broken syntax is skipped up to its close, and its text is not content (unlike Qwen XML).
* Conformance: 281/281 both policies (54 GLM, 57 DSML added), 0 stream≠nonstream, 0 non-monotone, 63,162 prefixes
  sound. Conformance now falls back to the reference model's `default_generation_prompt`, as CanIToolCall's
  `ReplayInput.from_fixture` does (GLM 4.7 has no opening `<think>`).
* Fuzz (`eval/fuzz_tags.py`, 3,000 cases, P1–P6; P6 = broken syntax drops only that call): 0 failures. It found
  two real bugs during development: text after a malformed DSML invoke became content and swallowed the later
  invokes, and skipping a nameless call blindly misread markup inside its values. P4 skips cuts inside a value
  that holds a recovery marker: such a prefix is the same text as a malformed call that rule 1 recovers.
* Mutants (`eval/mutants_tags.py`): 9 planted bugs, 0 missed. "No recovery" is caught only by fixtures (fuzz avoids
  ambiguous values by design); "malformed text becomes content" only by P6.
* Engines on the same fixtures (CanIToolCall 17 Dec snapshot, data only): GLM vLLM 44/54, SGLang 34/54,
  llama.cpp 44/54; DSML vLLM 49/57, SGLang 50/57, llama.cpp 30/57. All covered fixtures: vLLM 209/281, SGLang
  209/281. As before, earlystream's rules were written with these fixtures visible; this is not a held-out result.
* Not measured: speed against vLLM's GLM/DSML parsers (ParserEngine adapters `glm47`, `deepseek_v41`). They need
  the GLM-4.7 and DeepSeek-V4.1 tokenizers, which are not cached here.

## Update (2026-12-21): H100 server A/B (Modal)

* `results/server-ab-modal/README.md`: vLLM 0.34.0, Qwen3-0.6B, one H100, 16–256 streams, 3 repeats, identical
  output in every arm. At 256 streams Hermes keeps 0.620× of passthrough throughput and earlystream 0.735×
  (+18.5% tok/s over Hermes; repeat spread ≤2.6%). At 64–128 streams throughput is equal but mean ITL is 6.2 / 6.8 /
  8.5 ms and 11.0 / 12.6 / 16.5 ms (passthrough / earlystream / Hermes). Parser cost above vLLM's floor is 2.0–2.7×
  lower than Hermes. Billed $1.29.
* This is the first end-to-end throughput effect. It holds only against vLLM's older Hermes parser and only at high
  concurrency with a tiny model. The plugin wrapper probably accounts for much of earlystream's remaining 26%.

## Prior art found 2026-12-21 (changes the novelty picture)

Read from the projects' own docs, not their code:

* **llm-dialects** (github.com/cB-Sigma/llm-dialects, Apache-2.0, README only): hand-written char-at-a-time streaming
  parsers for 14 dialects including GLM and Qwen3-Coder. The README claims minimal marker holdback, identical events for
  any chunking, argument deltas that concatenate to valid JSON, and every-split-point testing over 222 cases. Not
  covered: DSML. Not stated: complexity. Self-reported: 10 of 14 dialects never run on a live model.
* **Hugging Face transformers response templates** (docs v5.27.0): a declarative per-model spec in
  tokenizer_config.json, with a streaming `ResponseParser` that holds partial end-markers back and casts arguments by
  schema. Spec-driven streaming is therefore not new.
* **llama.cpp autoparser** (docs/autoparser.md): derives a PEG parser from the Jinja template by rendering probe
  pairs and diffing, plus hand-written workarounds and handlers. No stated streaming, earliest-emission or
  chunk-invariance guarantees.
* **Earliest query answering** (Gauwin, Niehren, Tison 2009; Gienieczko et al., arXiv 2606.07408): theory of
  earliest output over streams, including bounded delay as a tractability condition.

**Consequence:** "a spec-driven, chunk-invariant streaming parser with minimal holdback" is not a novel contribution
by itself. What none of the above states: earliest emission as a proved property, which formats can be streamed at
all (delay bounds), the interaction of recovery contracts with streaming, or the template as a test oracle for every
engine.

## Earliest emission (2026-12-21): definitions and first results

**Definitions.** M is a reference batch semantics, from text to message. For a prefix p, E(p) = glb_c M(p+c) over all
completions c (field-wise longest common prefix; calls append-only). A streaming parser S is *sound* if S(p) ⊑ E(p),
and *earliest* if S(p) = E(p).

**Observation (soundness is free against itself).** An append-only parser whose batch result is "feed everything,
then finish" is sound with respect to its own batch semantics: what it emitted at p is part of every run that extends
p. So streaming correctness splits into (a) the batch semantics is right (conformance) and (b) the parser is
earliest for it. Both (a) and (b) need a fixed reference: a parser can hide lateness by also changing what a
truncated stream means (mutant "eager arguments wait for a string char" drops the held text at end of stream).

**Checker** (`eval/earliest.py`). E(p) is approximated from above by a finite completion bank, so S(p) = glb_bank(p)
is a *certificate* that S is earliest at p: the bank holds witness completions that disagree right after S(p).
S(p) ⊏ glb_bank(p) is only a candidate, to be explained by hand.

**First run.** 63,162 prefixes over 281 fixtures, both policies. Certified earliest everywhere except llama-json
(259 candidates in 8 fixtures). After adding witnesses (JSON call bodies; real continuations spliced from other
fixtures at the same context) two were real lateness bugs:
1. A whole-JSON output whose leading object closes without being a call (`{"p": 1} tail`) was held until end of
   stream, although no completion can make it a call: **unbounded** lateness. Fixed: content is decided when a part
   does not start with `{`, a closed part is not a call, or anything other than whitespace or `;` follows a closed
   part. Content then streams from that point on.
2. Whitespace before a held `<|python_tag|>` prefix was held, although that marker keeps the whitespace in front of
   it: one character late. Fixed.
After the fixes, all 63,162 prefixes are certified earliest under both policies, and conformance (281/281), soundness,
and all fuzzers are unchanged.

**Robustness bug found by the checker.** A continuation that puts a raw control character or an invalid escape in a
JSON key made the Hermes/DeepSeek lexer raise `JSONDecodeError`, crashing the parser instead of treating the call as
malformed. Fixed: such a key matches no key, and such a name is not committed. The batch parse already rejected the
body. `eval/crash_fuzz.py`: 0 failures in 3,000 cases per format, both policies; the pre-fix parser fails on it.

**Lateness mutants** (`eval/mutants_earliest.py`, reference = unmodified parser). See `results/mutants-earliest.txt`.

**Inherent lag** (`eval/lag.py`, `results/lag.txt`; `eval/lag_scaling.py`, `results/lag-scaling.txt`).
lag(i) = i − max{ j ≤ i : M(x[:j]) ⊑ S(x[:i]) }, the input the output has not caught up with, measured against the
policy's own truncation semantics. On the fixtures the parser is certified earliest, so this is the lag of the
format, not of the implementation.

| family of inputs, size n | max lag, n = 10 / 100 / 1000 | class |
|---|---|---|
| Hermes, Qwen3 XML, one long string argument | 10 / 10 / 10 | bounded by the longest marker |
| llama, non-call JSON object, then n chars | 12 / 12 / 12 (24 / 114 / 1014 before the fix) | bounded |
| GLM, `</tool_call>` inside a value, then n chars | 22 / 112 / 1012 | unbounded |
| llama whole-JSON call with an n-char argument | 48 / 138 / 1038 | unbounded |

Witness pairs for the unbounded rows. No parser with these semantics can emit any of the n characters before the
decisive text arrives:
* GLM, p = `<tool_call>f<arg_key>a</arg_key><arg_value>v</tool_call>` xⁿ. With the continuation
  `</arg_value></tool_call>`, the value is `v</tool_call>xⁿ` and there is no content. At end of stream, recovery rule
  1 ends the value at the marker: the value is `v` and xⁿ is text after the call. The arguments disagree right after
  `v`, and the content is xⁿ in one case and empty in the other. So E(p) holds every x, under both policies.
* llama, p = `{"name": "f", "parameters": {"a": "` xⁿ. With the continuation `"}}` the output is a call; with
  `"}} tail` all of it is content. The content is empty in one case and everything in the other, and there is a call
  in one and none in the other. So E(p) is empty: whole-output formats cannot stream a call at all.

So the unbounded delays come from two features of the semantics, not from the parsers: decisions that depend on end
of stream (whole-output formats), and recovery rules that reinterpret already-read text (rule 1). Without them, delay
is bounded by marker holdback.

**Random inputs** (`eval/earliest_fuzz.py`: fuzz-generator texts, a third with one random corruption). On corrupted
texts the checker found three more lateness classes, all on malformed output, all fixed:
1. Llama: a whole-JSON part that is no longer a JSON prefix (`{,`, `{"name": a`) is content at once. This uses
   `earlystream/jsonprefix.py`, an incremental JSON-prefix automaton.
2. GLM/DSML recovery: once a value-open appears in the text held after a recovery marker, the value ended at the
   marker. This is decided there, not at the next value close.
3. Typed values (GLM, DSML, Qwen3 XML) that no continuation can coerce any more fall back to the raw string, and are
   streamed as strings from that point (`TypedViable`). A value suspended at a recovery marker is a string if both
   outcomes are strings.
`eval/jsonprefix_check.py` checks the two safety properties the fixes rely on (50,000 cases, 0 failures): the
automaton accepts every prefix of valid JSON and agrees with json.loads on whole texts, and a typed value it rejects
coerces to its raw text under every continuation tried. It caught one unsound rejection (a lone `+` for `number`,
since `+0` coerces), fixed. Two more gaps in the continuation bank were filled: markers that DSML builds once a
block opens, and continuations that close nested JSON and add a call body. Seed 777, 300 texts per format: 0
candidates in every format and policy (about 430k prefixes per policy). Speed at 64 KB is unchanged (GLM 0.081 s,
DSML 0.080 s).

## Random-input certification, seed 4242, and one bank gap (2026-12-21)

- 600 texts per format, a third corrupted, both policies. Strict: 0 candidates. Eager: 1 candidate, `fuzz/glm/186` at
  prefix 423.
- Triage: a bank gap, not lateness. Parameter `p1` is typed `object`, and the held text
  `{"üü": 1, "": 1, "kkarg_value></tool_call>` can still become an object: the continuation
  `": 1}</arg_value></tool_call>` gives `"p1": {...}`, and end of stream gives the raw string. The parser shows exactly
  `"p1": `, which is the glb. The bank had JSON closers and marker closers but never a JSON closer followed by a
  marker; added (`eval/earliest.py`, `bank`). The text is now 0/0 in both policies, and the full run is repeated on
  the new bank.

## Classical anchor for the unbounded classes

- Mohri 1997 (Computational Linguistics vol. 23, §2, Theorem 6), stating Choffrut 1978 (thèse d'État, Paris 7; not
  read): a partial string function is subsequential iff it has bounded variation for d(u,v) = |u|+|v|−2|u∧v|, and
  preimages of rational sets are rational.
- Both witness pairs violate bounded variation under a content-first message encoding. Llama: inputs at d = 5
  (` tail`); GLM: d = 24 (`</arg_value></tool_call>`). In both, outputs are at distance ≥ 2n. Used in draft §3.3.
- Mohri's survey text was extracted with a stdlib-only script (no PDF tools installed); the extraction drops some
  glyphs, so the issue number is not cited.

## Delay instead of lag, Proposition 2, five unbounded features (2026-12-21)

- **Lag hid cases.** Lag is measured behind the truncated parse, so it is blind wherever truncation drops what is
  held. In eager mode an open typed value is dropped at truncation, so lag stayed at 10 while the value waited for
  its close. Strict calls are the same. This is §2.3's trap, in the metric.
- **New metric.** `eval/delay_scaling.py` measures per-character delay (release − read) on synthetic inputs with a
  payload, and certifies each input earliest. Results are in `results/delay-scaling.txt`.
- **Proposition 2 (draft §3.2).** Bounded lookahead for region ends (H1) plus per-character rendering (H2) give
  delay ≤ L in eager mode.
- **Five features break it, each with a witness checked against the parser:**
  - strict policy: a call exists only at its close;
  - content whitespace trimming: `hi`+spaces then `there`, against a call or end of stream;
  - typed values with a string fallback: 1ⁿ then close gives a number, 1ⁿ then `x` gives a string;
  - recovery rule 1;
  - Llama end-of-stream decisions.
- **Gauwin–Niehren–Tison slides read** (LATA 2009, from labri.fr). Delay is the number of tags between a candidate
  becoming complete and the first point where it can be selected. Bounded delay is decidable in polynomial time for
  deterministic automata, via ambiguity (words) and valuedness (trees). The paper itself is still unread: HAL blocks
  automated access.
- **EQA full text read** (arXiv 2606.07408v1): it shows an Ω(n) memory lower bound for some queries, and has no
  dichotomy result. The HTML has no reference list.

## Plugin overhead, CPU profile (2026-12-21)

- **Measured** on the 64 KB Hermes input, interleaved medians of 7 runs per token: passthrough 0.69 µs, bare parser
  1.23, plugin as run on the H100 4.93, plugin now 4.16.
- **Change:** `DeltaFunctionCall` is passed as a model, not dumped to a dict and validated again.
  `bench/plugin_chunks_check.py` confirms byte-identical `model_dump_json(exclude_unset=True)` chunks: 674,366 chunks,
  279 inputs, chunk sizes 1 and 7.
- **Tried and dropped:** `model_construct`, at 5.85 µs (Python-level in pydantic 2).
- **What's left** is mostly vLLM's three pydantic objects per argument token. In-server effect not yet measured
  (would need a GPU run).

## The declared typed-value contract (21 Dec 2026)

§3.4 said typed values have a streamable alternative. Built it and measured it instead of leaving it as a claim.

- `make_stream(..., contract='declared')`: a tag-format value whose declared types exclude string is read as a value
  of those types (jsonprefix.DeclaredValue). Anything else makes the call malformed instead of a string.
- First version accepted strict JSON only. On held-out Qwen3.5 outputs it changed 40 of 352 results: the model
  writes `True`/`False` and `00`. The second version accepts what coerce() accepts, rendered as canonical JSON, and
  changes 2 (both an empty boolean value, which the fallback reads as the string "").
- Eager delay of typed values: 1,012–1,027 at n = 1,000 under fallback, 0 under declared. Certified on fixtures and
  1,800 random texts in both policies (`results/earliest-declared.txt`).
- Fallback results unchanged at every prefix of 2,381 inputs against the committed parser.
- Checker validation: the first mutant run found nothing, because the checker used the mutant as its own reference.
  In eager mode a cut-off value keeps only what was shown, so a late lexer is earliest against itself
  (Proposition 1). With an independent copy of the package as reference, both mutants are caught
  (`results/mutants-declared.txt`). The REF hook now passes the contract through.
- Typed values in practice are short: median 1.5–4 characters, max 51–100 (`results/contract-impact.txt`, paper §3.5).
  So the "costly one in practice" wording in §3.4 was wrong and is gone: the unbounded delay applies to short values
  except objects and arrays.

## Gauwin–Niehren–Tison, journal version, read (21 Dec 2026)

We read the journal preprint (Elsevier, 6 Sep 2010, 52 pp.; the PDF is not in the repo) in full.
What it changed in the paper:
- Our E(p) is their "sufficient for selection" (Def. 3) with the universal schema; their delay (§4.2) is our
  release − read. Their schemas = grammar-constrained decoding for us (smaller C(p), larger E): new bullet in §3.4.
- Prop. 13 / Thm. 4: on words, unbounded delay iff a cycle through unsafe states; our witness pairs pump such a
  cycle. Noted in §3.3, without claiming their algorithm applies (our semantics are not finite-state).
- Prop. 6: bounded delay implies bounded concurrency, not conversely; their counterexample has the shape of our
  strict and Llama features. For an output transformation, undecided characters must be stored, so delay and
  memory coincide: Proposition 3 (new), premises checked on the parser (`eval/memory_witness.py`).
- First version of the Prop. 3 proof compared total message lengths; messages are ordered field by field, so the
  hypothesis is now "same length in every field" and the script checks it.
- The HAL copy (inria-00491495v1, deposited 6 Sep 2010, after acceptance) is the same file as the preprint; the published version was checked on 22 Dec 2026 and every cited number matches.

## Held-out GLM outputs (21 Dec 2026)

- GLM-4.6V-Flash (zai-org, MIT, rev 411bb4d), 352 outputs, same prompts/tools/sampling as heldout/generate.py plus the
  model's own top-k 2; one L40S on Modal, 399 s in the container (heldout/generate_glm_modal.py). GLM-4.5 layout.
- earlystream: 0 self-consistency failures; reference certified earliest on 152,177 prefixes in both policies.
- Engines (vLLM glm45, SGLang glm): value delay 0.1 / 0.2 tokens mean; both wrong on the same 3 calls (p03).
- 32 disagreeing outputs read: 28 unfinished calls, 2 open values closed by </tool_call> (recovery rule 1), 1 markup
  ambiguity, 1 undeclared dotted keys (SGLang reads JSON).
- Unfinished calls (heldout/unfinished_calls.py): vLLM non-streaming reports every unfinished GLM call (28) as a call,
  24 without the open argument; 9 of them ended at an end token, where finish_reason is tool_calls. Same pattern on
  Qwen (27 of 52; 3 at an end token).
- Harness fix: after_think splits at the first </think> (vLLM reasoning parsers partition on it). 3 GLM outputs have
  a second </think> inside a value; no Qwen output has two, so Qwen results are byte-identical.
- Declared contract: 0 of 352 GLM results change; 159 typed values all fit (eval/contract_impact.py, typed_lengths.py).

## Held-out DeepSeek V4.1 Flash outputs (22 Dec 2026)

- 352 outputs from Fireworks serverless `deepseek-v4p1-flash`, prompt rendered with DeepSeek's encoder and sent as
  token ids; returned token ids kept. 110 s, US$0.15 at published rates. 320 with DSML, 62 cut at 448 tokens.
- earlystream: 0 self-consistency failures; certified earliest on 203,108 prefixes (both policies); equals DeepSeek's
  own decoder on all 290 finished outputs. Declared contract: 0/352 change, 144 typed values.
- vLLM: 45 unfinished calls reported as calls (43 without the started argument; all at the limit, so finish_reason
  is `length`); 1 `string="true"` "null" re-typed to null by the ParserEngine's schema coercion.
- SGLang: `strip_string_param_value = True` (V3.2 detector, inherited by V4.1) trims 72 finished outputs' strings
  (64 write_file final newline, 8 edit_file old/new_string indentation); 1 call dropped when only the final `>` of
  `</｜DSML｜ calls>` was cut; holds whole invokes in streaming (names median 31 tokens late).
- Bedrock was tried first and refused on both AWS accounts (support case, automated denial).
