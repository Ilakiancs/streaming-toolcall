# As early as possible, and no earlier: earliest emission for streaming tool-call parsing

*Draft v0.3, 22 December 2026. Superseded: the paper's source is now paper/vldb/ (LaTeX, PVLDB template). Kept as a
record of the Markdown drafts; not updated.*

## Abstract

LLM serving engines turn a model's raw output into tool calls while it streams. A streaming parser can fail in two
ways. It can show text too early, and then the stream contradicts what the model meant. Or it can hold text too
long, and then agents wait and the server spends the time. Engines and libraries today make ad hoc choices between
the two, and no definition of the best possible behaviour exists to judge them by. We give one. For a reference
batch semantics M, the earliest output after a prefix p is E(p), the longest output that every completion of p
agrees on. A streaming parser is sound if it never shows more than E(p), and earliest if it always shows exactly
E(p).

Four results follow. (1) Soundness against a parser's own batch result is free: an append-only parser can never be
early with respect to itself. So both properties have to be measured against a fixed reference, and a parser can
hide lateness by redefining what a cut-off stream means, and so can a delay metric. (2) A sufficient condition for
bounded delay: bounded lookahead to find where a region ends, and per-character rendering. In seven tool-call
formats, delay is bounded by marker length except where one of five features breaks the condition: the strict
policy, whitespace trimming, typed values with a string fallback, recovery rules that reinterpret text already read,
and end-of-stream decisions (Llama). For each we give a pair of continuations proving that no parser can do better,
and each pair violates Choffrut's bounded variation. Because an undecided character must be stored, each feature
also forces memory linear in the payload on every sound parser. The typed-value feature can be removed: in a contract where the
declared type alone decides how a value is read, every typed value streams with delay 0, and on 1,056 real outputs
of three models only 2 results change. (3) A checker certifies earliestness prefix by prefix, using continuations as
witnesses. On our parser it found five lateness bugs, one of them unbounded, and a crash, all now fixed. The parser
is now certified earliest on all 63,162 prefixes of the 281 CanIToolCall fixtures and on about 1.3 million prefixes
of random and corrupted inputs, in both policies. (4) Measured token by token against the bound on 255 fixtures,
vLLM 0.34 is at or near it for most formats. SGLang 1.0 holds whole Qwen3-XML argument values (a mean of 671 tokens
late) and whole DeepSeek V3 and DSML calls. On 1,403 real outputs of four models in four formats, replayed on
the models' own tokens, the same pattern holds: vLLM is within 0.2 tokens of the bound on average, SGLang's XML
values are 58 tokens late, and its DSML call names a median of 31. On DeepSeek V4.1 Flash, earlystream returns the
same calls as DeepSeek's own decoder on all 290 finished outputs; SGLang changes 72 of them by trimming whitespace
from string values. Both engines also report calls the model never finished as finished ones: vLLM's
non-streaming parser returns all 28 unfinished GLM calls and all 45 unfinished DeepSeek calls as calls, 24 and 43
of them without the argument being written.
On an H100 at 256 concurrent streams, the earliest parser gives more throughput than vLLM's Hermes parser in two
runs: +18.5% and +24.4%.

## 1 Introduction

A model that calls tools writes the call as text in its own format: JSON inside `<tool_call>` tags (Hermes,
Qwen3), XML-like parameters (Qwen3-Coder), `<arg_key>`/`<arg_value>` pairs (GLM), DeepSeek's DSML markup, or a bare
JSON object for the whole output (Llama 3). The serving engine has to separate content, reasoning and calls *while
tokens arrive*, so that clients can start acting on a call, and show its arguments, before generation ends.

Doing this right is harder than it looks, and engines get it wrong in both directions:

- **Too early.** A parser that shows `<tool_ca` as content, or starts a call whose name is still growing, shows
  something no later text can take back. CallDiff measures 1,023 streaming divergences in 1,356 token-boundary
  variants on SGLang 0.5.23 [CallDiff]. It shows that in the right setting they become authorization bypasses.
- **Too late.** A parser that waits for the end of a call, or of the stream, is safe. But an agent writing a file
  sees nothing until the whole file is written, and the server holds the text in memory. CallDiff's fix buffers
  tool-call bytes until end of stream; the paper does not measure what that costs.

There is no stated optimum between these. Libraries promise "nothing emitted that might be taken back" and that a
split marker "is held, minimally, until it is decided" [llm-dialects]. Hugging Face's response parser holds tokens
"until we're sure" [HF]. Neither defines when "decided" is, or checks that it is reached.

We define it, following earliest query answering for streamed trees, where an answer is output "as soon as the
node is guaranteed to be an answer" [EQA-streamed]. Here what is output is a growing message (content, reasoning,
calls with argument text), not a set of nodes. The optimum depends on a batch semantics M: what the finished
output means, including what a cut-off or malformed output means. We take M from CanIToolCall's fixtures and
recovery contract, and make it explicit.

**Contributions.**
1. A definition of sound and earliest streaming for tool-call parsing, relative to a reference batch semantics
   (§2). The observation that soundness against a parser's own batch result is free, so both properties need a
   fixed reference, and lateness can hide in truncation semantics (§2.3).
2. Where delay comes from (§3): a sufficient condition for bounded delay (Proposition 2), and five features of
   current formats that break it. For each, a pair of continuations proves the lower bound for every parser, and the
   same pair forces memory linear in the payload (Proposition 3).
   Under the fallback rule, every non-string argument of Qwen3 XML, GLM and DSML waits for its close. We give and
   implement a contract without the fallback, under which they stream, and measure what it changes (§3.5).
3. A checker that certifies earliestness at each prefix with witness continuations, validated with planted-late
   mutants (§4). It found five lateness bugs and a crash in our own parser.
4. A parser, earlystream, certified earliest on every prefix of the 281 CanIToolCall fixtures and of 6,300 random
   and corrupted texts, in both policies. Its cost is linear in output length (§5).
5. A token-level measurement of vLLM 0.34 and SGLang 1.0 against the bound (§6), and an end-to-end throughput
   measurement on a T4 and an H100 (§7).

## 2 Definitions

### 2.1 Messages and the prefix order

A message is a triple (content, reasoning, calls), where each call is a name, an argument string and a completeness
flag. a ⊑ b if a's content and reasoning are prefixes of b's, a has at most as many calls, corresponding calls have
equal names, and each argument string of a is a prefix of b's. This is what a client can see grow: text is
appended, calls are appended, and arguments are appended. For a set of messages, glb is the field-wise longest
common prefix. A later call is included only if every earlier call is identical in all the messages.

### 2.2 Sound and earliest

A batch semantics M maps a complete model output to a message. For a prefix p, let C(p) be all strings c (including
the empty string: the model may stop) and define

    E(p) = glb { M(p·c) : c ∈ C(p) }.

E(p) is what every possible future agrees on: the most any parser can show after p without risking a contradiction.
A streaming parser S, which shows S(p) after reading p, is **sound** if S(p) ⊑ E(p) for every p, and **earliest**
if S(p) = E(p) for every p. An earliest parser is automatically chunk-invariant: S(p) depends on p only, not on how
p was split into deltas.

C(p) is the set of *all* strings. In the terms of Gauwin, Niehren and Tison, this is the universal schema: they
restrict continuations to the documents a schema allows [GNT 2011, Def. 3, §4.4]. A smaller set of continuations
can only make E larger. Grammar-constrained decoding is such a schema, and §3.4 returns to it.

Two policies give two semantics, and so two optima. Under **strict**, a call exists only once its own close marker
arrives. Unfinished or malformed calls are not calls, as CanIToolCall's recovery contract requires. Under
**eager**, a call is committed once its name is complete and its arguments stream. A call that ends unfinished is
kept and flagged incomplete, and nothing already shown is retracted.

### 2.3 Soundness against yourself is free

**Proposition 1.** Let S be a parser that only appends to its message, and let its batch result be "feed the whole
text, then finish": M_S(t) = finish(S after t). Then S is sound with respect to M_S.

*Proof.* For any completion c, M_S(p·c) is reached from the state after p by appending only. So S(p) ⊑ M_S(p·c) for
every c, hence S(p) ⊑ glb = E_S(p). ∎

So "stream equals non-stream" and "the stream never contradicts itself" are consequences of construction, not
achievements. What has to be checked is (a) that M_S is the *right* semantics (conformance against fixtures), and
(b) that S is earliest for it. The reference must be fixed independently of the parser under test. Otherwise a
parser can hide lateness by also changing what a truncated stream means. Our mutant "eager arguments wait for a
string char" does exactly this: it holds argument text and drops it at end of stream. Against its own semantics it
is sound by Proposition 1 and passes every stream-equals-batch test; against the unmodified parser's semantics it is
946 prefixes late (§4.2).

## 3 Where delay comes from

### 3.1 Delay

Take a text x. A character read at prefix length j is *released* at the first i ≥ j at which the earliest output
E(x[:i]) contains its contribution to the message, and its delay is i − j. This is the delay of earliest query
answering. Gauwin, Niehren and Tison count, for an answer, the events from the one at which it is complete onward at
which it is not yet selected in every continuation [GNT 2011, §4.2]. Read event j counts and release event i does
not, so their count is our i − j. A format and policy has *bounded delay* if one k bounds the delay of every character of
every input. Delay is a property of the semantics, since an earliest parser releases each character exactly when E
does.

We first measured something else: lag behind the truncated parse, i − max{ j ≤ i : M(x[:j]) ⊑ S(x[:i]) }. It hides
the cases that matter. Stopping inside a typed value drops that value, so a stream that holds the value is never
behind the stop-here answer, and the lag stays at 10 while the value waits for its close. This is the trap of §2.3
again, in the metric instead of the parser. Delay does not depend on what a cut-off stream means.

### 3.2 A sufficient condition

**Proposition 2** (eager policy). Suppose that after reading p, the reference semantics is inside a *region* that
began at position s: the content, or the value of an argument of a call whose name is in E(p). Suppose the region's
place in the message is the same for every completion of p, and:
- **(H1) bounded lookahead:** for every position k ≤ |p| − L in the region, whether the region ends at k is
  determined by x[:k+L], and so by p;
- **(H2) per-character rendering:** the region's text t contributes enc(t) to the message, where enc(uv) =
  enc(u)·enc(v) (the identity, or JSON string escaping), and nothing else in the message depends on t.

Then E(p) contains enc(p[s:|p|−L]), so every character of the region is released at most L characters after it is
read.

*Proof.* By (H1), ends at positions k ≤ |p| − L are decided by p alone. The semantics is still inside the region
after p, so none of them is an end, and in every completion p·c the region ends after |p| − L. Its text in p·c
therefore starts with p[s:|p|−L], and by (H2) every M(p·c) contains enc(p[s:|p|−L]) at the same place. ∎

Which regions satisfy the hypotheses:
- **Marker-terminated regions.** A region that ends at the first occurrence of a marker satisfies (H1), with L the
  longest marker length. It has a sharper bound: only the longest suffix that is a proper prefix of a marker is ever
  held.
- **JSON values.** A JSON value that ends at its closing bracket satisfies (H1) with L = 1.
- **The seven formats:**
  - Hermes and DeepSeek arguments are JSON text passed through.
  - Qwen3-XML string values are marker-terminated.
  - GLM and DSML string values are marker-terminated until a call-close or next-parameter marker appears inside them.
    From then on recovery applies (feature 4 below) and (H1) fails.
  - Content satisfies (H2) except for runs of whitespace, which may be trimmed (feature 2).
  - A string-or-null value violates (H2) only by its first four characters (`None`, `null`), so its delay stays
    bounded.

In eager mode, then, these regions have delay bounded by marker length. Proposition 2 is sufficient, not necessary.

**Checked mechanically.** The hypotheses are argued above from the format specs. Their conclusion can also be checked
without a continuation bank. Our parser is the reference, so it is sound against it (Proposition 1) and shows no
more than E. If the parser holds back at most L characters of a region, then so does E.

`eval/holdback_check.py` checks this on every region body made of up to three *atoms*, plus 20,000 random longer
bodies per region:
- the atoms are every proper prefix of every marker that can end or interrupt the region, plus `x`, a space and a
  newline;
- full recovery markers are excluded, since recovery is unbounded (§3.3, feature 4);
- JSON arguments are covered by a small JSON grammar whose strings are built from the same atoms, escapes and
  non-ASCII characters.

It covers content in five formats (both policies), Qwen3 XML, GLM and DSML string values, and the JSON arguments
of Hermes and DeepSeek V3/V3.1: 2.4 million inputs and 110 million prefixes in all (`results/holdback-check.txt`).
- **No prefix was unsound.**
- **The held text always had the predicted form.** It was a proper prefix of a terminator, for content after a
  whitespace run, and empty for JSON.
- **The maximum held matched the bound.** It equalled the longest proper marker prefix in every region (10 for
  `<tool_call`, 24 for XML's `\n</parameter>\n</function`), except DSML content (21 against 22). JSON arguments
  held nothing.

### 3.3 Five ways to lose it, each with a lower bound for every parser

Each feature below breaks one hypothesis or premise of Proposition 2. Each comes with two completions of the same
prefix that disagree on n characters, so no parser can release those characters before the disagreement is resolved.

1. **Strict policy** (premise: the call is in E). p = `<tool_call>\n{"name": "f", "arguments": {"a": "` xⁿ. With
   `"}}\n</tool_call>` the call exists with xⁿ in its argument. At end of stream there is no call. Every argument
   character waits for the call's close.
2. **Whitespace trimming** (H2). Content whitespace directly before a call, or at end of stream, is dropped. With
   p = `hi` + n spaces, the continuation `there` gives the content `hi`, n spaces, `there`. A call or end of stream
   gives `hi`. The spaces wait for the next non-space character.
3. **Typed values with a string fallback** (H2). A tag-format value is coerced to its declared type, and falls back
   to the raw string if it does not fit. With p = `<parameter=a>\n` 1ⁿ, closing the value gives `{"a": 11…1}`. One
   more `x` gives `{"a": "11…1x"}`. They disagree right after `{"a": `, so the whole value waits for its close.
4. **Recovery that reinterprets text already read** (H1). CanIToolCall's rule 1 lets an unclosed value end at a
   call-close or next-parameter marker. Text after such a marker is undecided until the value's close arrives (it
   was text) or a value-open arrives first (the value ended at the marker). With p =
   `<tool_call>f<arg_key>a</arg_key><arg_value>v</tool_call>` xⁿ, the continuation `</arg_value></tool_call>` gives the
   value `v</tool_call>`xⁿ and no content. End of stream gives the value `v` and xⁿ as content.
5. **End-of-stream decisions** (premise: the region's kind is fixed). Llama 3's output is a call only if *all* of it
   is `;`-separated call objects. With p = `{"name": "f", "parameters": {"a": "` xⁿ, the continuation `"}}` gives a
   call. `"}} tail` gives the whole text as content. Nothing of a Llama call can be streamed.

All five pairs were checked against the parser (`eval/delay_scaling.py`, `notes/prototype.md`).

**The classical form.** Choffrut characterised the string functions that a subsequential transducer can compute
(a deterministic finite-state machine that writes output as it reads). They are the functions of *bounded
variation* for d(u, v) = |u| + |v| − 2|u ∧ v|, where u ∧ v is the longest common prefix, plus a regularity
condition [Mohri 1997, Thm 6, after Choffrut 1978]. Every pair above violates bounded variation. The two inputs
differ by a continuation of fixed length, so they stay within a constant d of each other for every n. Under a
content-first encoding of messages, their outputs are at distance at least n. Unbounded inherent delay is the
streaming face of unbounded variation.

**The automaton form.** For queries on words given by deterministic automata, delay is unbounded exactly when a cycle
of the automaton passes only through states that are not yet safe for selection. In that case a word pumps the
cycle, and otherwise the delay is the longest path through such states [GNT 2011, Prop. 13, Thm. 4]. Each pair above
has this shape. It repeats one unit (x, a space, a digit) in a state where neither completion is ruled out yet. Our
semantics track JSON nesting and declared types, so they are not finite-state, and the algorithm does not apply to
them directly.

**Unbounded delay is unbounded memory.** In node selection the two come apart. A query that selects the first letter
of every word ending in `b` has unbounded delay but only one undecided candidate at a time [GNT 2011, after Prop.
6]. That is the shape of features 1 and 5. A candidate there costs one pointer. Here an undecided character has to
be stored, so the two coincide.

**Proposition 3.** Model a streaming parser as a machine whose output delta for each input depends only on its state
and that input. Take a prefix q, a continuation c, and a set of payload characters Σ. Suppose that for all u ∈ Σⁿ:
- E(q·u) is the same message W;
- the messages M(q·u·c) are pairwise distinct and have the same *shape*: the same length in every field (content,
  reasoning, number of calls, each call's name and arguments).

Then every sound streaming parser whose final output is M has at least |Σ|ⁿ different states after the prefixes q·u.
That is, it needs n·log₂|Σ| bits of memory.

*Proof.* Suppose q·u and q·u′ lead to the same state, with u ≠ u′. Then reading c and finishing appends the same
delta Δ to both, so the final messages are S(q·u)·Δ and S(q·u′)·Δ. They have the same shape, so S(q·u) and S(q·u′)
have the same length in every field. Both are prefixes of W (soundness), so they are equal field by field. Then
the final messages are equal, which contradicts distinctness. ∎

The five pairs of this section meet the hypotheses with |Σ| = 2, each payload character rendering as one character
(`eval/memory_witness.py`, all 1,024 payloads at n = 10, sampled inputs certified earliest). So whitespace
trimming, typed values with a fallback, recovery rule 1, Llama's end-of-stream rule and the strict policy each force
every correct parser to buffer the payload itself:
- **Strict.** Every correct parser buffers each call until its close. CallDiff's fix, which holds calls to the end
  of the stream, pays this memory and more.
- **Bounded delay.** A parser at the bound of a format with bounded delay k holds at most k undecided characters at
  any time, beyond its own nesting and type state.

### 3.4 Table 1, and what it means for format design

Every input below is certified earliest by the checker (§4) in both policies, so the numbers belong to the format,
not to our parser. Delay is the maximum over the n payload characters.

| input (payload of n characters) | eager delay, n = 10 / 100 / 1,000 | strict delay, n = 1,000 | class |
|---|---|---|---|
| Hermes, string argument | 0 / 0 / 0 | 1,016 | bounded |
| Qwen3 XML, string value | 0 / 0 / 0 | 1,038 | bounded |
| Qwen3 XML, value made of `</parameter`x repeated | 11 / 11 / 11 | 1,045 | bounded (marker length) |
| Hermes, content made of `<tool_cal`x repeated | 9 / 9 / 9 | 9 | bounded (marker length) |
| DSML, `string="true"` value | 0 / 0 / 0 | 1,034 | bounded |
| Hermes, spaces inside content | 11 / 101 / 1,001 | 1,001 | trimming |
| Qwen3 XML, integer value | 35 / 125 / 1,025 | 1,038 | typed |
| GLM, integer value | 22 / 112 / 1,012 | 1,024 | typed |
| DSML, `string="false"` value | 28 / 118 / 1,018 | 1,034 | typed |
| GLM, `</tool_call>` inside a value | 22 / 112 / 1,012 | 1,024 | recovery |
| Llama, whole-JSON call | 14 / 104 / 1,004 | 1,004 | end of stream |

(Full table, 19 input families under the fallback contract and 9 under the declared contract of §3.5, every row
certified: `results/delay-scaling.txt`.)

The unbounded classes are design choices, and each has a streamable alternative:
- **Typed values:** every integer, boolean or object argument in Qwen3 XML, GLM and DSML waits for its close.
  - The cause is the fallback to the raw string, not the typing. §3.5 removes the fallback and measures the result.
  - DSML's `string="true|false"` attribute fixes the kind before the value starts, but a `false` value still falls
    back.
  - In real outputs most typed values are short (§3.5): the wait matters for object and array values, and for
    engines that wait longer than the bound (vLLM shows such values only after the next parameter, §6).
- **Trimming** costs only the length of a whitespace run, which is short in practice.
- **Recovery rules** trade latency for robustness, and a contract writer can now state that trade precisely. Rule 1
  makes delay unbounded, because whether a value ended at a marker depends on text arbitrarily far ahead. Suppose a
  rule ended a value at a call-close marker only when the next value-open, or the end of the stream, follows at
  once. That rule decides within one marker length of the call-close, so it keeps (H1).
- **Strict** is a policy, not a format: it buys "a call exists only when complete" with a delay of the call's
  length.
- **Constrained decoding is a schema** (§2.2). If a grammar guarantees well-typed values, the fallback never
  applies, so typed values become as streamable as under the declared contract of §3.5. The strict pair needs a
  stream that ends inside a call. A decoder can still be cut there by a token limit, so a grammar removes that pair
  only if a cut call is excluded too. We have not measured engines under constrained decoding.

### 3.5 A streamable typed-value contract

Under the **declared** contract, the declared type alone decides how a tag-format value is read. A value whose
declared types exclude `string` is read as JSON of one of those types. Anything else makes the call malformed, so
strict drops it and eager flags it incomplete. It never becomes a string.

Real models do not write strict JSON. In the held-out outputs (§5.3), Qwen3.5-0.8B writes `True`, `False` and minutes
as `00`, so the contract
accepts the same spellings as CanIToolCall's coercion:
- `True`/`False`/`None` and `true`/`false`/`null`;
- numbers with a leading `+` or leading zeros, `.5` and `1.`.

Each is rendered as canonical JSON (`00` becomes `0`, `.5` becomes `0.5`). `NaN` and `Infinity` are rejected:
Python's `json.loads` accepts them, but they are not JSON.

The value then streams as it is read:
- a literal is held until it is complete, at most 5 characters;
- a number streams digit by digit, holding only a `+`, a run of leading zeros, or a `.` until its next character;
- objects and arrays stream as JSON text.

Only the run of leading zeros is unbounded, and it is like trimming. The value lexer is property-tested against the
fallback coercion (`eval/declared_check.py`, 50,000 cases, 0 failures). An accepted value equals what the fallback
coerces it to. A rejected value is one the fallback would turn into a string.

| | fallback (CanIToolCall) | declared |
|---|---|---|
| eager delay, typed values (Qwen3 XML integer and object, GLM integer, DSML `string="false"`), n = 1,000 | 1,012–1,027 | 0 |
| certified earliest, fixtures / random texts (both policies) | yes / yes | yes / yes (41,877 / 410,442 prefixes, 0 / 0) |
| CanIToolCall tag-format fixtures whose result changes, strict / eager | – | 0 / 1 of 169 |
| held-out Qwen3.5-0.8B outputs whose result changes, strict / eager | – | 2 / 2 of 352 |

What changes:
- **Held out.** The 2 held-out changes are both `<parameter=repeat></parameter>` for a boolean. The fallback reads
  it as the string `""`, which is not a boolean either. The declared contract makes the call malformed.
- **Fixtures.** The one fixture change is a GLM stream cut inside `3.14`. Under the fallback the cut drops the
  number. Under the declared contract it was already streamed, so the incomplete call keeps it.
- **Unchanged.** Results under the fallback contract are unchanged at every prefix of 2,381 inputs, against the
  parser before the contract was added.
- **GLM.** On the 352 held-out GLM-4.6V-Flash outputs (§5.3) the declared contract changes no result in either
  policy. All 159 typed values in their calls fit their declared type.
- **DSML.** On the 352 held-out DeepSeek V4.1 Flash outputs (§5.3) it changes no result either. All 144 typed
  values fit their declared type.

How long typed values are in practice (Table 3):

| | values | typed | typed length median / max | string length median / max |
|---|---|---|---|---|
| held-out Qwen3.5-0.8B (Qwen3 XML) | 733 | 180 (25%) | 1.5 / 51 | 6 / 1,198 |
| held-out GLM-4.6V-Flash (GLM) | 624 | 159 (25%) | 2 / 51 | 8 / 1,451 |
| held-out DeepSeek V4.1 Flash (DSML) | 613 | 144 (23%) | 2 / 51 | 8 / 1,516 |
| CanIToolCall fixtures, Qwen3 XML | 99 | 34 (34%) | 2 / 89 | 6 / 3,838 |
| CanIToolCall fixtures, GLM | 75 | 16 (21%) | 4 / 100 | 6 / 2,999 |

The unbounded delay is real, but the values it applies to are short. A contract writer gives up little by dropping
the fallback, and gains a format in which every kind of value streams. The recovery rule (feature 4) is untouched.

## 4 Certifying earliestness

### 4.1 The checker

E(p) quantifies over infinitely many completions. The checker (`eval/earliest.py`) evaluates M on a finite bank
B(p) of completions and computes glb_B(p). Since B(p) ⊆ C(p), glb_B(p) ⊒ E(p). Hence:

- if S(p) = glb_B(p), then S(p) ⊒ E(p), and S is *proved* not late at p. The bank holds witnesses that disagree
  right after S(p). Together with Proposition 1 (S(p) ⊑ E(p) against its own semantics), S(p) = E(p);
- if S(p) ⊏ glb_B(p), it is a *candidate* lateness: either S is late, or the bank lacks a witness. Every candidate
  is explained by hand.

The certificates in §4.3 are against the parser's own batch semantics. Conformance (§5.3) is what ties that
semantics to the CanIToolCall contract. The mutants (§4.2) use the unmodified parser as a fixed reference, as §2.3
requires.

The bank holds:
- the empty completion (end of stream) and the true remainder;
- single characters;
- every marker of the format, including those a format builds at run time;
- completions of a marker that p ends inside;
- closer sequences before markers;
- JSON call bodies, and closers that complete any open JSON structure and add `"name"`/`"parameters"` at the top
  level, alone or followed by a marker (a typed tag value that holds JSON);
- real continuations spliced from other texts of the same format at the same 1–8 character context.

Candidates that turned out to be bank gaps were fixed by adding witnesses, never by changing what counts as late.
The last one came from the seed-4242 run. A GLM parameter typed `object` held
`{"üü": 1, "": 1, "kkarg_value></tool_call>`. The parser showed only `"p1": `, because `": 1}</arg_value></tool_call>`
still makes the value an object, but the bank had no JSON closer followed by a marker. Once that witness was added,
the text and the whole run were 0.

### 4.2 Validation

- **Planted lateness.** A wrapper that hides the last content character of the streamed message: 1,407 late prefixes
  reported, all correctly attributed.
- **Mutants** (`eval/mutants_earliest.py`, reference = unmodified parser, `results/mutants-earliest.txt`). Each
  mutant is a one-line change to one of the three parser modules. The late ones keep the batch result on (almost)
  every fixture text but stream later; the early ones show text that a later character can contradict. All 8 are
  caught, in every policy where they apply:

  | mutant | kind | policies | batch result unchanged | late prefixes | unsound prefixes |
  |---|---|---|---|---|---|
  | content holds one extra char | late | both | 112/112 | 1,255 | 0 |
  | whitespace waits for a held marker | late | both | 112/112 | 13 | 0 |
  | whole-JSON content waits for the end | late | both | 112/112 | 14 | 0 |
  | eager arguments wait for a string char | late | eager | 110/112 | 946 | 0 |
  | XML value holds one extra char | late | eager | 57/58 | 4,554 | 0 |
  | GLM/DSML value holds one extra char | late | eager | 108/111 | 6,664 | 0 |
  | trailing whitespace emitted early | early | both | 91/112 | 0 | 2,300 |
  | no content marker holdback | early | both | 32/112 | 0 | 14,244 |

  The three eager-only mutants hold argument text that strict mode never streams, so in strict they change nothing.
  The early mutants are caught only because the reference is the unmodified parser: against their own semantics
  they would be sound by Proposition 1.
- **Declared-contract mutants** (`eval/mutants_declared.py`, `results/mutants-declared.txt`, eager, 169 fixtures and
  300 random texts). "Numbers wait for the close" is 5,400 prefixes late, and "literals wait for the close" 2,271;
  the unmodified lexer is 0.
  - Both are reported unsound at a few prefixes too: when a held value turns out bad they drop it and append later
    arguments after the gap.
  - The first run checked them against their own semantics and found nothing. In eager mode a cut-off stream keeps
    only what the parser showed, so by Proposition 1 a mutant is never late against itself. With an independent
    copy of the unmodified parser as the reference, both are caught. This is §2.3's trap, met again in practice.

### 4.3 Coverage

Table 5 lists every input set the checker has certified, in both policies.

| input set | texts | prefixes per policy | candidates, strict / eager |
|---|---|---|---|
| CanIToolCall fixtures (17 Dec snapshot) | 281 | 63,162 | 0 / 0 |
| random texts, seed 777, ⅓ corrupted | 2,100 | ~430,000 | 0 / 0 |
| random texts, seed 4242, ⅓ corrupted | 4,200 | 868,624 | 0 / 0 |
| declared contract: tag-format fixtures | 169 | 41,877 | 0 / 0 |
| declared contract: random tag-format texts, seed 4242 | 1,800 | 410,442 | 0 / 0 |

## 5 A parser at the bound

### 5.1 Design

earlystream reads one character at a time and is driven by a small per-format spec (markers, body layout). Its state
after p depends only on p, so chunk boundaries cannot change anything. Text is held only while it could still be a
marker, or while recovery or type coercion is undecided. The batch parse is the same machine run to the end. Work
per character is O(1) amortised, plus marker-length terms.

### 5.2 What the checker found in it

1. **Unbounded:** a Llama output whose leading object closes without being a call (`{"p": 1} tail`) was held to the
   end of the stream. Its content delay grew with the text; it is 0 now (Table 1). Fixed: content is decided once
   a part does not start with `{`, is no longer a JSON prefix, is closed without being a call, or is followed by
   anything but whitespace or `;`.
2. Whitespace before a held `<|python_tag|>` prefix was held, though that marker keeps it: one character late.
3. GLM/DSML recovery was decided at the next value close instead of at the first value-open in the held text.
4. Typed values that no continuation can coerce any more fall back to the raw string, but they were held until the
   value closed.
5. A string value suspended at a recovery marker before its first character did not show its opening quote,
   although both outcomes are strings.
6. **Crash:** a continuation that put a raw control character or invalid escape in a JSON key made the Hermes and
   DeepSeek lexer raise instead of treating the call as malformed. A fuzzer of random marker fragments and control
   characters (`eval/crash_fuzz.py`) reproduces it on the old code; the fixed code has 0 failures in 3,000 cases per
   format.

Fixes 1 and 4 need to know when text can no longer become valid JSON, or a value of a declared type. For this we use
an incremental JSON-prefix automaton and a viability test for typed values. An unsound rejection here would make the
parser early, so both are property-tested (`eval/jsonprefix_check.py`, 50,000 cases):
- the automaton accepts every prefix of valid JSON, and agrees with `json.loads` on whole texts;
- a value the viability test rejects coerces to its raw text under every continuation tried.

The test caught one unsound rejection during development: a lone `+` for a `number` parameter, since `+0` coerces.

### 5.3 Conformance and cost

- **Conformance:** 281/281 CanIToolCall fixtures in both policies. vLLM 0.34.0 and SGLang 1.0.0 each pass 209/281 of
  the same fixtures under their own parsers.
- **Self-consistency:** 0 stream ≠ non-stream, 0 non-monotone deltas, and 0 soundness violations over 63,162
  prefixes.
- **Held out:** 704 real outputs of Qwen3-0.6B and Qwen3.5-0.8B, never seen during design. There are 0
  self-consistency failures (stream ≠ non-stream, non-monotone, unsound prefix, invalid arguments). Of 91
  disagreements with vLLM and SGLang, all triaged by hand, 60 are engine errors and 14 are judgment calls. In 3,
  earlystream is weaker: the model stopped inside a value with no close tags, SGLang recovers the value, and
  earlystream rejects the call.
- **Held out, GLM:** 352 outputs of GLM-4.6V-Flash (10.3B, MIT, revision `411bb4d`), generated after the parser was
  frozen. The prompts and tools are the same, and so are temperature 0.8, top-p 0.95 and 448 new tokens; the model's
  own generation config adds top-k 2 (`heldout/generate_glm_modal.py`; one L40S on Modal, 399 s). 298 outputs contain
  call markup, in GLM-4.5 layout. There are 0 self-consistency failures in either policy. 32 outputs disagree with an
  engine; we read all of them:
  - 28 are calls the model never finished: 19 at the token limit, 9 ended by an end token. earlystream reports no
    call (strict) or a call marked incomplete (eager). The engines' handling is in §6.
  - 2 are values the model left open before `</tool_call>`. earlystream closes the value at `</tool_call>`, as
    rule 1 of CanIToolCall's proposed recovery contract says. Both engines return the call without that argument,
    which is the real-output counterpart of fixture `glm/glm47-missing-last-close-arg-value`.
  - 1 puts call markup inside a value (the prompt asks for a note about markup). Neither reading recovers what the
    model meant; we count it as a judgment call.
  - 1 uses undeclared dotted keys (`filters.max_price`). SGLang's non-streaming parser reads their values as JSON,
    the others as strings: a judgment call.
  - The harness splits reasoning at the first `</think>`, as vLLM's reasoning parsers do. Three GLM outputs write a
    second `</think>` inside a value; splitting at the last one, our first choice, hid those three calls from the
    engines.
- **Held out, DSML:** 352 outputs of DeepSeek V4.1 Flash, generated after the parser was frozen. The model is too
  large to host cheaply, so the outputs come from Fireworks' serverless endpoint (`deepseek-v4p1-flash`, 22 Dec
  2026, US$0.15). To keep the input exactly as DeepSeek specifies, the prompt is rendered with DeepSeek's own encoder
  (`encoding/encoding.py`, revision `dba1be0`), sent as token ids, and the completion's token ids are kept and decoded
  with the pinned tokenizer; the text the API returns equals the decoded ids in all 352
  (`heldout/generate_api_dsml.py`). Prompts, tools and sampling are as above. 320 outputs contain DSML markup and 62
  stop at the token limit. There are 0 self-consistency failures in either policy.
  - **Against DeepSeek's decoder.** DeepSeek's encoder ships a reference decoder (`parse_message_from_completion_text`).
    On all 290 outputs that ended with an end token, earlystream's calls equal its calls, names and arguments. vLLM's
    equal them on 289 and SGLang's on 218. The decoder rejects cut text, so the 62 cut outputs are compared with the
    engines only.
  - **vLLM, 46 outputs.** 45 are calls the model never finished (§6). In 1 the model writes `label` with
    `string="true"` and the text `null`, for a string-or-null parameter. DeepSeek's decoder and earlystream return the
    string `"null"`. vLLM's DSML converter does too, but its parser engine then re-types every string argument by the
    tool's schema and returns `null`, overriding the type the model declared.
  - **SGLang, 73 outputs.** 72 have whitespace trimmed from string values: its DeepSeek V3.2 detector sets
    `strip_string_param_value = True`, and the V4.1 detector inherits it. In 64, `write_file` loses the file's final
    newline. In 8, `edit_file` loses the leading indentation of both `old_string` and `new_string`, so an exact-match
    edit looks for text that is not in the file. In the last one the token limit cut only the final `>` of
    `</｜DSML｜ calls>`, after the call had closed: earlystream and vLLM return the finished call, SGLang returns none.
- **Cost:** for one 64 KB call, total parser time is 0.036–0.038 s for Hermes and DeepSeek V3/V3.1, against 1.70–7.98 s
  for vLLM's parsers and 17–258 s for SGLang's. vLLM and SGLang re-parse the accumulated text on every delta, so their
  per-token cost grows with output length; earlystream's stays at about 1.4 µs. For GLM and DSML, earlystream takes
  0.08 s, and vLLM's newer linear parsers 0.165 and 0.218 s through its serving path.

## 6 How far production parsers are from the bound

**Setup** (`bench/engines_earliest.py`, `analysis/engines_earliest.py`).
- **Inputs:** 255 fixtures, each tokenized once with the format's pinned tokenizer and replayed one token per delta,
  identically for every engine. Llama is skipped: no tokenizer is pinned.
- **Engines:** vLLM 0.34.0 through its serving path (`ParserManager` → `parse_delta`); SGLang 1.0.0 through
  `FunctionCallParser.parse_stream_chunk`.
- **Reference:** our eager parser, certified earliest at every character prefix, so at each token boundary it shows
  exactly E.
- **Metrics:** for each expected call the engine gets right, we record three release tokens: the first token at
  which the full name is visible, at which each decoded character of the string values is visible, and at which the
  arguments parse to the expected object. delay = engine − reference.

| engine | format | calls correct | name delay med / max | value delay mean / p90 / max (tokens) | chars late / early |
|---|---|---|---|---|---|
| vLLM | Hermes | 43/44 | 0 / 0 | 0.0 / 0 / 1 | 1 / 0 |
| vLLM | Qwen3 XML | 54/57 | 0 / 2 | 0.0 / 0 / 11 | 33 / 0 |
| vLLM | DeepSeek V3 | 16/16 | 0 / 0 | 0.0 / 0 / 1 | 6 / 0 |
| vLLM | DeepSeek V3.1 | 10/11 | 0 / 0 | 0 / 0 / 0 | 0 / 0 |
| vLLM | GLM | 51/54 | 0 / 1 | 0.1 / 0 / 7 | 58 / 0 |
| vLLM | DSML | 51/52 | 0 / 0 | 1.8 / 0 / 46 | 268 / 0 |
| SGLang | Hermes | 37/44 | 0 / 0 | 1.1 / 1 / 7 | 4,592 (all) / 0 |
| SGLang | Qwen3 XML | 55/57 | 0 / 0 | **671 / 1,435 / 1,609** | 4,624 / 62 |
| SGLang | DeepSeek V3 | 16/16 | **20 / 85** | 20.2 / 60 / 77 | 302 (all) / 0 |
| SGLang | DeepSeek V3.1 | 11/11 | 0 / 0 | 0.0 / 0 / 1 | 1 / 0 |
| SGLang | GLM | 50/54 | 0 / 1 | −0.2 / 0 / 1 | 69 / 58 |
| SGLang | DSML | 47/52 | **39 / 138** | 31.3 / 51 / 107 | 699 (all) / 0 |

What the delays are, from the worst case of each row:
- **vLLM** is at the bound except for typed values in tag formats (DSML `string="false"`, GLM JSON objects, XML
  `anyOf`). These appear only after the *next* parameter, up to 46 tokens late.
- **SGLang** holds whole calls in DeepSeek V3 and DSML. It holds whole values in Qwen3 XML: a 1,609-token `content`
  argument appears in one piece. In Hermes it is one token behind on every character.
- **Neither engine ever showed a partial or wrong name, or value text it later contradicted**, on these fixtures.
- **SGLang's "early" characters are premature under the CanIToolCall contract, not contradictions on these
  fixtures.** It streams typed GLM and XML values before they are complete. It also ends an XML value at
  `</parameter>` without the contract's lookahead: `</parameter>` ends a value only if `<parameter=` or `</function>`
  follows. Both are right when the model's output is well formed.

**On real model outputs.** The held-out generations of Qwen3-0.6B (Hermes), Qwen3.5-0.8B (Qwen3 XML),
GLM-4.6V-Flash (GLM) and DeepSeek V4.1 Flash (DSML) are replayed on the models' own token ids, after `</think>` as in
§5.3 (`bench/engines_earliest.py --heldout`, `results/engines-earliest-heldout{,-glm,-dsml}.md`). The reference is
certified earliest on all 265,328 prefixes of the 699 Qwen texts, all 152,177 prefixes of the 352 GLM texts and all
203,108 prefixes of the 352 DeepSeek texts, in both policies (`eval/earliest_heldout.py`). Expected calls are the reference's strict batch result.

| engine | format | outputs with calls | calls correct | name delay med / max | value delay mean / p90 / max (tokens) | chars late / early |
|---|---|---|---|---|---|---|
| vLLM | Hermes | 193 | 241/241 | 0 / 0 | 0.2 / 1 / 2 | 801 / 0 |
| vLLM | Qwen3 XML | 262 | 316/330 | 1 / 1 | 0.1 / 0 / 15 | 371 / 0 |
| SGLang | Hermes | 193 | 241/241 | 0 / 0 | 1.5 / 2 / 7 | 6,815 (all) / 0 |
| SGLang | Qwen3 XML | 262 | 316/330 | 0 / 0 | **57.7 / 152 / 313** | 17,066 / 112 |
| vLLM | GLM | 270 | 267/270 | 1 / 1 | 0.1 / 0 / 12 | 440 / 0 |
| SGLang | GLM | 270 | 267/270 | 0 / 0 | 0.2 / 1 / 2 | 4,534 / 128 |
| vLLM | DSML | 275 | 334/335 | 0 / 0 | 0.1 / 0 / 16 | 556 / 0 |
| SGLang | DSML | 275 | 262/335 | **31 / 73** | **18.8 / 32 / 61** | 3,526 (all) / 0 |

The fixture findings carry over to real outputs:
- **SGLang** holds XML values whole: a value appears a mean of 58 tokens after the reference shows it.
- **vLLM** is within a token of the bound on average.
- **No unsound events.** Neither engine showed a wrong name or value text that it later contradicted.
- **Disagreements.** Each engine gets 14 XML calls wrong, 12 of them the same. All 15 outputs involved are among the
  held-out disagreements triaged in §5.3. On GLM both get the same 3 calls wrong (§5.3).
- **GLM** values stream within a token or two of the bound in both engines. SGLang's GLM parser is close to the
  bound, though its XML parser is not, so the lateness belongs to a parser, not to the engine.
- **SGLang holds whole DSML calls** on real outputs, as on the fixtures. Its detector emits nothing for an `invoke`
  until the invoke has closed, so a name appears a median of 31 tokens after the reference shows it, and every value
  character is late. Its value delays cover only the 262 calls it gets right. The 73 others, mostly long file
  contents, are in §5.3, so the delays understate. vLLM gets one DSML call wrong, the re-typed `"null"` (§5.3).

**Calls the model never finished.** A call can end without its closing tag: the token limit cuts it, or the model
emits an end token first. Its message under M has the call incomplete. earlystream's strict policy shows nothing
for it, and eager shows it with `complete` false. Engines have no completeness field per call, so what they report
is all the client gets (`heldout/unfinished_calls.py`, `results/heldout-unfinished-calls.txt`):

| outputs with an unfinished call | engine, path | no call | reported as a call | ... missing the open argument | arguments not valid JSON |
|---|---|---|---|---|---|
| Qwen, 52 (34 at the token limit) | vLLM, non-streaming | 25 | 27 | 25 | 0 |
| | vLLM, streaming | 0 | 5 | 0 | 47 |
| | SGLang, non-streaming | 25 | 27 (23 with the cut value as final) | 0 | 0 |
| | SGLang, streaming | 1 | 0 | 0 | 51 |
| GLM, 28 (19 at the token limit) | vLLM, non-streaming | 0 | 28 | 24 | 0 |
| | vLLM, streaming | 0 | 6 | 2 | 22 |
| | SGLang, non-streaming | 27 | 1 | 1 | 0 |
| | SGLang, streaming | 0 | 1 | 1 | 27 |
| DeepSeek, 45 (all at the token limit) | vLLM, non-streaming | 0 | 45 | 43 | 0 |
| | vLLM, streaming | 0 | 2 | 0 | 43 |
| | SGLang, non-streaming | 45 | 0 | 0 | 0 |
| | SGLang, streaming | 45 | 0 | 0 | 0 |

At the token limit vLLM reports `finish_reason` `length`, which keeps the cut visible to a careful client
(`resolve_finish_reason`). At an end token it reports `tool_calls`. Then a call that was never finished arrives as a
finished one, 3 times on Qwen and 9 on GLM through vLLM's non-streaming path (never on DeepSeek, whose 45 all
stopped at the limit). Examples are `write_file` with a path
and no content, and `edit_file` whose last argument key was never written. In streaming, most unfinished calls end
as argument text that does not parse. That is detectable, but only once the stream is over. A completeness bit per
call, decided as early as E decides it, would let a client act on a finished call at once and never on an unfinished
one.

## 7 Does it matter end to end?

The lateness above is a latency cost to clients. Parser *cost* is a throughput cost to the server, because both
engines parse synchronously in the API server's event loop. We put earlystream into vLLM 0.34.0 as a tool-parser
plugin. We then served Qwen3-0.6B with three parsers chosen per request:
- `passthrough`: a no-op parser, the floor of vLLM's parse path;
- vLLM's Hermes parser;
- earlystream.

Each stream copies a synthetic text into one `write_file` call.

- **T4** (Kaggle, 4 vCPUs, 4–10 streams): throughput is the same for all three parsers (within 0.4%). Parser time per
  token is 187–254 µs for Hermes and 94–108 µs for earlystream, but the GPU is the bottleneck.
- **H100** (Modal, 16–256 streams, 3 repeats, identical output tokens and content hashes across parsers, repeat
  spread ≤ 2.6%). At 256 streams, Hermes keeps 0.620× and earlystream 0.735× of passthrough throughput: 18.5% more
  tokens per second for earlystream. At 64–128 streams throughput is equal, but mean inter-token latency is 6.2 /
  6.8 / 8.5 ms and 11.0 / 12.6 / 16.5 ms (passthrough / earlystream / Hermes). The run cost $1.29.
- **H100, run 2** (128 and 256 streams, 3 repeats, a fourth arm with the plugin exactly as in run 1; outputs
  identical across arms; `results/server-ab-modal-v2/`). At 256 streams, Hermes keeps 0.573× and earlystream
  0.713× of passthrough throughput: +24.4%. Every earlystream repeat is above every Hermes repeat. The gain's size
  varies between runs, but its direction does not. The run cost $1.20.

earlystream still loses 26–29% against passthrough at 256 streams. A CPU profile of the plugin, through the same
vLLM call path on the 64 KB Hermes input (`bench/plugin_chunks_check.py`), shows where its per-token cost goes:

| per token, Apple M4, one process | µs |
|---|---|
| passthrough (one `DeltaMessage` per token) | 0.69 |
| earlystream parser alone | 1.23 |
| plugin as run on the H100 | 4.93 |
| plugin now, `DeltaFunctionCall` passed as a model instead of a dumped and revalidated dict | 4.16 |

- **Mostly message building.** About 1.2 µs of the plugin's 4.2 µs above passthrough is parsing. The rest is
  building vLLM's pydantic delta objects: a `DeltaMessage`, a `DeltaToolCall` and a `DeltaFunctionCall` per
  argument token, where passthrough builds one.
- **The fix is small.** Removing a dict round trip saves 0.8 µs, and the streamed chunks stay byte-identical
  (674,366 chunks over 279 inputs and two chunkings). Skipping validation with `model_construct` made it slower
  (5.85 µs): in pydantic 2 it runs in Python.
- **The remaining cost belongs to vLLM's delta protocol,** and vLLM's own parsers pay it too.

**The fix does not show up in the server.** In run 2 the old and the new plugin ran side by side. The new one
spends 4% less time parsing (6.28 against 6.54 s), but its throughput is 2.1% lower, inside a 16–21%
repeat-to-repeat spread for both arms. So what keeps earlystream at 0.71–0.73 of passthrough is not this round
trip. The cause is still open: more Python work per token in the event loop, but no single piece we have measured.

## 8 Limitations

- **Certification is per prefix, not a proof for all inputs.** It covers the fixtures and 6,300
  random texts. A new kind of input could expose lateness the bank cannot see; every candidate so far was either
  fixed or explained.
- **Proposition 2 is a sufficient condition, not a characterisation.** That the regions of Hermes, DeepSeek,
  Qwen3 XML, GLM and DSML satisfy (H1) and (H2) is argued from the formats' specs. Its conclusion is checked
  bounded-exhaustively (§3.2), up to three marker-prefix atoms per body plus random longer bodies. That check is not
  a proof for unbounded inputs. The five unbounded features are the ones in these seven formats; another format could
  add another. The lower bounds (§3.3) are proofs, by witness pairs.
- **Delay is measured on synthetic inputs** with a recognisable payload. On real outputs there is no alignment of
  output to input characters, so fixture-level numbers are lag (`results/lag.txt`), with the caveat of §3.1.
- **The semantics is CanIToolCall's contract,** with our choices where it is silent: `None` for a string-or-null
  value reads as null, and an empty boolean value is "". A different contract gives a different E. The method
  carries over; the numbers do not. The declared contract (§3.5) is ours. It is not part of CanIToolCall, and the
  engines in §6 do not implement it.
- **What the declared contract changes was measured on three models' outputs** (Qwen3.5-0.8B, GLM-4.6V-Flash and
  DeepSeek V4.1 Flash, 352 each) and the fixtures. A model that writes typed values in a looser form than CanIToolCall's coercion accepts would lose calls
  that the fallback keeps as strings.
- **Engine measurement:** fixtures in six formats and real outputs of four models (two small Qwen models,
  GLM-4.6V-Flash, 10B, and DeepSeek V4.1 Flash) in four formats, with no reasoning parser and tool calls only. Delays
  are in tokens of the respective tokenizers. There are no real DeepSeek V3/V3.1 outputs. GLM sampling used the
  model's own top-k 2, so its outputs are less varied than the Qwen ones. The DeepSeek outputs come from a hosted
  endpoint: we pin the encoder and tokenizer and keep the returned token ids, but the served weights are known only by
  the provider's model id.
- **End-to-end:**
  - One model (0.6B, so decode is fast and the API server is stressed early) and one workload.
  - One T4 run and two H100 runs. The H100 gain over Hermes was +18.5% in one run and +24.4% in the other: its
    direction replicated, its size did not.
  - Compared against vLLM's older Hermes parser only. vLLM's newer ParserEngine parsers were faster than the
  earlystream plugin in our standalone head-to-head and were not measured in the server.

## 9 Related work

- **Streaming tool-call parsers.**
  - llm-dialects: hand-written, character-at-a-time parsers for 14 dialects. It claims minimal holdback, chunk
    invariance and arguments that concatenate to valid JSON, and tests every split point over 222 cases. It has no
    DSML support and no definition of when output is decided [llm-dialects].
  - Hugging Face transformers' response templates: a declarative per-model spec with a streaming `ResponseParser`
    that holds back partial end markers and casts arguments by schema [HF].
  - llama.cpp's autoparser: derives a PEG parser from the chat template by rendering probe pairs and diffing them;
    its documentation states no streaming guarantees [llama.cpp].
  - The streaming parsers of vLLM and SGLang, measured here.

  None of them states or checks earliestness.
- **Correctness and security of engine parsers.** CallDiff shows that SGLang's streaming tool parsers diverge across
  token boundaries and can drop calls before an authorization gate. Its fix buffers tool calls until end of stream
  [CallDiff]. In our terms, that fix trades the earliest bound for whole-turn authorization. A parser whose state
  depends only on the characters read is chunk-invariant by construction, so it cannot have the token-boundary
  divergences CallDiff measures. By Proposition 1, its stream also never contradicts its own batch result.
- **Earliest query answering.** For XPath/JSONPath-style queries over streamed trees, an answer node is output as
  soon as it is guaranteed regardless of how the document ends; MSO-definable unary queries can be answered with
  constant update time [EQA-streamed]. We apply the same criterion to a streaming *transformation* whose output is a
  growing message, with a semantics that includes recovery from malformed input. They show that some queries need
  memory linear in the input, and note that the earlier line of work restricts attention to queries where delay and
  concurrency can be bounded.
- **Bounded delay and concurrency.** Gauwin, Niehren and Tison define the delay and concurrency (undecided
  candidates) of a query. They show that both are bounded-or-not decidable in polynomial time for queries given by
  deterministic automata [GNT 2011].
  - On words, delay is computed by a direct construction and concurrency by reduction to automaton ambiguity.
  - On trees, both go by reduction to the bounded valuedness of recognisable relations, for concurrency at a fixed
    arity.
  - Our delay is theirs, for output characters instead of selected nodes, and our C(p) is their universal schema.
  - Our semantics are not finite-state, so we give a sufficient condition (Proposition 2) and lower bounds by
    witness pairs instead of a decision procedure.
  - Their bounded delay implies bounded concurrency, but not the converse. For an output transformation the two
    coincide (Proposition 3).
- **Sequential transducers.** Output as early as possible is the normal form behind the minimisation of sequential
  transducers, and Choffrut's bounded-variation theorem says which string functions a subsequential transducer can
  compute [Mohri 1997]. Tool-call semantics are not finite-state: they track JSON nesting and declared types. They
  also produce structured messages, not strings. So we use the theorem only to place the five unbounded features
  (§3.3), and we check the bound per prefix instead of by construction.

## 10 Conclusion

"As early as possible, and no earlier" can be defined, checked and met for tool-call streaming. Once it is defined,
the remaining delays separate cleanly. Some are inherent, and cost every parser memory as well as latency. Five
features of current formats force them, and at least one of them, the string fallback for typed values, can be
removed: without it every typed value streams, and on real outputs almost nothing else changes. Others belong to
implementations, and a checker finds those. Production engines leave some of each on the table: SGLang holds whole
XML values and whole DeepSeek calls and trims DeepSeek string values, and vLLM holds typed tag-format values for one
parameter. The cost of parsing
becomes visible in throughput only when the GPU is fast and streams are many.

## References (all read unless marked)

- [CallDiff] K. Xu. *CallDiff: How Shotgun Tool-Call Parsing Bypasses Whole-Turn Authorization.* arXiv:2612.17987,
  v2, 18 Dec 2026.
- [EQA-streamed] M. Gienieczko, M. Muñoz, F. Murlak, C. Paperman. *Earliest query answering over streamed trees.*
  arXiv:2606.07408v1, 5 Jun 2026. (Full text read; the HTML version has no reference list.)
- [GNT 2011] O. Gauwin, J. Niehren, S. Tison. *Queries on XML Streams with Bounded Delay and Concurrency.* Journal
  version of the LATA 2009 paper (LNCS 5457, pp. 350–361), which it extends. Read in full as the preprint submitted
  to Elsevier, dated 6 Sep 2010, 52 pages. The published version in *Information and
  Computation* (2011) was not compared with it; check the volume, pages and any changes before submission. The LATA
  version itself was not read.
- [llm-dialects] cB-Sigma/llm-dialects, README (Apache-2.0), read 21 Dec 2026. (README only; code not read.)
- [HF] Hugging Face transformers, *Response Parsing* documentation (v5.27.0 links), read 21 Dec 2026.
- [llama.cpp] ggml-org/llama.cpp, `docs/autoparser.md`, read 21 Dec 2026.
- [CanIToolCall] fixtures, family notes and recovery contract, snapshot 6e43d2b, 17 Dec 2026.
- [Mohri 1997] M. Mohri. *Finite-State Transducers in Language and Speech Processing.* Computational Linguistics
  vol. 23, 1997. §2 (Theorems 5–8) read.
- [Choffrut 1978] C. Choffrut. *Contributions à l'étude de quelques familles remarquables de fonctions
  rationnelles.* Thèse de doctorat d'État, Université Paris 7, 1978. Cited and stated as in [Mohri 1997]. **Not read.**

## Before submission

- Check the published *Information and Computation* version of [GNT 2011] against the preprint we read, and cite
  its volume and pages.
- Decide whether to propose the declared typed-value contract (§3.5) to CanIToolCall's maintainers, with its
  measurements. That would mean contacting them: the authors' decision.
- Find what keeps earlystream at 0.71–0.73 of passthrough in the server (§7). Compare against vLLM's ParserEngine
  parsers there.
- Venue, license, and whether to make the repository public: the authors' decision.
