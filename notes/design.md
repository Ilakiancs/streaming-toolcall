# Design: earliest-sound streaming of tool calls, 20 December 2026 (draft)

## Definitions
- A format spec F with a finalization policy P defines the non-streaming parse M(x): the message (content, reasoning, calls[(name, argument text)]) for a final text x. Truncated or invalid final text is handled by P: drop incomplete calls, pass through as content, or keep partial and flag it.
- For a prefix p, C(p) is the set of final texts that P allows from p: every complete continuation, plus p itself when the stream may stop there (`length`, abort).
- A streaming parser is a function S from prefixes to messages. Deltas are S(p_i) "minus" S(p_{i−1}).

## Properties
1. **Chunking invariance.** S is a function of the prefix alone; deltas depend on chunk boundaries only through which prefixes are sampled. This removes M1 and M4.
2. **Monotone deltas.** S(p) ⊑ S(pq), where ⊑ is prefix order per field and an append-only call list. Nothing emitted is retracted.
3. **Soundness.** S(p) ⊑ M(x) for every x in C(p).
4. **Final agreement.** At finish, S(x) = M(x), so streamed equals non-streamed.
5. **Earliest.** S(p) = ⊓{M(x) : x ∈ C(p)}, the field-wise longest common prefix. This is the unique maximal function satisfying 2 and 3. It removes M2, and it turns M3 and M5 into stated policy choices with a measurable delay instead of bugs.

**Lineage.** These are earliest-output constructions.
- Mohri's longest-common-prefix output for sequential transducers. Not yet read; cite only after reading.
- Earliest query answering for streaming XML. Gauwin, Niehren and **Tison**, *Earliest query answering for deterministic nested word automata*, FCT 2009, LNCS 5699, pp. 121–132; also their LATA 2009 paper on bounded delay. Confirmed by search on 20 Dec 2026 (the first draft said "Roos": wrong). A 2024 Lille thesis reports the general dNWA algorithm was impractical for XPath because the automata grew large. Our formats are much smaller.
- To read before writing: the FCT paper and the thesis chapter.

**Closest work: CallDiff** (Xu, arXiv 2612.17987, v1, 11 Dec 2026; read in full on 20 Dec).
- It defines a "Total Fail-Closed Recognizer" with Stream Invariance: stream(R, chunks) = R(r) for every chunking.
- It measured 1,023 of 1,356 SGLang 0.5.23 token-boundary variants diverging, and framed dropped calls as an authorization bypass.
- Its fix streams prose until the first `<tool_call>` opener, then buffers everything and recognizes it at end of stream. That covers Hermes only, as an offline prototype.
- No latency numbers, no truncation policy, no early argument streaming, no generated parser, no code.
- Positioning: CallDiff's end-of-stream buffer is the trivially invariant, maximally delayed end of the trade-off. We give the earliest emission that keeps invariance and soundness, for any spec and policy, in linear time, and we measure the delay against CallDiff-style buffering. Soundness (never emitting a call that is not in every allowed completion) also covers its authorization concern under P_strict. The new parts are the setting (LLM tool-call formats with special-token markers, embedded JSON and policy-defined completions), the policy parameter, and a linear-time incremental implementation that engines can use.

## Policy is a parameter, and it decides the delay
- **P_strict** ("an incomplete call is not a call"). p is in C(p) at every point, so nothing inside an unclosed call is emitted: arguments are released at the call's close marker. This matches what CanIToolCall expects, at the price of no argument streaming.
- **P_eager** (truncation is reported by `finish_reason: length`, and a partial call is kept and flagged). Mid-call stops leave C(p), so arguments stream as they arrive, apart from marker-prefix holdback.
- The construction computes the earliest emission for either policy. The evaluation measures the latency cost (characters held back) of each.

## Implementation sketch (to validate on 3 formats first)
- **Spec language.** Marker literals (special tokens written as text), free-text regions (content, reasoning), JSON-valued arguments, simple scalar fields, repetition of calls. Compile-time checks enforce determinism given the policy.
- **Runtime.**
  - A deterministic recognizer over characters, with a small stack for JSON nesting and string or escape state.
  - Each region keeps a holdback buffer. Text is released as soon as no marker can begin in it, meaning the longest suffix that is a proper prefix of a reachable marker (Aho–Corasick over the markers live in the current state) is held back. Inside JSON strings, markers are text, unless the spec says the format treats them as markers.
  - Where two branches stay live (Llama: is `{` a call or content?), output stays pending until they separate. The pending text is bounded by the branch region, and the parse continues in parallel to keep linear time.
- **Cost.** O(1) amortized per character for regular-plus-JSON specs, with no re-parse.
- **Reference.** M is implemented from the same spec by running the recognizer to the end. Properties 1–4 are checked by differential fuzzing (random chunkings, random truncations) against M.

## Evaluation plan
1. **Correctness on CanIToolCall's corpus**, all eight chunking strategies.
   - Expect 0 chunking-invariance failures and streamed = non-streamed under each policy.
   - Report the expected-match rate separately: it depends on whether the spec matches the reference behaviour.
2. **Cost.** Per-chunk CPU time for 1–256 KB arguments, in Python. Compare with vLLM's incremental parsers, SGLang's re-parse loop and llama.cpp's C++ re-parse (measured: 0.46 ms per chunk at 64 KB, Qwen3-Coder).
3. **Emission delay.** Characters and tokens held back against the eager engines, under P_strict and P_eager.
4. **Coverage.** How many of CanIToolCall's 12 families the spec language expresses without escape hatches.
5. **Property-based fuzzing** of properties 1–4 against the reference M.

## Open risks
- Formats may need context-dependent rules: Harmony channels, Gemma's `<|"|>` quoting, DeepSeek code fences. The spec language must stay small, or the guarantees weaken.
- An engine that adopts structural-tag-derived parsing (vLLM structural tags, llama.cpp PEG) could close the gap before publication.
- Novelty depends on the lineage check above. If earliest query answering already covers this practically, the contribution shifts to the policy result and engineering.
