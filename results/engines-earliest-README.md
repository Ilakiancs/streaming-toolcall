# vLLM and SGLang streaming parsers against the earliest-emission bound (2026-12-21)

Files: `bench/engines_earliest.py` (runs), `analysis/engines_earliest.py` (table: `results/engines-earliest.md`),
raw token-by-token states in `results/engines-earliest-{reference,vllm,sglang}.jsonl`.

**Setup.** 255 CanIToolCall fixtures (llama skipped: no pinned tokenizer), each tokenized once with the format's
pinned tokenizer (Qwen3-0.6B, Qwen3-Coder-30B, DeepSeek-V3.1, DeepSeek-V3-0324, GLM-4.7, DeepSeek-V4.1-Flash; DSML
V3.2/V4 fixtures use the V4.1 tokenizer) and streamed one token per delta. Every engine replays the same ids and
deltas. vLLM 0.34.0 goes through the serving path (`ParserManager` → `parse_delta`); SGLang 1.0.0 through
`FunctionCallParser.parse_stream_chunk`. The reference is earlystream eager, which `eval/earliest.py` certifies as
earliest at every character prefix of these fixtures, so at each token it shows exactly what had been decided.

**Metric.** For every expected call that the engine gets right in the end: the token at which the full name is
first visible, the token at which each decoded string-value character is first visible, and the token at which the
arguments parse to the expected object. delay = engine − reference, in tokens. Value-start positions are excluded
(when an opening quote is decided depends on truncation semantics, not on the parser).

## Results (value delay in tokens)

| engine | format | calls correct | name delay med / max | value chars | value delay mean / p90 / max | chars late | chars early |
|---|---|---|---|---|---|---|---|
| vLLM | Hermes | 43/44 | 0 / 0 | 4,600 | 0.0 / 0 / 1 | 1 | 0 |
| vLLM | Qwen3 XML | 54/57 | 0 / 2 | 4,686 | 0.0 / 0 / 11 | 24 | 0 |
| vLLM | DeepSeek V3 | 16/16 | 0 / 0 | 302 | 0.0 / 0 / 1 | 6 | 0 |
| vLLM | DeepSeek V3.1 | 10/11 | 0 / 0 | 141 | 0 / 0 / 0 | 0 | 0 |
| vLLM | GLM | 51/54 | 0 / 1 | 3,477 | 0.1 / 0 / 7 | 58 | 0 |
| vLLM | DSML | 51/52 | 0 / 0 | 3,304 | 1.8 / 0 / 46 | 268 | 0 |
| SGLang | Hermes | 37/44 | 0 / 0 | 4,592 | 1.1 / 1 / 7 | **4,592 (all)** | 0 |
| SGLang | Qwen3 XML | 55/57 | 0 / 0 | 4,699 | **671 / 1,435 / 1,609** | 4,615 | 71 |
| SGLang | DeepSeek V3 | 16/16 | **20 / 85** | 302 | 20.2 / 60 / 77 | 302 (all) | 0 |
| SGLang | DeepSeek V3.1 | 11/11 | 0 / 0 | 199 | 0.0 / 0 / 1 | 1 | 0 |
| SGLang | GLM | 50/54 | 0 / 1 | 3,477 | −0.2 / 0 / 1 | 69 | 58 |
| SGLang | DSML | 47/52 | **39 / 138** | 699 | 31.3 / 51 / 107 | 699 (all) | 0 |

Neither engine ever showed a partial or wrong name, or value text that it later contradicted, on these fixtures.

## What the delays are (worst case per row, read from the raw text)

* **vLLM is at the bound except for typed values in tag formats.** In DSML `string="false"` parameters, GLM JSON
  objects, and Qwen3 XML `anyOf` values, a typed value appears only after the *next* parameter (up to 46 tokens late
  in `deepseek/v32-string-false-json`). String values and Hermes/DeepSeek JSON arguments are on time.
* **SGLang holds whole calls in DeepSeek V3 and DSML.** The name comes 85 to 138 tokens late and the values at the
  end of the call (`deepseek/v3-nested-json`, `deepseek/v32-string-false-json`).
* **SGLang holds whole values in Qwen3 XML.** In `qwen3-xml/q38-long-arguments` the 1,609-token `content` value
  appears in one piece at `</parameter>`: nothing streams.
* **SGLang Hermes is one token behind** on every character (a held token), up to 7 in nested JSON.
* **"Early" is premature under the CanIToolCall contract, not a contradiction.** SGLang streams typed GLM and XML
  values (JSON objects and arrays) before the value is complete, and ends an XML value at `</parameter>` without the
  contract's lookahead (`</parameter>` ends a value only if followed by `<parameter=` or `</function>`). Both are
  right when the model's output is well formed, and wrong otherwise.

## Limits

One fixture set (CanIToolCall, 17 Dec snapshot; most outputs are short), one tokenizer per format, no reasoning
parser (reasoning text is not compared), only tool-call fields. Delays are in tokens of these tokenizers. The
reference is earliest for *its* semantics (the CanIToolCall recovery contract, eager policy); an engine with
different semantics can be "early" without being wrong for well-formed output.
