# Engines against the earliest-emission bound, held-out model outputs (model tokens)

Delays in tokens (engine minus certified-earliest reference). "early" = shown before it was decided.

| engine | format | fixtures w/ calls | calls correct | name delay med / max | name early | partial names | value chars | value delay mean / p90 / max | chars late | chars early | unsound value events | complete delay med / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm | dsml | 275 | 334/335 | 0.0 / 0 | 0 | 0 | 29977 | 0.1 / 0 / 16 | 556 | 0 | 0 | 0.0 / 0 |
|  |  | worst value lag: deepseek-v4.1-flash/p06-think-7 (128 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | dsml | 275 | 335/335 | 38 / 394 | 0 | 0 | 29981 | 112.6 / 256 / 382 | 29981 | 0 | 0 | 0 / 0 |
|  |  | worst value lag: deepseek-v4.1-flash/p18-nothink-5 (278639 token-chars) |  |  |  |  |  |  |  |  |  |  |
| reference | dsml | 275 | 335/335 | 0 / 0 | 0 | 0 | 29981 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0 / 0 |
