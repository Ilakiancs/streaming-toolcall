# Engines against the earliest-emission bound, held-out model outputs (model tokens)

Delays in tokens (engine minus certified-earliest reference). "early" = shown before it was decided.

| engine | format | fixtures w/ calls | calls correct | name delay med / max | name early | partial names | value chars | value delay mean / p90 / max | chars late | chars early | unsound value events | complete delay med / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm | glm | 270 | 267/270 | 1 / 1 | 0 | 0 | 21246 | 0.1 / 0 / 12 | 440 | 0 | 0 | 0 / 0 |
|  |  | worst value lag: glm-4.6v-flash/p06-nothink-2 (209 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | glm | 270 | 267/270 | 0 / 0 | 0 | 0 | 21246 | 0.2 / 1 / 2 | 4534 | 128 | 0 | 0 / 0 |
|  |  | worst value lag: glm-4.6v-flash/p13-nothink-1 (613 token-chars) |  |  |  |  |  |  |  |  |  |  |
| reference | glm | 270 | 270/270 | 0.0 / 0 | 0 | 0 | 22030 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0.0 / 0 |
