# Engines against the earliest-emission bound, held-out model outputs (model tokens)

Delays in tokens (engine minus certified-earliest reference). "early" = shown before it was decided.

| engine | format | fixtures w/ calls | calls correct | name delay med / max | name early | partial names | value chars | value delay mean / p90 / max | chars late | chars early | unsound value events | complete delay med / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm | glm | 317 | 374/375 | 0.0 / 0 | 0 | 0 | 148699 | -0.3 / 0 / 12 | 895 | 679 | 0 | 0.0 / 0 |
|  |  | worst value lag: glm-5.3/p16-low-0 (383 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | glm | 317 | 372/375 | 0.0 / 0 | 0 | 0 | 147677 | 0.1 / 0 / 8 | 13322 | 243 | 0 | 0.0 / 0 |
|  |  | worst value lag: glm-5.3/p12-low-6 (1231 token-chars) |  |  |  |  |  |  |  |  |  |  |
| reference | glm | 317 | 375/375 | 0 / 0 | 0 | 0 | 149338 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0 / 0 |
