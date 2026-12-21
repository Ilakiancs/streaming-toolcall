# Engines against the earliest-emission bound, held-out model outputs (model tokens)

Delays in tokens (engine minus certified-earliest reference). "early" = shown before it was decided.

| engine | format | fixtures w/ calls | calls correct | name delay med / max | name early | partial names | value chars | value delay mean / p90 / max | chars late | chars early | unsound value events | complete delay med / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm | qwen3-hermes | 193 | 241/241 | 0 / 0 | 0 | 0 | 6815 | 0.2 / 1 / 2 | 801 | 0 | 0 | 0 / 0 |
|  |  | worst value lag: qwen3-0.6b/p13-nothink-2 (578 token-chars) |  |  |  |  |  |  |  |  |  |  |
| vllm | qwen3-xml | 262 | 316/330 | 1 / 1 | 0 | 0 | 16607 | 0.1 / 0 / 15 | 371 | 0 | 0 | 0 / 0 |
|  |  | worst value lag: qwen3.5-0.8b/p16-think-7 (363 token-chars) |  |  |  |  |  |  |  |  |  |  |
|  |  | order: 1 calls skipped |  |  |  |  |  |  |  |  |  |  |
| sglang | qwen3-hermes | 193 | 241/241 | 0 / 0 | 0 | 0 | 6815 | 1.5 / 2 / 7 | 6815 | 0 | 0 | 0 / 1 |
|  |  | worst value lag: qwen3-0.6b/p13-nothink-2 (892 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | qwen3-xml | 262 | 316/330 | 0.0 / 0 | 0 | 0 | 17178 | 57.7 / 152 / 313 | 17066 | 112 | 0 | 0.0 / 0 |
|  |  | worst value lag: qwen3.5-0.8b/p03-think-1 (183991 token-chars) |  |  |  |  |  |  |  |  |  |  |
| reference | qwen3-hermes | 193 | 241/241 | 0 / 0 | 0 | 0 | 6815 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0 / 0 |
| reference | qwen3-xml | 262 | 330/330 | 0.0 / 0 | 0 | 0 | 21405 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0.0 / 0 |
