# Engines against the earliest-emission bound

Delays in tokens (engine minus certified-earliest reference). "early" = shown before it was decided.

| engine | format | fixtures w/ calls | calls correct | name delay med / max | name early | partial names | value chars | value delay mean / p90 / max | chars late | chars early | unsound value events | complete delay med / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vllm | deepseek-v3 | 14 | 16/16 | 0.0 / 0 | 0 | 0 | 302 | 0.0 / 0 / 1 | 6 | 0 | 0 | 0.0 / 0 |
|  |  | worst value lag: deepseek/v3-marker-in-arguments (6 token-chars) |  |  |  |  |  |  |  |  |  |  |
| vllm | deepseek-v31 | 10 | 10/11 | 0.0 / 0 | 0 | 0 | 141 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0.0 / 0 |
| vllm | dsml | 44 | 51/52 | 0 / 0 | 0 | 0 | 3304 | 1.8 / 0 / 46 | 268 | 0 | 0 | 0 / 0 |
|  |  | worst value lag: deepseek/v4-string-false-json (1890 token-chars) |  |  |  |  |  |  |  |  |  |  |
| vllm | glm | 43 | 51/54 | 0 / 1 | 0 | 0 | 3477 | 0.1 / 0 / 7 | 58 | 0 | 0 | 0 / 0 |
|  |  | worst value lag: glm/glm47-typed-values (145 token-chars) |  |  |  |  |  |  |  |  |  |  |
| vllm | qwen3-hermes | 34 | 43/44 | 0 / 0 | 0 | 0 | 4600 | 0.0 / 0 / 1 | 1 | 0 | 0 | 0 / 0 |
|  |  | worst value lag: qwen3-hermes/json-string-argument (1 token-chars) |  |  |  |  |  |  |  |  |  |  |
| vllm | qwen3-xml | 49 | 54/57 | 0.0 / 2 | 0 | 0 | 4686 | 0.0 / 0 / 11 | 33 | 0 | 0 | 0.0 / 0 |
|  |  | worst value lag: qwen3-xml/vllm-coder-anyof-coercion (154 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | deepseek-v3 | 14 | 16/16 | 20.0 / 85 | 0 | 0 | 302 | 20.2 / 60 / 77 | 302 | 0 | 0 | 1.0 / 1 |
|  |  | worst value lag: deepseek/v3-nested-json (3216 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | deepseek-v31 | 10 | 11/11 | 0 / 0 | 0 | 0 | 199 | 0.0 / 0 / 1 | 1 | 0 | 0 | 0 / 0 |
|  |  | worst value lag: deepseek/v31-marker-in-arguments (1 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | dsml | 44 | 52/52 | 39.0 / 718 | 0 | 0 | 3304 | 264.5 / 598 / 706 | 3304 | 0 | 0 | 0.0 / 0 |
|  |  | worst value lag: deepseek/v41-long-arguments (847712 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | glm | 43 | 50/54 | 0.0 / 1 | 0 | 0 | 3477 | -0.2 / 0 / 1 | 69 | 58 | 0 | 0.0 / 0 |
|  |  | worst value lag: glm/glm47-long-arguments (59 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | qwen3-hermes | 34 | 37/44 | 0 / 0 | 0 | 0 | 4592 | 1.1 / 1 / 7 | 4592 | 0 | 0 | 0 / 1 |
|  |  | worst value lag: qwen3-hermes/long-arguments (4112 token-chars) |  |  |  |  |  |  |  |  |  |  |
| sglang | qwen3-xml | 49 | 55/57 | 0 / 0 | 0 | 0 | 4699 | 671.1 / 1435 / 1609 | 4624 | 62 | 0 | 0 / 0 |
|  |  | worst value lag: qwen3-xml/q38-long-arguments (3145301 token-chars) |  |  |  |  |  |  |  |  |  |  |
| reference | deepseek-v3 | 14 | 16/16 | 0.0 / 0 | 0 | 0 | 302 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0.0 / 0 |
| reference | deepseek-v31 | 10 | 11/11 | 0 / 0 | 0 | 0 | 199 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0 / 0 |
| reference | dsml | 44 | 52/52 | 0.0 / 0 | 0 | 0 | 3304 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0.0 / 0 |
| reference | glm | 43 | 54/54 | 0.0 / 0 | 0 | 0 | 3656 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0.0 / 0 |
| reference | qwen3-hermes | 34 | 44/44 | 0.0 / 0 | 0 | 0 | 4659 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0.0 / 0 |
| reference | qwen3-xml | 49 | 57/57 | 0 / 0 | 0 | 0 | 4859 | 0.0 / 0 / 0 | 0 | 0 | 0 | 0 / 0 |
