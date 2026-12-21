# In-server A/B (serverab-a7679420, complete)

vLLM vllm==0.34.0, Qwen/Qwen3-0.6B @c1899de, NVIDIA H100 80GB HBM3, one server, arms per request. Reps 3. KV tokens per server: 643584. Skipped cells: 0.

Medians over rounds. tok/s = output tokens of all streams / cell wall time. ITL = gap between streamed chunks. Parser s = time inside vLLM DelegatingParser.parse_delta (API server), summed over streams.

| cap | tokens/call | streams | arm | reps | tok/s | vs passthrough | ITL mean ms | ITL p99 ms | parser s | parser µs/token | parser/wall | API CPU s | lines ok | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 1000 | 256 | passthrough | 3 | 14870 | 1.000 | 16.3 | 27.3 | 2.84 | 11.1 | 0.1661 | 17.5 | [68] | 0 |
| 1000 | 1000 | 256 | hermes | 3 | 9220 | 0.620 | 27.6 | 34.2 | 11.86 | 46.3 | 0.4272 | 28.8 | [68] | 0 |
| 1000 | 1000 | 256 | earlystream | 3 | 10928 | 0.735 | 22.8 | 29.4 | 7.37 | 28.8 | 0.3173 | 23.6 | [68] | 0 |
| 2000 | 1990 | 16 | passthrough | 3 | 5885 | 1.000 | 2.7 | 3.5 | 0.42 | 13.1 | 0.0773 | 3.2 | [99] | 0 |
| 2000 | 1990 | 16 | hermes | 3 | 5880 | 0.999 | 2.7 | 3.5 | 2.05 | 64.4 | 0.3791 | 5.0 | [99] | 0 |
| 2000 | 1990 | 16 | earlystream | 3 | 5874 | 0.998 | 2.7 | 3.5 | 1.03 | 32.3 | 0.1903 | 3.9 | [99] | 0 |
| 2000 | 1990 | 64 | passthrough | 3 | 10145 | 1.000 | 6.2 | 8.8 | 1.38 | 10.9 | 0.1106 | 9.2 | [99] | 0 |
| 2000 | 1990 | 64 | hermes | 3 | 10148 | 1.000 | 8.5 | 10.4 | 5.48 | 43.0 | 0.4363 | 12.7 | [99] | 0 |
| 2000 | 1990 | 64 | earlystream | 3 | 10145 | 1.000 | 6.8 | 8.9 | 3.33 | 26.1 | 0.2654 | 11.7 | [99] | 0 |
| 2000 | 1990 | 128 | passthrough | 3 | 11503 | 1.000 | 11.0 | 15.6 | 2.60 | 10.2 | 0.1174 | 17.0 | [99] | 0 |
| 2000 | 1990 | 128 | hermes | 3 | 11482 | 0.998 | 16.5 | 19.8 | 9.72 | 38.2 | 0.4382 | 22.6 | [99] | 0 |
| 2000 | 1990 | 128 | earlystream | 3 | 11480 | 0.998 | 12.6 | 15.7 | 6.12 | 24.0 | 0.2759 | 20.8 | [99] | 0 |

Round-to-round tok/s spread, (max-min)/mean (same arm, same cell): median 0.004, max 0.026 (n=12)

Output token totals per cell (identical prompts and greedy decoding should give equal counts across arms):
```
(1000, 256): {'hermes': [256000], 'passthrough': [256000], 'earlystream': [256000]}
(2000, 16): {'hermes': [31840], 'earlystream': [31840], 'passthrough': [31840]}
(2000, 64): {'passthrough': [127360], 'hermes': [127360], 'earlystream': [127360]}
(2000, 128): {'hermes': [254720], 'earlystream': [254720], 'passthrough': [254720]}
```

Recovered file content hashes per cell and arm (same generation gives the same hash in every arm):
```
(1000, 256): {'hermes': ['dcf6e0848322ca61'], 'passthrough': ['dcf6e0848322ca61'], 'earlystream': ['dcf6e0848322ca61']}
(2000, 16): {'hermes': ['43e3e5edb76079d4'], 'earlystream': ['43e3e5edb76079d4'], 'passthrough': ['43e3e5edb76079d4']}
(2000, 64): {'passthrough': ['43e3e5edb76079d4'], 'hermes': ['43e3e5edb76079d4'], 'earlystream': ['43e3e5edb76079d4']}
(2000, 128): {'hermes': ['43e3e5edb76079d4'], 'earlystream': ['43e3e5edb76079d4'], 'passthrough': ['43e3e5edb76079d4']}
```
