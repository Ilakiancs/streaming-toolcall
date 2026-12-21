# In-server A/B on an H100 (Modal, 2026-12-21)

Run `serverab-a7679420`, `bench/server/modal_app.py` (plan: `bench/server/modal-plan.md`). The table is in
`summary.md`, made by `bench/server/analyze.py`. The raw zip (82 MB) is kept locally, not in git.

**Setup.** vLLM 0.34.0 serving Qwen3-0.6B @c1899de (fp16) on one NVIDIA H100 80GB HBM3, Modal container with 4
requested cores and 32 GiB (the container saw `cpus=20`, so CPU was not capped at 4 as on Kaggle). One server; the
tool parser is chosen per request: `passthrough` (a no-op engine-based parser, the floor of vLLM's parse path),
`hermes` (vLLM's Hermes2ProToolParser) and `earlystream` (`earlystream/vllm_plugin.py`, eager). Each stream copies a
synthetic numbered text into one `write_file` call. 4 cells × 3 arms × 3 repeats, shuffled within each repeat,
0 errors, 0 skipped cells. KV cache 643,584 tokens. Harness time 932 s. Billed **$1.29** (H100 $1.158, memory $0.069,
CPU $0.051, egress $0.007; `modal billing report`).

**Correctness.** In every cell all arms produced the same output-token totals and the same recovered-content hash,
and the hashes were the same in all 3 repeats (unlike fp16 on the T4). Round-to-round throughput spread (max−min)/mean:
median 0.4%, max 2.6%.

## Results (medians of 3 repeats)

| streams × tokens | arm | tok/s | vs passthrough | ITL mean ms | ITL p99 ms | parser µs/token | parser/wall |
|---|---|---|---|---|---|---|---|
| 16 × 2,000 | passthrough | 5,885 | 1.000 | 2.7 | 3.5 | 13.1 | 0.08 |
| | hermes | 5,880 | 0.999 | 2.7 | 3.5 | 64.4 | 0.38 |
| | earlystream | 5,874 | 0.998 | 2.7 | 3.5 | 32.3 | 0.19 |
| 64 × 2,000 | passthrough | 10,145 | 1.000 | 6.2 | 8.8 | 10.9 | 0.11 |
| | hermes | 10,148 | 1.000 | 8.5 | 10.4 | 43.0 | 0.44 |
| | earlystream | 10,145 | 1.000 | 6.8 | 8.9 | 26.1 | 0.27 |
| 128 × 2,000 | passthrough | 11,503 | 1.000 | 11.0 | 15.6 | 10.2 | 0.12 |
| | hermes | 11,482 | 0.998 | 16.5 | 19.8 | 38.2 | 0.44 |
| | earlystream | 11,480 | 0.998 | 12.6 | 15.7 | 24.0 | 0.28 |
| **256 × 1,000** | passthrough | 14,870 | 1.000 | 16.3 | 27.3 | 11.1 | 0.17 |
| | hermes | **9,220** | **0.620** | 27.6 | 34.2 | 46.3 | 0.43 |
| | earlystream | **10,928** | **0.735** | 22.8 | 29.4 | 28.8 | 0.32 |

parser/wall = seconds inside `DelegatingParser.parse_delta` (API server, all streams) ÷ cell wall time.

## Reading

* **On a fast GPU the tool parser costs throughput.** At 256 streams Hermes loses 38% of passthrough throughput and
  earlystream 26%. That is 18.5% more tokens/s for earlystream than Hermes (10,928 vs 9,220), far outside the 2.6%
  repeat spread. On the Kaggle T4 no arm changed throughput (`results/server-ab/README.md`).
* **Below that point the cost shows up as latency.** From 64 to 128 streams throughput is equal across arms, but mean
  inter-token latency rises with parser cost: at 128 streams 11.0 ms passthrough, 12.6 earlystream, 16.5 Hermes. At
  64 streams: 6.2, 6.8, 8.5. earlystream adds about a quarter to a third of Hermes' extra ITL.
* **Parser CPU.** Above the passthrough floor (10–13 µs/token, vLLM's own parse path), Hermes costs 28–51 µs/token
  and earlystream 14–19, about 2.0–2.7× less, consistent with the T4 run (2.5–4×).
* **earlystream is not free.** At 256 streams it still loses 26% against passthrough. The standalone parser is 2–3×
  faster than the plugin in the same-machine head-to-head (`results/h2h.md`), so much of what remains is probably the
  plugin's per-delta `DeltaMessage` building. That is a hypothesis; it has not been measured in the server.

## Limits

* One model (0.6B, so decode is very fast and the API server is stressed early), one workload (one long string
  argument per stream), one format (Hermes), one vLLM version, one run. The 256-stream cell uses 1,000-token calls
  that hit the cap (`finish=length`) in every arm.
* The client runs in the same container as the server and shares its CPUs.
* Comparison is against vLLM's older Hermes parser. vLLM's newer ParserEngine parsers (qwen3_coder, glm47,
  deepseek_v41) were faster than the earlystream plugin in the head-to-head and were not tested in the server.
