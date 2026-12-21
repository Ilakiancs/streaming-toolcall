# In-server A/B on a real vLLM server (Kaggle T4, 2026-12-21)

**Setup** (`bench/server/`; notebook `server-ab-earlystream` version 2, private; run `serverab-9f667134`, 10,940 s)
- **Server:** stock vLLM 0.34.0 serving Qwen3-0.6B @c1899de, fp16, one Tesla T4 (GPU 0), 4 vCPUs.
- **Arms:** one server; `timed_plugin.py` picks the tool parser per request from `chat_template_kwargs.parser_arm`. vLLM drops that key before rendering, so the prompt is identical across arms.
  - **passthrough:** an engine-based no-op parser; it measures what vLLM's parse path costs with no parsing.
  - **hermes:** vLLM's `Hermes2ProToolParser`.
  - **earlystream:** `earlystream/vllm_plugin.py`, eager policy.
- **Timing:** `DelegatingParser.parse_delta` is wrapped and timed per arm inside the API server. This includes vLLM's own per-delta bookkeeping.
- **Workload:** S identical streaming requests, each asking the model to copy a synthetic numbered text into `write_file`. Decoding is greedy and max_tokens is the cap, so each stream gets one long tool call.
- **Order:** arm and cell order were shuffled.
- **Coverage:** the 3-hour guard cut repeat 2 short, so only the 6000 × 10 cell has two repeats for every arm.
- **Version 1** (three separate servers) was cancelled: a server pass took about 2 hours on the T4.

**Results** (copied from the run log's final report; medians over repeats)

| cap tokens × streams | arm | reps | tok/s | vs passthrough | ITL mean | parser s | parser µs/token | parser share of wall | API-server CPU s |
|---|---|---|---|---|---|---|---|---|---|
| 2000 × 10 | passthrough | 1 | 119 | 1.000 | 84.1 ms | 0.88 | 44 | 0.5% | 5.3 |
| | hermes | 1 | 119 | 1.001 | 84.2 ms | 3.72 | 187 | 2.2% | 8.7 |
| | earlystream | 1 | 119 | 1.001 | 84.2 ms | 1.87 | 94 | 1.1% | 6.6 |
| 6000 × 4 | passthrough | 1 | 42 | 1.000 | 96.1 ms | 1.31 | 55 | 0.2% | 10.5 |
| | hermes | 2 | 41 | 0.996 | 96.1 ms | 6.08 | 254 | 1.1% | 15.5 |
| | earlystream | 1 | 42 | 1.000 | 96.2 ms | 2.59 | 108 | 0.4% | 12.0 |
| 6000 × 10 | passthrough | 2 | 45 | 1.000 | 221.4 ms | 2.85 | 49 | 0.2% | 19.7 |
| | hermes | 2 | 45 | 1.000 | 221.9 ms | 14.42 | 248 | 1.1% | 32.7 |
| | earlystream | 2 | 45 | 1.001 | 221.7 ms | 5.82 | 100 | 0.4% | 23.6 |

(µs/token = parser seconds / output tokens of the cell. Share of wall = parser seconds / cell wall time: the fraction of one asyncio event loop spent parsing.)

## Reading

- **Correctness inside a real server:** in every cell and repeat, all three arms recovered the same file content: same leading lines and the same content hash, with no errors.
  - Hashes differ between repeats in every arm, including passthrough. So fp16 generation itself varies run to run.
  - That variation also explains one finish-reason difference. In the 6000 × 4 cell, Hermes repeat 1 ended `tool_calls` (the engine stopped) while repeat 2 ended `length`.
- **Cost:** vLLM's per-delta path costs 44–55 µs per token even with no parsing (passthrough).
  - Above that floor, earlystream adds about 50 µs per token and Hermes about 140–200 µs, roughly 3–4×.
  - API-server CPU follows the same order: at 6000 × 10, 23.6 s for earlystream against 32.7 s for Hermes, with passthrough at 19.7 s.
- **Throughput and latency:** throughput is unchanged (within ±0.4%) and per-chunk latency (ITL) matches within 0.5 ms. On a T4, decoding is slow (84–222 ms per step) and KV memory caps load at about 60k tokens in flight. Under those limits the parser uses at most 2.2% of the event loop, so the faster parser cannot show up in throughput. The earlier event-loop model predicted exactly this for this load.
- **Absolute costs are about 15× the M4 microbenchmark** (earlystream 6–9 µs per token there).
  - The Kaggle host has 4 shared vCPUs. The engine-core process, the client and the GPU sampler share them with the API server.
  - Wall-clock timing inside `parse_delta` also counts time the thread was descheduled.
  - The ratio between arms is the robust number, not the absolute µs.
- **Bottom line for the paper:** on this hardware, earlystream's speed advantage is real in CPU cost but does not reach throughput. It would only matter where decode is fast and concurrency is high, such as large GPUs serving small models. That regime was not measured here.
