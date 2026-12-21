# In-server A/B on an H100, run 2 (Modal, 2026-12-21)

**Run.** `serverab-8cb3e11b`, from commit 8aa9cec, using `bench/server/modal_app.py`.
- **Same setup as run 1** (`results/server-ab-modal/`): vLLM 0.34.0, Qwen3-0.6B @c1899de fp16, one H100, one server, tool parser chosen per request, synthetic `write_file` workload.
- **Changes:** 2 cells (128 streams × 2,000 tokens, 256 × 1,000), 4 arms, 3 repeats, shuffled. The new arm is
  `earlystream_v0` (`bench/server/vllm_plugin_v0.py`): the plugin exactly as run in run 1. `earlystream` is the
  current plugin, which passes `DeltaFunctionCall` as a model instead of a dumped and revalidated dict. Its
  chunks are byte-identical to v0's (`bench/plugin_chunks_check.py`).

**Outcome.** 24/24 cells, 0 errors, 0 skipped. Per cell, all arms gave the same output-token totals and the same
recovered-content hash. The hashes are the same as in run 1 for the 256-stream cell.

**Cost:** **$1.20** from `modal billing report`: H100 $1.0745, memory $0.0641, CPU $0.0474, egress $0.0090. The
approved cap was $3; the Modal timeout was 2,200 s. The app stopped at 17:13 +0530.

**Results lost.** The client's fetch of the function's return value (the 88 MB results zip) failed with a gRPC
`Deadline exceeded` after the app had stopped, so the zip is gone. The harness prints its final report and every
cell's line to the log, and those are kept in `run.log`. Local paths and the dashboard URL are redacted, and
client traceback noise is removed. `modal_app.py` now returns only files of 2 MB or less.

## Results (medians of 3 repeats, from the harness report in run.log)

| streams × tokens | arm | tok/s | vs passthrough | ITL mean | ITL p99 | parser s | parser / wall | API CPU s |
|---|---|---|---|---|---|---|---|---|
| 256 × 1,000 | passthrough | 16,965 | 1.000 | 14.1 ms | 29.5 ms | 2.61 | 0.174 | 15.3 |
| | hermes | 9,716 | 0.573 | 26.3 ms | 38.9 ms | 11.09 | 0.421 | 27.0 |
| | earlystream | 12,091 | 0.713 | 20.7 ms | 30.9 ms | 6.28 | 0.302 | 21.4 |
| | earlystream_v0 | 12,350 | 0.728 | 20.3 ms | 28.7 ms | 6.54 | 0.316 | 20.8 |
| 128 × 2,000 | passthrough | 11,507 | 1.000 | 10.7 ms | 15.8 ms | 2.50 | 0.113 | 15.1 |
| | hermes | 11,551 | 1.004 | 13.7 ms | 18.4 ms | 10.10 | 0.457 | 22.3 |
| | earlystream | 11,517 | 1.001 | 11.4 ms | 15.8 ms | 5.45 | 0.246 | 19.1 |
| | earlystream_v0 | 11,505 | 1.000 | 11.5 ms | 15.7 ms | 5.81 | 0.263 | 19.0 |

Per repeat at 256 streams (256,000 tokens ÷ cell wall time, in run order):

| arm | repeat 1 | repeat 2 | repeat 3 | spread (max−min)/mean |
|---|---|---|---|---|
| passthrough | 16,954 | 17,067 | 16,732 | 2.0% |
| hermes | 9,517 | 9,734 | 10,039 | 5.4% |
| earlystream | 11,378 | 12,075 | 13,264 | 15.6% |
| earlystream_v0 | 10,281 | 12,367 | 12,864 | 21.4% |

## Reading

- **earlystream beats Hermes again at 256 streams.** It is +24.4% (current plugin) and +27.1% (v0), against
  +18.5% in run 1. Every earlystream repeat is above every Hermes repeat. The size of the gain varies between runs
  and containers; its direction does not.
- **The plugin change is not visible in the server.** Parser time is 4% lower (6.28 against 6.54 s), but
  throughput is 2.1% lower. Both earlystream arms climbed across the repeats (16–21% spread), so the two cannot be
  told apart. The 0.8 µs saved per token on the CPU (`paper/draft.md` §7) is too small to show up here.
- **At 128 streams throughput is equal** for all arms, as in run 1. Mean inter-token latency is 10.7 / 11.4 /
  11.5 / 13.7 ms (passthrough / earlystream / v0 / hermes).
- **earlystream still keeps only 0.71–0.73 of passthrough** at 256 streams. What closes that gap is not known:
  removing a dict round trip did not move it.
