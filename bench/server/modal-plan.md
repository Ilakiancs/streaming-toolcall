# Fast-GPU server A/B on Modal

The run is the AWS design of `aws-plan.md` on Modal: `run_aws()` cells (16 / 64 / 128 streams × 2,000 tokens,
256 × 1,000), three parser arms, 3 repeats, Qwen3-0.6B @c1899de fp16, vLLM 0.34.0, synthetic workload. Run 2 used
the 128- and 256-stream cells with a fourth arm, `earlystream_v0` (`vllm_plugin_v0.py`, the plugin
at commit 014cc9f, as run in run 1).

## Price (modal.com/pricing, read 2026-12-21; per-second list prices × 3600)

| item | list price | per hour |
|---|---|---|
| Nvidia L40S | $0.000553 / sec | $1.9908 |
| Nvidia H100 SXM5 | $0.001192 / sec | $4.2912 |
| CPU, physical core (2 vCPU) | $0.0000131 / core / sec | $0.0472 per core |
| Memory | $0.00000222 / GiB / sec | $0.0080 per GiB |

The container gets 4 physical cores (8 vCPU) and 32 GiB, about $4.74/h with an H100. The H100 was chosen because
the question is the fast-GPU regime, where the API server, not the GPU, may be the bottleneck; 80 GB also leaves
more KV room. Actual costs were $1.29 (run 1) and $1.20 (run 2).

## How it runs

* `bench/server/modal_app.py`: a debian-slim Python 3.12 image with the hash-checked `serverab_aws.py`, and one
  function with `gpu="H100"`, `cpu=4.0`, `memory=32768`, `retries=0` and `max_containers=1`. It applies
  `run_aws()`'s cells within a time budget and returns the results. vLLM is installed at run time by the harness.
  No volumes, secrets or web endpoints.
* Started with `modal run`; billing stops when the function returns or hits its timeout. Nothing stays deployed.
* Default Modal functions can be preempted, and the harness does not resume. A run-once flag in an ephemeral
  `modal.Dict` makes any rescheduled input return at once, so a preemption cannot cause a second billed run.
