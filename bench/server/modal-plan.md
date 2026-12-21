# Fast-GPU server A/B on Modal: costed plan (not started, awaiting approval)

An alternative to `aws-plan.md`, whose 4-vCPU G quota request is pending. `~/Sandbox/llm-rollout` records that AWS
declined the same request before. The run itself is unchanged: `run_aws()` cells (16 / 64 / 128 streams × 2,000
tokens, 256 × 1,000), three parser arms, 3 repeats, Qwen3-0.6B @c1899de fp16, vLLM 0.34.0, synthetic workload.

## Price (modal.com/pricing, read 2026-12-21; per-second list prices × 3600)

| item | list price | per hour |
|---|---|---|
| Nvidia L40S | $0.000553 / sec | $1.9908 |
| Nvidia H100 SXM5 | $0.001192 / sec | $4.2912 |
| CPU, physical core (2 vCPU) | $0.0000131 / core / sec | $0.0472 per core |
| Memory | $0.00000222 / GiB / sec | $0.0080 per GiB |

The container gets 4 physical cores (8 vCPU) and 32 GiB.

| GPU | total / h | expected (about 1.5 h) | hard cap (2.5 h timeout) |
|---|---|---|---|
| L40S | $2.44 | $3.65 | **$6.09** |
| **H100 (proposed)** | $4.74 | $7.10 | **$11.84** |

H100 is proposed because the question is the fast-GPU regime, where the API server, not the GPU, may be the
bottleneck. 80 GB also leaves more KV room. Both caps sit inside the Starter plan's "$30 / month free credits"
(Starter: $0 + compute, 10 GPU concurrency). Modal's FAQ says AWS credits cannot be applied to Modal. No region
selection (that adds 1.15–1.75×) and no non-preemptible option (3× on CPU and memory).

## How it runs

* `bench/server/modal_app.py` (to write): an image with uv + vllm==0.34.0, plus one function with `gpu="H100"`,
  `cpu=4`, `memory=32768` and `timeout=9000` (2.5 h, Modal's own hard stop). It runs `run_aws()` with
  `EXPECT_GPU='H100'` and returns the results zip to the laptop. No volumes, secrets or web endpoints.
* Started with `modal run` from this machine; billing stops when the function returns or hits the timeout. Nothing
  stays deployed.
* Risk: default Modal functions can be preempted, and the harness does not resume. A preempted run is reported as
  such and not retried without asking.

## Needs from the user

1. A Modal account (Starter). Sign-up and `modal token new` (browser login) must be done by the user.
2. OK to install the `modal` Python client from PyPI into a local venv.
3. Approval of the spend above.
