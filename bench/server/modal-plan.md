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

* `bench/server/modal_app.py` (written, with client modal 1.7.1 in `.engines/venv-modal`): a debian-slim 3.12 image
  with the hash-checked `serverab_aws.py`, and one function with `gpu="H100"`, `cpu=4.0`, `memory=32768`,
  `timeout=9000` (Modal's default is 300 s), `retries=0` and `max_containers=1`. It applies `run_aws()`'s cells with
  a 2 h budget for starting new cells and returns the results zips to `results/server-ab-modal/`. vLLM is installed
  at run time by the harness (a few billed GPU minutes). No volumes, secrets or web endpoints.
* Started with `modal run` from this machine; billing stops when the function returns or hits the timeout. Nothing
  stays deployed.
* Risk: default Modal functions can be preempted, and the harness does not resume. A run-once flag in an ephemeral
  `modal.Dict` makes any rescheduled input return at once, so a preemption cannot cause a second billed run. It is
  reported and not retried without asking.

## Needs from the user

1. A Modal account (Starter). Sign-up and `modal token new` (browser login) must be done by the user.
2. ~~OK to install the `modal` client~~ done: modal 1.7.1 (Apache-2.0) in `.engines/venv-modal`.
3. Approval of the spend above.
