# Fast-GPU server A/B: costed plan (not started, awaiting approval)

**Question.** On the Kaggle T4, parser CPU was 0.4–2.2% of API-server CPU, and swapping parsers did not change
throughput (`results/server-ab/README.md`). The open question is the fast-GPU, high-concurrency regime, where
vLLM's single API-server process may become CPU-bound and parser cost could show up in tokens/s and inter-token
latency (ITL).

**Run.** The same harness (`bench/server/run.py`, one server, per-request parser arms passthrough / hermes /
earlystream), the same pinned model (Qwen/Qwen3-0.6B @c1899de, fp16), the same synthetic workload. Concurrency
goes higher than on Kaggle: 16, 64, 128 and 256 streams at 2,000 tokens each, 2 repeats per arm. Public model and
synthetic data only.

## Price (AWS Price List API `GetProducts`, us-east-1, On-Demand Linux, effective 2026-12-01, read 2026-12-21)

| instance | GPU | vCPU | $/h |
|---|---|---|---|
| g6.xlarge | 1× L4 24 GB | 4 | 0.8048 |
| g5.xlarge | 1× A10G 24 GB | 4 | 1.006 |
| **g6e.xlarge (proposed)** | 1× L40S 48 GB | 4 | **1.861** |
| g7e.2xlarge | 1× 96 GB (per Price List) | 8 | 3.36312 |
| p5.4xlarge | 1× H100 80 GB | 16 | 6.88 |

The proposal is g6e.xlarge: much more memory bandwidth than the T4 (so the GPU is less likely to be the
bottleneck) and 48 GB for KV at 256 streams, at a quarter of the H100 price. Its 4 vCPUs match the Kaggle box,
which keeps the CPU-contention comparison like for like.

## Spend

* Expected runtime about 1.5–2 h: setup about 15 min (uv install of vllm==0.34.0, about 1.2 GB model download),
  then 4 concurrency levels × 3 arms × 2 repeats.
* Hard cap 3 h. **Maximum spend about $5.65**: 3 h × $1.861 = $5.58 for the instance, about $0.03 for a 100 GB gp3
  root volume for 3 h ($0.08/GB-month), and well under $0.01 for S3 (results zip under 1 MB) and requests.

## Blocker

The account's Service Quotas (read 2026-12-21, us-east-1) show *Running On-Demand G and VT instances* = 0 vCPU and
*Running On-Demand P instances* = 0 vCPU. A quota increase request to 4 vCPU (G and VT) is needed first. It is
free, but it is a request to AWS and needs your approval; approval time is AWS's decision.

## Shutdown plan

1. Launch with `InstanceInitiatedShutdownBehavior=terminate` and `DeleteOnTermination=true` on the root volume.
2. User-data runs `shutdown -h +180` before anything else, a hard 3 h backstop that terminates the instance.
3. The runner uploads the results zip to a new private S3 bucket and then runs `shutdown -h now`.
4. I confirm the `terminated` state with `DescribeInstances` and confirm no volumes are left. After you have the
   results, I delete the bucket (with your OK).
5. Only an IAM instance profile scoped to that one bucket. No SSH key and no inbound security-group rules.
