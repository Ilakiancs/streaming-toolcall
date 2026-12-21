# Fast-GPU server A/B: costed plan (approved 2026-12-21; waiting on quota and network)

**Question.** On the Kaggle T4, parser CPU was 0.4–2.2% of API-server CPU, and swapping parsers did not change
throughput (`results/server-ab/README.md`). The open question is the fast-GPU, high-concurrency regime, where
vLLM's single API-server process may become CPU-bound and parser cost could show up in tokens/s and inter-token
latency (ITL).

**Run.** The same harness (`bench/server/run.py` → `run_aws()`, built into `serverab_aws.py` by `build.py`): one
server, per-request parser arms passthrough / hermes / earlystream, the same pinned model (Qwen/Qwen3-0.6B @c1899de,
fp16) and the same synthetic workload. Concurrency goes higher than on Kaggle: 16, 64 and 128 streams × 2,000
tokens, and 256 streams × 1,000 tokens (to fit the about 350k-token KV cache), with `--max-num-seqs 256` and
3 repeats per arm. Public model and synthetic data only.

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

## Status (2026-12-21)

* Spend approved by the user. Quota request `{QUOTA_REQUEST_ID}` (G and VT, 4 vCPU) is in
  an AWS support case, status CASE_OPENED.
* AMI: Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261218, `ami-0f3444b701cb8ef7c` (via SSM
  parameter), 75 GB root. g6e.xlarge is offered in us-east-1a–d.
* The region had no VPC. With the user's OK, a tagged temporary network was created: VPC 10.42.0.0/16, one public
  subnet in us-east-1a, an internet gateway with a default route, and security group `serverab-no-inbound` (no
  inbound rules). All are free and listed for deletion in `aws_launch.json`.
* Presigned URLs from this tool expire after 15 minutes, too short for the run, so the design went back to the
  instance profile in the approved plan. `serverab-ec2` may only `GetObject` the script and `PutObject` under
  `out/` in bucket `{BUCKET}` (private, public access blocked, SSE-S3). The script's SHA-256 is pinned
  in the user-data. `RunInstances` DryRun passed; the launch waits only on the quota.

## Shutdown plan

1. Launch with `InstanceInitiatedShutdownBehavior=terminate` and `DeleteOnTermination=true` on the root volume.
2. User-data runs `shutdown -h +180` before anything else, a hard 3 h backstop that terminates the instance.
3. The runner uploads the results zip to a new private S3 bucket and then runs `shutdown -h now`.
4. I confirm the `terminated` state with `DescribeInstances` and confirm no volumes are left. After you have the
   results, I delete the bucket (with your OK).
5. The instance profile can touch only that bucket's script and `out/`; IMDSv2 only; no SSH key and no inbound rules.
6. Afterwards I delete the role, profile, bucket and network listed in `aws_launch.json`.
