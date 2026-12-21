# Fast-GPU server A/B: AWS runner (prepared, not used)

**Question.** On the Kaggle T4, parser CPU was 0.4–2.2% of API-server CPU, and swapping parsers did not change
throughput (`results/server-ab/README.md`). The open question is the fast-GPU, high-concurrency regime, where
vLLM's single API-server process may become CPU-bound and parser cost could show up in tokens/s and inter-token
latency (ITL).

**Run.** The same harness as on Kaggle (`bench/server/run.py` → `run_aws()`, built into `serverab_aws.py` by
`build.py`): one server, per-request parser arms passthrough / hermes / earlystream, Qwen/Qwen3-0.6B @c1899de
(fp16) and the synthetic `write_file` workload. Cells: 16, 64 and 128 streams × 2,000 tokens, and 256 streams ×
1,000 tokens, with `--max-num-seqs 256` and 3 repeats per arm.

**Target instance.** g6e.xlarge (1× L40S 48 GB, 4 vCPU; US$1.861/h On-Demand in us-east-1, AWS Price List API,
read 2026-12-21). Its 4 vCPUs match the Kaggle machine, which keeps the CPU-contention comparison like for like.

**Launch design** (`aws_launch.json`, `aws_userdata.sh`). The instance terminates on shutdown and its root volume
is deleted with it; the user-data schedules a hard 3 h shutdown before anything else; the runner script is fetched
from a private S3 bucket and checked against a SHA-256 pinned in the user-data; results are uploaded under `out/`
and the instance shuts down. The instance profile may only read the script and write under `out/`; IMDSv2 only,
no SSH key, no inbound rules.

**Outcome.** The account's GPU instance quota was 0 vCPU and the increase was not granted in time, so the same
harness was run on Modal instead (`modal-plan.md`, `modal_app.py`, results in `results/server-ab-modal*/`).
