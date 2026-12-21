# Figure data

- `data/ccdf-{vllm,sglang}-{hermes,xml,glm,dsml}.dat`: fraction of string-value characters an engine releases more than
  d tokens after the certified-earliest reference, on the held-out model outputs. Written by
  `analysis/delay_distribution.py` from `results/engines-earliest-heldout*-{reference,vllm,sglang}.jsonl`; its means
  match `results/engines-earliest-heldout*.md`.
- `data/server-run1.dat`, `data/server-run2.dat`: medians of 3 repeats, copied from
  `results/server-ab-modal/summary.md` and `results/server-ab-modal-v2/README.md` (throughput relative to
  passthrough; mean inter-token latency in ms). The 256-stream cell has 1,000 tokens per call, the others 2,000.
- `fig-overview.tex`: the earliest row is earlystream's eager output at the marked prefixes.
