# In-server A/B on an H100, run 3 (Modal, 2026-12-22)

**Run.** `serverab-c5b87a4d`, harness sources sha `015827213786ca1a`, using `bench/server/modal_app.py`.
- **Same setup as runs 1 and 2:** vLLM 0.34.0, Qwen3-0.6B @c1899de fp16, one H100 80GB, one server, tool parser
  chosen per request, synthetic `write_file` workload.
- **Changes:** only the cell where the parser matters (256 streams × 1,000 tokens); three arms (passthrough,
  hermes, earlystream); six repeats in shuffled order. Before the first repeat each arm runs one unrecorded warm-up
  cell of the same size (`WARM` in `bench/server/run.py`), since in run 2 both earlystream arms climbed across
  their repeats.

**Outcome.** 21/21 cells (3 warm-up, 18 recorded), 0 errors. All arms gave the same output-token totals and the
same recovered-content hash (`dcf6e0848322ca61`).

**Cost:** **$0.84** from `modal billing report`. The spending cap was $4; the Modal timeout was 2,200 s. The app
has stopped. Local paths and the dashboard URL are redacted in `run.log`.

## Results (medians of 6 repeats, harness report in `run.log` and `serverab-c5b87a4d/report.txt`)

| arm | tok/s | vs passthrough | ITL mean | ITL p99 | parser s | parser / wall | API CPU s |
|---|---|---|---|---|---|---|---|
| passthrough | 18,074 | 1.000 | 13.3 ms | 29.3 ms | 2.30 | 0.161 | 14.4 |
| hermes | 10,491 | 0.580 | 24.1 ms | 34.6 ms | 10.33 | 0.423 | 25.0 |
| earlystream | 13,257 | 0.733 | 18.8 ms | 28.7 ms | 5.82 | 0.299 | 19.5 |

Per repeat (256,000 tokens ÷ cell wall time as logged to 0.1 s, repeats in order):

| arm | 1 | 2 | 3 | 4 | 5 | 6 | spread (max−min)/mean |
|---|---|---|---|---|---|---|---|
| passthrough | 18,156 | 16,732 | 18,028 | 17,778 | 18,028 | 18,156 | 8.0% |
| hermes | 10,756 | 10,492 | 10,281 | 10,756 | 10,079 | 10,492 | 6.5% |
| earlystream | 13,545 | 13,617 | 12,249 | 12,249 | 12,929 | 13,617 | 10.5% |

## Reading

- **earlystream beats Hermes a third time.** The medians give +26.4% (0.733 against 0.580); runs 1 and 2 gave
  +18.5% and +24.4%. Paired by repeat, the gain is 25.9, 29.8, 19.1, 13.9, 28.3 and 29.8%: mean 24.5%, 95%
  confidence interval 17.6–31.3% (t, 5 degrees of freedom). Every earlystream repeat is above every Hermes repeat.
- **With a warm-up, earlystream no longer climbs across repeats.** Its spread is 10.5%, against 15.6–21.4% in run 2,
  and its lowest repeats are the third and fourth.
- **earlystream keeps 0.733 of passthrough**, as in runs 1 and 2 (0.713–0.735).
