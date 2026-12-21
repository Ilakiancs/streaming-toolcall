# Self-review before submission (22 Dec 2026)

A read of the full paper as a PVLDB reviewer, and what was done about each point.

| # | likely reviewer concern | response |
|---|---|---|
| 1 | Fit: why is this a data-management paper? | Intro now states the problem as streaming query evaluation over a character stream that yields structured records, with the link to earliest query answering made explicit. |
| 2 | Delays are in tokens; what do they cost a client in time? | Token delays are converted with the inter-token latencies measured in our own H100 runs (§6.3). |
| 3 | Real servers send several tokens per delta (stream interval, speculative decoding). Do results depend on the split? | New check `bench/chunking.py`: every input replayed with 2, 4, 8 and random 1–8 token chunks (8,290 replays per engine). earlystream: no change. SGLang: 24 inputs change, all with an unfinished call. vLLM: 30 change, 15 without an unfinished call; its DeepSeek V3/V3.1 parsers drop argument text of finished calls (unchanged in 0.35.0). Added to §6.3. |
| 4 | Engine versions: vLLM 0.35.0 (8 Dec) and SGLang 1.0.1 (19 Dec) are out. | Parser code diffed. SGLang's Qwen3-XML and DSML detectors are byte-identical in 1.0.1, so its two lateness results carry over. A rerun on both new versions is pending approval (new code, new dependency). |
| 5 | Models are small, outputs capped at 448 tokens. | Proposed: GLM-5.3 outputs from a hosted endpoint with longer outputs (pending spend approval). |
| 6 | Throughput: two runs of three repeats; the gain varies 18.5–24.4%; earlystream repeats climb across a run. | Proposed: a third H100 run with more repeats and a warm-up round (pending spend approval). |
| 7 | Theory is light (short proofs). | Not changed: the contribution is the definition, the lower-bound pairs and the certificate; the paper says so. |
| 8 | Reference semantics comes from a community project. | Already addressed: DeepSeek's own decoder agrees with earlystream on all 290 finished DSML outputs. |

## Reproduction from a fresh clone

Every script in the README's reproduction table was run from a fresh clone of the public repository with the pinned
fixtures. All outputs match the committed results (timings aside), and scripts that write into `results/` or the
figure data regenerated identical files. Fixes made on the way: the Table 1 command was missing its arguments
(`fallback declared`); the fuzz commands now give the paper's sizes and seeds; the seed-777 fuzz run, previously only
in `notes/prototype.md`, is now `results/earliest-fuzz-777.txt` (429,788 prefixes, replacing "≈430,000" in Table 5);
the GLM and DSML certifications have their own result files; the stale caveat in `results/mutants-earliest.txt` is
gone, since a full rerun with the current bank gives the same table; and the engine environments are now pinned
(`bench/requirements-*.txt`) and created by `bench/fetch_engines.sh`.
