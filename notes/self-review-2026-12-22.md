# Self-review before submission (22 Dec 2026)

A read of the full paper as a PVLDB reviewer, and what was done about each point.

| # | likely reviewer concern | response |
|---|---|---|
| 1 | Fit: why is this a data-management paper? | Intro now states the problem as streaming query evaluation over a character stream that yields structured records, with the link to earliest query answering made explicit. |
| 2 | Delays are in tokens; what do they cost a client in time? | Token delays are converted with the inter-token latencies measured in our own H100 runs (§6.3). |
| 3 | Real servers send several tokens per delta (stream interval, speculative decoding). Do results depend on the split? | New check `bench/chunking.py`: every input replayed with 2, 4, 8 and random 1–8 token chunks (10,050 replays per engine with GLM-5.3). earlystream: no change. SGLang: 27 inputs change, 24 with an unfinished call and 3 GLM-5.3 outputs with call markup inside a value. vLLM: 30 change, 15 without an unfinished call; its DeepSeek V3/V3.1 parsers drop argument text of finished calls (unchanged in 0.35.0). Added to §6.3. |
| 4 | Engine versions: vLLM 0.35.0 (8 Dec) and SGLang 1.0.1 (19 Dec) are out. | Every engine replay was repeated on both (`results/engines-latest/`). vLLM 0.35.0: identical. SGLang 1.0.1: identical except DSML, where it no longer trims string values (290/290 equal DeepSeek's decoder, was 218) but still emits a call only once it closes (value characters a mean of 113 tokens late with all 335 calls counted). The paper says so in §6.1–6.3. |
| 5 | Models are small, outputs capped at 448 tokens. | Added GLM-5.3 (256-expert MoE, GLM-4.7 call layout) from Fireworks, 352 outputs at up to 3,072 tokens, $0.29. Certified earliest on all 264,226 prefixes; vLLM and SGLang near the bound on GLM; 6 disagreements (3 unfinished calls, 3 call markup inside a value); string values up to 11,223 characters. |
| 6 | Throughput: two runs of three repeats; the gain varies 18.5–24.4%; earlystream repeats climb across a run. | Third H100 run (`results/server-ab-modal-v3/`, $0.84): one warm-up cell per parser, six repeats. 0.733 vs 0.580 of passthrough (+26.4%); paired mean +24.5%, 95% CI 17.6–31.3%; every earlystream repeat above every Hermes repeat; no climb. |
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

## Engine bug reports (22 Dec 2026)

Not filed: each finding is already reported, most with a fix under review. vLLM DeepSeek V3/V3.1 parsers under
multi-token deltas: issues 48342, 72484, 73279, 74093 (fix PRs 67078, 72495, 74100); a test for tokens-per-delta
independence: PR 76281. SGLang Qwen3 XML string values held whole: PRs 25246, 41313. SGLang DSML calls held until
`</invoke>`: PR 58383 (names only). SGLang GLM unclosed calls not marked incomplete: PR 57956. SGLang DSML string
trimming: fixed in 1.0.1. The paper now cites the main reports (§6.3, §7).
