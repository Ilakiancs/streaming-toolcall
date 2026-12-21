"""Summarize a serverab-*.zip (Kaggle or Modal) into a markdown summary.
    python3 bench/server/analyze.py results/server-ab/serverab-XXXX.zip [out.md]"""
import json, statistics, sys, zipfile
from pathlib import Path

z = zipfile.ZipFile(sys.argv[1])
cells = json.loads(z.read('cells.json'))
run = json.loads(z.read('run.json'))
GPU = z.read('gpu.txt').decode().split(',')[1].strip() if 'gpu.txt' in z.namelist() else 'GPU'
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('results/server-ab/summary.md')
ARMS = ('passthrough', 'hermes', 'earlystream', 'earlystream_v0')


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]


def metrics(r):
    ss = [s for s in r['streams_out'] if not s['error']]
    gaps = [g for s in ss for g in s['gaps']]
    toks = sum((s['usage'] or {}).get('completion_tokens', 0) for s in ss)
    return dict(tok_s=toks / r['wall'], itl=1e3 * statistics.fmean(gaps), p99=1e3 * pct(gaps, .99), parser_s=r['parser_s'],
                share=r['parser_s'] / r['wall'], cpu=r['api_cpu_s'], tokens=toks, lines_ok={s['check']['lines_ok'] for s in ss},
                shas={s['check']['content_sha'] for s in ss}, n=len(r['streams_out']), errors=len(r['streams_out']) - len(ss),
                parser_max_ms=1e3 * r['parser_max_s'], per_tok_us=1e6 * r['parser_s'] / max(1, toks))


by = {}
for r in cells:
    by.setdefault((r['tokens'], r['streams']), {}).setdefault(r['arm'], []).append(metrics(r))
med = lambda ms, k: statistics.median([m[k] for m in ms if m[k] is not None] or [float('nan')])
out = [f"# In-server A/B ({run['name']}, {run['status']})", '',
       f"vLLM {run['vllm']}, {run['model']} @{run['revision'][:7]}, {GPU}, one server, arms per request. Reps {run['reps']}. "
       f"KV tokens per server: {run.get('kv_tokens')}. Skipped cells: {len(run['skipped'])}.", '',
       'Medians over rounds. tok/s = output tokens of all streams / cell wall time. ITL = gap between streamed chunks. '
       'Parser s = time inside vLLM DelegatingParser.parse_delta (API server), summed over streams.', '',
       '| cap | tokens/call | streams | arm | reps | tok/s | vs passthrough | ITL mean ms | ITL p99 ms | parser s | parser µs/token | parser/wall | API CPU s | lines ok | errors |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for (L, S) in sorted(by):
    arms = by[(L, S)]
    b = med(arms['passthrough'], 'tok_s') if 'passthrough' in arms else None
    for a in ARMS:
        if a not in arms: continue
        ms = arms[a]
        out.append(f"| {L} | {med(ms, 'tokens') / S:.0f} | {S} | {a} | {len(ms)} | {med(ms, 'tok_s'):.0f} | "
                   f"{med(ms, 'tok_s') / b:.3f} | {med(ms, 'itl'):.1f} | {med(ms, 'p99'):.1f} | {med(ms, 'parser_s'):.2f} | {med(ms, 'per_tok_us'):.1f} | "
                   f"{med(ms, 'share'):.4f} | {med(ms, 'cpu'):.1f} | {sorted(set().union(*[m['lines_ok'] for m in ms]))} | {sum(m['errors'] for m in ms)} |"
                   if b else f"| {L} | {S} | {a} | {len(ms)} | {med(ms, 'tok_s'):.0f} | - |")
# spread between rounds, to judge what differences are noise
spread = [(max(m['tok_s'] for m in ms) - min(m['tok_s'] for m in ms)) / statistics.fmean([m['tok_s'] for m in ms])
          for arms in by.values() for ms in arms.values() if len(ms) >= 2]
out += ['', f"Round-to-round tok/s spread, (max-min)/mean (same arm, same cell): median {statistics.median(spread):.3f}, max {max(spread):.3f} (n={len(spread)})" if spread else '']
toks = {(T, S): {a: sorted({m['tokens'] for m in ms}) for a, ms in arms.items()} for (T, S), arms in by.items()}
out += ['', 'Output token totals per cell (identical prompts and greedy decoding should give equal counts across arms):', '```',
        *[f'{k}: {v}' for k, v in sorted(toks.items())], '```']
shas = {(T, S): {a: sorted(set().union(*[m['shas'] for m in ms])) for a, ms in arms.items()} for (T, S), arms in by.items()}
out += ['', 'Recovered file content hashes per cell and arm (same generation gives the same hash in every arm):', '```',
        *[f'{k}: {v}' for k, v in sorted(shas.items())], '```']
OUT.write_text('\n'.join(out) + '\n')
print(OUT)
print('\n'.join(out))
