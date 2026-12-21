"""Distribution of per-character value delays of the engines on the held-out model outputs, for the paper's plot.

Uses the same selection and timeline as analysis/engines_earliest.py (calls the engine gets right, decoded string-value
characters only, delay = engine token - reference token). Writes, per engine and format, the fraction of value
characters released more than d tokens after the reference, for d = 0..D, to paper/vldb/figures/data/ccdf-*.dat, and
prints each set's mean so it can be checked against results/engines-earliest-heldout*.md.

    python3 -I analysis/delay_distribution.py
"""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'analysis'))
from engines_earliest import timeline, values, loads   # noqa: E402

SETS = {'': ('qwen3-hermes', 'qwen3-xml'), '-glm': ('glm',), '-glm53': ('glm',), '-dsml': ('dsml',)}
NAMES = {'qwen3-hermes': 'hermes', 'qwen3-xml': 'xml', 'glm': 'glm', 'dsml': 'dsml'}
D = 320
OUT = ROOT / 'paper/vldb/figures/data'


def delays(suf, engine):
    load = lambda e: {r['id']: r for r in map(json.loads, open(ROOT / f'results/engines-earliest-heldout{suf}-{e}.jsonl'))}
    ref, runs = load('reference'), load(engine)
    out = defaultdict(list)
    for fid, r in runs.items():
        exp = (ref[fid].get('expected') or {}).get('tool_calls') or []
        if not exp or 'states' not in r or 'states' not in ref[fid]: continue
        R, fin = ref[fid]['states'], r['states'][-1]
        for k, c in enumerate(exp):
            ok = k < len(fin) and fin[k][0] == c['name'] and loads(fin[k][1]) == c['arguments']
            rk = k < len(R[-1]) and R[-1][k][0] == c['name'] and loads(R[-1][k][1]) == c['arguments']
            if not ok or not rk: continue
            fv = values(R[-1][k][1])
            if values(fin[k][1]) != fv: continue
            _, rv, _, _, _ = timeline(R, k, c['name'], c['arguments'], fv)
            _, ev, _, _, _ = timeline(r['states'], k, c['name'], c['arguments'], fv)
            out[r['format']] += [x - y for ch, x, y in zip(fv, ev, rv) if ch != '\x00' and x is not None and y is not None]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for suf, fmts in SETS.items():
        if not (ROOT / f'results/engines-earliest-heldout{suf}-reference.jsonl').exists():
            continue
        for e in ('vllm', 'sglang'):
            dd = delays(suf, e)
            for f in fmts:
                v = dd[f]
                name = NAMES[f] + ('53' if suf == '-glm53' else '')
                print(f'{e:6} {name:13} chars {len(v):6}  mean {statistics.fmean(v):6.1f}  max {max(v):4}  late {sum(x > 0 for x in v)}')
                rows = ['d frac']
                for d in range(D + 1):
                    rows.append(f'{d} {sum(x > d for x in v) / len(v):.5f}')
                (OUT / f'ccdf-{e}-{name}.dat').write_text('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
