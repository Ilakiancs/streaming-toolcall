"""Classify every non-streamed tool-call disagreement between earlystream (strict) and an engine on held-out data.
Categories were set by reading cases (see heldout/README.md); every case must land in one, or this fails."""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
D = [d for d in json.load(open(HERE / 'disagreements.json')) if d['mode'] == 'nonstream']
R = {}
for f in ('qwen3-0.6b.jsonl', 'qwen3.5-0.8b.jsonl'):
    for l in open(HERE / f): r = json.loads(l); R[r['id']] = r


def category(d):
    r, es, eng = R[d['id']], d['earlystream'], d['engine_calls']
    raw = r['raw_output']
    if r['family'] == 'qwen3-hermes':
        if len(eng) < len(es) and all(c in es for c in eng):
            return 'engine drops well-formed calls because another call is malformed or truncated', 'engine'
    if [c[0] for c in eng[:len(es)]] == [c[0] for c in es] and len(eng) == len(es) + 1 and d['finish'] == 'length':
        return 'engine returns the unfinished (truncated) call', 'engine'
    if len(es) == 0 and len(eng) == 1 and d['finish'] == 'length':
        return 'engine returns the unfinished (truncated) call', 'engine'
    if d['finish'] == 'stop' and len(es) == 0 and len(eng) == 1 and '</tool_call>' not in raw and '</function>' not in raw:
        if d['engine'] == 'sglang':
            return 'model stopped (EOS) inside a value, no close tags: engine recovers, earlystream rejects cleanly', 'earlystream (weaker)'
        return 'model stopped (EOS) inside a value, no close tags: engine returns the call without the open value', 'engine'
    if r['prompt_id'] == 3:
        return 'value contains tool-call markup (prompt p03); inline cases: engine cuts the value, line-aligned: ambiguous', 'ambiguous/engine'
    diffs = set()
    for (n, x), (_, y) in zip(es, eng):
        for k in set(x) | set(y):
            if x.get(k) != y.get(k):
                diffs.add((x.get(k), y.get(k)))
    if diffs and all(a is None and b == 'None' for a, b in diffs):
        return 'string|null value `None`: earlystream null, engine "None" (template-dependent)', 'judgment'
    if diffs and all(a == '' and b is False for a, b in diffs) or diffs and all(a == '' and b == '' for a, b in diffs):
        return 'empty value for a boolean: earlystream "", engine false', 'judgment'
    return None, None


C, unk = collections.Counter(), []
for d in D:
    cat, who = category(d)
    if cat is None: unk.append(d['id'] + ' ' + d['engine']); continue
    C[R[d['id']]['family'], d['engine'], cat, who] += 1
for (fam, eng, cat, who), n in sorted(C.items()):
    print(f'{fam:13} {eng:7} {n:3d}  [{who}] {cat}')
print('total', sum(C.values()), 'unclassified', len(unk), unk[:10])
sys.exit(1 if unk else 0)
