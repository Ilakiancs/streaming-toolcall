"""Per-fixture outcome of each engine in CanIToolCall's 17 Dec 2026 snapshot, on the fixtures earlystream covers (281 with GLM and DSML).
A fixture passes when every check (non-streamed expected_match/expected_error, every streamed strategy,
stream_equals_nonstream, split_invariance) is pass or soft_pass. Data only; no CanIToolCall code is run."""
import collections, glob, gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.formats import spec_for

FIX = {json.loads(l)['id']: json.loads(l) for f in glob.glob('vendor/canitoolcall/fixtures/*/*.jsonl') for l in open(f) if l.strip()}
covered = {i: spec_for(fx).name for i, fx in FIX.items() if spec_for(fx) and not fx.get('assumes')}
snap = Path('vendor/canitoolcall/results/2026-12-17')
print(f"{'engine':18} " + ' '.join(f'{n:>14}' for n in sorted(set(covered.values()))) + f" {'total':>10}")
for f in sorted(snap.glob('*.json.gz')):
    d = json.load(gzip.open(f))
    res = collections.defaultdict(lambda: [0, 0])
    for c in d['cases']:
        fam = covered.get(c.get('fixture_id'))
        if fam is None: continue
        res[fam][1] += 1
        if c['status'] != 'unsupported' and all(x['status'] in ('pass', 'soft_pass') for x in c['checks']):
            res[fam][0] += 1
    tot = [sum(v[0] for v in res.values()), sum(v[1] for v in res.values())]
    print(f"{f.name.removesuffix('.json.gz'):18} " + ' '.join(f"{res[n][0]:>6}/{res[n][1]:<7}" for n in sorted(set(covered.values()))) + f" {tot[0]:>4}/{tot[1]}")
