"""Dump vLLM (or another engine's) streaming-only failures with fixture text, for manual classification."""
import glob, gzip, json, sys
snap, eng, out = sys.argv[1], sys.argv[2], sys.argv[3]
fx = {}
for f in glob.glob('vendor/canitoolcall/fixtures/*/*.jsonl'):
    for l in open(f):
        if l.strip():
            r = json.loads(l); fx[r['id']] = r
d = json.load(gzip.open(f'{snap}/{eng}.json.gz'))
rows = []
for c in d['cases']:
    if c['status'] == 'unsupported': continue
    ch = c['checks']
    ns = any(x['check'] == 'expected_match' and x['strategy'] == 'nonstream' and x['status'] == 'fail' for x in ch)
    bad = [x for x in ch if x['check'] in ('stream_equals_nonstream', 'split_invariance') and x['status'] == 'fail']
    if ns or not bad: continue
    f = fx[c['fixture_id']]
    rows.append(dict(id=c['fixture_id'], tags=f['tags'], raw=f['raw_output'], expected=f.get('expected') or f.get('expected_error'),
                     fails=[(x['check'], x['strategy'], x['detail']) for x in bad], other=[(x['check'], x['strategy'], x['detail']) for x in ch if x['status'] == 'fail' and x not in bad]))
json.dump(rows, open(out, 'w'), indent=1)
print(len(rows), 'cases')
import collections
print(collections.Counter(t for r in rows for t in r['tags']).most_common(25))
