"""Streaming-specific failures in CanIToolCall's 17 Dec 2026 snapshot (data only; no CanIToolCall code is run)."""
import collections, gzip, json, sys
from pathlib import Path

snap = Path(sys.argv[1])
print(f'{"engine":24s} {"supported":>9s} {"nonstream wrong":>15s} {"stream != nonstream":>19s} {"split variant":>13s} {"stream-only":>11s}')
checks_seen = collections.Counter()
for f in sorted(snap.glob('*.json.gz')):
    d = json.load(gzip.open(f))
    sup = ns_bad = sen = split = stream_only = 0
    for c in d['cases']:
        if c['status'] == 'unsupported':
            continue
        sup += 1
        ch = c['checks']
        checks_seen.update(x['check'] for x in ch)
        ns = any(x['check'] == 'expected_match' and x['strategy'] == 'nonstream' and x['status'] == 'fail' for x in ch)
        s1 = any(x['check'] == 'stream_equals_nonstream' and x['status'] == 'fail' for x in ch)
        s2 = any(x['check'] == 'split_invariance' and x['status'] == 'fail' for x in ch)
        ns_bad += ns; sen += s1; split += s2; stream_only += (s1 or s2) and not ns
    name = f.name.removesuffix('.json.gz')
    print(f'{name:24s} {sup:9d} {ns_bad:15d} {sen:19d} {split:13d} {stream_only:11d}')
print('checks:', dict(checks_seen))
