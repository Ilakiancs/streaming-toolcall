"""Heuristic mechanism classes for streaming-only failures (checked by hand for vLLM; see notes/step2.md)."""
import collections, json, sys
rows = json.load(open(sys.argv[1]))
def cls(r):
    t = set(r['tags']); strat = {x[1].split(':')[0] for x in r['fails'] if x[0] == 'stream_equals_nonstream'}
    if 'truncated' in t: return 'M3 truncation semantics'
    if t & {'x-json-in-content-not-a-call', 'marker-in-arguments'}: return 'M2 early commitment under ambiguity'
    if strat and strat <= {'one', 'special'}: return 'M1 chunk-size assumption (whole/special chunks)'
    if 'token' not in strat and strat: return 'M1 chunk-size assumption (multi-token chunks)'
    return 'other (fails at one token per chunk)'
c = collections.Counter(cls(r) for r in rows)
for k, v in sorted(c.items()): print(f'{v:3d}  {k}')
oth = [r['id'] for r in rows if cls(r).startswith('other')]
print('other:', oth[:20])
