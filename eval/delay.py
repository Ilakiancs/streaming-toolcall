"""Emission delay on CanIToolCall fixtures with >=1 expected call: where in the output (fraction of characters
consumed, char-by-char feed) a client first sees each call's name and its full arguments.
CallDiff-style end-of-stream buffering shows every call at 1.0."""
import glob, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.core import Stream
from earlystream.formats import spec_for, make_stream, parse_any

fx = [json.loads(l) for f in sorted(glob.glob('vendor/canitoolcall/fixtures/*/*.jsonl')) for l in open(f) if l.strip()]
rows = {'strict': [], 'eager': []}
for f in fx:
    spec = spec_for(f)
    if not spec or f.get('assumes') or not (f.get('expected') or {}).get('tool_calls'): continue
    x = f['raw_output']
    for pol in rows:
        s, first_name, first_arg, done = make_stream(spec, f.get('generation_prompt'), pol, f.get('tools')), {}, {}, {}
        for i, ch in enumerate(x):
            d = s.feed(ch)
            for idx, name, a in d.calls:
                if name is not None: first_name.setdefault(idx, (i + 1) / len(x))
                if a: first_arg.setdefault(idx, (i + 1) / len(x))
            for idx in d.completed: done.setdefault(idx, (i + 1) / len(x))
        d = s.finish()
        for idx in d.completed: done.setdefault(idx, 1.0)
        for idx in first_name:
            rows[pol].append((spec.name, first_name[idx], first_arg.get(idx, 1.0), done.get(idx, 1.0)))
for pol, r in rows.items():
    n = len(r)
    print(f'{pol:6} calls={n}  name seen at: median {statistics.median(x[1] for x in r):.2f}  '
          f'first arg byte: median {statistics.median(x[2] for x in r):.2f}  complete: median {statistics.median(x[3] for x in r):.2f}  '
          f'calls complete before end of stream: {sum(x[3] < 1 for x in r)}/{n}')
    for fam in sorted({x[0] for x in r}):
        rr = [x for x in r if x[0] == fam]
        print(f'        {fam:14} n={len(rr):3d} name {statistics.median(x[1] for x in rr):.2f}  arg {statistics.median(x[2] for x in rr):.2f}  complete {statistics.median(x[3] for x in rr):.2f}')
