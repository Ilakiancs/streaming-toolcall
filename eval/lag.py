"""Inherent emission lag per format and policy, measured with a parser that eval/earliest.py certifies as earliest on
these inputs (so the lag belongs to the format and policy, not to the implementation).

For a text x and position i, c(i) = max { j <= i : M(x[:j]) ⊑ S(x[:i]) } is the latest cut whose truncated batch
parse has already been fully streamed, and lag(i) = i - c(i) is how many of the last characters read the output has
not caught up with. lag stays below the longest marker when only marker holdback delays output; it grows with the
input when a decision waits on arbitrarily distant text (a strict call waiting for its close, recovery suspension,
a whole-JSON call waiting for end of stream).

    python3 -I eval/lag.py
"""
import copy, glob, json, statistics, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.formats import spec_for, make_stream
from eval.conformance import gen_prompt


def below(a, b):
    """a ⊑ b (as in eval/soundness.py)."""
    if not (b.content.startswith(a.content) and b.reasoning.startswith(a.reasoning) and len(a.calls) <= len(b.calls)):
        return False
    return all(x.name == y.name and y.arguments.startswith(x.arguments) for x, y in zip(a.calls, b.calls))


def lags(fx, policy):
    spec = spec_for(fx)
    x, gp, tools = fx['raw_output'], gen_prompt(fx), fx.get('tools')
    s = make_stream(spec, gp, policy, tools)
    t = copy.deepcopy(s); t.finish(); trunc = [t.msg]          # M(x[:0])
    out = []
    for i, ch in enumerate(x):
        s.feed(ch)
        t = copy.deepcopy(s); t.finish(); trunc.append(t.msg)  # M(x[:i+1])
        S = s.msg
        j = i + 1
        while j > 0 and not below(trunc[j], S):
            j -= 1
        out.append(i + 1 - j)
    return spec.name, out


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))]


if __name__ == '__main__':
    fxs = [json.loads(l) for f in sorted(glob.glob('vendor/canitoolcall/fixtures/*/*.jsonl')) for l in open(f) if l.strip()]
    fxs = [f for f in fxs if spec_for(f) and not f.get('assumes')]
    print(f'{"format":14} {"policy":6} {"prefixes":>8} {"lag median":>10} {"p90":>5} {"p99":>5} {"max":>5}  {"max / text length":>17}  worst fixture')
    for policy in ('strict', 'eager'):
        by, worst = defaultdict(list), {}
        for f in fxs:
            name, ls = lags(f, policy)
            by[name] += ls
            m = max(ls)
            if m > worst.get(name, (-1,))[0]: worst[name] = (m, len(f['raw_output']), f['id'])
        for name in sorted(by):
            ls, (m, n, fid) = by[name], worst[name]
            print(f'{name:14} {policy:6} {len(ls):8d} {statistics.median(ls):10.0f} {pct(ls, .9):5d} {pct(ls, .99):5d} {max(ls):5d}  '
                  f'{m:>8d} / {n:<7d}  {fid}')
