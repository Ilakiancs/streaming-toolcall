"""Soundness fuzz: for every prefix p of every fixture, the streamed message S(p) must be a prefix
(field-wise; calls append-only) of M(x) for completions x in C(p). Checked completions: the full
fixture text, and p itself (truncation), under the strict policy. Also: S(p) is a function of p alone."""
import glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.core import Stream, parse
from earlystream.formats import spec_for, make_stream, parse_any
from eval.conformance import gen_prompt


def below(a, b):
    """a ⊑ b: every field of a is a prefix of b's; calls append-only with equal names, argument prefixes."""
    if not (b.content.startswith(a.content) and b.reasoning.startswith(a.reasoning) and len(a.calls) <= len(b.calls)):
        return False
    return all(x.name == y.name and y.arguments.startswith(x.arguments) for x, y in zip(a.calls, b.calls))


POLICY = sys.argv[1] if len(sys.argv) > 1 else 'strict'
fixtures = [json.loads(l) for f in sorted(glob.glob('vendor/canitoolcall/fixtures/*/*.jsonl')) for l in open(f) if l.strip()]
n_prefix = bad_full = bad_trunc = 0
for fx in fixtures:
    spec = spec_for(fx)
    if spec is None or fx.get('assumes'):
        continue
    x, gp = fx['raw_output'], gen_prompt(fx)
    full = parse_any(spec, x, gp, POLICY, fx.get('tools'))
    s = make_stream(spec, gp, POLICY, fx.get('tools'))
    for i, ch in enumerate(x):
        s.feed(ch)
        cur = s.msg
        p = x[:i + 1]
        n_prefix += 1
        if not below(cur, full):
            bad_full += 1; print('not below full parse:', fx['id'], i)
        if not below(cur, parse_any(spec, p, gp, POLICY, fx.get('tools'))):
            bad_trunc += 1; print('not below truncated parse:', fx['id'], i)
print(f'{POLICY}: prefixes checked {n_prefix}; violations vs full parse {bad_full}; vs truncation {bad_trunc}')
