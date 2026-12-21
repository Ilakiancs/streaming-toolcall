"""Property test for jsonprefix.DeclaredValue, the typed-value lexer of the 'declared' contract.

For random value texts and declared type sets without 'string', compare with coerce() (the 'fallback' contract):
- accepted by DeclaredValue  =>  coerce gives the same value (not a string), and the JSON text is its rendering;
- rejected                   =>  coerce gives the raw string back (the value would fall back),
  except for NaN/Infinity, which Python's json.loads accepts but are not JSON: declared rejects them on purpose;
- what feed() streamed plus close()'s tail is the whole rendering (nothing is taken back or reordered).

    python3 -I eval/declared_check.py [cases]
"""
import json, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.jsonprefix import DeclaredValue
from earlystream.xml import coerce

TYPES = [{'integer'}, {'number'}, {'boolean'}, {'object'}, {'array'}, {'integer', 'null'}, {'number', 'null'},
         {'boolean', 'null'}, {'object', 'array'}, {'integer', 'boolean'}, {'object', 'array', 'number', 'integer', 'boolean', 'null'}]
ATOMS = list('0123456789') * 3 + list('+-.eE ') + ['\n', 'true', 'false', 'null', 'True', 'False', 'None', 'Tr', 'x',
         '{', '}', '[', ']', '"', ':', ',', '"k": ', '00', 'NaN', 'Infinity']
SEEDS = ['0', '00', '007', '-0', '+3', '.5', '1.', '1e5', '1.e5', '1E+05', '-1.5e-3', 'True', 'false', 'None', '{}',
         '[1, 2]', '{"a": 1}', ' 42 ', '\n7\n', '[True]']


def sample(r):
    if r.random() < .3:
        x = r.choice(SEEDS)
        if r.random() < .5:
            i = r.randrange(len(x) + 1); x = x[:i] + r.choice(ATOMS) + x[i:]
        return x
    return ''.join(r.choice(ATOMS) for _ in range(r.randint(0, 6)))


def same(a, b):
    if type(a) is not type(b): return False
    if isinstance(a, float) and math.isnan(a): return math.isnan(b)
    return a == b


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
    r = random.Random(20261221)
    bad = []; acc = rej = nonjson = 0
    for _ in range(n):
        x, ty = sample(r), r.choice(TYPES)
        d = DeclaredValue(ty)
        streamed = ''.join(d.feed(c) for c in x)
        ok, v, tail = d.close()
        fb = coerce(x, ty)
        if ok:
            acc += 1
            text = streamed + tail
            if not same(fb, v) or isinstance(fb, str) or not same(json.loads(text), v):
                bad.append(('accepted, differs', x, sorted(ty), text, v, fb))
        else:
            rej += 1
            if not isinstance(fb, str):
                if isinstance(fb, float) and (math.isnan(fb) or math.isinf(fb)) and any(w in x for w in ('NaN', 'Infinity')):
                    nonjson += 1
                else:
                    bad.append(('rejected, coerce accepts', x, sorted(ty), streamed, fb))
    print(f'cases {n}: accepted {acc}, rejected {rej} (NaN/Infinity, deliberately not JSON: {nonjson}); failures {len(bad)}')
    for b in bad[:15]: print('  ', b)
