"""Property checks for earlystream/jsonprefix.py.
1. JsonPrefix accepts every prefix of every valid JSON text, and complete() agrees with json.loads on whole texts.
2. typed_viable never rejects a raw value that some continuation would coerce (xml.coerce) to a fitting value.

    python3 -I eval/jsonprefix_check.py [cases]"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.jsonprefix import JsonPrefix, typed_viable
from earlystream.xml import coerce

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
r = random.Random(7)
ATOM = list('{}[]":,.-+eE0123456789 \n\tabcfnlrstuTFNoe\\') + ['true', 'false', 'null', 'None', 'True', '"x"', '1.5', '-0', '1e5', '\\u00e9', '\x01']


def rjson(d=0):
    k = r.random()
    if d > 2 or k < .3: return r.choice([0, -1, 1.5, 1e5, 10, 'x', 'a"b\\', '', True, False, None, 'é\n'])
    if k < .65: return [rjson(d + 1) for _ in range(r.randint(0, 3))]
    return {r.choice(['a', 'b', 'k"']): rjson(d + 1) for _ in range(r.randint(0, 3))}


bad = 0
for _ in range(N):                                   # 1: valid texts and all their prefixes
    t = json.dumps(rjson(), ensure_ascii=r.random() < .5, indent=r.choice([None, 1]))
    if r.random() < .3: t = ' ' * r.randint(0, 2) + t + ' ' * r.randint(0, 2)
    j = JsonPrefix()
    for i, ch in enumerate(t):
        if not j.feed(ch): bad += 1; print('rejected valid prefix', repr(t[:i + 1])); break
    else:
        if not j.complete(): bad += 1; print('valid text not complete', repr(t))
for _ in range(N):                                   # 1b: random texts: complete() implies json.loads succeeds
    t = ''.join(r.choice(ATOM) for _ in range(r.randint(1, 8)))
    j = JsonPrefix(); j.feed(t)
    try: json.loads(t); valid = True
    except (json.JSONDecodeError, ValueError): valid = False
    if valid and not (j.ok and j.complete()): bad += 1; print('valid json rejected', repr(t))
    if j.ok and j.complete() and not valid: bad += 1; print('complete but invalid', repr(t))
TYPES = [{'integer'}, {'number'}, {'boolean'}, {'object'}, {'array'}, {'null'}, {'integer', 'null'}, {'string', 'integer'},
         {'object', 'array', 'number', 'integer', 'boolean', 'null'}, {'number', 'string'}, {'array', 'string'}]
rej = 0
for _ in range(N):                                   # 2: rejection is final
    raw = ''.join(r.choice(ATOM) for _ in range(r.randint(0, 6)))
    ty = r.choice(TYPES)
    if typed_viable(raw, ty): continue
    rej += 1
    for _ in range(40):
        s = ''.join(r.choice(ATOM) for _ in range(r.randint(0, 6)))
        if r.random() < .3: s = r.choice(['', ' ', '"', '}', ']', '0', 'e', 'rue', 'ull', 'one'])
        v = coerce(raw + s, ty)
        if not (isinstance(v, str) and v == raw + s):
            bad += 1; print('typed_viable rejected', repr(raw), ty, 'but', repr(raw + s), '->', repr(v)); break
print(f'cases {N}; typed values rejected {rej}; failures {bad}')
