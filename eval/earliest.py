"""Earliest-emission check. For a prefix p, the earliest output any parser with batch semantics M can stream is

    E(p) = glb { M(p + c) : c a completion },

the field-wise longest common prefix (calls append-only, same names) of the batch parses of all completions. A
streaming parser is sound if S(p) ⊑ E(p) and earliest if S(p) = E(p).

E(p) is approximated from above by a finite completion bank C(p): end of stream, the true remainder, single
characters, every marker of the format, completions of a marker that p ends inside, closer sequences before
markers, generic JSON call bodies, and real continuations spliced from other fixtures of the same format at a matching context (the last
1-8 characters). glb over C(p) ⊒ E(p), so
  * glb_C(p) == S(p) proves S is earliest at p (the bank holds the witnesses),
  * glb_C(p) ⊐ S(p) is a *candidate* lateness: either S is late, or the bank lacks a witness.
Candidates are printed with the held text, so each one can be explained by hand.

Against its own batch semantics an append-only parser is sound by construction (what it streamed at p is part of
every run that extends p), so soundness is a property relative to a reference semantics; so is earliestness: a
parser can hide lateness by also changing what a truncated stream means. eval/mutants_earliest.py therefore sets
REF to the unmodified parser.

    python3 -I eval/earliest.py [strict|eager] [--examples N] [--family F] [--serial]
"""
import copy, glob, json, os, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream import core, tags, xml
from earlystream.core import Message, Call
from earlystream.formats import spec_for, make_stream
from eval.conformance import gen_prompt

ALPH = list(' \n\t"\\{}[],:<>/=-.0123456789aentfulxyz|') + ['｜', '▁']
JSON_PRE = ['', '"', '": 1', '": {}', '": "v"', ': 1', '1', '}']
JSON_BODY = [' "name": "f", "parameters": {}}', ', "name": "f", "parameters": {}}', ', "name": "f", "arguments": {}}', ', "name": "f"}']
CLOSERS = ['', '"', '}', '"}', '}}', '"}}', ']}', '"]}', ']}}', '"]}}', '\n', '"\n', '}\n', '}}\n']


def _strings(obj, out, depth=0):
    if isinstance(obj, str):
        if 2 <= len(obj) <= 40 and any(c in obj for c in '<>|｜'):
            out.add(obj)
    elif isinstance(obj, (list, tuple, set, frozenset)) and depth < 3:
        for x in obj: _strings(x, out, depth + 1)
    elif isinstance(obj, dict) and depth < 3:
        for k, v in obj.items(): _strings(k, out, depth + 1); _strings(v, out, depth + 1)


def markers(spec, stream):
    out = set()
    for mod in (core, tags, xml):
        for k, v in vars(mod).items():
            if not k.startswith('__'): _strings(v, out)
    _strings(vars(spec) if hasattr(spec, '__dict__') else {f: getattr(spec, f) for f in spec.__dataclass_fields__}, out)
    _strings(vars(stream), out)
    return sorted(out)


def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]: i += 1
    return a[:i]


def glb(a: Message, b: Message) -> Message:
    calls = []
    for x, y in zip(a.calls, b.calls):
        if x.name != y.name: break
        calls.append(Call(x.name, lcp(x.arguments, y.arguments), x.complete and y.complete))
        if x.arguments != y.arguments or x.complete != y.complete:
            break   # a later call cannot be agreed before this one is
    return Message(lcp(a.content, b.content), lcp(a.reasoning, b.reasoning), calls)


def key(m: Message):
    return (len(m.content), len(m.reasoning), tuple((c.name, len(c.arguments), c.complete) for c in m.calls))


def gap(s: Message, e: Message):
    """Fields where e is strictly above s."""
    out = []
    if len(e.content) > len(s.content): out.append(('content', e.content[len(s.content):]))
    if len(e.reasoning) > len(s.reasoning): out.append(('reasoning', e.reasoning[len(s.reasoning):]))
    for i, ce in enumerate(e.calls):
        if i >= len(s.calls): out.append(('call', f'{ce.name}({ce.arguments[:40]})')); break
        cs = s.calls[i]
        if len(ce.arguments) > len(cs.arguments): out.append(('args', ce.arguments[len(cs.arguments):]))
        if ce.complete and not cs.complete: out.append(('complete', ce.name))
    return out


REF = None    # optional reference machine factory (spec, gp, policy, tools, contract) -> stream; default: the parser itself
SPLICE = {}   # format -> {context: [remainders]} from all fixtures of that format (set per worker)


def splice_index(fxs, ks=(1, 2, 4, 8), cap=24, length=400):
    idx = defaultdict(lambda: defaultdict(list))
    for f in fxs:
        x, name = f['raw_output'], spec_for(f).name
        for j in range(len(x) + 1):
            for k in ks:
                if j < k: break
                lst = idx[name][x[j - k:j]]
                r = x[j:j + length]
                if len(lst) < cap and r not in lst: lst.append(r)
    return {n: dict(d) for n, d in idx.items()}


def _init(index):
    SPLICE.update(index)


def json_closers(p, starts=8):
    """For the last few '{' in p from which p is still a JSON prefix: a continuation that completes the value, with
    "name" and "parameters" added to the top-level object (json.loads keeps the last of duplicate keys)."""
    from earlystream.jsonprefix import JsonPrefix
    pos = [i for i in range(len(p) - 1, max(-1, len(p) - 4000), -1) if p[i] == '{'][:starts]
    for i in pos:
        j = JsonPrefix()
        if not j.feed(p[i:]) or j.done: continue
        out, st = [], j.state
        if st == 'esc': out.append('n'); st = 'str'
        if st == 'uhex': out.append('0' * (4 - j.uhex)); st = 'str'
        if st == 'str':
            out.append('"'); st = 'colon' if j._key else 'comma_or_end'
        if st == 'lit': out.append(next(l for l in ('true', 'false', 'null') if l.startswith(j.lit))[len(j.lit):]); st = 'comma_or_end'
        if st == 'num': out.append('' if j.num[-1:].isdigit() else '0'); st = 'comma_or_end'
        if st == 'colon': out.append(': 1'); st = 'comma_or_end'
        if st == 'value': out.append('1'); st = 'comma_or_end'
        if st == 'key': out.append('"k": 1'); st = 'comma_or_end'
        for d in range(len(j.stack) - 1, -1, -1):
            c = j.stack[d]
            if d == 0:
                out.append(('' if st == 'key_or_end' else ', ') + '"name": "f", "parameters": {}}')
            else:
                out.append('}' if c == '{' else ']')
            st = 'comma_or_end'
        yield ''.join(out)


def bank(p, rest, marks, name=None):
    yield ''
    yield rest
    for m in marks:                       # p ends inside a marker: finish it, or not
        for k in range(1, len(m)):
            if p.endswith(m[:k]):
                yield m[k:]; yield m[k:] + rest
    for c in ALPH: yield c
    for m in marks: yield m
    for cl in CLOSERS[1:]: yield cl
    for cl in CLOSERS:
        for m in marks: yield cl + m
    for pre in JSON_PRE:                   # finish the current JSON key or value, then a call body
        for body in JSON_BODY:
            yield pre + body
    for c in json_closers(p):              # complete open JSON structures, adding a call body at the top level
        yield c
        for m in marks: yield c + m        # ... then close the value that holds the JSON (typed tag values)
    for k in (8, 4, 2, 1):                 # real continuations from other fixtures at the same context
        for r in SPLICE.get(name, {}).get(p[-k:], ()):
            yield r


def check(args):
    fx, policy = args
    spec = spec_for(fx)
    x, gp, tools = fx['raw_output'], gen_prompt(fx), fx.get('tools')
    contract = fx.get('contract', 'fallback')         # typed-value contract of tag formats (formats.make_stream)
    s = make_stream(spec, gp, policy, tools, contract)
    r = REF(spec, gp, policy, tools, contract) if REF else s   # E(p) is computed with the reference semantics
    full = make_stream(spec, gp, policy, tools, contract); full.feed(x)   # some formats build markers once a block opens
    marks = sorted(set(markers(spec, s)) | set(markers(spec, full)))
    n = late = unsound = 0
    cand = []
    for i, ch in enumerate(x):
        s.feed(ch)
        if r is not s: r.feed(ch)
        S = s.msg
        p, rest = x[:i + 1], x[i + 1:]
        n += 1
        E = None
        for c in bank(p, rest, marks, spec.name):
            t = copy.deepcopy(r); t.feed(c); t.finish()
            E = t.msg if E is None else glb(E, t.msg)
            if key(E) == key(S): break
        g = gap(S, E)
        if key(glb(S, E)) != key(S):
            unsound += 1
            cand.append((fx['id'], i, 'UNSOUND', repr(p[-30:]), str(S)[:200], str(E)[:200]))
        elif g:
            late += 1
            cand.append((fx['id'], i, g, repr(p[-40:])))
    return spec.name, fx['id'], n, late, unsound, cand


if __name__ == '__main__':
    argv = sys.argv[1:]
    policy = argv[0] if argv and not argv[0].startswith('--') else 'strict'
    nex = int(argv[argv.index('--examples') + 1]) if '--examples' in argv else 15
    fam = argv[argv.index('--family') + 1] if '--family' in argv else None
    fxs = [json.loads(l) for f in sorted(glob.glob('vendor/canitoolcall/fixtures/*/*.jsonl')) for l in open(f) if l.strip()]
    fxs = [f for f in fxs if spec_for(f) and not f.get('assumes') and (fam is None or spec_for(f).name == fam)]
    if '--contract' in argv:             # typed-value contract of the tag formats (formats.make_stream)
        contract = argv[argv.index('--contract') + 1]
        fxs = [dict(f, contract=contract) for f in fxs if spec_for(f).name in ('qwen3-xml', 'glm', 'dsml')]
        print('contract', contract)
    jobs = [(f, policy) for f in fxs]
    index = splice_index(fxs)
    if '--serial' in argv:
        _init(index); res = list(map(check, jobs))
    else:
        with Pool(os.cpu_count(), initializer=_init, initargs=(index,)) as pool:
            res = pool.map(check, jobs, chunksize=1)
    by = defaultdict(lambda: [0, 0, 0, 0, 0])
    kinds = Counter(); allc = []
    for name, fid, n, late, uns, cand in res:
        b = by[name]; b[0] += 1; b[1] += n; b[2] += late; b[3] += uns; b[4] += bool(late or uns)
        allc += cand
        for c in cand:
            if c[2] != 'UNSOUND':
                for k, _ in c[2]: kinds[(name, k)] += 1
    print(f'policy {policy}: fixtures {len(res)}')
    print(f'{"format":14} {"fixtures":>8} {"prefixes":>9} {"late":>6} {"unsound":>7} {"fixtures w/ late":>16}')
    for name, (nf, n, late, uns, fw) in sorted(by.items()):
        print(f'{name:14} {nf:8d} {n:9d} {late:6d} {uns:7d} {fw:16d}')
    tot = [sum(b[i] for b in by.values()) for i in range(5)]
    print(f'{"total":14} {tot[0]:8d} {tot[1]:9d} {tot[2]:6d} {tot[3]:7d} {tot[4]:16d}')
    print('late prefixes by field:', dict(sorted(kinds.items())))
    seen = set()
    for c in allc:
        sig = (c[0], c[2] if c[2] == 'UNSOUND' else tuple(k for k, _ in c[2]))
        if sig in seen: continue
        seen.add(sig)
        print(' ', c)
        if len(seen) >= nex: break
