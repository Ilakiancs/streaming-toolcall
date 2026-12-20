"""Generative property test for Qwen3 XML, with a ground-truth oracle (independent of the parser).

Random tools with typed parameters (string, string|null, integer, number, boolean, object, array, anyOf) and
random calls are rendered as the Qwen3 templates do: raw string values, tojson for objects and arrays, Python or
JSON literals for scalars, with or without the wrapping newlines. String values include inline markup
(</parameter>, </function>, <parameter=x>, <tool_call>) that is not line-aligned; a value whose rendering would
contain a real terminator is redrawn, because the format cannot tell it apart (see qwen3-xml.md, marker fixtures).
Properties P1 truth, P2 chunk invariance + append-only, P3 prefix soundness, P4 truncation at marker boundaries,
P5 a call with an empty function name is dropped and the others survive, for both policies.
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.formats import QWEN3_XML, make_stream, parse_any
from earlystream.xml import TERMINATORS

TEXT = ['a', 'b c', ' ', '\n', '"', '\\', 'ü', '😀', '<', '>', '</parameter> x', 'y </function>', '<parameter=k> z',
        '<tool_call>', '</tool_call>', '<think>', 'nu', 'll', 'No', 'ne', '  ', '\t', '{', '}', '&amp;']
PROSE = ['Let me check', ' ', '\n', '<tool', '<func', 'x < y', 'ok.', 'café', '</para']
TYPES = [{'type': 'string'}, {'type': ['string', 'null']}, {'type': 'integer'}, {'type': 'number'},
         {'type': 'boolean'}, {'type': 'object'}, {'type': 'array'}, {'anyOf': [{'type': 'integer'}, {'type': 'null'}]},
         {'anyOf': [{'type': 'string'}, {'type': 'integer'}, {'type': 'null'}]}]
MARKERS = ['<tool_call>', '</tool_call>', '<function=', '</function>', '<parameter=', '</parameter>', '<think>', '</think>']


def rstr(r, pieces, n):
    return ''.join(r.choice(pieces) for _ in range(r.randint(0, n)))


def value_for(r, sch):
    t = sch.get('type', None)
    if t == 'string':
        return rstr(r, TEXT, 6)
    if t == ['string', 'null']:
        return None if r.random() < .3 else rstr(r, TEXT, 6)
    if t == 'integer':
        return r.randint(-10**6, 10**6)
    if t == 'number':
        return r.choice([0.5, -2.25, 1e20, 3])
    if t == 'boolean':
        return r.random() < .5
    if t == 'object':
        return {rstr(r, ['k', 'ü', '"'], 3): r.choice([1, 'v</parameter>', None, [1, 2], {'n': True}]) for _ in range(r.randint(0, 3))}
    if t == 'array':
        return [r.choice([1, 'a\nb', None, {'x': 'y'}]) for _ in range(r.randint(0, 3))]
    if 'anyOf' in sch and len(sch['anyOf']) == 2:
        return None if r.random() < .3 else r.randint(0, 99)
    return r.randint(0, 99)                        # string|integer|null: integers render unambiguously


def render_value(r, v, sch):
    if isinstance(v, bool):
        return r.choice([str(v), json.dumps(v)])  # Python (older templates) or JSON literal
    if v is None:
        return r.choice(['None', 'null'])
    if isinstance(v, str):
        return v
    if isinstance(v, int) and v >= 0 and r.random() < .3:
        return '0' + str(v)                        # leading zero, as Qwen3.5 wrote "00" for minute (held-out)
    return json.dumps(v, ensure_ascii=False)


def ok_raw(raw, v, sch, nl=True):
    """The rendered value must not contain a terminator, and a string must not read as something else."""
    probe = '\n' + raw + '\n'
    if any(t in probe for t in TERMINATORS):
        return False
    if not nl and (raw.startswith('\n') or raw.endswith('\n')):
        return False                               # compact form: a wrapping newline reads as template markup
    if isinstance(v, str) and sch.get('type') == ['string', 'null'] and v in ('null', 'None'):
        return False
    return True


def sample(r):
    tools = []
    for i in range(r.randint(1, 3)):
        props = {f'p{j}': r.choice(TYPES) for j in range(r.randint(0, 4))}
        tools.append({'type': 'function', 'function': {'name': f'fn{i}', 'parameters': {'type': 'object', 'properties': props}}})
    think = r.random() < .4
    gp = '<|im_start|>assistant\n<think>\n' if think else r.choice(['<|im_start|>assistant\n', '<|im_start|>assistant\n<think>\n\n</think>\n\n'])
    reasoning = rstr(r, PROSE, 5).strip() if think else ''
    content = rstr(r, PROSE, 5).strip()
    nl = r.random() < .85                         # template newlines, or the compact no-newline form
    calls, parts, bounds = [], [], []
    if think:
        parts.append(reasoning + '\n</think>\n\n')
    parts.append(content)
    for _ in range(r.randint(0, 3)):
        t = r.choice(tools)['function']
        args = {}
        body = '<function=' + t['name'] + '>' + ('\n' if nl else '')
        for k, sch in t['parameters']['properties'].items():
            if r.random() < .2:
                continue
            for _try in range(20):
                v = value_for(r, sch); raw = render_value(r, v, sch)
                if ok_raw(raw, v, sch, nl): break
            else:
                continue
            args[k] = v
            body += '<parameter=' + k + '>' + ('\n' + raw + '\n' if nl else raw) + '</parameter>' + ('\n' if nl else '')
        body += '</function>'
        parts.append(('\n' if (nl and (parts[-1] or len(parts) > 1)) else '') + '<tool_call>' + ('\n' if nl else '') + body + ('\n' if nl else '') + '</tool_call>')
        calls.append((t['name'], args))
        bounds.append(sum(map(len, parts)))
    x = ''.join(parts)
    marks = sorted({i for m in MARKERS for i in _find_all(x, m)} | {i + len(m) for m in MARKERS for i in _find_all(x, m)})
    return x, gp, tools, reasoning, content, calls, bounds, marks


def _find_all(s, m):
    i = s.find(m)
    while i >= 0:
        yield i; i = s.find(m, i + 1)


def below(a, b):
    return (b.content.startswith(a.content) and b.reasoning.startswith(a.reasoning) and len(a.calls) <= len(b.calls)
            and all(p.name == q.name and q.arguments.startswith(p.arguments) for p, q in zip(a.calls, b.calls)))


def calls_of(m, complete_only=True):
    return [(c.name, json.loads(c.arguments)) for c in m.calls if c.complete or not complete_only]


def check(r, policy):
    x, gp, tools, reasoning, content, calls, bounds, marks = sample(r)
    P = lambda t, pol=policy: parse_any(QWEN3_XML, t, gp, pol, tools)
    ref = P(x)
    if not (ref.content == content and ref.reasoning == reasoning and calls_of(ref, False) == calls and all(c.complete for c in ref.calls)):
        return 'P1', x, ref
    for _ in range(3):
        s, i, prev = make_stream(QWEN3_XML, gp, policy, tools), 0, None
        while i < len(x):
            n = r.randint(1, 12); s.feed(x[i:i + n]); i += n
            cur = s.msg
            if prev and not below(prev, cur): return 'P2-monotone', x, cur
            prev = cur
        s.finish()
        if s.msg != ref: return 'P2', x, s.msg
    s = make_stream(QWEN3_XML, gp, policy, tools)
    for k in range(len(x)):
        s.feed(x[k])
        if k % 3 == 0 or k == len(x) - 1:
            cur = s.msg
            if not (below(cur, ref) and below(cur, P(x[:k + 1]))): return 'P3', x[:k + 1], cur
    if policy == 'strict':
        for k in marks:
            got = calls_of(P(x[:k]))
            want = [c for c, b in zip(calls, bounds) if b <= k]
            if got != want: return 'P4', x[:k], got
    if calls:                                       # P5
        bad = r.randrange(len(calls))
        occ = [i for i in _find_all(x, '<function=')]
        j = occ[bad] + len('<function=')
        y = x[:j] + x[j + len(calls[bad][0]):]
        got = calls_of(P(y))
        want = [c for i, c in enumerate(calls) if i != bad]
        if got != want or any(c.name == '' for c in P(y).calls): return 'P5', y, got
    return None


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    r, bad, ok = random.Random(20261221), [], 0
    for policy in ('strict', 'eager'):
        for _ in range(N):
            res = check(r, policy)
            if res: bad.append((policy, res))
            else: ok += 1
    print('passed', ok, 'failures', len(bad))
    for b in bad[:5]: print('  ', b[0], b[1][0], repr(b[1][1])[:400], '|', repr(b[1][2])[:300])
