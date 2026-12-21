"""Generative property test for GLM and DSML, with a ground-truth oracle (independent of the parser).

Random tools with typed parameters and random calls are rendered as the chat templates do (CanIToolCall
docs/formats/glm.md and deepseek.md): GLM 4.5 with newlines or 4.7/5.x compact, values raw for strings and tojson
otherwise; DSML V3.2 / V4 / V4.1 with string="true|false", one call block, and a self-closing invoke for some
empty calls. String values carry markup from every format. A value that would be ambiguous is redrawn: one that
contains its own close tag, or a recovery marker (the call close or the next parameter's open) followed later by
a value open, which reads as a value whose close went missing (recovery contract, rule 1).

Properties, for both policies: P1 truth, P2 chunk invariance + append-only, P3 prefix soundness, P4 strict
truncation at structural marker boundaries keeps exactly the calls closed before the cut, P5 a call with an empty
name is dropped and the others survive, P6 a call with broken syntax is dropped, the others survive and its text
is not content.
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.formats import GLM, DSML_SPEC, make_stream, parse_any

D = '｜DSML｜'
TEXT = ['a', 'b c', ' ', '\n', '"', '\\', 'ü', '😀', '<', '>', '  ', '\t', '{', '}', '3', 'nu', 'll',
        '<tool_call>', '</tool_call>', '<arg_key>', '</arg_key>', '<arg_value>', '</arg_val', '<think>', '</think>',
        '<' + D + 'invoke name="x">', '</' + D + 'invoke>', '<' + D + 'parameter name="', '</' + D + 'parameter',
        '<' + D + 'function_calls>', '</' + D + 'tool_calls>', '<' + D + ' calls>', '</' + D + ' parameter>',
        ' string="true">', '/>']
PROSE = ['Let me check', ' ', '\n', '<tool', 'x < y', 'ok.', 'café', '</arg', '<' + D, '<' + D + ' inv', 'a/>']
TYPES = [{'type': 'string'}, {'type': ['string', 'null']}, {'type': 'integer'}, {'type': 'number'},
         {'type': 'boolean'}, {'type': 'object'}, {'type': 'array'}, {'anyOf': [{'type': 'integer'}, {'type': 'null'}]}]

# variant: (format, gp with thinking, gp without, newline style or DSML tag prefix and block tag)
VARIANTS = [('glm45', '<|assistant|>', '<|assistant|>\n<think></think>'),
            ('glm47', '<|assistant|><think>', '<|assistant|></think>'),
            ('v32', '<｜Assistant｜><think>', '<｜Assistant｜></think>'),
            ('v4', '<｜Assistant｜><think>', '<｜Assistant｜></think>'),
            ('v41', '<｜Assistant｜><think>', '<｜Assistant｜></think>')]
DSML_TAGS = {'v32': ('<' + D, 'function_calls'), 'v4': ('<' + D, 'tool_calls'), 'v41': ('<' + D + ' ', 'calls')}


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
        return {rstr(r, ['k', 'ü', '"'], 3): r.choice([1, 'v</arg_value>', None, [1, 2], {'n': True}]) for _ in range(r.randint(0, 3))}
    if t == 'array':
        return [r.choice([1, 'a\nb', None, {'x': 'y'}]) for _ in range(r.randint(0, 3))]
    return None if r.random() < .3 else r.randint(0, 99)


def render_value(r, v):
    if isinstance(v, str):
        return v
    if isinstance(v, int) and not isinstance(v, bool) and v >= 0 and r.random() < .2:
        return '0' + str(v)
    return json.dumps(v, ensure_ascii=False)


class Markup:
    def __init__(self, fmt):
        self.fmt = fmt
        if fmt.startswith('glm'):
            self.nl = '\n' if fmt == 'glm45' else ''
            self.val_open, self.val_close = '<arg_value>', '</arg_value>'
            self.recovery = ['</tool_call>', '<arg_key>']
        else:
            P, self.block = DSML_TAGS[fmt]
            self.P, self.C = P, '</' + P[1:]
            self.val_open = self.P + 'parameter name="'
            self.val_close = self.C + 'parameter>'
            self.recovery = [self.C + 'invoke>', self.val_open]

    def ok(self, raw, v, sch):
        if self.val_close in raw:
            return False
        for m in self.recovery:
            i = raw.find(m)
            if i >= 0 and self.val_open in raw[i + len(m):]:
                return False
        if isinstance(v, str) and sch.get('type') == ['string', 'null'] and v in ('null', 'None'):
            return False
        if not isinstance(v, str) and self.fmt.startswith('glm') and sch.get('type') == 'string':
            return False
        return True


def sample(r):
    fmt, gp_think, gp_plain = r.choice(VARIANTS)
    mk = Markup(fmt)
    glm = fmt.startswith('glm')
    tools = []
    for i in range(r.randint(1, 3)):
        props = {f'p{j}': r.choice(TYPES) for j in range(r.randint(0, 4))}
        tools.append({'type': 'function', 'function': {'name': f'fn{i}', 'parameters': {'type': 'object', 'properties': props}}})
    think = r.random() < .4
    gp = gp_think if think else gp_plain
    reasoning = rstr(r, PROSE, 5).strip() if think else ''
    content = rstr(r, PROSE, 5).strip()
    calls, parts, bounds, marks, names, amb, brk = [], [], [], set(), [], [], []

    def put(s, structural=False):
        if structural:
            marks.add(sum(map(len, parts)))
        parts.append(s)
        if structural:
            marks.add(sum(map(len, parts)))

    def val(raw):
        if any(m in raw for m in mk.recovery):         # a cut inside reads as a value missing its close
            start = sum(map(len, parts))
            amb.append((start, start + len(raw)))
        put(raw)

    if think:
        put('\n<think>' if fmt == 'glm45' else '', True)
        put(reasoning)
        put('</think>', True)
        put('\n' if fmt == 'glm45' else '')
    put(content)
    n = r.randint(0, 3)
    if n and not glm:
        put('\n\n' if (content or r.random() < .5) else '')
        put(mk.P + mk.block + '>', True)
        put('\n')
    for ci in range(n):
        t = r.choice(tools)['function']
        args = {}
        if glm:
            put(('\n' if (fmt == 'glm45' or r.random() < .3) and (content or ci) else ''))
            put('<tool_call>', True)
            names.append(sum(map(len, parts)))
            put(t['name'] + mk.nl)
        else:
            put(mk.P + 'invoke name="', True)
            names.append(sum(map(len, parts)))
            put(t['name'] + '"')
        pieces = []
        for k, sch in t['parameters']['properties'].items():
            if r.random() < .2:
                continue
            for _try in range(20):
                v = value_for(r, sch); raw = render_value(r, v)
                if mk.ok(raw, v, sch): break
            else:
                continue
            args[k] = v
            pieces.append((k, v, raw))
        if not glm and not pieces and r.random() < .5:
            put('/>', True)
        else:
            if not glm:
                put('>\n')
            if pieces and not any('<' in raw for _, _, raw in pieces):   # P6 site: markup-free values
                at = sum(map(len, parts)) + (len('<arg_key>' + pieces[0][0] + '</arg_key>' + mk.nl) if glm
                                             else len(mk.val_open + pieces[0][0]))
                brk.append((ci, at, '<arg_value>' if glm else '" string="', '<arg_valu>' if glm else '" strinG="'))
            for k, v, raw in pieces:
                if glm:
                    put('<arg_key>', True); put(k); put('</arg_key>', True); put(mk.nl)
                    put('<arg_value>', True); val(raw); put('</arg_value>', True); put(mk.nl)
                else:
                    put(mk.val_open, True)
                    put(k + '" string="' + ('true' if isinstance(v, str) else 'false') + '">')
                    val(raw); put(mk.val_close, True); put('\n')
            put('</tool_call>' if glm else mk.C + 'invoke>', True)
        calls.append((t['name'], args))
        bounds.append(sum(map(len, parts)))
        if not glm:
            put('\n')
    if n and not glm:
        put(mk.C + mk.block + '>', True)
    return ''.join(parts), gp, tools, reasoning, content, calls, bounds, sorted(k for k in marks if not any(a < k <= b for a, b in amb)), names, brk, (GLM if glm else DSML_SPEC), fmt


def below(a, b):
    return (b.content.startswith(a.content) and b.reasoning.startswith(a.reasoning) and len(a.calls) <= len(b.calls)
            and all(p.name == q.name and q.arguments.startswith(p.arguments) for p, q in zip(a.calls, b.calls)))


def calls_of(m, complete_only=True):
    return [(c.name, json.loads(c.arguments)) for c in m.calls if c.complete or not complete_only]


def check(r, policy):
    x, gp, tools, reasoning, content, calls, bounds, marks, names, brk, spec, fmt = sample(r)
    P = lambda t, pol=policy: parse_any(spec, t, gp, pol, tools)
    ref = P(x)
    if not (ref.content == content and ref.reasoning == reasoning and calls_of(ref, False) == calls and all(c.complete for c in ref.calls)):
        return 'P1', fmt, x, ref
    for _ in range(3):
        s, i, prev = make_stream(spec, gp, policy, tools), 0, None
        while i < len(x):
            n = r.randint(1, 12); s.feed(x[i:i + n]); i += n
            cur = s.msg
            if prev and not below(prev, cur): return 'P2-monotone', fmt, x, cur
            prev = cur
        s.finish()
        if s.msg != ref: return 'P2', fmt, x, s.msg
    s = make_stream(spec, gp, policy, tools)
    for k in range(len(x)):
        s.feed(x[k])
        if k % 3 == 0 or k == len(x) - 1:
            cur = s.msg
            if not (below(cur, ref) and below(cur, P(x[:k + 1]))): return 'P3', fmt, x[:k + 1], cur
    if policy == 'strict':
        for k in marks:
            got = calls_of(P(x[:k]))
            want = [c for c, b in zip(calls, bounds) if b <= k]
            if got != want: return 'P4', fmt, x[:k], got
    if calls:                                       # P5
        bad = r.randrange(len(calls))
        j = names[bad]
        y = x[:j] + x[j + len(calls[bad][0]):]
        got = calls_of(P(y))
        want = [c for i, c in enumerate(calls) if i != bad]
        if got != want or any(c.name == '' for c in P(y).calls): return 'P5', fmt, y, got
    if brk:                                         # P6: broken syntax drops that call, keeps the rest and the content
        ci, at, old, new = r.choice(brk)
        assert x.startswith(old, at)
        y = x[:at] + new + x[at + len(old):]
        m = P(y)
        want = [c for i, c in enumerate(calls) if i != ci]
        if calls_of(m) != want or m.content != content or m.reasoning != reasoning: return 'P6', fmt, y, m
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
    for b in bad[:6]: print('  ', b[0], b[1][0], b[1][1], repr(b[1][2])[:500], '|', repr(b[1][3])[:300])
