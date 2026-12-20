"""Generative property test with a ground-truth oracle (independent of the parser).

A random message (reasoning, content, calls with adversarial argument strings) is rendered in a format's
template. Checks, for both policies:
  P1 truth:      parse(x) recovers the message (strict; eager with every call complete)
  P2 chunking:   streamed result equals parse(x) for random chunkings; deltas append-only
  P3 soundness:  S(p) ⊑ parse(x) and S(p) ⊑ parse(p) for every prefix p
  P4 truncation: at every marker boundary k, strict parse(x[:k]) keeps exactly the calls closed by k
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.core import Stream, parse
from earlystream.formats import HERMES, DEEPSEEK_V3, DEEPSEEK_V31, DS_SECTION, DS_CALL, DS_SEP

MARKERS = ['<tool_call>', '</tool_call>', '<think>', '</think>', *DS_SECTION, *DS_CALL, DS_SEP]
PIECES = MARKERS + ['\\', '"', '{', '}', '[', ']', 'ü', '\n', '```json', '```', '<tool', '<｜tool▁', 'a', 'b c', ' ', ':', ',', '\\"']
PROSE = ['Let me check', ' ', '\n', '<tool', '<', '</', 'x < y', '<｜tool▁', '```', 'café', '{"a":1}', 'ok.']


def rstr(r, pieces, n):
    return ''.join(r.choice(pieces) for _ in range(r.randint(0, n)))


def rval(r, d=0):
    k = r.random()
    if d < 3 and k < .25: return {f'k{i}{rstr(r, ["_", "ü", "<"], 2)}': rval(r, d + 1) for i in range(r.randint(0, 3))}
    if d < 3 and k < .35: return [rval(r, d + 1) for _ in range(r.randint(0, 3))]
    if k < .45: return r.choice([0, -1.5, 3e5, True, False, None])
    return rstr(r, PIECES, 8)


def sample(r, spec):
    reasoning = rstr(r, PROSE + ['</thin', 'think'], 5).strip() if r.random() < .3 else None
    content = rstr(r, PROSE, 6).strip()
    calls = [(f'fn_{r.randint(0, 99)}', {f'p{i}': rval(r) for i in range(r.randint(0, 3))}) for _ in range(r.randint(0, 3))]
    gp, parts, bounds = '', [], []   # bounds: (end offset of each call's close marker)
    if reasoning is not None:
        gp = '<|im_start|>assistant\n<think>\n' if spec is HERMES else '<｜Assistant｜><think>'
        parts.append(reasoning + '\n</think>\n\n')
    elif spec is not HERMES:
        gp = '<｜Assistant｜></think>'
    parts.append(content)
    if spec is HERMES:
        for n, a in calls:
            obj = {'name': n, 'arguments': a} if r.random() < .8 else {'arguments': a, 'name': n}
            parts.append('\n<tool_call>\n' + json.dumps(obj, ensure_ascii=r.random() < .3) + '\n</tool_call>')
            bounds.append(sum(map(len, parts)))
    elif calls:
        parts.append(DS_SECTION[0])
        for n, a in calls:
            aj = json.dumps(a, ensure_ascii=False)
            body = n + DS_SEP + aj if spec is DEEPSEEK_V31 else 'function' + DS_SEP + n + '\n```json\n' + aj + '\n```'
            parts.append(DS_CALL[0] + body + DS_CALL[1])
            bounds.append(sum(map(len, parts)))
        parts.append(DS_SECTION[1])
    x = ''.join(parts)
    marks = sorted({i for m in MARKERS for i in _find_all(x, m)} | {i + len(m) for m in MARKERS for i in _find_all(x, m)})
    return x, gp, reasoning or '', content, calls, bounds, marks


def _find_all(s, m):
    i = s.find(m)
    while i >= 0:
        yield i; i = s.find(m, i + 1)


def below(a, b):
    return (b.content.startswith(a.content) and b.reasoning.startswith(a.reasoning) and len(a.calls) <= len(b.calls)
            and all(p.name == q.name and q.arguments.startswith(p.arguments) for p, q in zip(a.calls, b.calls)))


def calls_of(m):
    return [(c.name, json.loads(c.arguments)) for c in m.calls]


def check(r, spec, policy, stats):
    x, gp, reasoning, content, calls, bounds, marks = sample(r, spec)
    ref = parse(spec, x, gp, policy)
    # P1
    ok = ref.content == content and ref.reasoning == reasoning and calls_of(ref) == [(n, a) for n, a in calls] \
        and all(c.complete for c in ref.calls)
    if not ok:
        return 'P1', x, gp, ref
    # P2
    for _ in range(3):
        s, i, prev = Stream(spec, gp, policy), 0, None
        while i < len(x):
            n = r.randint(1, 12); s.feed(x[i:i + n]); i += n
            cur = s.msg
            if prev and not below(prev, cur): return 'P2-monotone', x, gp, cur
            prev = cur
        s.finish()
        if s.msg != ref: return 'P2', x, gp, s.msg
    # P3
    s = Stream(spec, gp, policy)
    for k in range(len(x)):
        s.feed(x[k])
        if k % 3 == 0 or k == len(x) - 1:
            cur = s.msg
            if not (below(cur, ref) and below(cur, parse(spec, x[:k + 1], gp, policy))): return 'P3', x[:k + 1], gp, cur
    # P4 (strict, token-realistic cuts)
    if policy == 'strict':
        for k in marks:
            got = calls_of(parse(spec, x[:k], gp, 'strict'))
            want = [(n, a) for (n, a), b in zip(calls, bounds) if b <= k]
            if got != want: return 'P4', x[:k], gp, got
    stats[spec.name, policy] = stats.get((spec.name, policy), 0) + 1
    return None


def check_malformed(r, spec, policy):
    """P5: one call's argument JSON loses its last character. strict drops exactly that call; eager keeps it
    flagged incomplete, with argument text drawn only from the call body (no marker characters leak in)."""
    calls = [(f'fn_{i}', {f'p{j}': rval(r) for j in range(r.randint(0, 2))}) for i in range(r.randint(1, 3))]
    bad = r.randrange(len(calls))
    o, c = ('<tool_call>\n', '\n</tool_call>') if spec is HERMES else DS_CALL
    parts, bodies = [], []
    for i, (n, a) in enumerate(calls):
        aj = json.dumps(a, ensure_ascii=False)
        if i == bad: aj = aj[:-1]
        if spec is HERMES: body = '{"name": "' + n + '", "arguments": ' + aj + '}'
        elif spec is DEEPSEEK_V31: body = n + DS_SEP + aj
        else: body = 'function' + DS_SEP + n + '\n```json\n' + aj + '\n```'
        bodies.append(body); parts.append(o + body + c)
    x = '\n'.join(parts) if spec is HERMES else DS_SECTION[0] + ''.join(parts) + DS_SECTION[1]
    gp = '' if spec is HERMES else '<｜Assistant｜></think>'
    m = parse(spec, x, gp, policy)
    good = [(n, a) for i, (n, a) in enumerate(calls) if i != bad]
    if [(k.name, json.loads(k.arguments)) for k in m.calls if k.complete] != good:
        return 'P5-calls', x, gp, m
    flagged = [k for k in m.calls if not k.complete]
    if policy == 'eager' and (len(flagged) > 1 or (flagged and flagged[0].arguments not in bodies[bad])):
        return 'P5-leak', x, gp, m
    if policy == 'strict' and flagged:
        return 'P5-strict-flag', x, gp, m
    return None


if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    r, stats, bad = random.Random(20261220), {}, []
    for spec in (HERMES, DEEPSEEK_V31, DEEPSEEK_V3):
        for policy in ('strict', 'eager'):
            for _ in range(N):
                res = check(r, spec, policy, stats)
                if res: bad.append((spec.name, policy, res))
                res = check_malformed(r, spec, policy)
                if res: bad.append((spec.name, policy, res))
    for k, v in sorted(stats.items()): print(f'{k[0]:14} {k[1]:7} {v} passed')
    print('failures', len(bad))
    for b in bad[:6]: print('  ', b[0], b[1], b[2][0], repr(b[2][1])[:300], '| gp', repr(b[2][2]), '|', repr(b[2][3])[:300])
