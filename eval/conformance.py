"""Replay CanIToolCall fixtures through earlystream: non-streamed parse plus many chunkings.

Comparison follows CanIToolCall soft-v1 (checks.py at 6e43d2b): "" -> None, arguments compared as parsed JSON,
soft = strip whitespace. expected_error: no tool call may be returned, outcome must be accepted.
"""
import collections, glob, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.core import Stream, parse
from earlystream.formats import spec_for, make_stream, parse_any

FIX = Path(__file__).resolve().parent.parent / 'vendor/canitoolcall/fixtures'
_FAM = {}


def gen_prompt(fx):
    """The fixture's generation_prompt, else its reference model's default_generation_prompt from family.json
    (models[0], exact repo match), as CanIToolCall's ReplayInput.from_fixture does."""
    if fx.get('generation_prompt') is not None:
        return fx['generation_prompt']
    fam = fx['family']
    if fam not in _FAM:
        _FAM[fam] = json.loads((FIX / fam / 'family.json').read_text())
    ref = next((m for m in _FAM[fam].get('reference_models', []) if m['repo'] == fx['models'][0]), None)
    return ref.get('default_generation_prompt') if ref else None


def chunkings(text, seeds=8):
    yield 'one', [text]
    yield 'char', list(text)
    for s in range(seeds):
        r, out, i = random.Random(s), [], 0
        while i < len(text):
            n = r.randint(1, 16); out.append(text[i:i + n]); i += n
        yield f'rand{s}', out


def norm(t, soft):
    if t is None: return None
    if soft: t = t.strip()
    return t or None


def canon(m, soft):
    calls = []
    for c in m.calls:
        try: a = json.loads(c.arguments)
        except Exception: a = ('INVALID', c.arguments)
        calls.append((c.name, json.dumps(a, sort_keys=True) if not isinstance(a, tuple) else a))
    return (norm(m.content, soft), norm(m.reasoning, soft), calls)


def want(exp):
    from earlystream.core import Message, Call
    return Message(exp.get('content') or '', exp.get('reasoning_content') or '',
                   [Call(c['name'], json.dumps(c['arguments'], ensure_ascii=False)) for c in exp['tool_calls']])


def verdict(fx, m):
    if fx.get('expected') is not None:
        w = want(fx['expected'])
        if canon(w, False) == canon(m, False): return 'pass'
        if canon(w, True) == canon(m, True): return 'soft_pass'
        return 'fail'
    err = fx['expected_error']
    if m.calls: return 'fail'
    outcomes = {'no_tool_calls'}
    if norm(m.content, True) == norm(fx['raw_output'], True): outcomes.add('content_passthrough')
    return 'pass' if outcomes & set(err['accept']) else 'fail'


def run(policy='strict', verbose=False):
    fixtures = [json.loads(l) for f in sorted(glob.glob(str(FIX / '*/*.jsonl'))) for l in open(f) if l.strip()]
    tally = collections.Counter(); fails = []
    for fx in fixtures:
        spec = spec_for(fx)
        if spec is None:
            continue
        if fx.get('assumes'):
            tally['skipped (assumes)'] += 1; continue
        ref = parse_any(spec, fx['raw_output'], gen_prompt(fx), policy, fx.get('tools'))
        if any(not c.complete for c in ref.calls):
            tally['eager: call committed early, then flagged incomplete'] += 1
        # a client honours complete=False by discarding the call; score what it ends up with
        kept = ref.copy(); kept.calls = [c for c in kept.calls if c.complete]
        v = verdict(fx, kept)
        tally[f'nonstream {v}'] += 1
        diverge = mono = 0
        for label, chunks in chunkings(fx['raw_output']):
            s = make_stream(spec, gen_prompt(fx), policy, fx.get('tools'))
            prev = s.msg
            for ch in chunks:
                s.feed(ch)
                cur = s.msg
                ok = (cur.content.startswith(prev.content) and cur.reasoning.startswith(prev.reasoning)
                      and len(cur.calls) >= len(prev.calls)
                      and all(c.name == p.name and c.arguments.startswith(p.arguments) for c, p in zip(cur.calls, prev.calls)))
                mono += not ok
                prev = cur
            s.finish()
            fin = s.msg
            if canon(fin, False) != canon(ref, False):
                diverge += 1
        tally['stream != nonstream (fixtures)'] += diverge > 0
        tally['non-monotone deltas (fixtures)'] += mono > 0
        if v == 'fail' or diverge or mono:
            fails.append((fx['id'], v, diverge, mono))
    return tally, fails


if __name__ == '__main__':
    policy = sys.argv[1] if len(sys.argv) > 1 else 'strict'
    t, f = run(policy)
    for k in sorted(t): print(f'{t[k]:4d}  {k}')
    for x in f: print('  ', x)
