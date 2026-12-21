"""Engines against the earliest-emission bound, from bench/engines_earliest.py runs (same token stream for all).

The reference is earlystream eager, certified earliest at every character prefix of these fixtures by
eval/earliest.py, so at each token boundary it shows exactly what has been decided. For each expected call:

  name       token at which the full name is first visible
  values     per character of the decoded string argument values, the token at which it is first visible
  complete   token at which the accumulated arguments parse to the expected object

delay = engine token - reference token. Negative delay means the engine showed it before any parser could know it
(premature: a guess that happened to be right). Unsound: a partial or wrong name, or value text that is not a prefix
of the final values, was shown at some token. Timing uses only calls whose final name and arguments are correct, and
counts decoded value characters only (not the start of each value: whether an opening quote is decided before the
first character depends on what a truncated stream means, not on the parser).

    python3 -I analysis/engines_earliest.py
"""
import os, glob, json, statistics, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ESC = {'"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f', 'n': '\n', 'r': '\r', 't': '\t'}


def values(s: str) -> str:
    """Decoded characters of the string values in a (possibly partial) JSON text; each value starts with \\x00."""
    out, stack, expect, i, n = [], [], None, 0, len(s)
    while i < n:
        c = s[i]
        if c == '"':
            is_key = bool(stack) and stack[-1] == 'obj' and expect == 'key'
            if not is_key: out.append('\x00')
            i += 1
            while i < n and s[i] != '"':
                if s[i] == '\\':
                    if i + 1 >= n: return ''.join(out)
                    e = s[i + 1]
                    if e == 'u':
                        if i + 6 > n: return ''.join(out)
                        try: ch = chr(int(s[i + 2:i + 6], 16))
                        except ValueError: ch = '?'
                        i += 6
                    else:
                        ch = ESC.get(e, e); i += 2
                    if not is_key: out.append(ch)
                else:
                    if not is_key: out.append(s[i])
                    i += 1
            i += 1
            continue
        if c == '{': stack.append('obj'); expect = 'key'
        elif c == '[': stack.append('arr')
        elif c in '}]':
            if stack: stack.pop()
        elif c == ':': expect = 'value'
        elif c == ',' and stack and stack[-1] == 'obj': expect = 'key'
        i += 1
    return ''.join(out)


def loads(a):
    try: return json.loads(a)
    except (json.JSONDecodeError, TypeError): return None


def timeline(states, k, name, args_obj, final_values):
    """Release tokens for call k: name, per value char, complete; plus unsoundness counts."""
    t_name, t_done, t_val = None, None, [None] * len(final_values)
    partial = wrong = 0
    got = 0
    for t, st in enumerate(states):
        if k >= len(st): continue
        nm, a = st[k]
        if nm and nm != name:
            if name.startswith(nm): partial += 1
            else: wrong += 1
        if t_name is None and nm == name: t_name = t
        v = values(a)
        if not final_values.startswith(v): wrong += 1
        else:
            while got < len(v):
                t_val[got] = t; got += 1
        if t_done is None and loads(a) == args_obj: t_done = t
    return t_name, t_val, t_done, partial, wrong


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float('nan')


def main():
    held = '--heldout' in sys.argv                    # held-out model outputs; expected = reference strict result
    hs = os.environ.get('HELDOUT_SET', 'qwen')
    suf = '' if hs == 'qwen' else '-' + hs
    tag = f'heldout{suf}-' if held else ''
    load = lambda e: {r['id']: r for r in map(json.loads, open(ROOT / f'results/engines-earliest-{tag}{e}.jsonl'))}
    ref = load('reference')
    if held:
        fx = {i: {'expected': r.get('expected')} for i, r in ref.items()}
    else:
        fx = {json.loads(l)['id']: json.loads(l) for f in sorted(glob.glob(str(ROOT / 'vendor/canitoolcall/fixtures/*/*.jsonl'))) for l in open(f) if l.strip()}
    engines = [e for e in ('vllm', 'sglang') if (ROOT / f'results/engines-earliest-{tag}{e}.jsonl').exists()]
    lines = ['# Engines against the earliest-emission bound', '',
             'Delays in tokens (engine minus certified-earliest reference). "early" = shown before it was decided.', '',
             '| engine | format | fixtures w/ calls | calls correct | name delay med / max | name early | partial names | '
             'value chars | value delay mean / p90 / max | chars late | chars early | unsound value events | complete delay med / max |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for e in engines + ['reference']:
        runs = load(e)
        agg = defaultdict(lambda: defaultdict(list))
        for fid, r in runs.items():
            exp = (fx[fid].get('expected') or {}).get('tool_calls') or []
            if not exp or 'states' not in r or 'states' not in ref.get(fid, {}): continue
            R = ref[fid]['states']
            a = agg[r['format']]
            a['fixtures'].append(fid)
            fin = r['states'][-1]
            for k, c in enumerate(exp):
                a['calls'].append(1)
                ok = k < len(fin) and fin[k][0] == c['name'] and loads(fin[k][1]) == c['arguments']
                rk = k < len(R[-1]) and R[-1][k][0] == c['name'] and loads(R[-1][k][1]) == c['arguments']
                if not ok:
                    a['wrong'].append(fid); continue
                a['correct'].append(1)
                if not rk: a['ref_mismatch'].append(fid); continue
                fv = values(R[-1][k][1])
                if values(fin[k][1]) != fv: a['order'].append(fid); continue
                rn, rv, rd, _, _ = timeline(R, k, c['name'], c['arguments'], fv)
                en, ev, ed, part, wrong = timeline(r['states'], k, c['name'], c['arguments'], fv)
                a['name'].append(en - rn); a['partial'].append(part); a['unsound'].append(wrong)
                if rd is not None and ed is not None: a['done'].append(ed - rd)
                pairs = [(x, y) for ch, x, y in zip(fv, ev, rv) if ch != '\x00' and x is not None and y is not None]
                a['val'] += [x - y for x, y in pairs]      # value-start markers excluded: when an opening quote is
                a['val_fix'].append((sum(x - y for x, y in pairs), fid))   # decided depends on truncation semantics
        for fmt in sorted(agg):
            a = agg[fmt]
            v = a['val']
            lines.append(f"| {e} | {fmt} | {len(a['fixtures'])} | {len(a['correct'])}/{len(a['calls'])} | "
                         f"{statistics.median(a['name']) if a['name'] else '-'} / {max(a['name']) if a['name'] else '-'} | "
                         f"{sum(x < 0 for x in a['name'])} | {sum(a['partial'])} | {len(v)} | "
                         + (f"{statistics.fmean(v):.1f} / {pct(v, .9)} / {max(v)} | {sum(x > 0 for x in v)} | {sum(x < 0 for x in v)} | " if v else '- | - | - | ')
                         + f"{sum(a['unsound'])} | "
                         + (f"{statistics.median(a['done'])} / {max(a['done'])} |" if a['done'] else '- |'))
            worst = sorted(a['val_fix'], reverse=True)[:1]
            if worst and worst[0][0] > 0 and e != 'reference':
                lines.append(f"|  |  | worst value lag: {worst[0][1]} ({worst[0][0]} token-chars) |  |  |  |  |  |  |  |  |  |  |")
            for key in ('ref_mismatch', 'order'):
                if a[key]: lines.append(f"|  |  | {key}: {len(a[key])} calls skipped |  |  |  |  |  |  |  |  |  |  |")
    if held: lines[0] = '# Engines against the earliest-emission bound, held-out model outputs (model tokens)'
    out = ROOT / f'results/engines-earliest{"-heldout" + suf if held else ""}.md'
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
