"""Unbounded delay forces unbounded memory (paper §3.3, Proposition 3): a check of the proof's premises.

For each of the five unbounded features, take the witness prefix p_u = before + u for every payload u in Σ^n
(Σ two characters that are each rendered as one character), and check on our earliest parser:
  (a) the message shown after p_u is the same for every u (the payload is undecided, so a sound parser shows
      none of it);
  (b) after the resolving continuation and finish, the messages for different u are pairwise distinct and have the
      same shape (length of every field).
If (a) and (b) hold, two payloads that left the parser in the same state would get the same output, so the
parser has at least |Σ|^n states after these prefixes: n bits of memory. The proposition says this for every
sound parser whose batch result is the reference; here we check its premises on the reference itself.

    python3 -I eval/memory_witness.py [n]
"""
import itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.formats import spec_for, make_stream
from eval.delay_scaling import FAMILIES, fixture, gen_prompt
from eval import earliest
import random

CASES = [  # (family label in delay_scaling.FAMILIES, policy, alphabet)
    ('Hermes, string argument', 'strict', 'xy'),
    ('Hermes, spaces inside content', 'eager', ' \t'),
    ('Qwen3 XML, integer value', 'eager', '12'),
    ('GLM, call-close marker inside a value', 'eager', 'xy'),
    ('Llama, whole-JSON call', 'eager', 'xy'),
]
FEATURE = {'Hermes, string argument': 'strict policy', 'Hermes, spaces inside content': 'whitespace trimming',
           'Qwen3 XML, integer value': 'typed value, string fallback', 'GLM, call-close marker inside a value':
           'recovery rule 1', 'Llama, whole-JSON call': 'end-of-stream decision'}


def flat(m):
    return (m.content, m.reasoning, tuple((c.name, c.arguments, c.complete) for c in m.calls))


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    fam = {f[0]: f for f in FAMILIES}
    ok_all = True
    earliest._init({})
    print(f'{"feature":30} {"policy":6} {"payloads":>8}  same shown after p_u  distinct, same shape     shown  certified (12 sampled)')
    for label, policy, sigma in CASES:
        _, _, family, tags, gp, tools, _, before, _, after = fam[label]
        shown, final, held, shapes = set(), set(), set(), set()
        for u in map(''.join, itertools.product(sigma, repeat=n)):
            fx = fixture(family, tags, gp, tools, before + u + after)
            s = make_stream(spec_for(fx), gen_prompt(fx), policy, tools)
            s.feed(before + u)
            m = flat(s.msg); shown.add(m)
            held.add(sum(map(len, (m[0], m[1]))) + sum(len(a) for _, a, _ in m[2]))
            s.feed(after); s.finish(); final.add(flat(s.msg))
            fm = flat(s.msg); shapes.add((len(fm[0]), len(fm[1]), tuple((len(nm), len(ar), cp) for nm, ar, cp in fm[2])))
        # (a) is about what our parser shows; it is about E only where the parser is earliest: certify a sample
        sample = random.Random(1).sample(list(map(''.join, itertools.product(sigma, repeat=n))), 12)
        cert = [earliest.check((fixture(family, tags, gp, tools, before + u + after), policy)) for u in sample]
        c = all(late == 0 and uns == 0 for _, _, _, late, uns, _ in cert)
        ok_all &= c
        a, b = len(shown) == 1, len(final) == len(sigma) ** n and len(shapes) == 1
        ok_all &= a and b
        print(f'{FEATURE[label]:30} {policy:6} {len(sigma) ** n:8d}  {"yes" if a else "NO (" + str(len(shown)) + ")":20} '
              f'{"yes" if b else "NO (" + str(len(final)) + ")":25} {sorted(held)!s:6} {"yes" if c else "NO"}')
    print('premises hold for all five' if ok_all else 'PREMISES FAIL')
