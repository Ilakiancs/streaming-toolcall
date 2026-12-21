"""Robustness fuzz: random text built from every format's marker fragments, JSON punctuation and control
characters must never raise, and the char-by-char stream must equal the batch parse (both policies).

    python3 -I eval/crash_fuzz.py [cases per format]"""
import random, sys, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.formats import HERMES, DEEPSEEK_V31, DEEPSEEK_V3, QWEN3_XML, LLAMA_JSON, GLM, DSML_SPEC, make_stream, parse_any
from eval.earliest import markers

TOOLS = [{'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'object', 'properties': {
    'a': {'type': 'string'}, 'n': {'type': 'integer'}, 'o': {'type': 'object'}, 's': {'type': ['string', 'null']}}}}}]
ATOMS = list('{}[]":,\\ \n\t\r\x00\x01\x1fa0-.') + ['"name"', '"arguments"', '"parameters"', '"f"', 'null', 'true',
         '"\\u00e9"', '"\\q"', '"a\nb"', 'f', 'a', 'n', 'o', 's', '1', '{"x": 1}', '｜', '▁']
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
bad = 0
for spec in (HERMES, DEEPSEEK_V31, DEEPSEEK_V3, QWEN3_XML, LLAMA_JSON, GLM, DSML_SPEC):
    r = random.Random(spec.name)
    atoms = ATOMS + markers(spec, make_stream(spec, None, 'strict', TOOLS)) * 3
    for i in range(N):
        x = ''.join(r.choice(atoms) for _ in range(r.randint(1, 40)))
        for policy in ('strict', 'eager'):
            for gp in (None, '<think>'):
                try:
                    m = parse_any(spec, x, gp, policy, TOOLS)
                    s = make_stream(spec, gp, policy, TOOLS)
                    for ch in x: s.feed(ch)
                    s.finish()
                    if s.msg != m:
                        bad += 1; print('stream != batch', spec.name, policy, repr(x)[:120])
                except Exception:
                    bad += 1
                    if bad < 6: print('CRASH', spec.name, policy, repr(x)[:120]); traceback.print_exc(limit=2)
    print(f'{spec.name:14} cases {N}  failures so far {bad}')
print('failures', bad)
