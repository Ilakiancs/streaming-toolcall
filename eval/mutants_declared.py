"""Planted-late mutants for the 'declared' typed-value contract (jsonprefix.DeclaredValue), eager policy.

The reference is an independent copy of the unmodified package (earlystream_ref), because the mutants patch
DeclaredValue in place and, by Proposition 1, a mutant checked against its own semantics is never late: in eager
mode a cut-off stream keeps only what the parser showed. Inputs: the Qwen3 XML, GLM and DSML fixtures and 100
random texts per format (seed 7). A late mutant can also be reported unsound: when a held value turns out bad it is
dropped, and later arguments are appended after the gap, which no reference message has as a prefix.

    python3 -I eval/mutants_declared.py
"""
import importlib, json, glob, shutil, sys, tempfile
from pathlib import Path
repo = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, repo)
d = tempfile.mkdtemp(); shutil.copytree(repo + '/earlystream', d + '/earlystream_ref'); sys.path.insert(0, d)
REFF = importlib.import_module('earlystream_ref.formats')
import earlystream.jsonprefix as jp
from earlystream.formats import spec_for
from eval import earliest, earliest_fuzz
assert REFF.__file__.startswith(d)
earliest.REF = lambda spec, gp, policy, tools, contract: REFF.make_stream(
    getattr(REFF, {'qwen3-xml': 'QWEN3_XML', 'glm': 'GLM', 'dsml': 'DSML_SPEC'}[spec.name]), gp, policy, tools, contract)
store = {}
def late_num(self, c, orig=jp.DeclaredValue._num):          # numbers wait for the value's close
    out = orig(self, c)
    if out: store[id(self)] = store.get(id(self), '') + out
    return ''
def late_lit(self, c, orig=jp.DeclaredValue.feed):          # a literal waits for the value's close
    out = orig(self, c)
    if out and self.mode == 'lit': store[id(self)] = store.get(id(self), '') + out; return ''
    return out
def close(self, oc=jp.DeclaredValue.close):
    ok, v, tail = oc(self)
    return ok, v, (store.pop(id(self), '') + tail) if ok else (store.pop(id(self), None) and '')
fxs = [json.loads(l) for f in sorted(glob.glob(repo + '/vendor/canitoolcall/fixtures/*/*.jsonl')) for l in open(f) if l.strip()]
fxs = [f for f in fxs if spec_for(f) and not f.get('assumes')] + earliest_fuzz.texts(100, 7)
fxs = [dict(f, contract='declared') for f in fxs if spec_for(f).name in ('qwen3-xml', 'glm', 'dsml')]
earliest._init(earliest.splice_index(fxs))
def init(self, types, oi=jp.DeclaredValue.__init__):
    oi(self, types); store.pop(id(self), None)         # ids are reused: start each value with nothing held
jp.DeclaredValue.__init__ = init
for name, patch in (('none (control)', {}), ('numbers wait for the close', {'_num': late_num, 'close': close}),
                    ('literals wait for the close', {'feed': late_lit, 'close': close})):
    saved = {k: getattr(jp.DeclaredValue, k) for k in patch}
    for k, f in patch.items(): setattr(jp.DeclaredValue, k, f)
    late = uns = 0
    for f in fxs:
        _, _, n, l, u, c = earliest.check((f, 'eager')); late += l; uns += u
    for k, f in saved.items(): setattr(jp.DeclaredValue, k, f)
    print(f'{name:30} inputs {len(fxs)}  late prefixes {late}  unsound {uns}', flush=True)
