"""Mutation check for the earliest-emission property. Each mutant keeps the batch result (the same machine run to
the end) but streams some output later than the input allows, or earlier. The late ones must be caught by
eval/earliest.py, the early ones by its soundness check, both measured against the unmodified parser as the
reference semantics (earliest.REF). 'late-eager' mutants delay argument values, which strict mode never streams,
so they run under eager only.

    python3 -I eval/mutants_earliest.py"""
import glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import earlystream.core, earlystream.xml, earlystream.tags, earlystream.formats as formats
from earlystream.formats import spec_for, parse_any
from eval import earliest
from eval.conformance import gen_prompt

ONE_MORE = 'len({h}) < 2 or '
MUTANTS = [   # (name, module, class patched in formats, old, new, expected: 'late' | 'early')
    ('content holds one extra char', 'core', 'Stream',
     "            if any(m.startswith(self.hold) for m in ms):\n",
     "            if len(self.hold) < 2 or any(m.startswith(self.hold) for m in ms):\n", 'late'),
    ('whitespace waits for a held marker', 'core', 'Stream',
     "if (self.spec.keep_ws_before_call and self.region.pending_ws", "if (False and self.region.pending_ws", 'late'),
    ('whole-JSON content waits for the end', 'core', 'Stream',
     "    def _whole_step(self, ch: str):\n", "    def _whole_step(self, ch: str):\n        return\n", 'late'),
    ('eager arguments wait for a string char', 'core', 'Stream',
     "        if close and close.startswith(self.args_hold):\n", "        if True:\n", 'late-eager'),
    ('XML value holds one extra char', 'xml', 'XmlStream',
     "            if any(t.startswith(self.vhold) for t in TERMINATORS):\n",
     "            if len(self.vhold) < 2 or any(t.startswith(self.vhold) for t in TERMINATORS):\n", 'late-eager'),
    ('GLM/DSML value holds one extra char', 'tags', 'TagStream',
     "            if any(t.startswith(self.vhold) for t in self.VTERMS):\n",
     "            if len(self.vhold) < 2 or any(t.startswith(self.vhold) for t in self.VTERMS):\n", 'late-eager'),
    ('trailing whitespace emitted early', 'core', 'Stream',
     "                self.pending_ws += ch          # bounded by the whitespace run\n            return ''",
     "                return ch\n            return ''", 'early'),
    ('no content marker holdback', 'core', 'Stream',
     "            if any(m.startswith(self.hold) for m in ms):\n", "            if False:\n", 'early'),
]
FORMATS = {'core': {'qwen3-hermes', 'deepseek-v3', 'deepseek-v31', 'llama-json'}, 'xml': {'qwen3-xml'}, 'tags': {'glm', 'dsml'}}

fxs = [json.loads(l) for f in sorted(glob.glob('vendor/canitoolcall/fixtures/*/*.jsonl')) for l in open(f) if l.strip()]
fxs = [f for f in fxs if spec_for(f) and not f.get('assumes')]
earliest._init(earliest.splice_index(fxs))
orig = {k: getattr(formats, k) for k in ('Stream', 'XmlStream', 'TagStream')}


def ref_make(spec, gp, policy, tools, contract='fallback'):
    if isinstance(spec, formats.XmlSpec): return orig['XmlStream'](spec, gp, policy, tools, contract)
    if isinstance(spec, formats.TagSpec): return orig['TagStream'](spec, gp, policy, tools, contract)
    return orig['Stream'](spec, gp, policy)


earliest.REF = ref_make
flat = lambda m: (m.content, m.reasoning, [(c.name, c.arguments, c.complete) for c in m.calls])
missed = 0
print(f'{"mutant":42} {"expect":10} {"policy":6} {"batch same":>10} {"late":>6} {"unsound":>7}  verdict')
for name, mod, cls, a, b, expect in MUTANTS:
    m = getattr(earlystream, mod)
    src = Path(m.__file__).read_text()
    assert src.count(a) == 1, name
    ns = {'__name__': f'earlystream.{mod}_mut', '__package__': 'earlystream'}
    exec(compile(src.replace(a, b), f'{mod}_mut', 'exec'), ns)
    for policy in (('eager',) if expect == 'late-eager' else ('strict', 'eager')):
        sel = [f for f in fxs if spec_for(f).name in FORMATS[mod]]
        base = {f['id']: flat(parse_any(spec_for(f), f['raw_output'], gen_prompt(f), policy, f.get('tools'))) for f in sel}
        setattr(formats, cls, ns[cls])
        try:
            same = sum(flat(parse_any(spec_for(f), f['raw_output'], gen_prompt(f), policy, f.get('tools'))) == base[f['id']] for f in sel)
            late = uns = 0
            for f in sel:
                _, _, _, l, u, _ = earliest.check((f, policy)); late += l; uns += u
        finally:
            setattr(formats, cls, orig[cls])
        caught = (late > 0) if expect.startswith('late') else (uns > 0)
        missed += not caught
        print(f'{name:42} {expect:10} {policy:6} {same:>5}/{len(sel):<4} {late:6d} {uns:7d}  {"caught" if caught else "MISSED"}')
print('missed', missed)
