"""Mutation check for the GLM / DSML parser: each planted bug must be caught by fuzz_tags.py's properties or by
the fixture conformance run (eval/conformance.py logic, both policies)."""
import json, random, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import earlystream.tags as T
import earlystream.formats as F
import conformance
import fuzz_tags

src = Path(T.__file__).read_text()
MUTANTS = {
    'no recovery (value ends only at its own close)': (
        "self.VTERMS = [self.VAL_CLOSE, self.CALL_CLOSE, self.PARAM_OPEN] if", "self.VTERMS = [self.VAL_CLOSE] if"),
    'recovery marker ends the value at once': (
        "                self.susp = (hit, [])\n",
        "                self.susp = (hit, [])\n                return self._recover()\n"),
    'value whitespace stripped': ("        raw = ''.join(self.raw)\n        if self.vmode == 'json':",
                                  "        raw = ''.join(self.raw).strip()\n        if self.vmode == 'json':"),
    'string|null streamed before null is ruled out': (
        "            if any(n.startswith(self.pend) for n in ('null', 'None')):\n                return", "            if False:\n                return"),
    'DSML string attribute ignored': ("            self.vmode = 'str' if is_string else 'typed'",
                                      "            self.types = {'object', 'array', 'number', 'integer', 'boolean', 'null', 'string'}\n            self.vmode = 'typed'"),
    'no text holdback for markers': ("            if any(m.startswith(self.hold) for m in ms):\n                return\n            c, self.hold",
                                     "            if any(m.startswith(self.hold) for m in ms) and len(self.hold) < 3:\n                return\n            c, self.hold"),
    'strict call released at its last value': (
        "            v = raw\n        self.args[self.key] = v\n",
        "            v = raw\n        self.args[self.key] = v\n        if self.call_idx is None and self.policy == 'strict' and not getattr(self, '_rel', 0):\n            self._rel = 1; self.b.new_call(self.name, json.dumps(self.args, ensure_ascii=False), complete=True)\n"),
    'malformed-call text becomes content': ("        if self.mode == 'after_call':        # the rest of a malformed call is markup, not content\n            return",
                                            "        if self.mode == 'after_call':\n            self.mode = 'content'"),
    'nameless call kept': ("        elif self.name:\n            self.b.new_call", "        else:\n            self.b.new_call"),
}


def conformance_fails(make, parse):
    fx = [json.loads(l) for f in sorted(conformance.FIX.glob('*/*.jsonl')) for l in open(f) if l.strip()]
    bad = 0
    for policy in ('strict', 'eager'):
        for f in fx:
            spec = F.spec_for(f)
            if not isinstance(spec, T.TagSpec):
                continue
            try:
                ref = parse(spec, f['raw_output'], conformance.gen_prompt(f), policy, f.get('tools'))
                kept = ref.copy(); kept.calls = [c for c in kept.calls if c.complete]
                bad += conformance.verdict(f, kept) != 'pass'
                s = make(spec, conformance.gen_prompt(f), policy, f.get('tools'))
                for ch in f['raw_output']:
                    s.feed(ch)
                s.finish()
                bad += conformance.canon(s.msg, False) != conformance.canon(ref, False)
            except Exception:
                bad += 1
    return bad


missed = 0
for name, (a, b) in MUTANTS.items():
    assert src.count(a) == 1, name
    mod = types.ModuleType('earlystream.tags_mut'); mod.__package__ = 'earlystream'
    exec(compile(src.replace(a, b), 'mut', 'exec'), mod.__dict__)
    def make(spec, gp=None, policy='strict', tools=None, _m=mod): return _m.TagStream(spec, gp, policy, tools)
    def parse(spec, text, gp=None, policy='strict', tools=None):
        s = make(spec, gp, policy, tools); s.feed(text); s.finish(); return s.msg
    fuzz_tags.make_stream, fuzz_tags.parse_any = make, parse
    r, caught = random.Random(7), {}
    for policy in ('strict', 'eager'):
        for _ in range(300):
            try: res = fuzz_tags.check(r, policy)
            except Exception: res = ('crash',)
            if res: caught[res[0]] = caught.get(res[0], 0) + 1
    cf = conformance_fails(make, parse)
    missed += not caught and not cf
    print(f'{name:48} fuzz: {caught or "NOTHING"}  fixtures failing: {cf}')
print('mutants missed by both:', missed)
