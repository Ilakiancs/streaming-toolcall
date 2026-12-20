"""Mutation check: each deliberately broken parser must be caught by fuzz.py's properties."""
import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import earlystream.core as core
sys.path.insert(0, str(Path(__file__).resolve().parent)); import fuzz
from earlystream.formats import HERMES, DEEPSEEK_V31, DEEPSEEK_V3

orig_src = Path(core.__file__).read_text()
MUTANTS = {
    'close marker ignores JSON strings': ("if not (self.j and self.j.in_str) and s.call_close", "if s.call_close"),
    'no marker holdback': ("            if any(m.startswith(self.hold) for m in ms):\n                return",
                           "            if False:\n                return"),
    'trailing whitespace emitted early': ("                self.pending_ws += ch          # bounded by the whitespace run\n            return ''",
                                          "                return ch\n            return ''"),
    'held marker flushed into arguments': ("            self.args_hold = ''                        # held text was the close marker itself",
                                           "            self._args_flush()"),
    'eager sends close-marker prefix': ("        if close and close.startswith(self.args_hold):\n            return",
                                        "        if False:\n            return"),
}
for name, (a, b) in MUTANTS.items():
    assert orig_src.count(a) == 1, name
    ns = {'__name__': 'earlystream.core_mut'}
    exec(compile(orig_src.replace(a, b), 'mut', 'exec'), ns)
    fuzz.Stream, fuzz.parse = ns['Stream'], ns['parse']
    r, caught = random.Random(1), {}
    for spec in (HERMES, DEEPSEEK_V31, DEEPSEEK_V3):
        for policy in ('strict', 'eager'):
            for _ in range(150):
                try: res = fuzz.check(r, spec, policy, {}) or fuzz.check_malformed(r, spec, policy)
                except Exception as e: res = ('crash',)
                if res: caught[res[0]] = caught.get(res[0], 0) + 1
    print(f'{name:38} caught: {caught or "NOTHING"}')
