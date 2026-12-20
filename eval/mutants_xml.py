"""Mutation check for the Qwen3 XML parser: each broken variant must be caught by fuzz_xml.py's properties."""
import random, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import earlystream.xml as X
import earlystream.formats as F
import fuzz_xml

src = Path(X.__file__).read_text()
MUTANTS = {
    'no lookahead after </parameter>': ("TERMINATORS = [a + PARAM_CLOSE + b + c for a in ('', '\\n') for b in ('', '\\n') for c in (PARAM_OPEN, FUNC_CLOSE)] \\\n    + ['\\n' + PARAM_OPEN, '\\n' + FUNC_CLOSE]",
                                        "TERMINATORS = ['\\n' + PARAM_CLOSE, PARAM_CLOSE, '\\n' + PARAM_OPEN, '\\n' + FUNC_CLOSE]"),
    'string|null streamed before null is ruled out': ("            if any(n.startswith(self.pend) for n in NULLS):\n                return", "            if False:\n                return"),
    'value whitespace stripped': ("        raw = ''.join(self.raw)\n", "        raw = ''.join(self.raw).strip()\n"),
    'no leading-newline strip': ("            if ch == '\\n':\n                return\n", ""),
    'call complete at </function> (no </tool_call>)': ("        elif self.call_idx is not None:          # eager: committed call never reached </tool_call>\n            self.b.set_complete(self.call_idx, False)",
                                        "        elif self.mode == 'post_func' and self.func_closed and self.ok:\n            self._release_call()\n        elif self.call_idx is not None:\n            self.b.set_complete(self.call_idx, False)"),
}
for name, (a, b) in MUTANTS.items():
    assert src.count(a) == 1, name
    mod = types.ModuleType('earlystream.xml_mut'); mod.__package__ = 'earlystream'
    exec(compile(src.replace(a, b), 'mut', 'exec'), mod.__dict__)
    mod.json = __import__('json'); X.json = mod.json
    def make(spec, gp=None, policy='strict', tools=None, _m=mod): return _m.XmlStream(spec, gp, policy, tools)
    def parse(spec, text, gp=None, policy='strict', tools=None):
        s = make(spec, gp, policy, tools); s.feed(text); s.finish(); return s.msg
    fuzz_xml.make_stream, fuzz_xml.parse_any = make, parse
    r, caught = random.Random(7), {}
    for policy in ('strict', 'eager'):
        for _ in range(300):
            try: res = fuzz_xml.check(r, policy)
            except Exception: res = ('crash',)
            if res: caught[res[0]] = caught.get(res[0], 0) + 1
    print(f'{name:48} caught: {caught or "NOTHING"}')
