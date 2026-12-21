"""Inherent character delay on synthetic inputs of growing size n.

Each input has a payload: n copies of one character (x, or 1 for numbers) that appear nowhere else in the output. For
the k-th payload character, read at input position pos_k, release_k is the first prefix length at which the streamed
message contains k payload characters (content, reasoning and argument text together). delay = max_k (release_k -
pos_k). Unlike lag (eval/lag.py), this does not depend on what a cut-off stream means: a value that the truncated
parse drops, and the stream therefore holds, still counts as delayed.

The parser is first certified earliest on every prefix of each input (eval/earliest.py, both policies), so the delay
is that of the format and policy, not of the implementation. A growing row is an unbounded inherent delay; the witness
pairs are in notes/prototype.md.

    python3 -I eval/delay_scaling.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.formats import spec_for, make_stream
from eval import earliest
from eval.conformance import gen_prompt


def T(typ): return [{'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'object', 'properties': {'a': typ}}}}]
S, I, O = T({'type': 'string'}), T({'type': 'integer'}), T({'type': 'object'})

# Each input is (before, payload, after): the payload is n characters, and only payload positions are measured. The
# payload character may occur elsewhere (in markers, in JSON): output occurrences shown before the payload starts are
# subtracted, and the payload's own come next in the output.
H = ('<tool_call>\n{"name": "f", "arguments": {"a": ', '}}\n</tool_call>')
XMLW = ('<tool_call>\n<function=f>\n<parameter=a>\n', '\n</parameter>\n</function>\n</tool_call>')
GLMW = ('<tool_call>f<arg_key>a</arg_key><arg_value>', '</arg_value></tool_call>')
DSMLW = lambda s: ('<｜DSML｜function_calls>\n<｜DSML｜invoke name="f">\n<｜DSML｜parameter name="a" string="' + s + '">',
                   '</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>')
V3W = ('<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>f\n```json\n{"a": ',
       '}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>')
CALL = '<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>'
rep = lambda unit: (lambda n: unit * (n // len(unit) + 1))

FAMILIES = [  # (label, class, family, tags, generation prompt, tools, payload char, before, payload(n), after)
    ('Hermes, string argument', 'marker', 'qwen3-hermes', [], '', S, 'x', H[0] + '"', rep('x'), '"' + H[1]),
    ('Hermes, string argument of marker prefixes', 'marker', 'qwen3-hermes', [], '', S, '<', H[0] + '"', rep('</tool_callx'), '"' + H[1]),
    ('Hermes, integer argument', 'marker', 'qwen3-hermes', [], '', I, '1', H[0], rep('1'), H[1]),
    ('DeepSeek V3, string argument', 'marker', 'deepseek', ['x-deepseek-v3'], '', S, 'x', V3W[0] + '"', rep('x'), '"' + V3W[1]),
    ('Qwen3 XML, string value', 'marker', 'qwen3-xml', [], '', S, 'x', XMLW[0], rep('x'), XMLW[1]),
    ('Qwen3 XML, string value of marker prefixes', 'marker', 'qwen3-xml', [], '', S, '<', XMLW[0], rep('</parameterx'), XMLW[1]),
    ('Qwen3 XML, spaces inside a string value', 'marker', 'qwen3-xml', [], '', S, ' ', XMLW[0] + 'a', rep(' '), 'b' + XMLW[1]),
    ('DSML, string value (string="true")', 'marker', 'deepseek', ['x-deepseek-v41'], '', S, 'x', DSMLW('true')[0], rep('x'), DSMLW('true')[1]),
    ('Hermes, content', 'marker', 'qwen3-hermes', [], '', S, 'x', '', rep('x'), ''),
    ('Hermes, content of marker prefixes', 'marker', 'qwen3-hermes', [], '', S, '<', '', rep('<tool_calx'), ''),
    ('Llama, content after a non-call object', 'marker', 'llama', ['x-llama-json'], '', S, 'x', '{"answer": 1} ', rep('x'), ''),
    ('Hermes, spaces inside content', 'whitespace', 'qwen3-hermes', [], '', S, ' ', 'hi', rep(' '), 'there'),
    ('Hermes, spaces inside content, then a call', 'whitespace', 'qwen3-hermes', [], '', S, ' ', 'hi', rep(' '), 'there' + CALL),
    ('Qwen3 XML, integer value', 'typed', 'qwen3-xml', [], '', I, '1', XMLW[0], rep('1'), XMLW[1]),
    ('Qwen3 XML, object value', 'typed', 'qwen3-xml', [], '', O, 'x', XMLW[0] + '{"k": "', rep('x'), '"}' + XMLW[1]),
    ('GLM, integer value', 'typed', 'glm', [], '<|assistant|></think>', I, '1', GLMW[0], rep('1'), GLMW[1]),
    ('DSML, typed value (string="false")', 'typed', 'deepseek', ['x-deepseek-v41'], '', I, '1', DSMLW('false')[0], rep('1'), DSMLW('false')[1]),
    ('GLM, call-close marker inside a value', 'recovery', 'glm', [], '<|assistant|></think>', S, 'x',
     GLMW[0] + 'v</tool_call>', rep('x'), GLMW[1]),
    ('Llama, whole-JSON call', 'end of stream', 'llama', ['x-llama-json'], '', S, 'x', '{"name": "f", "parameters": {"a": "', rep('x'), '"}}'),
]


def visible(m, ch):
    return (m.content + m.reasoning + ''.join(c.arguments for c in m.calls)).count(ch)


def delay(fx, policy, ch, lo, hi):
    """Max over payload chars (input positions lo..hi-1) of release - read, and how many the final output drops."""
    spec = spec_for(fx)
    x = fx['raw_output']
    s = make_stream(spec, gen_prompt(fx), policy, fx.get('tools'), fx.get('contract', 'fallback'))
    s.feed(x[:lo]); base = visible(s.msg, ch)
    pos = [i + 1 for i in range(lo, hi) if x[i] == ch]
    rel = []
    for i in range(lo, len(x)):
        s.feed(x[i])
        while len(rel) < len(pos) and visible(s.msg, ch) - base > len(rel):
            rel.append(i + 1)
    s.finish()
    while len(rel) < len(pos) and visible(s.msg, ch) - base > len(rel):
        rel.append(len(x) + 1)                              # released only at end of stream
    d = max((r - p for r, p in zip(rel, pos)), default=None)
    return d, len(pos) - len(rel)


def fixture(fam, tags, gp, tools, x, contract='fallback'):
    return {'family': fam, 'tags': tags, 'raw_output': x, 'tools': tools, 'id': 'synthetic', 'generation_prompt': gp,
            'models': ['-'], 'contract': contract}


if __name__ == '__main__':
    ns = (10, 100, 1000)
    contracts = sys.argv[1:] or ['fallback']
    print(f'{"input family":46} {"class":14} {"contract":9} {"policy":6} {"certified":>9}  delay at n = 10 / 100 / 1000')
    for contract in contracts:
        for label, cls, fam, tags, gp, tools, ch, pre, pay, post in FAMILIES:
            if contract != 'fallback' and fam not in ('qwen3-xml', 'glm', 'deepseek'):
                continue                                     # the contract only changes tag-format values
            if contract != 'fallback' and fam == 'deepseek' and 'x-deepseek-v41' not in tags:
                continue
            for policy in ('strict', 'eager'):
                fx = fixture(fam, tags, gp, tools, pre + pay(30) + post, contract)
                _, _, n, late, uns, cand = earliest.check((fx, policy))
                cert = 'yes' if late == 0 and uns == 0 else f'NO {late}/{uns}'
                row = [delay(fixture(fam, tags, gp, tools, pre + pay(k) + post, contract), policy, ch, len(pre),
                             len(pre) + len(pay(k))) for k in ns]
                txt = ' / '.join(str(d) for d, _ in row)
                if any(l for _, l in row): txt += f'   (payload chars never shown: {[l for _, l in row]})'
                print(f'{label:46} {cls:14} {contract:9} {policy:6} {cert:>9}  {txt}', flush=True)
                for c in cand[:2]: print('     ', str(c)[:200])
