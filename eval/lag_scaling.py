"""Lag scaling: synthetic inputs of growing size n per format. Bounded lag stays constant in n; unbounded lag grows
with n. Each growing row is an inherent delay of the format and policy (the parser is certified earliest on the
fixtures by eval/earliest.py; a witness pair for every held character is given in notes/prototype.md).

    python3 -I eval/lag_scaling.py"""
import sys; sys.path.insert(0,'.')
from eval.lag import lags
tools=[{'type':'function','function':{'name':'f','parameters':{'type':'object','properties':{'a':{'type':'string'}}}}}]
fams = {
 'hermes': ('qwen3-hermes', [], '', lambda n: '<tool_call>\n{"name": "f", "arguments": {"a": "' + 'x'*n + '"}}\n</tool_call>'),
 'qwen3-xml': ('qwen3-xml', [], '', lambda n: '<tool_call>\n<function=f>\n<parameter=a>\n' + 'x'*n + '\n</parameter>\n</function>\n</tool_call>'),
 'glm, recovery in value': ('glm', [], '<|assistant|></think>', lambda n: '<tool_call>f<arg_key>a</arg_key><arg_value>v</tool_call>' + 'x'*n + '</arg_value></tool_call>'),
 'llama whole-JSON call': ('llama', ['x-llama-json'], '', lambda n: '{"name": "f", "parameters": {"a": "' + 'x'*n + '"}}'),
 'llama non-call JSON': ('llama', ['x-llama-json'], '', lambda n: '{"answer": 1} ' + 'x'*n),
}
for label,(fam,tags,gp,mk) in fams.items():
    for pol in ('strict','eager'):
        row=[]
        for n in (10,100,1000):
            fx={'family':fam,'tags':tags,'raw_output':mk(n),'tools':tools,'id':'synthetic','generation_prompt':gp,'models':['-']}
            _, ls = lags(fx,pol); row.append(max(ls))
        print(f'{label:24} {pol:6} max lag at n=10,100,1000: {row}')
