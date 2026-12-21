"""Stream every CanIToolCall fixture token by token through an engine's streaming tool parser, and record the
accumulated tool-call state (name and argument text per call) after every token. analysis/engines_earliest.py
compares it with the certified-earliest reference stream on the same token boundaries.

    .engines/venv-vllm/bin/python bench/engines_earliest.py reference     # earlystream eager (certified earliest)
    .engines/venv-vllm/bin/python bench/engines_earliest.py vllm          # vLLM 0.34.0, serving path (parse_delta)
    .engines/venv-sglang/bin/python bench/engines_earliest.py sglang      # SGLang 1.0.0 FunctionCallParser

    ... --heldout   the 704 held-out model outputs (heldout/*.jsonl) instead of the fixtures, replayed on the model's
                    own tokens after </think>; expected calls = the reference's strict batch result

Tokenization (reference run, vLLM venv; the engines replay the same ids and deltas): the output text is tokenized with one pinned tokenizer per format and decoded incrementally, so the
deltas join back to the text exactly (bench/h2h.py token_deltas). Llama fixtures are skipped (no tokenizer pinned).
"""
import glob, json, os, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'bench'))
from earlystream.formats import spec_for, make_stream
from eval.conformance import gen_prompt

TOK = {   # format -> (tokenizer repo, revision); the same pins as bench/h2h.py
    'qwen3-hermes': ('Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca'),
    'qwen3-xml': ('Qwen/Qwen3-Coder-30B-A3B-Instruct', 'b2cff646eb4bb1d68355c01b18ae02e7cf42d120'),
    'deepseek-v31': ('deepseek-ai/DeepSeek-V3.1', 'c0781d039fb7a1ba2abc4add0bdc293e92d2b8db'),
    'deepseek-v3': ('deepseek-ai/DeepSeek-V3-0324', 'e9b33add76883f293d6bf61f6bd89b497e80e335'),
    'glm': ('zai-org/GLM-4.7', '602d01efcdd332c5238ca4bcede555defbe83eb7'),
    'dsml': ('deepseek-ai/DeepSeek-V4.1-Flash', 'dba1be0a40aa45a94ad051997016db3960a90277'),
}


def parser_name(engine, fx):
    name, tags = spec_for(fx).name, set(fx['tags'])
    v = 'v32' if 'x-deepseek-v32' in tags else 'v4' if 'x-deepseek-v4' in tags else 'v41'
    glm45 = 'x-glm45' in tags
    if engine == 'vllm':
        return {'qwen3-hermes': 'hermes', 'qwen3-xml': 'qwen3_coder', 'deepseek-v31': 'deepseek_v31',
                'deepseek-v3': 'deepseek_v3', 'glm': 'glm45' if glm45 else 'glm47', 'dsml': 'deepseek_' + v}[name]
    return {'qwen3-hermes': 'qwen', 'qwen3-xml': 'qwen3_coder', 'deepseek-v31': 'deepseekv31', 'deepseek-v3': 'deepseekv3',
            'glm': 'glm' if glm45 else 'glm47', 'dsml': 'deepseek' + v}[name]


def snap(calls):
    return [[c['name'], c['arguments']] for _, c in sorted(calls.items())]


def run_reference(fx, ids, deltas):
    s = make_stream(spec_for(fx), gen_prompt(fx), 'eager', fx.get('tools'))
    out = []
    for d in deltas:
        s.feed(d)
        out.append([[c.name, c.arguments] for c in s.msg.calls])
    s.finish()
    out.append([[c.name, c.arguments] for c in s.msg.calls])
    return out


def run_vllm(fx, ids, deltas, tok):
    from vllm.parser.parser_manager import ParserManager
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    cls = ParserManager.get_parser(tool_parser_name=parser_name('vllm', fx), reasoning_parser_name=None,
                                   enable_auto_tools=True, model_name='m', is_harmony=False, tokenizer=tok)
    req = ChatCompletionRequest(model='m', messages=[{'role': 'user', 'content': 'go'}], stream=True,
                                tools=fx.get('tools') or None, tool_choice='auto')
    ctk = dict(req.build_chat_params(None, 'auto').chat_template_kwargs)
    req = cls(tok, req.tools, model_config=None, chat_template_kwargs=ctk).adjust_request(request=req)
    p = cls(tok, req.tools, chat_template_kwargs=ctk, model_config=None)
    calls, out = {}, []
    for i, (tid, d) in enumerate(zip(ids, deltas)):
        m = p.parse_delta(d, [tid], req, prompt_token_ids=[], finished=i == len(deltas) - 1)
        for tc in (m.tool_calls if m and m.tool_calls else []):
            c = calls.setdefault(tc.index, {'name': '', 'arguments': ''})
            f = tc.function
            if f is not None:
                if getattr(f, 'name', None): c['name'] += f.name
                if getattr(f, 'arguments', None): c['arguments'] += f.arguments
        out.append(snap(calls))
    out.append(snap(calls))
    return out


def run_sglang(fx, ids, deltas):
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    p = FunctionCallParser([Tool(**t) for t in (fx.get('tools') or [])], parser_name('sglang', fx))
    calls, out = {}, []

    def take(items):
        for it in items:
            c = calls.setdefault(it.tool_index, {'name': '', 'arguments': ''})
            if it.name: c['name'] += it.name
            if it.parameters: c['arguments'] += it.parameters
    for d in deltas:
        _, items = p.parse_stream_chunk(d); take(items); out.append(snap(calls))
    _, items = p.parse_stream_end(); take(items); out.append(snap(calls))
    return out


def heldout_inputs():
    """Held-out records as fixtures: the text after </think>, the model's own token ids and deltas, and the expected
    calls (reference strict batch result on that text)."""
    sys.path.insert(0, str(ROOT / 'heldout'))
    import evaluate as H
    from earlystream.formats import parse_any
    out = []
    for rec in H.records():
        tok = H.load_tok(rec['model'], rec['revision'])
        deltas = H.token_deltas(tok, rec['output_token_ids'], rec['raw_output'])
        # reasoning is stripped below, so each format's prompt says reasoning is closed
        tags = H.rec_tags(rec)
        gp = {'glm': '<|assistant|><think></think>' if 'x-glm47' in tags else '<|assistant|>\n<think></think>',
              'deepseek': '<｜Assistant｜></think>'}.get(rec['family'], '<|im_start|>assistant\n')
        fx = dict(rec, tags=tags, generation_prompt=gp)
        if deltas is None:
            out.append((fx, None, None, tok)); continue
        ids, ds = H.after_think(rec, rec['output_token_ids'], deltas)
        fx['raw_output'] = ''.join(ds)
        m = parse_any(spec_for(fx), fx['raw_output'], gen_prompt(fx), 'strict', fx.get('tools'))
        fx['expected'] = {'tool_calls': [{'name': c.name, 'arguments': json.loads(c.arguments)} for c in m.calls]}
        out.append((fx, ids, ds, tok))
    return out


def main():
    engine = sys.argv[1]
    if '--heldout' in sys.argv:
        return main_heldout(engine)
    from h2h import token_deltas, load_tok
    fxs = [json.loads(l) for f in sorted(glob.glob(str(ROOT / 'vendor/canitoolcall/fixtures/*/*.jsonl'))) for l in open(f) if l.strip()]
    fxs = [f for f in fxs if spec_for(f) and not f.get('assumes') and spec_for(f).name in TOK]
    toks = {}
    ref = {} if engine == 'reference' else {r['id']: r for r in map(json.loads, open(ROOT / 'results/engines-earliest-reference.jsonl'))}
    out = open(ROOT / f'results/engines-earliest-{engine}.jsonl', 'w')
    t0 = time.time()
    for fx in fxs:
        name = spec_for(fx).name
        if name not in toks and (engine in ('reference', 'vllm')): toks[name] = load_tok(*TOK[name])
        rec = {'id': fx['id'], 'format': name, 'parser': None if engine == 'reference' else parser_name(engine, fx)}
        if ref:                                    # replay the reference run's tokens: identical input for every engine
            if 'ids' not in ref[fx['id']]:
                rec['error'] = 'no reference tokens'; out.write(json.dumps(rec) + '\n'); continue
            ids, deltas = ref[fx['id']]['ids'], ref[fx['id']]['deltas']
        else:
            try:
                ids, deltas = token_deltas(toks[name], fx['raw_output'])
            except AssertionError:
                rec['error'] = 'tokenization does not round-trip'; out.write(json.dumps(rec) + '\n'); continue
            rec['ids'], rec['deltas'] = ids, deltas
        rec['ends'] = [len(''.join(deltas[:i + 1])) for i in range(len(deltas))]
        try:
            rec['states'] = (run_reference(fx, ids, deltas) if engine == 'reference' else
                             run_vllm(fx, ids, deltas, toks[name]) if engine == 'vllm' else run_sglang(fx, ids, deltas))
        except Exception as e:
            rec['error'] = repr(e)[:300]; rec['trace'] = traceback.format_exc()[-800:]
        out.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(f'{engine}: {len(fxs)} fixtures in {time.time() - t0:.0f}s -> results/engines-earliest-{engine}.jsonl')


def main_heldout(engine):
    sys.path.insert(0, str(ROOT / 'heldout'))
    import evaluate as H
    name = f'results/engines-earliest-heldout{H.SUF}-{engine}.jsonl'
    out = open(ROOT / name, 'w')
    t0, n = time.time(), 0
    for fx, ids, deltas, tok in heldout_inputs():
        rec = {'id': fx['id'], 'format': spec_for(fx).name, 'parser': None if engine == 'reference' else parser_name(engine, fx),
               'expected': fx.get('expected')}
        if deltas is None:
            rec['error'] = 'detokenization does not round-trip'; out.write(json.dumps(rec) + '\n'); continue
        rec['n_tokens'] = len(deltas)
        if not deltas:
            rec['states'] = [[]]; out.write(json.dumps(rec) + '\n'); continue
        try:
            rec['states'] = (run_reference(fx, ids, deltas) if engine == 'reference' else
                             run_vllm(fx, ids, deltas, tok) if engine == 'vllm' else run_sglang(fx, ids, deltas))
        except Exception as e:
            rec['error'] = repr(e)[:300]; rec['trace'] = traceback.format_exc()[-800:]
        out.write(json.dumps(rec, ensure_ascii=False) + '\n'); n += 1
    print(f'{engine}: {n} held-out outputs in {time.time() - t0:.0f}s -> {name}')


if __name__ == '__main__':
    main()
