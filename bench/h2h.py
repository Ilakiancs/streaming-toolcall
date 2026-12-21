"""Head-to-head: earlystream vs vLLM 0.34.0 and SGLang 1.0.0 streaming tool parsers, same machine and inputs.

Usage (each engine in its own venv; earlystream runs under the vLLM venv's Python 3.12):
    .engines/venv-vllm/bin/python bench/h2h.py earlystream
    .engines/venv-vllm/bin/python bench/h2h.py vllm
    .engines/venv-sglang/bin/python bench/h2h.py sglang

Input: content text, then one write_file call whose `content` argument is N KB of text with quotes, backslashes
and non-ASCII. It is tokenized with the fixture-pinned tokenizer and streamed one token per delta, as a server
does. Only the parser call is timed (not detokenization or list upkeep). Each engine's reassembled call is
checked against the ground truth. A run stops after BUDGET seconds of parser time and reports how far it got.
"""
import json, os, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUDGET = float(os.environ.get('H2H_BUDGET', 300))
SIZES = [int(x) for x in os.environ.get('H2H_KB', '1,4,16,64').split(',')]

DS = dict(cb='<｜tool▁calls▁begin｜>', ce='<｜tool▁calls▁end｜>', b='<｜tool▁call▁begin｜>', e='<｜tool▁call▁end｜>', s='<｜tool▁sep｜>')
FORMATS = {
    # name: (tokenizer repo, revision, vllm parser, sglang parser, earlystream spec, generation prompt)
    'qwen3-hermes': ('Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca', 'hermes', 'qwen', 'HERMES', ''),
    'deepseek-v31': ('deepseek-ai/DeepSeek-V3.1', 'c0781d039fb7a1ba2abc4add0bdc293e92d2b8db', 'deepseek_v31', 'deepseekv31', 'DEEPSEEK_V31', '<｜Assistant｜></think>'),
    'qwen3-xml': ('Qwen/Qwen3-Coder-30B-A3B-Instruct', 'b2cff646eb4bb1d68355c01b18ae02e7cf42d120', 'qwen3_coder', 'qwen3_coder', 'QWEN3_XML', '<|im_start|>assistant\n'),
    'deepseek-v3': ('deepseek-ai/DeepSeek-V3-0324', 'e9b33add76883f293d6bf61f6bd89b497e80e335', 'deepseek_v3', 'deepseekv3', 'DEEPSEEK_V3', '<｜Assistant｜>'),
    'glm47': ('zai-org/GLM-4.7', '602d01efcdd332c5238ca4bcede555defbe83eb7', 'glm47', 'glm47', 'GLM', '<|assistant|></think>'),
    'dsml-v41': ('deepseek-ai/DeepSeek-V4.1-Flash', 'dba1be0a40aa45a94ad051997016db3960a90277', 'deepseek_v41', 'deepseekv41', 'DSML_SPEC', '<｜Assistant｜></think>'),
}
DSML_P = '<｜DSML｜ '
TOOL = {'type': 'function', 'function': {'name': 'write_file', 'description': 'Write a file',
        'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}},
                       'required': ['path', 'content']}}}


def make_input(fmt, kb):
    line = 'def f(x): return "größe \\"q\\"" + x  # line\n'
    body = (line * (kb * 1024 // len(line) + 1))[:kb * 1024]
    args = {'path': 'src/out.py', 'content': body}
    aj = json.dumps(args, ensure_ascii=False)
    pre = 'I will write the file now.'
    if fmt == 'qwen3-hermes':
        text = pre + '\n<tool_call>\n{"name": "write_file", "arguments": ' + aj + '}\n</tool_call>'
    elif fmt == 'qwen3-xml':
        text = pre + '\n<tool_call>\n<function=write_file>\n<parameter=path>\nsrc/out.py\n</parameter>\n<parameter=content>\n' \
            + body + '\n</parameter>\n</function>\n</tool_call>'
    elif fmt == 'glm47':
        text = pre + '<tool_call>write_file<arg_key>path</arg_key><arg_value>src/out.py</arg_value>' \
            '<arg_key>content</arg_key><arg_value>' + body + '</arg_value></tool_call>'
    elif fmt == 'dsml-v41':
        C = '</' + DSML_P[1:]
        text = pre + '\n\n' + DSML_P + 'calls>\n' + DSML_P + 'invoke name="write_file">\n' \
            + DSML_P + 'parameter name="path" string="true">src/out.py' + C + 'parameter>\n' \
            + DSML_P + 'parameter name="content" string="true">' + body + C + 'parameter>\n' + C + 'invoke>\n' + C + 'calls>'
    elif fmt == 'deepseek-v31':
        text = pre + DS['cb'] + DS['b'] + 'write_file' + DS['s'] + aj + DS['e'] + DS['ce']
    else:
        text = pre + DS['cb'] + DS['b'] + 'function' + DS['s'] + 'write_file\n```json\n' + aj + '\n```' + DS['e'] + DS['ce']
    return text, args


def token_deltas(tok, text):
    """Token ids and per-token text deltas that join back to text exactly (incremental decode)."""
    ids = tok.encode(text, add_special_tokens=False)
    deltas, prev = [], ''
    # decode in windows: text of ids[:k] grows monotonically except mid-UTF-8, where we wait
    k, start, acc = 0, 0, ''
    out_ids = []
    for k in range(len(ids)):
        piece = tok.decode(ids[start:k + 1], skip_special_tokens=False)
        if piece.endswith('\ufffd'):
            deltas.append(''); out_ids.append(ids[k]); continue
        deltas.append(piece); out_ids.append(ids[k]); start = k + 1
    assert ''.join(deltas) == text, 'detokenization does not round-trip'
    return out_ids, deltas


def summarize(name, fmt, kb, times, sent_half, final, truth, n_tokens, done):
    try:
        got = [(c['name'], json.loads(c['arguments'])) for c in final]
        correct = got == [('write_file', truth)]
    except Exception:
        correct = False
    st = sorted(times)
    tail = times[int(len(times) * .9):] or times
    return dict(engine=name, format=fmt, kb=kb, tokens=n_tokens, deltas_done=len(times), finished=done,
                total_s=sum(times), p50_us=st[len(st) // 2] * 1e6, tail_mean_us=statistics.mean(tail) * 1e6,
                max_us=st[-1] * 1e6, args_chars_at_half=sent_half, correct=correct,
                calls=[(c['name'], len(c['arguments'])) for c in final])


def run_earlystream(fmt, tok_ids, deltas, gp):
    sys.path.insert(0, str(ROOT))
    from earlystream import formats
    s = formats.make_stream(getattr(formats, FORMATS[fmt][4]), gp, 'eager', [TOOL])
    times, sent, half = [], 0, None
    for i, d in enumerate(deltas):
        t = time.perf_counter(); r = s.feed(d); times.append(time.perf_counter() - t)
        sent += sum(len(a) for _, _, a in r.calls)
        if i == len(deltas) // 2: half = sent
    t = time.perf_counter(); s.finish(); times.append(time.perf_counter() - t)
    final = [{'name': c.name, 'arguments': c.arguments} for c in s.msg.calls if c.complete]
    return times, half, final, True


def run_vllm(fmt, tok_ids, deltas, gp, tok):
    from vllm.tool_parsers import ToolParserManager
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    cls = ToolParserManager.get_tool_parser(FORMATS[fmt][2])
    req = ChatCompletionRequest(model='m', messages=[{'role': 'user', 'content': 'write it'}], tools=[TOOL])
    p = cls(tok, req.tools) if 'tools' in cls.__init__.__code__.co_varnames else cls(tok)
    req = p.adjust_request(req)
    prev_text, cur_text, prev_ids, cur_ids = '', '', [], []
    calls, times, sent, half, done = {}, [], 0, None, True
    for i, (tid, d) in enumerate(zip(tok_ids, deltas)):
        cur_text = prev_text + d; cur_ids.append(tid)
        t = time.perf_counter()
        m = p.extract_tool_calls_streaming(prev_text, cur_text, d, prev_ids, cur_ids, [tid], req)
        times.append(time.perf_counter() - t)
        prev_text = cur_text; prev_ids.append(tid)
        for tc in (m.tool_calls if m and m.tool_calls else []):
            c = calls.setdefault(tc.index, {'name': '', 'arguments': ''})
            f = tc.function
            if f is not None:
                if getattr(f, 'name', None): c['name'] += f.name
                if getattr(f, 'arguments', None): c['arguments'] += f.arguments; sent += len(f.arguments)
        if i == len(deltas) // 2: half = sent
        if sum(times) > BUDGET: done = False; break
    return times, half, [calls[k] for k in sorted(calls)], done


ES_FORMAT = {'qwen3-hermes': 'hermes', 'qwen3-xml': 'qwen3_xml', 'deepseek-v31': 'deepseek_v31', 'deepseek-v3': 'deepseek_v3',
             'glm47': 'glm', 'dsml-v41': 'dsml'}


def run_vllm_serving(fmt, tok_ids, deltas, gp, tok, parser_name=None):
    """The path OpenAIServingChat takes: ParserManager parser class, ChatStreamProcessor -> Parser.parse_delta
    (StreamState.advance builds previous_text + delta and previous_ids + delta_ids on every call). Built as
    CanIToolCall's adapter does (_setup/_request_and_parser), with no reasoning parser."""
    from vllm.parser.parser_manager import ParserManager
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    if parser_name == 'earlystream':
        from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
        os.environ['EARLYSTREAM_FORMAT'] = ES_FORMAT[fmt]
        ToolParserManager.import_tool_parser(str(ROOT / 'earlystream' / 'vllm_plugin.py'))
    cls = ParserManager.get_parser(tool_parser_name=parser_name or FORMATS[fmt][2], reasoning_parser_name=None,
                                   enable_auto_tools=True, model_name=FORMATS[fmt][0], is_harmony=False, tokenizer=tok)
    req = ChatCompletionRequest(model=FORMATS[fmt][0], messages=[{'role': 'user', 'content': 'write it'}],
                                stream=True, tools=[TOOL], tool_choice='auto')
    ctk = dict(req.build_chat_params(None, 'auto').chat_template_kwargs)
    req = cls(tok, req.tools, model_config=None, chat_template_kwargs=ctk).adjust_request(request=req)
    p = cls(tok, req.tools, chat_template_kwargs=ctk, model_config=None)
    calls, times, sent, half, done = {}, [], 0, None, True
    for i, (tid, d) in enumerate(zip(tok_ids, deltas)):
        t = time.perf_counter()
        m = p.parse_delta(d, [tid], req, prompt_token_ids=[], finished=i == len(deltas) - 1)
        times.append(time.perf_counter() - t)
        for tc in (m.tool_calls if m and m.tool_calls else []):
            c = calls.setdefault(tc.index, {'name': '', 'arguments': ''})
            f = tc.function
            if f is not None:
                if getattr(f, 'name', None): c['name'] += f.name
                if getattr(f, 'arguments', None): c['arguments'] += f.arguments; sent += len(f.arguments)
        if i == len(deltas) // 2: half = sent
        if sum(times) > BUDGET: done = False; break
    return times, half, [calls[k] for k in sorted(calls)], done


def run_sglang(fmt, tok_ids, deltas, gp):
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    p = FunctionCallParser([Tool(**TOOL)], FORMATS[fmt][3])
    calls, times, sent, half, done = {}, [], 0, None, True

    def take(items):
        nonlocal sent
        for it in items:
            c = calls.setdefault(it.tool_index, {'name': '', 'arguments': ''})
            if it.name: c['name'] += it.name
            if it.parameters: c['arguments'] += it.parameters; sent += len(it.parameters)
    for i, d in enumerate(deltas):
        t = time.perf_counter(); _, items = p.parse_stream_chunk(d); times.append(time.perf_counter() - t)
        take(items)
        if i == len(deltas) // 2: half = sent
        if sum(times) > BUDGET: done = False; break
    if done:
        t = time.perf_counter(); _, items = p.parse_stream_end(); times.append(time.perf_counter() - t); take(items)
    return times, half, [calls[k] for k in sorted(calls)], done


INPUTS = ROOT / '.engines' / 'h2h-inputs'


def load_tok(repo, rev):
    from transformers import AutoTokenizer
    snap = Path.home() / '.cache/huggingface/hub' / ('models--' + repo.replace('/', '--')) / 'snapshots' / rev
    return AutoTokenizer.from_pretrained(str(snap))


def prepare():
    """Tokenize once (vLLM venv) so every engine replays identical ids and deltas."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    for fmt, (repo, rev, *_r) in FORMATS.items():
        if os.environ.get('H2H_FORMATS') and fmt not in os.environ['H2H_FORMATS'].split(','): continue
        tok = load_tok(repo, rev)
        for kb in SIZES:
            text, truth = make_input(fmt, kb)
            ids, deltas = token_deltas(tok, text)
            (INPUTS / f'{fmt}-{kb}.json').write_text(json.dumps({'ids': ids, 'deltas': deltas, 'truth': truth}, ensure_ascii=False))
            print('prepared', fmt, kb, len(ids))


def main():
    engine = sys.argv[1]
    if engine == 'prepare':
        return prepare()
    out = ROOT / 'results' / f'h2h-{engine}{os.environ.get("H2H_SUFFIX", "")}.jsonl'
    rows = []
    only = os.environ.get('H2H_FORMATS')
    for fmt, (repo, rev, *_rest, gp) in FORMATS.items():
        if only and fmt not in only.split(','): continue
        tok = load_tok(repo, rev) if engine.startswith('vllm') else None
        for kb in SIZES:
            d = json.loads((INPUTS / f'{fmt}-{kb}.json').read_text())
            ids, deltas, truth = d['ids'], d['deltas'], d['truth']
            assert ''.join(deltas) == make_input(fmt, kb)[0]
            if engine == 'earlystream': r = run_earlystream(fmt, ids, deltas, gp)
            elif engine == 'vllm' and fmt in ('qwen3-xml', 'glm47', 'dsml-v41'): continue   # engine-based parsers: serving path only
            elif engine == 'vllm': r = run_vllm(fmt, ids, deltas, gp, tok)
            elif engine == 'vllm-serving': r = run_vllm_serving(fmt, ids, deltas, gp, tok)
            elif engine == 'vllm-earlystream': r = run_vllm_serving(fmt, ids, deltas, gp, tok, 'earlystream')
            else: r = run_sglang(fmt, ids, deltas, gp)
            row = summarize(engine, fmt, kb, r[0], r[1], r[2], truth, len(ids), r[3])
            rows.append(row)
            print(json.dumps(row), flush=True)
    out.write_text(''.join(json.dumps(r) + '\n' for r in rows))


if __name__ == '__main__':
    main()
