"""The vLLM plugin's streamed chunks are byte-identical before and after a change to how it builds them.
Runs both plugin versions through vLLM's serving path (ParserManager -> parse_delta) on the head-to-head inputs and
on every CanIToolCall fixture of the plugin's formats, replayed per character and per 7 characters, and compares
DeltaMessage.model_dump_json(exclude_unset=True), which is what OpenAIServingChat sends.

    .engines/venv-vllm/bin/python bench/plugin_chunks_check.py OLD_PLUGIN.py
"""
import glob, importlib.util, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from earlystream.formats import spec_for

FMT = {'qwen3-hermes': 'hermes', 'qwen3-xml': 'qwen3_xml', 'deepseek-v31': 'deepseek_v31', 'deepseek-v3': 'deepseek_v3',
       'glm': 'glm', 'dsml': 'dsml'}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def chunks(mod, fmt, text, tools, step):
    os.environ['EARLYSTREAM_FORMAT'] = fmt
    p = mod.EarlystreamToolParser(None, tools)
    out = []
    for i in range(0, len(text), step):
        m = p.extract_tool_calls_streaming('', '', text[i:i + step], [], [], [], None)
        out.append(None if m is None else m.model_dump_json(exclude_unset=True))
    m = p.finish_streaming()
    out.append(None if m is None else m.model_dump_json(exclude_unset=True))
    return [c for c in out if c is not None]


if __name__ == '__main__':
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    old = load(sys.argv[1], 'plugin_old')
    new = load(str(ROOT / 'earlystream' / 'vllm_plugin.py'), 'plugin_new')
    # ids are random per call: normalise them
    import re
    norm = lambda cs: [re.sub(r'"id":"[^"]*"', '"id":"X"', c) for c in cs]
    cases = []
    for f in sorted(glob.glob(str(ROOT / 'vendor/canitoolcall/fixtures/*/*.jsonl'))):
        for l in open(f):
            if not l.strip(): continue
            fx = json.loads(l); sp = spec_for(fx)
            if sp is None or fx.get('assumes') or sp.name not in FMT: continue
            tools = ChatCompletionRequest(model='m', messages=[{'role': 'user', 'content': 'x'}], tools=fx['tools']).tools if fx.get('tools') else None
            cases.append((FMT[sp.name], fx['raw_output'], tools, fx['id']))
    for f in sorted(glob.glob(str(ROOT / '.engines/h2h-inputs/*.json'))):
        name = Path(f).stem.rsplit('-', 1)[0]
        fmt = {'glm47': 'glm', 'dsml-v41': 'dsml'}.get(name, FMT.get(name))
        if fmt: cases.append((fmt, ''.join(json.loads(open(f).read())['deltas']), None, Path(f).stem))
    bad = n = 0
    for fmt, text, tools, cid in cases:
        for step in (1, 7):
            a, b = norm(chunks(old, fmt, text, tools, step)), norm(chunks(new, fmt, text, tools, step))
            n += len(a)
            if a != b:
                bad += 1
                k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                print('DIFF', cid, step, k, (a + [None])[k][:150] if k < len(a) else None, (b + [None])[k][:150] if k < len(b) else None)
    print(f'{len(cases)} inputs x 2 chunkings, {n} chunks compared, {bad} differing runs')
