"""Evaluate held-out generations (heldout/generate.py).

earlystream (no oracle needed):
  * stream = non-stream under per-token deltas (the model's own tokens), per-character and 8 random chunkings;
  * deltas append-only; every prefix's emission ⊑ the full parse and ⊑ the parse of that prefix (truncation);
  * every complete call has valid JSON arguments.
Engines (cross-check oracle for tool calls): vLLM 0.34.0 (serving path, `hermes` / `qwen3_coder`) and SGLang 1.0.0
(`qwen` / `qwen3_coder`), non-streamed and streamed per token. They get the text after `</think>` (a single token in
both models) and run with no reasoning parser, so only tool calls are compared.

    .engines/venv-vllm/bin/python heldout/evaluate.py earlystream
    .engines/venv-vllm/bin/python heldout/evaluate.py vllm
    .engines/venv-sglang/bin/python heldout/evaluate.py sglang
    python3 heldout/evaluate.py compare
"""
import json, os, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
# HELDOUT_SET=glm, glm53 or dsml selects the GLM-4.6V-Flash, GLM-5.3 or DeepSeek V4.1 Flash outputs; results files get a
# -glm / -glm53 / -dsml suffix
SET = os.environ.get('HELDOUT_SET', 'qwen')
FILES = {'qwen': ['qwen3-0.6b.jsonl', 'qwen3.5-0.8b.jsonl'], 'glm': ['glm-4.6v-flash.jsonl'],
         'glm53': ['glm-5.3.jsonl'], 'dsml': ['deepseek-v4.1-flash.jsonl']}[SET]
SUF = '' if SET == 'qwen' else '-' + SET
ENGINE_PARSERS = {'qwen3-hermes': ('hermes', 'qwen'), 'qwen3-xml': ('qwen3_coder', 'qwen3_coder'),
                  'glm': ('glm45', 'glm'), 'deepseek': ('deepseek_v41', 'deepseekv41')}
REC_TAGS = {'glm': ['x-glm45'], 'deepseek': ['x-deepseek-v41']}     # defaults for records that carry no tags


def rec_tags(rec):
    return rec.get('tags') or REC_TAGS.get(rec['family'], [])


def engine_parsers(rec):
    """(vLLM parser, SGLang parser) for a record; GLM-4.7-layout outputs (GLM-5.x, tagged x-glm47) use the glm47 parsers."""
    return ('glm47', 'glm47') if 'x-glm47' in rec_tags(rec) else ENGINE_PARSERS[rec['family']]


def rec_spec(rec):
    from earlystream.formats import spec_for
    return spec_for(dict(rec, tags=rec_tags(rec)))


def records():
    for f in FILES:
        p = HERE / f
        if p.exists():
            for l in open(p):
                try: yield json.loads(l)
                except json.JSONDecodeError: pass       # a line still being written


def load_tok(repo, rev, _cache={}):
    if (repo, rev) not in _cache:
        from transformers import AutoTokenizer
        snap = Path.home() / '.cache/huggingface/hub' / ('models--' + repo.replace('/', '--')) / 'snapshots' / rev
        _cache[repo, rev] = AutoTokenizer.from_pretrained(str(snap))
    return _cache[repo, rev]


def token_deltas(tok, ids, text):
    deltas, start = [], 0
    for k in range(len(ids)):
        piece = tok.decode(ids[start:k + 1], skip_special_tokens=False)
        if piece.endswith('\ufffd') and k < len(ids) - 1:
            deltas.append(''); continue
        deltas.append(piece); start = k + 1
    if ''.join(deltas) != text:
        return None
    return deltas


def after_think(rec, ids, deltas):
    """Token ids and deltas after the first </think> (or all of them when the prompt does not open reasoning). The first,
    as vLLM's reasoning parsers split (partition on the end token) and as earlystream leaves reasoning; a model can write
    a second </think> inside a tool-call value (3 GLM-4.6V-Flash outputs; no Qwen output has two)."""
    j = None
    for k, d in enumerate(deltas):
        if '</think>' in d:
            j = k; break
    if j is None:
        return (ids, deltas) if not rec['generation_prompt'].rstrip().endswith('<think>') else ([], [])
    head, _, tail = deltas[j].partition('</think>')
    return ids[j + 1:], ([tail] if tail else []) + deltas[j + 1:]


def norm_calls(calls):
    out = []
    for name, args in calls:
        try:
            out.append([name, json.loads(args) if isinstance(args, str) else args])
        except Exception:
            out.append([name, ['INVALID', args]])
    return out


# ------------------------------------------------------------------ earlystream
def eval_earlystream():
    from earlystream.formats import make_stream, parse_any
    out = open(HERE / f'results-earlystream{SUF}.jsonl', 'w')
    for rec in records():
        spec = rec_spec(rec)
        tok = load_tok(rec['model'], rec['revision'])
        x, gp, tools = rec['raw_output'], rec['generation_prompt'], rec['tools']
        deltas = token_deltas(tok, rec['output_token_ids'], x)
        res = {'id': rec['id'], 'family': rec['family'], 'finish': rec['finish'], 'detok_ok': deltas is not None}
        for pol in ('strict', 'eager'):
            ref = parse_any(spec, x, gp, pol, tools)
            r = random.Random(rec['id'])
            chunkings = {'token': deltas or [x], 'char': list(x)}
            for s in range(8):
                ch, i = [], 0
                while i < len(x):
                    n = r.randint(1, 16); ch.append(x[i:i + n]); i += n
                chunkings[f'rand{s}'] = ch
            diverge, mono = [], 0
            for name, chunks in chunkings.items():
                st, prev = make_stream(spec, gp, pol, tools), None
                for c in chunks:
                    st.feed(c); cur = st.msg
                    if prev is not None and not _below(prev, cur): mono += 1
                    prev = cur
                st.finish()
                if st.msg != ref: diverge.append(name)
            unsound, st = 0, make_stream(spec, gp, pol, tools)
            for k, ch in enumerate(x):
                st.feed(ch)
                if k % 4 == 0 or k == len(x) - 1:
                    cur = st.msg
                    if not (_below(cur, ref) and _below(cur, parse_any(spec, x[:k + 1], gp, pol, tools))): unsound += 1
            invalid = sum(1 for c in ref.calls if c.complete and not _valid(c.arguments))
            res[pol] = {'content': ref.content, 'reasoning': ref.reasoning,
                        'calls': norm_calls([(c.name, c.arguments) for c in ref.calls if c.complete]),
                        'flagged': sum(not c.complete for c in ref.calls),
                        'diverge': diverge, 'non_monotone': mono, 'unsound_prefixes': unsound, 'invalid_args': invalid}
        out.write(json.dumps(res, ensure_ascii=False) + '\n')
    out.close()


def _below(a, b):
    return (b.content.startswith(a.content) and b.reasoning.startswith(a.reasoning) and len(a.calls) <= len(b.calls)
            and all(p.name == q.name and q.arguments.startswith(p.arguments) for p, q in zip(a.calls, b.calls)))


def _valid(s):
    try: return isinstance(json.loads(s), dict)
    except Exception: return False


# ------------------------------------------------------------------ engines
def eval_vllm(parser_override=None, out_name='vllm'):
    from vllm.parser.parser_manager import ParserManager
    if parser_override == 'earlystream':
        from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
        ToolParserManager.import_tool_parser(str(ROOT / 'earlystream' / 'vllm_plugin.py'))
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    out = open(HERE / f'results-{out_name}{SUF}.jsonl', 'w')
    for rec in records():
        if parser_override == 'earlystream':
            os.environ['EARLYSTREAM_FORMAT'] = 'hermes' if rec['family'] == 'qwen3-hermes' else 'qwen3_xml'
        tok = load_tok(rec['model'], rec['revision'])
        deltas = token_deltas(tok, rec['output_token_ids'], rec['raw_output'])
        res = {'id': rec['id']}
        if deltas is None:
            res['error'] = 'detok'; out.write(json.dumps(res) + '\n'); continue
        ids, ds = after_think(rec, rec['output_token_ids'], deltas)
        text = ''.join(ds)
        cls = ParserManager.get_parser(tool_parser_name=parser_override or engine_parsers(rec)[0], reasoning_parser_name=None,
                                       enable_auto_tools=True, model_name=rec['model'], is_harmony=False, tokenizer=tok)

        def fresh():
            req = ChatCompletionRequest(model=rec['model'], messages=[{'role': 'user', 'content': rec['prompt']}],
                                        stream=True, tools=rec['tools'], tool_choice='auto')
            ctk = dict(req.build_chat_params(None, 'auto').chat_template_kwargs)
            req = cls(tok, req.tools, model_config=None, chat_template_kwargs=ctk).adjust_request(request=req)
            return req, cls(tok, req.tools, chat_template_kwargs=ctk, model_config=None)
        try:
            req, p = fresh()
            _, content, calls = p.parse(text, req, enable_auto_tools=True, model_output_token_ids=ids)
            res['nonstream'] = norm_calls([(c.name, c.arguments) for c in (calls or [])])
        except Exception as e:
            res['nonstream_error'] = f'{type(e).__name__}: {e}'[:200]
        try:
            req, p = fresh()
            acc = {}
            for i, (tid, d) in enumerate(zip(ids, ds)):
                m = p.parse_delta(d, [tid], req, prompt_token_ids=[], finished=i == len(ds) - 1)
                for tc in (m.tool_calls if m and m.tool_calls else []):
                    c = acc.setdefault(tc.index, ['', ''])
                    if tc.function is not None:
                        c[0] += getattr(tc.function, 'name', None) or ''
                        c[1] += getattr(tc.function, 'arguments', None) or ''
            res['stream'] = norm_calls([tuple(acc[k]) for k in sorted(acc)])
        except Exception as e:
            res['stream_error'] = f'{type(e).__name__}: {e}'[:200]
        out.write(json.dumps(res, ensure_ascii=False) + '\n')
    out.close()


def eval_sglang():
    from sglang.srt.entrypoints.openai.protocol import Tool
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    out = open(HERE / f'results-sglang{SUF}.jsonl', 'w')
    for rec in records():
        tok = load_tok(rec['model'], rec['revision'])
        deltas = token_deltas(tok, rec['output_token_ids'], rec['raw_output'])
        res = {'id': rec['id']}
        if deltas is None:
            res['error'] = 'detok'; out.write(json.dumps(res) + '\n'); continue
        _, ds = after_think(rec, rec['output_token_ids'], deltas)
        text = ''.join(ds)
        tools = [Tool(**t) for t in rec['tools']]
        name = engine_parsers(rec)[1]
        try:
            _, calls = FunctionCallParser(tools, name).parse_non_stream(text)
            res['nonstream'] = norm_calls([(tools[c.tool_index].function.name if c.name is None else c.name, c.parameters) for c in calls])
        except Exception as e:
            res['nonstream_error'] = f'{type(e).__name__}: {e}'[:200]
        try:
            p, acc = FunctionCallParser(tools, name), {}
            def take(items):
                for it in items:
                    c = acc.setdefault(it.tool_index, ['', ''])
                    c[0] += it.name or ''; c[1] += it.parameters or ''
            for d in ds:
                take(p.parse_stream_chunk(d)[1])
            take(p.parse_stream_end()[1])
            res['stream'] = norm_calls([tuple(acc[k]) for k in sorted(acc)])
        except Exception as e:
            res['stream_error'] = f'{type(e).__name__}: {e}'[:200]
        out.write(json.dumps(res, ensure_ascii=False) + '\n')
    out.close()


# ------------------------------------------------------------------ compare
def compare():
    import collections
    load = lambda n: {r['id']: r for r in map(json.loads, open(HERE / f'results-{n}{SUF}.jsonl'))}
    es, vl, sg = load('earlystream'), load('vllm'), load('sglang')
    recs = {r['id']: r for r in records()}
    T = collections.Counter()
    disagreements = []
    for i, e in es.items():
        fam = e['family']
        T[fam, 'outputs'] += 1
        T[fam, 'with call markup'] += any(m in recs[i]['raw_output'] for m in ('<tool_call>', '<function=', '｜DSML｜'))
        T[fam, 'truncated (length)'] += e['finish'] == 'length'
        for pol in ('strict', 'eager'):
            r = e[pol]
            T[fam, f'{pol}: stream≠nonstream'] += bool(r['diverge'])
            T[fam, f'{pol}: non-monotone'] += r['non_monotone'] > 0
            T[fam, f'{pol}: unsound prefix'] += r['unsound_prefixes'] > 0
            T[fam, f'{pol}: invalid args'] += r['invalid_args'] > 0
        T[fam, 'earlystream calls'] += len(e['strict']['calls'])
        T[fam, 'eager flagged incomplete'] += e['eager']['flagged'] > 0
        for name, eng in (('vllm', vl), ('sglang', sg)):
            g = eng.get(i, {})
            for mode in ('nonstream', 'stream'):
                v = g.get(mode)
                if v is None:
                    T[fam, f'{name} {mode} error'] += 1; continue
                if v == e['strict']['calls']:
                    T[fam, f'{name} {mode} agrees'] += 1
                else:
                    T[fam, f'{name} {mode} differs'] += 1
                    disagreements.append({'id': i, 'engine': name, 'mode': mode, 'earlystream': e['strict']['calls'], 'engine_calls': v,
                                          'finish': e['finish']})
            T[fam, f'{name} stream≠own nonstream'] += g.get('stream') != g.get('nonstream')
    for fam in sorted({k[0] for k in T}):
        print(f'== {fam}')
        for (f, k), v in sorted(T.items(), key=lambda kv: kv[0][1]):
            if f == fam: print(f'  {v:5d}  {k}')
    (HERE / f'disagreements{SUF}.json').write_text(json.dumps(disagreements, ensure_ascii=False, indent=1))
    print('disagreements written:', len(disagreements))


if __name__ == '__main__':
    {'earlystream': eval_earlystream, 'vllm': eval_vllm, 'sglang': eval_sglang, 'compare': compare,
     'vllm-earlystream': lambda: eval_vllm('earlystream', 'vllm-earlystream')}[sys.argv[1]]()
