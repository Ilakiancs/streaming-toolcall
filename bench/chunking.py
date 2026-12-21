"""Chunk invariance: does an engine's result depend on how many tokens arrive per delta?

Servers do not always send one token per delta: a stream interval, speculative decoding or a slow client batches
several tokens into one. An earliest parser's state after a prefix depends only on the prefix, so its result cannot
depend on the split. This script replays every input with the same token ids grouped into chunks, and compares each
engine's final calls and its intermediate states with the one-token-per-delta replay:

  - result changed: the final calls (name, arguments) differ from the one-token replay;
  - contradicted: some intermediate state is not below the final state (a name that changes, or argument text that
    is not a prefix of the final arguments), as in analysis/engines_earliest.py.

Chunkings: fixed sizes 2, 4 and 8 tokens, and two random partitions with sizes uniform in 1..8 (seeds 1, 2).
Inputs: the CanIToolCall fixtures (the reference run's tokens) and the held-out outputs (the model's tokens).

    .engines/venv-vllm/bin/python bench/chunking.py reference > results/chunking-reference.txt
    .engines/venv-vllm/bin/python bench/chunking.py vllm      > results/chunking-vllm.txt
    .engines/venv-sglang/bin/python bench/chunking.py sglang  > results/chunking-sglang.txt
"""
import json, os, random, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'bench')); sys.path.insert(0, str(ROOT / 'heldout'))
import engines_earliest as E
from earlystream.formats import spec_for, make_stream
from eval.conformance import gen_prompt


def partitions(n):
    out = {f'k={k}': [k] * ((n + k - 1) // k) for k in (2, 4, 8)}
    for seed in (1, 2):
        rng, sizes, t = random.Random(seed * 1_000_003 + n), [], 0
        while t < n:
            s = rng.randint(1, 8); sizes.append(s); t += s
        out[f'random{seed}'] = sizes
    return out


def group(ids, deltas, sizes):
    gi, gd, i = [], [], 0
    for s in sizes:
        if i >= len(deltas): break
        gi.append(ids[i:i + s]); gd.append(''.join(deltas[i:i + s])); i += s
    return gi, gd


def run_reference(fx, gids, gdeltas):
    s = make_stream(spec_for(fx), gen_prompt(fx), 'eager', fx.get('tools'))
    out = []
    for d in gdeltas:
        s.feed(d); out.append([[c.name, c.arguments] for c in s.msg.calls])
    s.finish(); out.append([[c.name, c.arguments] for c in s.msg.calls])
    return out


def run_vllm(fx, gids, gdeltas, tok):
    from vllm.parser.parser_manager import ParserManager
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    cls = ParserManager.get_parser(tool_parser_name=E.parser_name('vllm', fx), reasoning_parser_name=None,
                                   enable_auto_tools=True, model_name='m', is_harmony=False, tokenizer=tok)
    req = ChatCompletionRequest(model='m', messages=[{'role': 'user', 'content': 'go'}], stream=True,
                                tools=fx.get('tools') or None, tool_choice='auto')
    ctk = dict(req.build_chat_params(None, 'auto').chat_template_kwargs)
    req = cls(tok, req.tools, model_config=None, chat_template_kwargs=ctk).adjust_request(request=req)
    p = cls(tok, req.tools, chat_template_kwargs=ctk, model_config=None)
    calls, out = {}, []
    for i, (tids, d) in enumerate(zip(gids, gdeltas)):
        m = p.parse_delta(d, list(tids), req, prompt_token_ids=[], finished=i == len(gdeltas) - 1)
        for tc in (m.tool_calls if m and m.tool_calls else []):
            c = calls.setdefault(tc.index, {'name': '', 'arguments': ''})
            f = tc.function
            if f is not None:
                if getattr(f, 'name', None): c['name'] += f.name
                if getattr(f, 'arguments', None): c['arguments'] += f.arguments
        out.append(E.snap(calls))
    out.append(E.snap(calls))
    return out


def run(engine, fx, gids, gdeltas, tok):
    if engine == 'reference': return run_reference(fx, gids, gdeltas)
    if engine == 'vllm': return run_vllm(fx, gids, gdeltas, tok)
    return E.run_sglang(fx, gids, gdeltas)


def unfinished(fx, deltas):
    """Does the output contain a call the model never finished (the eager result has an incomplete call)?"""
    s = make_stream(spec_for(fx), gen_prompt(fx), 'eager', fx.get('tools'))
    s.feed(''.join(deltas)); s.finish()
    return any(not c.complete for c in s.msg.calls)


def contradicted(states):
    final = states[-1]
    for st in states:
        for i, (n, a) in enumerate(st):
            if i >= len(final) or final[i][0] != n or not final[i][1].startswith(a):
                return True
    return False


def inputs():
    from h2h import load_tok
    ref = {r['id']: r for r in map(json.loads, open(ROOT / 'results/engines-earliest-reference.jsonl'))}
    fxs = [json.loads(l) for f in sorted((ROOT / 'vendor/canitoolcall/fixtures').glob('*/*.jsonl')) for l in open(f) if l.strip()]
    fxs = [f for f in fxs if spec_for(f) and not f.get('assumes') and spec_for(f).name in E.TOK]
    toks = {}
    for fx in fxs:
        r = ref.get(fx['id'], {})
        if 'ids' not in r: continue
        name = spec_for(fx).name
        if name not in toks: toks[name] = load_tok(*E.TOK[name])
        yield 'fixtures', fx, r['ids'], r['deltas'], toks[name]
    import evaluate as H
    for hs in ('qwen', 'glm', 'glm53', 'dsml'):
        H.FILES = {'qwen': ['qwen3-0.6b.jsonl', 'qwen3.5-0.8b.jsonl'], 'glm': ['glm-4.6v-flash.jsonl'],
                   'glm53': ['glm-5.3.jsonl'], 'dsml': ['deepseek-v4.1-flash.jsonl']}[hs]
        for fx, ids, deltas, tok in E.heldout_inputs():
            if deltas: yield f'heldout-{hs}', fx, ids, deltas, tok


def main():
    engine = sys.argv[1]
    tally = Counter(); examples = []; changed_ids = set()
    for src, fx, ids, deltas, tok in inputs():
        key = (src, spec_for(fx).name)
        try:
            base = run(engine, fx, [[t] for t in ids], deltas, tok)
        except Exception as e:
            tally[key + ('error',)] += 1; continue
        tally[key + ('inputs',)] += 1
        tally[key + ('contradicted@1',)] += contradicted(base)
        for label, sizes in partitions(len(deltas)).items():
            gids, gd = group(ids, deltas, sizes)
            try:
                st = run(engine, fx, gids, gd, tok)
            except Exception as e:
                tally[key + ('error',)] += 1; continue
            changed = st[-1] != base[-1]
            tally[key + ('runs',)] += 1
            tally[key + ('changed',)] += changed
            tally[key + ('contradicted',)] += contradicted(st)
            if changed:
                tally[key + ('inputs changed', fx['id'])] = 1
                changed_ids.add((src, fx['id'], unfinished(fx, deltas)))
                if len(examples) < 12:
                    examples.append((src, fx['id'], label, base[-1], st[-1]))
    keys = sorted({k[:2] for k in tally})
    print(f'engine: {engine}')
    print(f'{"input set":16} {"format":14} {"inputs":>6} {"runs":>6} {"changed":>8} {"inputs chg":>10} {"contra@1":>8} {"contra":>7} {"errors":>6}')
    tot = Counter()
    for k in keys:
        ic = sum(v for kk, v in tally.items() if kk[:2] == k and len(kk) == 4)
        row = [tally[k + ('inputs',)], tally[k + ('runs',)], tally[k + ('changed',)], ic,
               tally[k + ('contradicted@1',)], tally[k + ('contradicted',)], tally[k + ('error',)]]
        for name, v in zip(('inputs', 'runs', 'changed', 'ichg', 'c1', 'c', 'err'), row): tot[name] += v
        print(f'{k[0]:16} {k[1]:14} ' + ' '.join(f'{v:>{w}}' for v, w in zip(row, (6, 6, 8, 10, 8, 7, 6))))
    print(f'{"total":31} ' + ' '.join(f'{tot[n]:>{w}}' for n, w in zip(('inputs', 'runs', 'changed', 'ichg', 'c1', 'c', 'err'), (6, 6, 8, 10, 8, 7, 6))))
    unf = sum(u for _, _, u in changed_ids)
    print(f'\ninputs whose result changed: {len(changed_ids)}, of which with a call the model never finished: {unf}')
    for c in sorted(changed_ids): print('  ', *c)
    print('\nexamples of changed results (input set, id, chunking, one-token result, chunked result):')
    for e in examples:
        print(json.dumps(e, ensure_ascii=False)[:600])


if __name__ == '__main__':
    main()
