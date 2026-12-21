"""Held-out GLM generations from a large model: GLM-5.3 through Fireworks' raw completions API.

The other held-out sets come from small and mid-sized models with at most 448 new tokens. This set tests the same
pipeline on a large production model with longer outputs. The prompt is rendered with GLM-5.3's own chat template
(the pinned tokenizer revision; the revision is recorded below once fetched and read), tokenized, and sent as token
ids; the completion's token ids are kept and decoded with the same tokenizer. Same 22 prompts and tools as
heldout/generate.py and 8 samples each, temperature 0.8, top-p 0.95, but up to MAX_NEW new tokens. GLM-5.3's
template always opens <think> and has no thinking switch; its reasoning_effort ('low' or 'high') takes the place of
thinking on/off, so there are again 352 outputs. GLM-5.3 writes calls in the GLM-4.7 layout (no newline after the
name), tagged x-glm47 as in the CanIToolCall fixtures. Every prompt is synthetic.

    python3 -I heldout/generate_api_glm53.py [--probe]

The API key is read from ~/.config/fireworks/api_key (never printed). Spend is computed from the returned usage at
the published rates and the run stops at MAX_USD.
"""
import concurrent.futures as cf
import json, sys, threading, time, urllib.request, urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO, REV = 'zai-org/GLM-5.3', 'ba32f8c19c8738e2c57c71798c601d477a7bf844'   # tokenizer and template read 22 Dec 2026
URL = 'https://api.fireworks.ai/inference/v1/completions'
MODEL = 'accounts/fireworks/routers/glm-5p3-flex'
PRICE_IN, PRICE_OUT = 0.70e-6, 2.20e-6           # USD per token, GLM 5.3 Flex, fireworks.ai/pricing, read 22 Dec 2026
MAX_USD = 2.5
MAX_NEW = 3072
OUT = HERE / 'glm-5.3.jsonl'


def load_prompts():
    src = (HERE / 'generate.py').read_text()
    start, end = src.index('def fn('), src.index('def main():')
    ns = {}
    exec(src[start:end], ns)
    return ns['PROMPTS'], ns['TOOLS']


def main():
    assert REV, 'pin the tokenizer revision first'
    from transformers import AutoTokenizer
    snap = Path.home() / '.cache/huggingface/hub' / ('models--' + REPO.replace('/', '--')) / 'snapshots' / REV
    tok = AutoTokenizer.from_pretrained(str(snap))
    stop_ids = {tok.convert_tokens_to_ids(t) for t in ('<|user|>', '<|observation|>', '<|endoftext|>')}
    key = (Path.home() / '.config/fireworks/api_key').read_text().strip()
    PROMPTS, TOOLS = load_prompts()
    jobs = [(pi, p, effort, s) for pi, p in enumerate(PROMPTS) for effort in ('low', 'high') for s in range(8)]
    if '--probe' in sys.argv:
        jobs = jobs[:1]
    done = {json.loads(l)['id'] for l in open(OUT)} if OUT.exists() and '--probe' not in sys.argv else set()
    spent = [0.0]; lock = threading.Lock()

    def one(job):
        pi, p, effort, s = job
        rid = f'glm-5.3/p{pi:02d}-{effort}-{s}'
        if rid in done: return None
        prompt = tok.apply_chat_template([{'role': 'user', 'content': p}], tools=TOOLS, tokenize=False,
                                         add_generation_prompt=True, reasoning_effort=effort)
        ids = tok.encode(prompt, add_special_tokens=False)
        assert tok.decode(ids, skip_special_tokens=False) == prompt
        body = {'model': MODEL, 'prompt': ids, 'max_tokens': MAX_NEW, 'temperature': 0.8, 'top_p': 0.95,
                'return_token_ids': True, 'raw_output': True}
        for attempt in range(5):
            with lock:
                if spent[0] >= MAX_USD: return {'error': 'spend cap reached'}
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), method='POST', headers={
                'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'User-Agent': 'heldout-generator/1'})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    res = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors='replace')[:500]
                if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(5 * (attempt + 1)); continue
                return {'error': f'HTTP {e.code}: {msg}', 'id': rid}
        else:
            return {'error': 'retries exhausted', 'id': rid}
        u = res.get('usage') or {}
        with lock:
            spent[0] += u.get('prompt_tokens', 0) * PRICE_IN + u.get('completion_tokens', 0) * PRICE_OUT
        ch = res['choices'][0]
        out_ids = ch.get('token_ids') or (ch.get('raw_output') or {}).get('completion_token_ids')
        finish = ch.get('finish_reason')
        if out_ids and out_ids[-1] in stop_ids:
            out_ids = out_ids[:-1]
        text = tok.decode(out_ids, skip_special_tokens=False) if out_ids else ch.get('text', '')
        return {'id': rid, 'model': REPO, 'revision': REV, 'served_by': 'fireworks', 'served_model': res.get('model', MODEL),
                'served_at': time.strftime('%Y-%m-%d'), 'family': 'glm', 'tags': ['x-glm47'],
                'prompt_id': pi, 'prompt': p, 'thinking': True, 'reasoning_effort': effort, 'sample': s,
                'generation_prompt': prompt[prompt.rfind('<|assistant|>'):], 'tools': TOOLS,
                'output_token_ids': out_ids, 'raw_output': text, 'api_text': ch.get('text'),
                'finish': 'stop' if finish == 'stop' else finish, 'usage': u}

    t0 = time.time(); n = 0
    with open(OUT if '--probe' not in sys.argv else HERE / 'glm53-probe.jsonl', 'a' if '--probe' not in sys.argv else 'w') as f, \
            cf.ThreadPoolExecutor(8) as pool:
        for rec in pool.map(one, jobs):
            if rec is None: continue
            if 'error' in rec:
                print('error', rec, flush=True); continue
            f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush(); n += 1
            if n % 20 == 0 or '--probe' in sys.argv:
                print(f'{n} done, ${spent[0]:.3f} spent, {time.time() - t0:.0f}s', flush=True)
    print(f'{n} records, ${spent[0]:.3f} spent at published rates, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
