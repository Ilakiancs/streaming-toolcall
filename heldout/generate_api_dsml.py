"""Held-out DSML generations: DeepSeek V4.1 Flash through Fireworks' raw completions API.

DeepSeek V4.1 Flash (~540B parameters) cannot be self-hosted cheaply, so its outputs come from a hosted endpoint.
To keep the input exactly what DeepSeek specifies, the prompt is rendered here with DeepSeek's official encoder
(encoding/encoding.py of DeepSeek-V4.1-Flash, revision dba1be0, MIT, sha256 502bdaec...; read before use and
passed in by path), tokenized with the pinned tokenizer, and sent as token ids. The completion's token ids are kept
and decoded with the same tokenizer. Same prompts, tools and sampling as heldout/generate.py: 22 prompts x
thinking/chat x 8 samples = 352 outputs, temperature 0.8, top-p 0.95, 448 new tokens. Every prompt is synthetic.

    python3 -I heldout/generate_api_dsml.py <path to encoding.py> [model id] [--probe]

The API key is read from ~/.config/fireworks/api_key (created by the user; never printed). Spend is computed from
the returned usage at the published Standard rates and the run stops at MAX_USD.
"""
import concurrent.futures as cf
import importlib.util, json, sys, threading, time, urllib.request, urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO, REV = 'deepseek-ai/DeepSeek-V4.1-Flash', 'dba1be0a40aa45a94ad051997016db3960a90277'
ENC_SHA = '502bdaec8a3fd88ebc24c4721a7038fbe42f2063c664638127056107920035c1'
URL = 'https://api.fireworks.ai/inference/v1/completions'
PRICE_IN, PRICE_OUT = 0.30e-6, 1.20e-6          # USD per token, fireworks.ai/pricing, read 21 Dec 2026 (Standard)
MAX_USD = 5.0
OUT = HERE / 'deepseek-v4.1-flash.jsonl'


def load_prompts():
    # PROMPTS and TOOLS from heldout/generate.py without importing torch: execute only the data definitions
    src = (HERE / 'generate.py').read_text()
    start, end = src.index('def fn('), src.index('def main():')
    ns = {}
    exec(src[start:end], ns)
    return ns['PROMPTS'], ns['TOOLS']


def main():
    import hashlib
    enc_path = Path(sys.argv[1])
    assert hashlib.sha256(enc_path.read_bytes()).hexdigest() == ENC_SHA, 'encoder file is not the one that was read'
    model = next((a for a in sys.argv[2:] if not a.startswith('--')), 'accounts/fireworks/models/deepseek-v4p1-flash')
    spec = importlib.util.spec_from_file_location('ds_encoding', enc_path)
    E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
    from transformers import AutoTokenizer
    snap = Path.home() / '.cache/huggingface/hub' / ('models--' + REPO.replace('/', '--')) / 'snapshots' / REV
    tok = AutoTokenizer.from_pretrained(str(snap))
    eos_id = tok.convert_tokens_to_ids(E.eos_token)
    key = (Path.home() / '.config/fireworks/api_key').read_text().strip()
    PROMPTS, TOOLS = load_prompts()

    jobs = [(pi, p, think, s) for pi, p in enumerate(PROMPTS) for think in (True, False) for s in range(8)]
    if '--probe' in sys.argv:
        jobs = jobs[:1]
    done = set()
    if OUT.exists() and '--probe' not in sys.argv:
        done = {json.loads(l)['id'] for l in open(OUT)}
    spent = [0.0]; lock = threading.Lock()

    def one(job):
        pi, p, think, s = job
        rid = f'deepseek-v4.1-flash/p{pi:02d}-{"think" if think else "nothink"}-{s}'
        if rid in done: return None
        msgs = [{'role': 'system', 'content': 'You are a helpful assistant.', 'tools': TOOLS}, {'role': 'user', 'content': p}]
        prompt = E.encode_messages(msgs, thinking_mode='thinking' if think else 'chat')
        ids = tok.encode(prompt, add_special_tokens=False)
        assert tok.decode(ids, skip_special_tokens=False) == prompt
        body = {'model': model, 'prompt': ids, 'max_tokens': 448, 'temperature': 0.8, 'top_p': 0.95,
                'return_token_ids': True, 'raw_output': True}
        for attempt in range(5):
            with lock:
                if spent[0] >= MAX_USD: return {'error': 'spend cap reached'}
            req = urllib.request.Request(URL, data=json.dumps(body).encode(), method='POST', headers={
                'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'User-Agent': 'heldout-generator/1'})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    res = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors='replace')[:500]
                if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                    time.sleep(5 * (attempt + 1)); continue
                return {'error': f'HTTP {e.code}: {msg}', 'id': rid}
        u = res.get('usage') or {}
        with lock:
            spent[0] += u.get('prompt_tokens', 0) * PRICE_IN + u.get('completion_tokens', 0) * PRICE_OUT
        ch = res['choices'][0]
        out_ids = ch.get('token_ids') or (ch.get('raw_output') or {}).get('completion_token_ids')
        finish = ch.get('finish_reason')
        if out_ids and out_ids[-1] == eos_id:
            out_ids = out_ids[:-1]
        text = tok.decode(out_ids, skip_special_tokens=False) if out_ids else ch.get('text', '')
        return {'id': rid, 'model': REPO, 'revision': REV, 'served_by': 'fireworks', 'served_model': res.get('model', model),
                'served_at': time.strftime('%Y-%m-%d'), 'family': 'deepseek', 'tags': ['x-deepseek-v41'],
                'prompt_id': pi, 'prompt': p, 'thinking': think, 'sample': s,
                'generation_prompt': prompt[prompt.rfind(E.ASSISTANT_SP_TOKEN):], 'tools': TOOLS,
                'output_token_ids': out_ids, 'raw_output': text, 'api_text': ch.get('text'),
                'finish': 'stop' if finish == 'stop' else finish, 'usage': u}

    t0 = time.time(); n = 0
    with open(OUT if '--probe' not in sys.argv else HERE / 'dsml-probe.jsonl', 'a' if '--probe' not in sys.argv else 'w') as f, \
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
