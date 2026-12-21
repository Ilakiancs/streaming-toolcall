"""Held-out GLM-format generations on Modal: GLM-4.6V-Flash (10.3B, MIT, pinned revision), text only.

Same prompts, tools and sampling as heldout/generate.py (22 prompts x thinking on/off x 8 samples = 352 outputs,
temperature 0.8, top-p 0.95, 448 new tokens), so the GLM set is comparable with the Qwen sets. The model writes
calls as <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call> (GLM family). Every prompt is synthetic.

    .engines/venv-modal/bin/modal run heldout/generate_glm_modal.py      # -> heldout/glm-4.6v-flash.jsonl

Cost controls: one L40S container, a 2400 s Modal timeout (hard stop; billing ends with it), retries=0, and a
run-once flag in an ephemeral Dict, so that a preempted input that Modal reschedules returns at once instead of
starting a second billed run. Nothing is deployed and nothing persists after the run.
"""
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO, REV = 'zai-org/GLM-4.6V-Flash', '411bb4d77144a3f03accbf4b780f5acb8b7cde4e'
OUT = HERE / 'glm-4.6v-flash.jsonl'

image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('torch==2.14.0', 'transformers==5.22.0', 'accelerate', 'huggingface_hub', 'safetensors')
         .add_local_file(HERE / 'generate.py', '/root/heldout_generate.py'))
app = modal.App('heldout-glm', image=image)


@app.function(gpu='L40S', cpu=4.0, memory=32768, timeout=2400, retries=0, max_containers=1)   # 2400 s x $2.44/h = $1.63
def generate(guard: modal.Dict, n_samples: int = 16, max_new: int = 448, batch: int = 16) -> dict:
    if not guard.put('started', time.time(), skip_if_exists=True):
        return {'error': 'restarted after preemption; not running a second time', 'records': []}
    import sys
    import torch
    sys.path.insert(0, '/root')
    import heldout_generate as G                      # PROMPTS and TOOLS only
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, GenerationConfig, Glm4vForConditionalGeneration
    t0 = time.time()
    snap = snapshot_download(REPO, revision=REV)
    print(f'downloaded in {time.time() - t0:.0f}s', flush=True)
    tok = AutoTokenizer.from_pretrained(snap)
    tok.padding_side = 'left'
    model = Glm4vForConditionalGeneration.from_pretrained(snap, dtype=torch.bfloat16, device_map='cuda').eval()
    gc = GenerationConfig.from_pretrained(snap)
    eos = set(gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id])
    pad = tok.pad_token_id if tok.pad_token_id is not None else min(eos)
    print('eos', sorted(eos), 'pad', pad, 'loaded in', f'{time.time() - t0:.0f}s', flush=True)
    jobs = [(pi, p, think, s) for pi, p in enumerate(G.PROMPTS) for think in (True, False) for s in range(n_samples // 2)]
    recs, err = [], None
    try:
        for b in range(0, len(jobs), batch):
            chunk = jobs[b:b + batch]
            prompts = [tok.apply_chat_template([{'role': 'user', 'content': p}], tools=G.TOOLS, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=think) for _, p, think, _ in chunk]
            enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
            torch.manual_seed(1000 * b + 7)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.8, top_p=0.95,
                                     pad_token_id=pad, eos_token_id=sorted(eos))
            for (pi, p, think, s), gp, row in zip(chunk, prompts, gen[:, enc['input_ids'].shape[1]:].tolist()):
                ids, finish = [], 'length'
                for t in row:
                    if t in eos:
                        finish = 'stop'; break
                    ids.append(t)
                recs.append({'id': f'glm-4.6v-flash/p{pi:02d}-{"think" if think else "nothink"}-{s}', 'model': REPO,
                             'revision': REV, 'family': 'glm', 'prompt_id': pi, 'prompt': p, 'thinking': think,
                             'sample': s, 'generation_prompt': gp[gp.rfind('<|assistant|>'):], 'tools': G.TOOLS,
                             'output_token_ids': ids, 'raw_output': tok.decode(ids, skip_special_tokens=False),
                             'finish': finish})
            print(f'{b + len(chunk)}/{len(jobs)} in {time.time() - t0:.0f}s', flush=True)
    except BaseException as e:                       # return what was generated
        err = repr(e)[:2000]
    return {'error': err, 'records': recs, 'seconds': time.time() - t0}


@app.local_entrypoint()
def main():
    with modal.Dict.ephemeral() as guard:
        res = generate.remote(guard)
    with open(OUT, 'w') as f:
        for r in res['records']:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f"{len(res['records'])} records -> {OUT.name}; error: {res['error']}; {res.get('seconds', 0):.0f}s in container")
