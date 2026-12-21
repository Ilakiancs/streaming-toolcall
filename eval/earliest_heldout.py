"""Earliest-emission certificate on the held-out model outputs (text after </think>, as the engines see it), eager
policy, so that they can serve as the reference in analysis/engines_earliest.py --heldout.

    python3 -I eval/earliest_heldout.py
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eval import earliest

if __name__ == '__main__':
    recs = [json.loads(l) for l in open(ROOT / 'results/engines-earliest-heldout-reference.jsonl')]
    held = {json.loads(l)['id']: json.loads(l) for f in ('qwen3-0.6b.jsonl', 'qwen3.5-0.8b.jsonl') for l in open(ROOT / 'heldout' / f)}
    sys.path.insert(0, str(ROOT / 'bench'))
    from engines_earliest import heldout_inputs                 # same text as the engines get
    fxs = [fx for fx, ids, ds, tok in heldout_inputs() if ds]
    for f in fxs: f.pop('expected', None)
    index = earliest.splice_index(fxs)
    for policy in ('eager', 'strict'):
        with Pool(os.cpu_count(), initializer=earliest._init, initargs=(index,)) as pool:
            res = pool.map(earliest.check, [(f, policy) for f in fxs], chunksize=4)
        n = sum(r[2] for r in res); late = sum(r[3] for r in res); uns = sum(r[4] for r in res)
        print(f'{policy}: outputs {len(res)}, prefixes {n}, late {late}, unsound {uns}', flush=True)
        for r in res:
            if r[5]: print('   ', str(r[5][0])[:300])
