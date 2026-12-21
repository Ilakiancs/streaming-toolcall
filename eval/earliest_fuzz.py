"""Earliest-emission check on random inputs, so the certificate is not tied to one fixture set. Texts come from the
fuzz generators (eval/fuzz.py for Hermes and DeepSeek V3/V3.1, eval/fuzz_xml.py for Qwen3 XML, eval/fuzz_tags.py for
GLM and DSML) and a small llama whole-JSON generator. A third of them get a random corruption: a marker fragment,
JSON punctuation or a control character inserted, or a span deleted. Every prefix of every text is checked as in
eval/earliest.py (continuation bank including continuations spliced from the other texts of the format).

    python3 -I eval/earliest_fuzz.py [texts per format] [seed]
"""
import json, os, random, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.formats import HERMES, DEEPSEEK_V31, DEEPSEEK_V3, spec_for, make_stream
from eval import earliest, fuzz, fuzz_xml, fuzz_tags

FAMILY = {'qwen3-hermes': ('qwen3-hermes', []), 'deepseek-v31': ('deepseek', ['x-deepseek-v31']),
          'deepseek-v3': ('deepseek', ['x-deepseek-v3']), 'qwen3-xml': ('qwen3-xml', []), 'glm': ('glm', []),
          'dsml': ('deepseek', ['x-deepseek-v41']), 'llama-json': ('llama', ['x-llama-json'])}
CORRUPT = float(os.environ.get('EARLIEST_CORRUPT', 1 / 3))   # share of texts that get one random corruption
NOISE = list('{}[]",:;\\ \n\t\x01') + ['<', '</', '<tool_call>', '</tool_call>', '<|python_tag|>', '"name": "f"',
         '</parameter>', '<parameter=', '</arg_value>', '<arg_value>', '｜', '<｜DSML｜', '</think>']


def llama_text(r):
    def call():
        o = {'name': f'fn{r.randint(0, 9)}', ('parameters' if r.random() < .8 else 'arguments'): {f'p{i}': r.choice([1, 'x y', True, None, [1, 2], {'a': 'b'}]) for i in range(r.randint(0, 3))}}
        if r.random() < .2: o = {'answer': r.randint(0, 9)}            # JSON that is not a call
        return json.dumps(o, ensure_ascii=r.random() < .3)
    k = r.random()
    if k < .4: return ' ' * r.randint(0, 2) + '; '.join(call() for _ in range(r.randint(1, 3)))
    if k < .6: return r.choice(['Let me check.', 'Sure', 'Hi there']) + r.choice([' ', '\n', '']) + '<|python_tag|>' + call()
    if k < .8: return call() + r.choice([' and more', '\n', ';', ' ; ' + call()])
    return r.choice(['The answer is 4.', 'Use {braces} here', '<b>bold</b>', '   spaced  '])


def corrupt(r, x):
    if not x or r.random() > CORRUPT: return x
    i = r.randrange(len(x) + 1)
    if r.random() < .7: return x[:i] + r.choice(NOISE) + x[i:]
    return x[:i] + x[i + r.randint(1, 12):]


def texts(n, seed):
    r = random.Random(seed)
    out = []
    for name in FAMILY:
        for k in range(n):
            tools = None
            if name in ('qwen3-hermes', 'deepseek-v31', 'deepseek-v3'):
                spec = {'qwen3-hermes': HERMES, 'deepseek-v31': DEEPSEEK_V31, 'deepseek-v3': DEEPSEEK_V3}[name]
                x, gp = fuzz.sample(r, spec)[:2]
            elif name == 'qwen3-xml':
                x, gp, tools = fuzz_xml.sample(r)[:3]
            elif name in ('glm', 'dsml'):
                while True:
                    s = fuzz_tags.sample(r)
                    if (s[-1].startswith('glm')) == (name == 'glm'): break
                x, gp, tools = s[:3]
            else:
                x, gp = llama_text(r), ''
            fam, tags = FAMILY[name]
            out.append({'id': f'fuzz/{name}/{k}', 'family': fam, 'tags': tags, 'raw_output': corrupt(r, x),
                        'generation_prompt': gp, 'tools': tools, 'models': ['-']})
    return out


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261221
    fxs = texts(n, seed)
    assert all(spec_for(f).name == f['id'].split('/')[1] for f in fxs)
    if '--contract' in sys.argv:         # typed-value contract of the tag formats (formats.make_stream)
        contract = sys.argv[sys.argv.index('--contract') + 1]
        fxs = [dict(f, contract=contract) for f in fxs if spec_for(f).name in ('qwen3-xml', 'glm', 'dsml')]
        print('contract', contract)
    index = earliest.splice_index(fxs)
    for policy in ('strict', 'eager'):
        with Pool(os.cpu_count(), initializer=earliest._init, initargs=(index,)) as pool:
            res = pool.map(earliest.check, [(f, policy) for f in fxs], chunksize=4)
        by = defaultdict(lambda: [0, 0, 0, 0]); ex = []
        for name, fid, k, late, uns, cand in res:
            b = by[name]; b[0] += 1; b[1] += k; b[2] += late; b[3] += uns; ex += cand[:1]
        print(f'policy {policy}, {n} texts per format, seed {seed}')
        for name, (nf, k, late, uns) in sorted(by.items()):
            print(f'  {name:14} texts {nf:5d} prefixes {k:8d} late {late:5d} unsound-vs-bank {uns:5d}')
        for c in ex[:12]: print('   ', str(c)[:300])
