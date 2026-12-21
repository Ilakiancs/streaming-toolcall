"""Bounded-exhaustive check of Proposition 2's conclusion, region by region (paper §3.2, §8).

Proposition 2 says: in a region that satisfies (H1) and (H2), E(p) shows the region's text except at most the last L
characters. Our parser is sound against the reference (Proposition 1: it is the reference), so what it shows is ⊑ E.
Hence if *our parser* holds back at most L characters of a region, so does E, and the region's delay is at most L.
That needs no continuation bank, so it can be checked on every input of a bounded set:

- marker-terminated regions (content; Qwen3 XML, GLM, DSML string values): every body made of up to K atoms, where
  the atoms are every proper prefix of every marker that can end or interrupt the region, plus 'x', ' ' and '\\n'.
  Atoms that spell a full recovery marker are excluded (recovery is unbounded, feature 4), as are bodies whose
  batch parse does not give back exactly that region text (the region would have ended inside the body);
- JSON regions (Hermes, DeepSeek V3 and V3.1 arguments): every value of a small JSON grammar, with strings made of
  the same marker-prefix atoms, escapes and non-ASCII characters.

For every prefix p = before + body[:i] the check computes held = body[:i] minus what the parser shows of the region,
and verifies that (a) what is shown is a prefix of the region text (sound), and (b) held has the allowed form:
- values: a proper prefix of one of the region's terminators (so |held| < L, the longest terminator);
- content: a whitespace run followed by a proper prefix of a marker (whitespace trimming is feature 2);
- JSON: empty (JSON text is passed through).

    python3 -I eval/holdback_check.py [K]
"""
import itertools, json, os, random, re, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.formats import make_stream, HERMES, QWEN3_XML, GLM, DSML_SPEC, DEEPSEEK_V3, DEEPSEEK_V31
from earlystream.xml import TERMINATORS as XML_TERMS
from eval.delay_scaling import S, H, XMLW, GLMW, DSMLW, V3W

GLM_GP = '<|assistant|></think>'
DSML_TERMS = ['</｜DSML｜parameter>', '</｜DSML｜invoke>', '<｜DSML｜parameter name="']
GLM_TERMS = ['</arg_value>', '</tool_call>', '<arg_key>']
DS_SEC = '<｜tool▁calls▁begin｜>'
V31W = ('<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>f<｜tool▁sep｜>', '<｜tool▁call▁end｜><｜tool▁calls▁end｜>')
CONTENT_MARKERS = {
    'qwen3-hermes': ['<tool_call>', '<think>', '</think>'],
    'qwen3-xml': ['<tool_call>', '<think>', '</think>'],
    'glm': ['<tool_call>', '<think>', '</think>'],
    'dsml': ['<｜DSML｜function_calls>', '<｜DSML｜ function_calls>', '<think>', '</think>'],   # both tag prefixes
    'deepseek-v3': [DS_SEC, '<｜tool▁call▁begin｜>', '<think>', '</think>'],
}
SPECS = {'qwen3-hermes': (HERMES, ''), 'qwen3-xml': (QWEN3_XML, ''), 'glm': (GLM, GLM_GP), 'dsml': (DSML_SPEC, ''),
         'deepseek-v3': (DEEPSEEK_V3, ''), 'deepseek-v31': (DEEPSEEK_V31, '')}
FILL = ['x', ' ', '\n']


def prefixes(markers):
    return sorted({m[:k] for m in markers for k in range(1, len(m))})


def str_value(args, key_prefix='{"a": '):
    rest = args[len(key_prefix):] if args.startswith(key_prefix) else None
    if rest is None: return None
    if rest == '': return ''
    if not rest.startswith('"'): return None
    rest = rest[1:]
    if rest.endswith('"') and not rest.endswith('\\"'): rest = rest[:-1]
    try: return json.loads('"' + rest + '"')
    except json.JSONDecodeError: return None


# ---------------------------------------------------------------- region kinds
def content_region(fmt):
    sp, gp = SPECS[fmt]
    ms = CONTENT_MARKERS[fmt]
    pat = re.compile(r'[ \t\r\n]*(' + '|'.join(re.escape(p) for p in [''] + prefixes(ms)) + r')\Z')
    return dict(name=f'{fmt} content', spec=sp, gp=gp, before='', after='y', atoms=prefixes(ms) + FILL,
                show=lambda m: m.content, full=lambda m, body: m.content == 'v' + body + 'y', lead='v',
                ok=lambda held: bool(pat.fullmatch(held)), bound=max(map(len, ms)) - 1, kind='content')


def value_region(name, fmt, before, after, terms, extra_terms=()):
    sp, gp = SPECS[fmt]
    tp = set(prefixes(terms))
    return dict(name=name, spec=sp, gp=gp, before=before, after=after, atoms=prefixes(list(terms) + list(extra_terms)) + FILL,
                show=lambda m: str_value(m.calls[0].arguments) if m.calls else '',
                full=lambda m, body: bool(m.calls) and m.calls[0].complete and json.loads(m.calls[0].arguments) == {'a': 'v' + body},
                lead='v', ok=lambda held: held == '' or held in tp, bound=max(map(len, terms)) - 1, kind='value')


def json_region(name, fmt, before, after):
    sp, gp = SPECS[fmt]
    pre = '{"a": '
    return dict(name=name, spec=sp, gp=gp, before=before, after=after, atoms=None,
                show=lambda m: m.calls[0].arguments[len(pre):] if m.calls and m.calls[0].arguments.startswith(pre) else '',
                full=lambda m, body: bool(m.calls) and m.calls[0].complete and m.calls[0].arguments == pre + body,
                lead='', ok=lambda held: held == '', bound=0, kind='json', pre=pre)


def regions():
    return [content_region(f) for f in CONTENT_MARKERS] + [
        value_region('qwen3-xml string value', 'qwen3-xml', XMLW[0], XMLW[1], XML_TERMS),
        value_region('glm string value (no recovery marker)', 'glm', GLMW[0], GLMW[1], GLM_TERMS),
        value_region('dsml string value (no recovery marker)', 'dsml', DSMLW('true')[0], DSMLW('true')[1], DSML_TERMS),
        json_region('hermes arguments (JSON)', 'qwen3-hermes', H[0], H[1][1:]),      # body closes the arguments
        json_region('deepseek-v3 arguments (JSON)', 'deepseek-v3', V3W[0], V3W[1][1:]),
        json_region('deepseek-v31 arguments (JSON)', 'deepseek-v31', V31W[0] + '{"a": ', V31W[1]),
    ]


# ---------------------------------------------------------------- bodies
def json_values(k):
    atoms = prefixes(['</tool_call>', '<｜tool▁call▁end｜>', '```']) + ['x', ' ', '\\"', '\\\\', '\\n', '\\u00e9', 'é', '}', ']']
    strs = ['"' + ''.join(t) + '"' for n in range(k) for t in itertools.product(atoms, repeat=n)]
    scal = ['0', '-1', '12', '1.5', '2e3', '-0.25E-2', 'true', 'false', 'null', '""']
    small = scal + strs[:60]
    nested = ['{}', '[]'] + ['{"b": ' + v + '}' for v in small] + ['[' + v + ']' for v in small] + \
             ['[' + a + ', ' + b + ']' for a in scal for b in scal] + ['{ "b" :' + v + ' , "c":[' + v + ']}' for v in small]
    deep = ['{"b": ' + v + '}' for v in nested[:200]] + ['[' + v + ',' + v + ']' for v in nested[:200]]
    return [v + '}' for v in scal + strs + nested + deep]          # the closing brace of the arguments object


def bodies(reg, k, rng):
    if reg['kind'] == 'json':
        return json_values(k)
    atoms = reg['atoms']
    out = [''.join(t) for n in range(1, k + 1) for t in itertools.product(atoms, repeat=n)]
    out += [''.join(rng.choice(atoms) for _ in range(rng.randint(k + 1, 2 * k + 2))) for _ in range(20000)]
    return out


# ---------------------------------------------------------------- check
REG = {}


def init():
    for r in regions(): REG[r['name']] = r


def check(job):
    name, policy, chunk = job
    r = REG[name]
    res = {'inputs': 0, 'skipped': 0, 'prefixes': 0, 'max_held': 0, 'unsound': [], 'bad': [], 'worst': ''}
    for body in chunk:
        body = r['lead'] + body
        text = r['before'] + body + r['after']
        s = make_stream(r['spec'], r['gp'], policy, S)
        s.feed(text); s.finish()
        if not r['full'](s.msg, body[len(r['lead']):]):
            res['skipped'] += 1; continue
        res['inputs'] += 1
        s = make_stream(r['spec'], r['gp'], policy, S)
        s.feed(r['before'])
        for i, ch in enumerate(body, 1):
            s.feed(ch)
            shown = r['show'](s.msg)
            if shown is None:
                res['unsound'].append((body, i, 'unparsable')); break
            tgt = body[:i]
            res['prefixes'] += 1
            if not tgt.startswith(shown):
                res['unsound'].append((body, i, shown)); break
            held = tgt[len(shown):]
            core = held.lstrip(' \t\r\n') if r['kind'] == 'content' else held
            if len(core) > res['max_held']: res['max_held'], res['worst'] = len(core), held
            if not r['ok'](held):
                res['bad'].append((body, i, held)); break
    return name, policy, res


if __name__ == '__main__':
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = random.Random(20261221)
    init()
    jobs = []
    for r in regions():
        bs = bodies(r, k, rng)
        for policy in (('eager',) if r['kind'] != 'content' else ('strict', 'eager')):
            for i in range(0, len(bs), 2000):
                jobs.append((r['name'], policy, bs[i:i + 2000]))
    with Pool(os.cpu_count(), initializer=init) as pool:
        out = pool.map(check, jobs, chunksize=1)
    agg = {}
    for name, policy, res in out:
        a = agg.setdefault((name, policy), {'inputs': 0, 'skipped': 0, 'prefixes': 0, 'max_held': 0, 'unsound': [], 'bad': [], 'worst': ''})
        for key in ('inputs', 'skipped', 'prefixes'): a[key] += res[key]
        a['unsound'] += res['unsound']; a['bad'] += res['bad']
        if res['max_held'] > a['max_held']: a['max_held'], a['worst'] = res['max_held'], res['worst']
    print(f'atoms per body up to {k} (plus 20,000 random longer bodies per marker region)')
    print(f'{"region":42} {"policy":6} {"inputs":>8} {"skipped":>8} {"prefixes":>10} {"max held":>8} {"bound":>5}  unsound  bad form  worst held')
    bad_total = 0
    for (name, policy), a in agg.items():
        bound = REG[name]['bound']
        bad_total += len(a['unsound']) + len(a['bad']) + (a['max_held'] > bound)
        print(f'{name:42} {policy:6} {a["inputs"]:8d} {a["skipped"]:8d} {a["prefixes"]:10d} {a["max_held"]:8d} {bound:5d}  '
              f'{len(a["unsound"]):7d}  {len(a["bad"]):8d}  {a["worst"]!r}')
        for e in (a['unsound'] + a['bad'])[:3]: print('      ', repr(e)[:200])
    print('all regions within their bound' if bad_total == 0 else f'VIOLATIONS: {bad_total}')
