"""How long typed values are in practice (paper §3.5 table). Every closed call block in the raw text (regex), every
parameter value in it, split by declared type (non-string vs string); length = characters of the raw value text,
stripped of surrounding whitespace.

    python3 -I eval/typed_lengths.py
"""
import glob, json, re, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from earlystream.xml import schema_types

XML = (r'<function=([^>\n]+)>(.*?)</function>', r'<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>')
GLMP = (r'<tool_call>([^\n<]+)(.*?)</tool_call>', r'<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>')
DSML41 = (r'<｜DSML｜ invoke name="([^"]+)">(.*?)</｜DSML｜ invoke>', r'<｜DSML｜ parameter name="([^"]+)" string="[a-z]+">(.*?)</｜DSML｜ parameter>')


def vals(recs, pat_fn, pat_val):
    out = []
    for h in recs:
        props = {t['function']['name']: (t['function'].get('parameters') or {}).get('properties') or {} for t in h.get('tools') or []}
        for m in re.finditer(pat_fn, h['raw_output'], re.S):
            fn, body = m.group(1).strip(), m.group(2)
            for pm in re.finditer(pat_val, body, re.S):
                ty = schema_types(props.get(fn, {}).get(pm.group(1)))
                out.append((bool(ty) and 'string' not in ty, len(pm.group(2).strip())))
    return out


def row(name, recs, pats):
    v = vals(recs, *pats)
    t = [n for typed, n in v if typed]; s = [n for typed, n in v if not typed]
    f = lambda xs: f'{statistics.median(xs):g} / {max(xs):,}' if xs else '-'
    print(f'| {name} | {len(v)} | {len(t)} ({100 * len(t) / max(1, len(v)):.0f}%) | {f(t)} | {f(s)} |')


if __name__ == '__main__':
    print('| | values | typed | typed length median / max | string length median / max |\n|---|---|---|---|---|')
    row('held-out Qwen3.5-0.8B (Qwen3 XML)', [json.loads(l) for l in open(ROOT / 'heldout/qwen3.5-0.8b.jsonl') if l.strip()], XML)
    if (ROOT / 'heldout/glm-4.6v-flash.jsonl').exists():
        row('held-out GLM-4.6V-Flash (GLM)', [json.loads(l) for l in open(ROOT / 'heldout/glm-4.6v-flash.jsonl') if l.strip()], GLMP)
    if (ROOT / 'heldout/glm-5.3.jsonl').exists():
        row('held-out GLM-5.3 (GLM)', [json.loads(l) for l in open(ROOT / 'heldout/glm-5.3.jsonl') if l.strip()], GLMP)
    if (ROOT / 'heldout/deepseek-v4.1-flash.jsonl').exists():
        row('held-out DeepSeek V4.1 Flash (DSML)', [json.loads(l) for l in open(ROOT / 'heldout/deepseek-v4.1-flash.jsonl') if l.strip()], DSML41)
    fx = [json.loads(l) for f in sorted(glob.glob(str(ROOT / 'vendor/canitoolcall/fixtures/*/*.jsonl'))) for l in open(f) if l.strip()]
    row('CanIToolCall fixtures, Qwen3 XML', [f for f in fx if f['family'] == 'qwen3-xml'], XML)
    row('CanIToolCall fixtures, GLM', [f for f in fx if f['family'] == 'glm'], GLMP)
