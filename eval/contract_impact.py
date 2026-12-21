"""What the 'declared' typed-value contract changes (formats.make_stream, paper §3.4).

Under 'fallback' (CanIToolCall's rule) a typed value that does not fit its declared type becomes the raw string.
Under 'declared' it makes the call malformed, which lets typed values stream. This script parses every tag-format
input under both contracts and reports where the results differ, and the raw value text responsible:

- the CanIToolCall fixtures of Qwen3 XML, GLM and DSML (expected results are written for 'fallback');
- the held-out Qwen3.5-0.8B outputs (heldout/qwen3.5-0.8b.jsonl, real model output never used in design);
- the held-out GLM-4.6V-Flash and DeepSeek V4.1 Flash outputs, when present.

Both policies. A call counts as equal if name, parsed arguments and completeness agree.

    python3 -I eval/contract_impact.py
"""
import glob, json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from earlystream.formats import spec_for, parse_any
from earlystream.xml import XmlSpec, schema_types
from earlystream.tags import TagSpec
from eval.conformance import gen_prompt


def calls(m):
    out = []
    for c in m.calls:
        try: a = json.loads(c.arguments)
        except json.JSONDecodeError: a = c.arguments
        out.append((c.name, json.dumps(a, sort_keys=True, ensure_ascii=False), c.complete))
    return out


def typed_values(fx):
    """(param, declared types, raw text) of typed values the fallback parse coerced or fell back on."""
    out = []
    props = {t['function']['name']: (t['function'].get('parameters') or {}).get('properties') or {} for t in fx.get('tools') or []}
    m = parse_any(spec_for(fx), fx['raw_output'], gen_prompt(fx), 'strict', fx.get('tools'))
    for c in m.calls:
        try: args = json.loads(c.arguments)
        except json.JSONDecodeError: continue
        for k, v in args.items():
            ty = schema_types(props.get(c.name, {}).get(k))
            if ty and 'string' not in ty:
                out.append((c.name, k, sorted(ty), v))
    return out


def run(name, fxs):
    diff = Counter(); n = Counter(); examples = []
    for fx in fxs:
        sp = spec_for(fx)
        if not isinstance(sp, (XmlSpec, TagSpec)): continue
        for pol in ('strict', 'eager'):
            n[pol] += 1
            a = calls(parse_any(sp, fx['raw_output'], gen_prompt(fx), pol, fx.get('tools'), 'fallback'))
            b = calls(parse_any(sp, fx['raw_output'], gen_prompt(fx), pol, fx.get('tools'), 'declared'))
            if a != b:
                diff[pol] += 1
                if pol == 'strict':
                    fell_back = [t for t in typed_values(fx) if isinstance(t[3], str)]
                    examples.append((fx['id'], fell_back[:3], len(a), len(b)))
    print(f'{name}: inputs strict {n["strict"]}, eager {n["eager"]}; results differ: strict {diff["strict"]}, eager {diff["eager"]}')
    for e in examples:
        print('   ', e[0], f'calls fallback {e[2]} -> declared {e[3]};', 'values that fell back to a string:', e[1])
    return diff, n


if __name__ == '__main__':
    fxs = [json.loads(l) for f in sorted(glob.glob(str(ROOT / 'vendor/canitoolcall/fixtures/*/*.jsonl'))) for l in open(f) if l.strip()]
    fxs = [f for f in fxs if spec_for(f) and not f.get('assumes')]
    run('CanIToolCall fixtures (Qwen3 XML, GLM, DSML)', fxs)
    held = [json.loads(l) for l in open(ROOT / 'heldout/qwen3.5-0.8b.jsonl') if l.strip()]
    for h in held: h.setdefault('tags', [])
    run('held-out Qwen3.5-0.8B outputs (Qwen3 XML)', held)
    # how many typed values appear at all, and how many of them fall back
    tv = [t for h in held for t in typed_values(h)]
    fb = [t for t in tv if isinstance(t[3], str)]
    print(f'held-out typed values (non-string declared type) in strict-parsed calls: {len(tv)}, falling back to a string: {len(fb)}')
    for t in fb[:10]: print('   ', t)
    # held-out GLM-4.6V-Flash and DeepSeek V4.1 Flash outputs, when generated (heldout/generate_glm_modal.py, generate_api_dsml.py)
    for f, fam, tag in (('glm-4.6v-flash.jsonl', 'glm', 'x-glm45'), ('glm-5.3.jsonl', 'glm', 'x-glm47'),
                        ('deepseek-v4.1-flash.jsonl', 'deepseek', 'x-deepseek-v41')):
        if not (ROOT / 'heldout' / f).exists(): continue
        held = [json.loads(l) for l in open(ROOT / 'heldout' / f) if l.strip()]
        for h in held: h['tags'] = [tag]
        run(f'held-out {f}', held)
        tv = [t for h in held for t in typed_values(h)]
        fb = [t for t in tv if isinstance(t[3], str)]
        print(f'  typed values in strict-parsed calls: {len(tv)}, falling back to a string: {len(fb)}')
        for t in fb[:10]: print('   ', t)
