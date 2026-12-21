"""Unfinished calls in the held-out outputs: a call the model opened but never closed (token limit, or an end token
before the closing tag). earlystream reports no complete call for it: strict shows nothing, eager shows the call with
complete=False. This script counts, per engine and mode, what the engine reported for those outputs:

  none        no call (agrees with earlystream strict)
  complete    a call whose arguments parse as a JSON object, i.e. indistinguishable from a finished call
  dropped     ... and with fewer argument keys than the model had started (the unfinished argument is gone)
  cut         ... and with the unfinished argument's partial value, presented as its final value
  invalid     a call whose argument text is not valid JSON (a client's json.loads fails)

Reads heldout/results-{earlystream,vllm,sglang}{suffix}.jsonl written by heldout/evaluate.py.

    python3 -I heldout/unfinished_calls.py > results/heldout-unfinished-calls.txt
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = [('Qwen3-0.6B + Qwen3.5-0.8B', ''), ('GLM-4.6V-Flash', '-glm'), ('GLM-5.3', '-glm53'), ('DeepSeek V4.1 Flash', '-dsml')]


def load(name, suf):
    p = HERE / f'results-{name}{suf}.jsonl'
    return {r['id']: r for r in map(json.loads, open(p))} if p.exists() else None


def main():
    for title, suf in SETS:
        es = load('earlystream', suf)
        if es is None: continue
        engines = {n: load(n, suf) for n in ('vllm', 'sglang')}
        unf = {i: e for i, e in es.items() if e['eager']['flagged'] > 0}
        trunc = sum(e['finish'] == 'length' for e in unf.values())
        print(f'== {title}: {len(es)} outputs, {len(unf)} with an unfinished call ({trunc} at the token limit, '
              f'{len(unf) - trunc} at an end token)')
        examples = []
        for name, eng in engines.items():
            if eng is None: continue
            for mode in ('nonstream', 'stream'):
                c = Counter()
                for i, e in sorted(unf.items(), key=lambda kv: kv[1]['finish']):
                    got = eng.get(i, {}).get(mode)
                    n_done = len(e['strict']['calls'])
                    if got is None:
                        c['error'] += 1; continue
                    extra = got[n_done:]
                    if not extra:
                        c['none'] += 1; continue
                    x = extra[0][1]
                    if isinstance(x, list) and x[:1] == ['INVALID']:
                        c['invalid'] += 1
                    else:
                        c['complete'] += 1
                        c['complete_at_stop'] += e['finish'] == 'stop'
                        started = _started_keys(e)
                        if started is not None and isinstance(x, dict) and len(x) < started[0]:
                            c['dropped'] += 1
                            if len(examples) < 3 and mode == 'nonstream':
                                examples.append((name, i, sorted(x)))
                        elif started is not None and isinstance(x, dict) and started[1] is not None and started[1][0] in x \
                                and isinstance(x[started[1][0]], str) and isinstance(started[1][1], str) \
                                and started[1][1].startswith(x[started[1][0]]):
                            c['cut'] += 1
                print(f'  {name:6s} {mode:9s}  none {c["none"]:3d}  complete {c["complete"]:3d} (of which dropped an '
                      f'argument {c["dropped"]:3d}, cut value {c["cut"]:3d}; at an end token {c["complete_at_stop"]:3d})  invalid JSON {c["invalid"]:3d}  error {c["error"]}')
        for name, i, keys in examples:
            print(f'    e.g. {name} {i}: reported complete with keys {keys}')


_RAW = {}


def _started_keys(e):
    """Number of argument keys the model had opened in its unfinished call: the eager parse's incomplete call, its
    argument text closed off as JSON."""
    import os, sys
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
    import evaluate as H
    from earlystream.formats import parse_any
    if not _RAW:
        for f in sum(({'qwen': ['qwen3-0.6b.jsonl', 'qwen3.5-0.8b.jsonl'], 'glm': ['glm-4.6v-flash.jsonl'],
                      'glm53': ['glm-5.3.jsonl'], 'dsml': ['deepseek-v4.1-flash.jsonl']}.values()), []):
            if (HERE / f).exists():
                for l in open(HERE / f): r = json.loads(l); _RAW[r['id']] = r
    rec = _RAW[e['id']]
    m = parse_any(H.rec_spec(rec), rec['raw_output'], rec['generation_prompt'], 'eager', rec['tools'])
    inc = [c for c in m.calls if not c.complete]
    if not inc: return None
    a = inc[0].arguments
    for tail in ('', '}', '"}', '"]}', ']}', '}}', '"}}', 'null}', ': null}', '": null}'):
        try:
            v = json.loads(a + tail)
            if not isinstance(v, dict): return None
            last = list(v.items())[-1] if v else None            # the argument being written when the call stopped
            return len(v), last
        except json.JSONDecodeError:
            pass
    return None


if __name__ == '__main__':
    main()
