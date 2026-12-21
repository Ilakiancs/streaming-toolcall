"""Held-out DSML outputs against DeepSeek's own decoder (paper §5.3).

DeepSeek V4.1 Flash's encoder (encoding/encoding.py, revision dba1be0, sha256 502bdaec...; read before use, passed
in by path) ships parse_message_from_completion_text, the reference reading of a completion. It takes only finished
text, so the outputs that ended with an end token are compared: earlystream (strict), vLLM and SGLang (non-streamed),
call names and arguments.

    python3 -I heldout/dsml_reference_check.py <path to encoding.py> > results/dsml-reference-check.txt
"""
import collections, hashlib, importlib.util, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENC_SHA = '502bdaec8a3fd88ebc24c4721a7038fbe42f2063c664638127056107920035c1'


def main():
    enc = Path(sys.argv[1])
    assert hashlib.sha256(enc.read_bytes()).hexdigest() == ENC_SHA, 'encoder file is not the one that was read'
    spec = importlib.util.spec_from_file_location('ds_encoding', enc)
    E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
    load = lambda n: {r['id']: r for r in map(json.loads, open(HERE / f'results-{n}-dsml.jsonl'))}
    es, vl, sg = load('earlystream'), load('vllm'), load('sglang')
    C, diffs = collections.Counter(), []
    for r in map(json.loads, open(HERE / 'deepseek-v4.1-flash.jsonl')):
        if r['finish'] != 'stop':
            C['cut at the token limit (not compared)'] += 1; continue
        m = E.parse_message_from_completion_text(r['raw_output'] + E.eos_token, 'thinking' if r['thinking'] else 'chat')
        ref = [[t['function']['name'], json.loads(t['function']['arguments'])] for t in m['tool_calls']]
        C['finished outputs'] += 1
        for name, got in (('earlystream', es[r['id']]['strict']['calls']), ('vllm', vl[r['id']]['nonstream']),
                          ('sglang', sg[r['id']]['nonstream'])):
            if got == ref: C[f'{name} equals the reference'] += 1
            else: diffs.append((name, r['id']))
    for k, v in C.items(): print(f'{v:4d}  {k}')
    for name, rid in diffs: print(f'  differs: {name:11s} {rid}')


if __name__ == '__main__':
    main()
