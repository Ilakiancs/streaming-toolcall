"""Held-out generations: real tool-calling outputs from small Qwen models, on prompts written for this test.

The parser's rules were designed with CanIToolCall's fixtures visible. These outputs were not: they are sampled
from Qwen3-0.6B (Hermes JSON format) and Qwen3.5-0.8B (Qwen3 XML format) at pinned revisions, with thinking on
and off, at temperature 0.8, with a token cap that truncates some outputs. Every prompt is synthetic.

    .engines/venv-vllm/bin/python heldout/generate.py qwen3   # -> heldout/qwen3-0.6b.jsonl
    .engines/venv-vllm/bin/python heldout/generate.py qwen35  # -> heldout/qwen3.5-0.8b.jsonl
"""
import json, random, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
MODELS = {
    'qwen3': ('Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca', 'qwen3-hermes', 'qwen3-0.6b'),
    'qwen35': ('Qwen/Qwen3.5-0.8B', '2fc06364715b967f1860aea9cf38778875588b17', 'qwen3-xml', 'qwen3.5-0.8b'),
}


def fn(name, desc, props, required=None):
    return {'type': 'function', 'function': {'name': name, 'description': desc, 'parameters': {
        'type': 'object', 'properties': props, 'required': required or list(props)}}}


S, I, N, B = {'type': 'string'}, {'type': 'integer'}, {'type': 'number'}, {'type': 'boolean'}
TOOLS = [
    fn('get_weather', 'Current weather for a city', {'city': S, 'unit': {'type': 'string', 'enum': ['c', 'f']}}, ['city']),
    fn('write_file', 'Write text to a file, replacing it', {'path': S, 'content': S}),
    fn('edit_file', 'Replace an exact string in a file', {'path': S, 'old_string': S, 'new_string': S}),
    fn('search_hotels', 'Search hotels', {'city': S, 'filters': {'type': 'object', 'properties': {
        'max_price': N, 'amenities': {'type': 'array', 'items': S}}}, 'limit': I}, ['city']),
    fn('set_alarm', 'Set an alarm', {'hour': I, 'minute': I, 'repeat': B, 'label': {'type': ['string', 'null']}}, ['hour', 'minute']),
    fn('run_shell', 'Run a shell command', {'command': S, 'timeout_s': N}, ['command']),
    fn('calculate', 'Evaluate an arithmetic expression', {'expression': S}),
]
PROMPTS = [
    "What's the weather in Zürich right now, in celsius?",
    "Compare the weather in Paris, Berlin and Tokyo.",
    "Write a Python script to hello.py that prints \"Hello, world!\" and a JSON object with escaped quotes.",
    "Create notes.md explaining that tool calls look like <tool_call>...</tool_call> and parameters like <parameter=name>.",
    "Write a C file main.c with #include <stdio.h> and a main that prints a backslash and a tab.",
    "In app.py, replace the line '    if x:' with '    if x is not None:'.",
    "Find hotels in Lisbon under 120.5 euros with a pool and wifi, at most 5 results.",
    "Set an alarm for 6:30 every day called gym.",
    "Set a one-off alarm at 7:05 with no label.",
    "List the files in /tmp and count them.",
    "What is (17 * 23) + 4 / 2?",
    "Say hi without using any tools.",
    "Write a long README.md for a todo-list CLI with installation, usage, examples and a FAQ section.",
    "Write an HTML page index.html with a table of three fruits and their prices.",
    "Run `grep -rn \"TODO\" src/` with a 30 second timeout.",
    "Write config.json containing {\"debug\": true, \"retries\": 3, \"name\": \"svc\"}.",
    "Check the weather in São Paulo and set an alarm for 8:00 to bring an umbrella if it rains.",
    "Edit README.md: change 'Usage' to 'Getting started'. Then write CHANGELOG.md noting the change.",
    "Write a shell script deploy.sh that uses $HOME, quotes, and a heredoc.",
    "Calculate 2**10 and tell me the weather in Oslo in fahrenheit.",
    "Write emoji.txt containing a line of emoji 😀🎉 and some CJK text 你好.",
    "Explain what a hash map is. Don't call tools.",
]


def main():
    key = sys.argv[1]
    repo, rev, family, stem = MODELS[key]
    n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    max_new = int(sys.argv[3]) if len(sys.argv) > 3 else 448
    snap = Path.home() / '.cache/huggingface/hub' / ('models--' + repo.replace('/', '--')) / 'snapshots' / rev
    tok = AutoTokenizer.from_pretrained(str(snap))
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16).to('mps').eval()
    eos = {tok.convert_tokens_to_ids(t) for t in ('<|im_end|>', '<|endoftext|>')}
    jobs = []
    for pi, p in enumerate(PROMPTS):
        for think in (True, False):
            for s in range(n_samples // 2):
                jobs.append((pi, p, think, s))
    out_path = HERE / f'{stem}.jsonl'
    done = {(r['prompt_id'], r['thinking'], r['sample']) for r in map(json.loads, open(out_path))} if out_path.exists() else set()
    jobs = [j for j in jobs if (j[0], j[2], j[3]) not in done]
    t0, batch = time.time(), 12
    with open(out_path, 'a') as f:
        for b in range(0, len(jobs), batch):
            chunk = jobs[b:b + batch]
            prompts = [tok.apply_chat_template([{'role': 'user', 'content': p}], tools=TOOLS, tokenize=False,
                                               add_generation_prompt=True, enable_thinking=think) for _, p, think, _ in chunk]
            enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('mps')
            torch.manual_seed(1000 * b + 7)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.8, top_p=0.95,
                                     pad_token_id=tok.pad_token_id)
            for (pi, p, think, s), gp, row in zip(chunk, prompts, gen[:, enc['input_ids'].shape[1]:].tolist()):
                ids = []
                finish = 'length'
                for t in row:
                    if t in eos:
                        finish = 'stop'; break
                    ids.append(t)
                rec = {'id': f'{stem}/p{pi:02d}-{"think" if think else "nothink"}-{s}', 'model': repo, 'revision': rev,
                       'family': family, 'prompt_id': pi, 'prompt': p, 'thinking': think, 'sample': s,
                       'generation_prompt': gp[gp.rfind('<|im_start|>assistant'):], 'tools': TOOLS,
                       'output_token_ids': ids, 'raw_output': tok.decode(ids, skip_special_tokens=False),
                       'finish': finish}
                f.write(json.dumps(rec, ensure_ascii=False) + '\n'); f.flush()
            print(f'{b + len(chunk)}/{len(jobs)} in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
