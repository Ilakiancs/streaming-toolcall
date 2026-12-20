"""Per-chunk cost and emission delay of earlystream for one long argument (4-byte chunks, as bench-stream-parse.cpp).

delay: characters of the argument string that a client has received at the moment the model has produced
half of the output. CallDiff-style buffering (stream prose, buffer the call to end of stream) gives 0 there."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from earlystream.core import Stream
from earlystream.formats import HERMES, DEEPSEEK_V31

def text_for(spec, n):
    body = ('line of file content with "quotes" and \\ escapes\n' * (n // 48 + 1))[:n]
    args = json.dumps({'path': 'out.txt', 'content': body}, ensure_ascii=False)
    if spec is HERMES:
        return '<tool_call>\n{"name": "write_file", "arguments": ' + args + '}\n</tool_call>', body
    return '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>write_file<｜tool▁sep｜>' + args + '<｜tool▁call▁end｜><｜tool▁calls▁end｜>', body

print(f"{'format':14} {'policy':7} {'KB':>4} {'total ms':>9} {'us/chunk p50':>12} {'us/chunk max':>12} {'last-10% us/chunk':>17} {'args sent at 50%':>16}")
for spec in (HERMES, DEEPSEEK_V31):
    for policy in ('strict', 'eager'):
        for kb in (1, 4, 16, 64, 256):
            text, body = text_for(spec, kb * 1024)
            chunks = [text[i:i+4] for i in range(0, len(text), 4)]
            s = Stream(spec, None, policy)
            ts, sent, half = [], 0, None
            t0 = time.perf_counter()
            for k, c in enumerate(chunks):
                a = time.perf_counter(); d = s.feed(c); ts.append(time.perf_counter() - a)
                sent += sum(len(x[2]) for x in d.calls)
                if half is None and k >= len(chunks) // 2: half = sent
            s.finish(); total = time.perf_counter() - t0
            m = s.msg
            assert len(m.calls) == 1 and json.loads(m.calls[0].arguments)['content'] == body and m.calls[0].complete
            st = sorted(ts); tail = ts[int(len(ts) * .9):]
            print(f"{spec.name:14} {policy:7} {kb:4d} {total*1e3:9.1f} {st[len(st)//2]*1e6:12.1f} {st[-1]*1e6:12.1f} {sum(tail)/len(tail)*1e6:17.1f} {half:16d}")
