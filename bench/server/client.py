"""Streaming client for the in-server A/B. One cell = S identical streaming chat requests started together.

    python client.py BASE ARM LINES STREAMS OUT.json   (ARM: base | hermes | earlystream)
Records per stream: start, first-token time, every chunk arrival, usage, finish reason, and the reconstructed content
and tool calls; checks that the written file content equals the source text."""
import asyncio, hashlib, json, sys, time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.server.workload import TOOLS, messages, text  # noqa: E402


async def sse_lines(base, path, body):
    """POST and yield SSE lines. Standard library only (no httpx/aiohttp in either environment); HTTP/1.1 with
    chunked or identity transfer encoding, as uvicorn sends."""
    u = urlsplit(base)
    reader, writer = await asyncio.open_connection(u.hostname, u.port or 80, limit=1 << 24)
    data = json.dumps(body).encode()
    writer.write(f'POST {path} HTTP/1.1\r\nHost: {u.netloc}\r\nContent-Type: application/json\r\n'
                 f'Accept: text/event-stream\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n'.encode() + data)
    await writer.drain()
    try:
        status = (await reader.readline()).decode()
        headers = {}
        while (h := (await reader.readline()).decode().strip()):
            k, _, v = h.partition(':'); headers[k.strip().lower()] = v.strip()
        code = int(status.split()[1])
        chunked = headers.get('transfer-encoding', '').lower() == 'chunked'
        buf = b''

        async def chunks():
            if not chunked:
                while (b := await reader.read(65536)):
                    yield b
                return
            while True:
                size = int((await reader.readline()).split(b';')[0].strip() or b'0', 16)
                if size == 0:
                    return
                b = await reader.readexactly(size); await reader.readexactly(2)
                yield b
        if code != 200:
            rest = b''.join([b async for b in chunks()])
            raise RuntimeError(f'HTTP {code}: {rest[:300]!r}')
        async for b in chunks():
            buf += b
            *done, buf = buf.split(b'\n')
            for line in done:
                yield line.decode().rstrip('\r')
        if buf:
            yield buf.decode()
    finally:
        writer.close()


async def one(client, base, model, arm, lines, seed):
    body = dict(model=model, messages=messages(lines, seed), tools=TOOLS, tool_choice='none' if arm == 'base' else 'auto',
                stream=True, temperature=0, max_tokens=int(lines * 16.5) + 256, seed=0,
                chat_template_kwargs={'enable_thinking': False}, stream_options={'include_usage': True})
    r = dict(t0=time.perf_counter(), chunks=[], content='', calls={}, usage=None, finish=None, error=None)
    try:
        async for line in sse_lines(base, '/v1/chat/completions', body):
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            ev = json.loads(line[6:])
            now = time.perf_counter()
            if ev.get('usage'):
                r['usage'] = ev['usage']
            for ch in ev.get('choices', []):
                d = ch.get('delta') or {}
                got = False
                if d.get('content'):
                    r['content'] += d['content']; got = True
                for tc in d.get('tool_calls') or []:
                    c = r['calls'].setdefault(tc['index'], {'name': '', 'arguments': ''})
                    f = tc.get('function') or {}
                    c['name'] += f.get('name') or ''
                    c['arguments'] += f.get('arguments') or ''
                    got = True
                if got:
                    r['chunks'].append(now - r['t0'])
                if ch.get('finish_reason'):
                    r['finish'] = ch['finish_reason']
    except Exception as e:  # recorded, not raised: one failed stream must not lose the cell
        r['error'] = repr(e)[:300]
    r['t_end'] = time.perf_counter() - r['t0']
    return r


def check(r, lines, seed):
    ref = text(lines, seed)
    if r['calls']:
        c = r['calls'][min(r['calls'])]
        try:
            a = json.loads(c['arguments'])
            return dict(where='tool_call', name=c['name'], args_json=True, exact=a.get('content') == ref, n_calls=len(r['calls']))
        except json.JSONDecodeError:
            return dict(where='tool_call', name=c['name'], args_json=False, exact=False, n_calls=len(r['calls']))
    # base arm: the call is plain content; check the copied text is inside it
    return dict(where='content', exact=json.dumps(ref)[1:-1] in r['content'], n_calls=0)


async def cell(base, model, arm, lines, streams, seed=1):
    t = time.perf_counter()
    rs = await asyncio.gather(*[one(None, base, model, arm, lines, seed) for _ in range(streams)])
    wall = time.perf_counter() - t
    out = []
    for r in rs:
        ch = r['chunks']
        gaps = [b - a for a, b in zip(ch, ch[1:])]
        out.append(dict(error=r['error'], finish=r['finish'], usage=r['usage'], ttft=ch[0] if ch else None, e2e=r['t_end'],
                        n_chunks=len(ch), gaps=gaps, check=check(r, lines, seed) if not r['error'] else None,
                        sha=hashlib.sha256(json.dumps([r['content'], r['calls']], sort_keys=True).encode()).hexdigest()[:16]))
    return dict(arm=arm, lines=lines, streams=streams, wall=wall, streams_out=out)


if __name__ == '__main__':
    base, model, arm, lines, streams, path = sys.argv[1:7]
    res = asyncio.run(cell(base, model, arm, int(lines), int(streams)))
    Path(path).write_text(json.dumps(res))
    ok = sum(1 for s in res['streams_out'] if s['check'] and s['check']['exact'])
    print(f"{arm} lines={lines} S={streams} wall={res['wall']:.1f}s exact={ok}/{streams} errors={sum(bool(s['error']) for s in res['streams_out'])}", flush=True)
