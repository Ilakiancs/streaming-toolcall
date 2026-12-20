"""Streaming client for the in-server A/B. One cell = S identical streaming chat requests started together.

    python client.py BASE MODEL ARM TOKENS STREAMS OUT.json   (ARM: passthrough | hermes | earlystream)
The server runs timed_plugin.py's ab_switch parser; the arm goes in chat_template_kwargs.parser_arm (the prompt is
identical across arms). TOKENS sets both the source text length (~14.4 tokens per line) and max_tokens.
Records per stream: first-token time, every chunk arrival, usage, finish reason, and the recovered file content:
how many leading lines of the source it reproduces (fp16 greedy copies on T4 drift on long texts, so exactness is
not required; arms are compared with each other)."""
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


async def one(client, base, model, arm, tokens, seed):
    body = dict(model=model, messages=messages(lines_for(tokens), seed), tools=TOOLS, tool_choice='auto',
                stream=True, temperature=0, max_tokens=tokens, seed=0,
                chat_template_kwargs={'enable_thinking': False, 'parser_arm': arm}, stream_options={'include_usage': True})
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


def lines_for(tokens):
    return max(10, int(tokens / 14.4))


def recovered_content(s):
    """The file content from arguments JSON or raw text, tolerant of truncation: text after '"content": "', cut at the
    last complete escape, JSON-unescaped."""
    i = s.find('"content": "')
    if i < 0:
        return ''
    body = s[i + len('"content": "'):]
    end = len(body)
    j = 0
    while j < len(body):                  # find the closing quote, honouring escapes
        if body[j] == '\\': j += 2; continue
        if body[j] == '"': end = j; break
        j += 1
    body = body[:min(end, len(body))]
    while body:
        try:
            return json.loads('"' + body + '"')
        except json.JSONDecodeError:
            body = body[:-1]
    return ''


def check(r, tokens, seed):
    ref = text(lines_for(tokens), seed).split('\n')
    if r['calls']:
        c = r['calls'][min(r['calls'])]
        raw, where = c['arguments'], 'tool_call'
        try:
            json.loads(raw); valid = True
        except json.JSONDecodeError:
            valid = False
    else:
        raw, where, valid = r['content'], 'content', None
    got = recovered_content(raw).split('\n')
    ok = 0
    for a, b in zip(got, ref):
        if a != b: break
        ok += 1
    return dict(where=where, n_calls=len(r['calls']), name=r['calls'][min(r['calls'])]['name'] if r['calls'] else None,
                args_json=valid, lines_ok=ok, lines_ref=len(ref), exact=ok == len(ref) and len(got) == len(ref),
                content_sha=hashlib.sha256('\n'.join(got).encode()).hexdigest()[:16])


async def cell(base, model, arm, tokens, streams, seed=1):
    t = time.perf_counter()
    rs = await asyncio.gather(*[one(None, base, model, arm, tokens, seed) for _ in range(streams)])
    wall = time.perf_counter() - t
    out = []
    for r in rs:
        ch = r['chunks']
        gaps = [b - a for a, b in zip(ch, ch[1:])]
        out.append(dict(error=r['error'], finish=r['finish'], usage=r['usage'], ttft=ch[0] if ch else None, e2e=r['t_end'],
                        n_chunks=len(ch), gaps=gaps, check=check(r, tokens, seed) if not r['error'] else None,
                        sha=hashlib.sha256(json.dumps([r['content'], r['calls']], sort_keys=True).encode()).hexdigest()[:16]))
    return dict(arm=arm, tokens=tokens, streams=streams, wall=wall, streams_out=out)


if __name__ == '__main__':
    base, model, arm, tokens, streams, path = sys.argv[1:7]
    res = asyncio.run(cell(base, model, arm, int(tokens), int(streams)))
    Path(path).write_text(json.dumps(res))
    so = res['streams_out']
    lok = sorted({s['check']['lines_ok'] for s in so if s['check']})
    print(f"{arm} tokens={tokens} S={streams} wall={res['wall']:.1f}s lines_ok={lok}/{lines_for(int(tokens))} "
          f"finish={sorted({str(s['finish']) for s in so})} where={sorted({s['check']['where'] for s in so if s['check']})} "
          f"errors={sum(bool(s['error']) for s in so)}", flush=True)
