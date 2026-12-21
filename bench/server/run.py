"""In-server A/B on Kaggle (GPU T4, GPU 0 only): stock vLLM 0.34.0 serving Qwen3-0.6B, one server, three arms
chosen per request (bench/server/timed_plugin.py, --tool-call-parser ab_switch, chat_template_kwargs.parser_arm):
    passthrough  engine-based no-op tool parser: the floor of vLLM's parse path
    hermes       vLLM's own Hermes2ProToolParser
    earlystream  earlystream/vllm_plugin.py, eager policy
    earlystream_v0  bench/server/vllm_plugin_v0.py, the plugin as first run on the H100
The prompt is identical across arms, and DelegatingParser.parse_delta is timed per arm in the API server.
Workload: S identical streaming requests asking the model to copy a synthetic numbered text into write_file
(greedy decoding, max_tokens = TOKENS), so one long tool call per stream. Every (cell, arm) runs REPS times; within
a rep, cell order and arm order are shuffled, so all arms share one server instance and its drift.
Version 1 (three servers, 2 rounds) was cancelled: on T4 a server pass took ~2 h and fp16 copies of 300+ lines drifted.
Adapted from structured-interference/gate/kaggle_run.py (server start, eager fallback, port/GPU release, archive)."""
import json, os, platform, random, re, shutil, signal, socket, statistics, subprocess as sp, sys, tempfile, time, uuid, zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

VLLM_PIN = 'vllm==0.34.0'
UV_PIN = 'uv==0.13.15'
MODEL, SHA = 'Qwen/Qwen3-0.6B', 'c1899de289a04d12100db370d81485cdf75e47ca'
BASE = 'http://127.0.0.1:8000'
CELLS = ((2000, 10), (6000, 4), (6000, 10))   # (tokens per tool call, concurrent streams)
REPS = 2
WARM = (300, 2)                   # warm-up cell per arm before the first rep (tokens, streams); not recorded
ARMS = ('passthrough', 'hermes', 'earlystream', 'earlystream_v0')
TIME_BUDGET_S = 3.0 * 3600         # stop starting new cells after this (Kaggle session limit is 12 h)
EXPECT_GPU, OUT_DIR, MAX_SEQS = 'T4', '/kaggle/working', 32   # run_aws() overrides these


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def capture(*cmd, timeout=60):
    return sp.run(cmd, text=True, stdout=sp.PIPE, stderr=sp.STDOUT, timeout=timeout).stdout.strip()


def setup(root, scratch):
    devices = capture('nvidia-smi', '--query-gpu=index,name,memory.total,driver_version,compute_cap', '--format=csv,noheader,nounits')
    print('GPUs:', devices, flush=True)
    (root / 'gpu.txt').write_text(devices)
    require(EXPECT_GPU in devices.splitlines()[0], f'Expected a {EXPECT_GPU} GPU (on Kaggle: GPU T4 x2).')
    (root / 'host.txt').write_text(f"cpus={os.cpu_count()}\n{capture('lscpu')}\n{capture('free', '-g')}\n{platform.platform()}\n")
    tools = scratch / 'tools'
    if not (tools / 'bin' / 'uv').exists():
        sp.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-cache-dir', '--target', str(tools), UV_PIN], check=True, timeout=300)
    uv = str(tools / 'bin' / 'uv')
    env = dict(os.environ, UV_CACHE_DIR=str(scratch / 'cache'), UV_PYTHON_INSTALL_DIR=str(scratch / 'python'),
               HF_HOME=str(scratch / 'hf'), HF_HUB_DISABLE_IMPLICIT_TOKEN='1', CUDA_VISIBLE_DEVICES='0',
               VLLM_NO_USAGE_STATS='1', PYTHONNOUSERSITE='1', VLLM_WORKER_MULTIPROC_METHOD='spawn')
    for key in ['PYTHONPATH', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'VLLM_API_KEY']:
        env.pop(key, None)
    venv = scratch / 'env'
    if not (venv / 'bin' / 'python').exists():
        sp.run([uv, 'venv', '--python', '3.12', str(venv)], env=env, check=True, timeout=300)
    py = str(venv / 'bin' / 'python')
    env['PATH'] = str(venv / 'bin') + os.pathsep + env['PATH']
    t = time.time()
    sp.run([uv, 'pip', 'install', '--python', py, VLLM_PIN], env=env, check=True, timeout=1800)
    print(f'install {time.time() - t:.0f}s', flush=True)
    (root / 'freeze.txt').write_text(capture(uv, 'pip', 'freeze', '--python', py))
    test = ('import torch,vllm; print(vllm.__version__, torch.__version__, torch.version.cuda, '
            'torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); print(torch.ones(2, device="cuda").sum())')
    info = sp.run([py, '-c', test], env=env, text=True, stdout=sp.PIPE, stderr=sp.STDOUT, timeout=300).stdout
    print(info, flush=True)
    (root / 'runtime.txt').write_text(info)
    require('tensor(2.' in info, 'CUDA smoke test failed. See runtime.txt.')
    # the plugin must import against the installed vLLM before any server is started
    chk = sp.run([py, '-c', 'import sys; sys.path.insert(0, sys.argv[1]); import bench.server.timed_plugin as t; print("plugin ok", t._s)',
                  str(SRC)], env=dict(env, PARSER_STATS=str(root / 'plugin-check.json')), text=True, stdout=sp.PIPE, stderr=sp.STDOUT, timeout=300).stdout
    print(chk[-1500:], flush=True)
    (root / 'plugin-check.txt').write_text(chk)
    require('plugin ok' in chk, 'earlystream plugin failed to import against the installed vLLM. See plugin-check.txt.')
    return py, env


def stop_process(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM); proc.wait(timeout=30)
    except sp.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL); proc.wait(timeout=10)
    except ProcessLookupError:
        pass


def server_cmd(py, eager):
    cmd = [py, '-m', 'vllm.entrypoints.openai.api_server', '--model', MODEL, '--revision', SHA, '--tokenizer-revision', SHA,
           '--host', '127.0.0.1', '--port', '8000', '--dtype', 'half', '--max-model-len', '16384', '--max-num-seqs', str(MAX_SEQS),
           '--gpu-memory-utilization', '0.90', '--seed', '0', '--enable-auto-tool-choice', '--tool-call-parser', 'ab_switch',
           '--tool-parser-plugin', str(SRC / 'bench' / 'server' / 'timed_plugin.py')]
    return cmd + (['--enforce-eager'] if eager else [])


def wait_released(timeout=180):
    t = time.monotonic(); used = None
    while time.monotonic() - t < timeout:
        with socket.socket() as s:
            listening = s.connect_ex(('127.0.0.1', 8000)) == 0
        used = int(capture('nvidia-smi', '-i', '0', '--query-gpu=memory.used', '--format=csv,noheader,nounits') or 0)
        if not listening and used < 1024:
            return
        time.sleep(2)
    raise RuntimeError(f'Port 8000 or GPU 0 still busy after {timeout}s (memory.used={used} MiB).')


@contextmanager
def server(root, py, env, tag):
    wait_released()
    proc = None
    stats = root / f'parser-stats-{tag}.json'
    senv = dict(env, PARSER_STATS=str(stats), EARLYSTREAM_ROOT=str(SRC), EARLYSTREAM_FORMAT='hermes', EARLYSTREAM_POLICY='eager')
    for eager in (False, True):
        log_path = root / f'server-{tag}{"-eager" if eager else ""}.log'
        cmd = server_cmd(py, eager)
        (root / f'command-{tag}.json').write_text(json.dumps(dict(cmd=cmd[1:], eager=eager)))
        log = log_path.open('w')
        proc = sp.Popen(cmd, env=senv, stdout=log, stderr=sp.STDOUT, start_new_session=True)
        t, deadline, ready = time.time(), time.monotonic() + 1500, False
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with urlopen(BASE + '/health', timeout=3) as r:
                    ready = r.status == 200
            except OSError:
                pass
            if ready:
                break
            time.sleep(3)
        if ready:
            print(f'{tag} server ready in {time.time() - t:.0f}s (eager={eager})', flush=True)
            break
        stop_process(proc); log.close()
        print(f'{tag} server failed (eager={eager}); tail:\n' + log_path.read_text(errors='replace')[-2500:], flush=True)
        proc = None
    require(proc is not None, f'vLLM server could not start for {tag}.')
    kv = re.findall(r'KV cache size: ([\d,]+) tokens', log_path.read_text(errors='replace'))
    sampler = sp.Popen(['nvidia-smi', '-i', '0', '--query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm',
                        '--format=csv', '-lms', '500'], stdout=(root / f'gpu-{tag}.csv').open('w'), start_new_session=True)
    try:
        yield dict(pid=proc.pid, stats=stats, kv_tokens=int(kv[-1].replace(',', '')) if kv else None, eager=eager)
    finally:
        stop_process(sampler); stop_process(proc)
        sp.run(['pkill', '-9', '-f', 'vllm.entrypoints.openai.api_server'], check=False)
        sp.run(['pkill', '-9', '-f', 'VLLM::EngineCore'], check=False)
        wait_released()


def proc_cpu(pid):
    """utime+stime of the API server process in seconds (the engine core is a separate child process)."""
    try:
        f = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf('SC_CLK_TCK')
    except OSError:
        return None


def read_stats(path, arm):
    try:
        return json.loads(Path(path).read_text()).get(arm, {})
    except (OSError, ValueError):
        return {}


def run_cell(root, srv, arm, tokens, streams, tag, record=True):
    out = root / 'cells' / f'{tag}-{arm}-T{tokens}-S{streams}.json'
    out.parent.mkdir(exist_ok=True)
    time.sleep(0.6); s0, c0 = read_stats(srv['stats'], arm), proc_cpu(srv['pid'])
    p = sp.run([sys.executable, '-I', str(SRC / 'bench' / 'server' / 'client.py'), BASE, MODEL, arm, str(tokens), str(streams), str(out)],
               text=True, stdout=sp.PIPE, stderr=sp.STDOUT, timeout=3 * 3600)
    time.sleep(0.6); s1, c1 = read_stats(srv['stats'], arm), proc_cpu(srv['pid'])
    print(f'[{tag}] ' + p.stdout.strip()[-600:], flush=True)
    if not record:
        return None
    require(out.exists(), f'client failed: {p.stdout[-1500:]}')
    r = json.loads(out.read_text())
    r.update(tag=tag, parser_s=s1.get('seconds', 0) - s0.get('seconds', 0), parser_calls=s1.get('calls', 0) - s0.get('calls', 0),
             parser_max_s=s1.get('max_s', 0), parser_over_10ms=s1.get('over_10ms', 0) - s0.get('over_10ms', 0),
             api_cpu_s=(c1 - c0) if c0 is not None and c1 is not None else None, kv_tokens=srv['kv_tokens'], eager=srv['eager'])
    out.write_text(json.dumps(r))
    return r


def fits(tokens, streams, kv):
    """Identical prompts share prefix-cache blocks, so KV ~ prompt + S * max_tokens. Keep 15% headroom."""
    need = tokens + 600 + streams * tokens
    return kv is None or need <= 0.85 * kv


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def cell_metrics(r):
    ss = [s for s in r['streams_out'] if not s['error']]
    gaps = [g for s in ss for g in s['gaps']]
    toks = sum((s['usage'] or {}).get('completion_tokens', 0) for s in ss)
    return dict(tok_s=toks / r['wall'], itl_mean_ms=1e3 * statistics.fmean(gaps) if gaps else None,
                itl_p50_ms=1e3 * pct(gaps, .5) if gaps else None, itl_p99_ms=1e3 * pct(gaps, .99) if gaps else None,
                ttft_s=statistics.median(s['ttft'] for s in ss if s['ttft'] is not None) if ss else None,
                parser_s=r['parser_s'], parser_share=r['parser_s'] / r['wall'], api_cpu_s=r['api_cpu_s'], wall=r['wall'],
                lines_ok=sorted({s['check']['lines_ok'] for s in ss if s['check']}), n=len(r['streams_out']),
                errors=len(r['streams_out']) - len(ss), tokens=toks, finish=sorted({str(s['finish']) for s in ss}),
                content_shas=sorted({s['check']['content_sha'] for s in ss if s['check']}))


def report(cells):
    by = {}
    for r in cells:
        by.setdefault((r['tokens'], r['streams'], r['arm']), []).append(cell_metrics(r))
    med = lambda ms, k: statistics.median(m[k] for m in ms if m[k] is not None) if any(m[k] is not None for m in ms) else float('nan')
    lines = ['tokens   S  arm           reps  tok/s  vs pass  ITL mean  ITL p99  parser s  parser/wall  API cpu s  tokens  lines_ok  content shas']
    for (T, S, arm) in sorted(by, key=lambda k: (k[0], k[1], ARMS.index(k[2]))):
        ms = by[(T, S, arm)]
        b = by.get((T, S, 'passthrough'))
        rel = med(ms, 'tok_s') / med(b, 'tok_s') if b else float('nan')
        lines.append(f"{T:6d} {S:3d}  {arm:12s}  {len(ms):4d}  {med(ms, 'tok_s'):5.0f}  {rel:7.3f}  {med(ms, 'itl_mean_ms'):6.1f}ms"
                     f"  {med(ms, 'itl_p99_ms'):5.1f}ms  {med(ms, 'parser_s'):8.2f}  {med(ms, 'parser_share'):11.3f}"
                     f"  {med(ms, 'api_cpu_s'):9.1f}  {med(ms, 'tokens'):6.0f}  {sorted({x for m in ms for x in m['lines_ok']})}"
                     f"  {sorted({x for m in ms for x in m['content_shas']})}")
    return '\n'.join(lines)


def archive(root, name):
    target = Path(OUT_DIR) / f'{name}.zip'
    if target.exists():
        target.unlink()
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file() and 'src' not in p.relative_to(root).parts[:1]:
                z.write(p, p.relative_to(root))
    print('Saved', target, round(target.stat().st_size / 1e6, 2), 'MB', flush=True)
    dest = os.environ.get('SERVERAB_S3')   # AWS: s3://bucket/out/, written with the instance profile
    if dest:
        r = sp.run(['aws', 's3', 'cp', '--only-show-errors', str(target), dest + target.name], text=True,
                   stdout=sp.PIPE, stderr=sp.STDOUT, timeout=300)
        print('uploaded' if r.returncode == 0 else 'upload failed', target.name, r.stdout[-500:], flush=True)


def run_kaggle(seed=20261220):
    require(Path('/kaggle/working').is_dir() and platform.system() == 'Linux', 'Run on Kaggle with GPU T4 x2.')
    run_ab(Path('/kaggle'), seed)


def run_aws(seed=20261221):
    """One g6e.xlarge (L40S 48 GB, 4 vCPU), launched per bench/server/aws-plan.md. Higher concurrency than Kaggle;
    the 256-stream cell uses 1,000 tokens so that it fits the KV cache (~350k tokens for Qwen3-0.6B fp16)."""
    global CELLS, REPS, EXPECT_GPU, OUT_DIR, MAX_SEQS, TIME_BUDGET_S
    CELLS = ((2000, 16), (2000, 64), (2000, 128), (1000, 256))
    REPS, EXPECT_GPU, OUT_DIR, MAX_SEQS = 3, 'L40S', '/opt/serverab/out', 256
    TIME_BUDGET_S = 2.25 * 3600        # the instance's own shutdown backstop is at 3 h
    require(platform.system() == 'Linux', 'Run on the AWS instance.')
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    run_ab(Path('/opt/serverab'), seed)


def run_ab(base, seed):
    global SRC
    name = 'serverab-' + uuid.uuid4().hex[:8]
    root = base / ('tmp-' + name); root.mkdir()
    SRC = root / 'src'; unpack_sources(SRC)
    t_start = time.time()
    status = dict(name=name, status='incomplete', start=t_start, vllm=VLLM_PIN, model=MODEL, revision=SHA, cells=CELLS,
                  arms=ARMS, reps=REPS, seed=seed, sources_sha=SOURCES_SHA, skipped=[], order=[])
    cells = []
    try:
        scratch = Path(tempfile.mkdtemp(prefix='serverab-env-'))
        py, env = setup(root, scratch)
        rng = random.Random(seed)
        with server(root, py, env, 'ab') as srv:
            status['kv_tokens'] = srv['kv_tokens']
            for arm in ARMS:
                run_cell(root, srv, arm, *WARM, 'warm', record=False)
            for rep in range(REPS):
                grid = list(CELLS); rng.shuffle(grid)
                for T, S in grid:
                    arms = list(ARMS); rng.shuffle(arms)
                    for arm in arms:
                        status['order'].append([rep, T, S, arm])
                        if not fits(T, S, srv['kv_tokens']):
                            status['skipped'].append([rep, T, S, arm, 'kv']); continue
                        if time.time() - t_start > TIME_BUDGET_S:
                            status['skipped'].append([rep, T, S, arm, 'time']); continue
                        cells.append(run_cell(root, srv, arm, T, S, f'rep{rep}'))
                    (root / 'cells.json').write_text(json.dumps(cells))
                    (root / 'report.txt').write_text(report(cells))
                    (root / 'run.json').write_text(json.dumps(status, indent=1))
                    archive(root, name + '-partial')
            status['unknown_arm_stats'] = read_stats(srv['stats'], 'unknown')
        status['status'] = 'complete'
    finally:
        status['end'] = time.time()
        (root / 'run.json').write_text(json.dumps(status, indent=1))
        if cells:
            (root / 'cells.json').write_text(json.dumps(cells))
            (root / 'report.txt').write_text(report(cells))
            print(report(cells), flush=True)
        archive(root, name)
