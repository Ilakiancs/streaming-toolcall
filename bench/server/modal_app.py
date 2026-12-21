"""Fast-GPU server A/B on Modal (bench/server/modal-plan.md): one H100 container runs the same harness as the AWS
plan (serverab_aws.py, built by build.py, sources embedded and hash-checked) and returns the results zips.

    .engines/venv-modal/bin/modal run bench/server/modal_app.py

Run 3 (2026-12-22, spending cap $4): the contested cell only (256 streams x 1,000 tokens), the three arms of the paper, 6 repeats,
and a full-size warm-up cell per arm before the first repeat (runs 1 and 2 warmed up with 300 tokens x 2 streams, and
run 2's earlystream repeats climbed across the run). Run 2 (2026-12-21, 4 arms incl. earlystream_v0, 128 and 256
streams; spending cap $3) used the settings in the comment below. Both: a 2200 s Modal timeout (hard stop, billing ends with it), the harness's
own 1500 s budget for starting new cells, retries=0, one container, and a run-once flag in an ephemeral Dict so that a preempted input that Modal
reschedules returns at once instead of starting a second billed run. Nothing is deployed and nothing persists.
"""
import hashlib
import importlib.util
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / 'serverab_aws.py'
SCRIPT_SHA = hashlib.sha256(SCRIPT.read_bytes()).hexdigest() if SCRIPT.exists() else None
GPU = 'H100'

image = (modal.Image.debian_slim(python_version='3.12')
         .apt_install('procps')                       # free and pkill (lscpu is in util-linux, already present)
         .add_local_file(SCRIPT, '/root/serverab_aws.py'))
app = modal.App('serverab', image=image)


@app.function(gpu=GPU, cpu=4.0, memory=32768, timeout=2200, retries=0, max_containers=1)   # 2200 s x $4.74/h = $2.90
def run_ab(guard: modal.Dict, sha: str) -> dict:
    if not guard.put('started', time.time(), skip_if_exists=True):
        return {'error': 'restarted after preemption; not running a second time', 'zips': {}}
    got = hashlib.sha256(Path('/root/serverab_aws.py').read_bytes()).hexdigest()
    if got != sha:
        return {'error': f'script hash mismatch {got}', 'zips': {}}
    spec = importlib.util.spec_from_file_location('serverab', '/root/serverab_aws.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    # run 1 (serverab-a7679420) used ((2000, 16), (2000, 64), (2000, 128), (1000, 256)) and a 2 h budget
    # run 2 (serverab-8cb3e11b) used CELLS ((2000, 128), (1000, 256)), all four arms and REPS 3
    m.CELLS = ((1000, 256),)
    m.ARMS = ('passthrough', 'hermes', 'earlystream')
    m.WARM = (1000, 256)
    m.REPS, m.EXPECT_GPU, m.OUT_DIR, m.MAX_SEQS = 6, GPU, '/opt/serverab/out', 256
    m.TIME_BUDGET_S = 1500
    Path(m.OUT_DIR).mkdir(parents=True, exist_ok=True)
    err = None
    try:
        m.run_ab(Path('/opt/serverab'), 20261221)
    except BaseException as e:                       # keep whatever was archived
        err = repr(e)[:2000]
    # Return the small files only. Run 2 lost its 88 MB zip when the client's fetch of the return value hit a gRPC
    # deadline; the report survived only because the harness prints it to the log.
    import zipfile
    small = {}
    final = sorted(Path(m.OUT_DIR).glob('*.zip'), key=lambda q: ('-partial' in q.name, q.name))
    if final:
        with zipfile.ZipFile(final[0]) as z:
            for i in z.infolist():
                if i.file_size <= 2_000_000 and not i.is_dir():
                    small[final[0].stem + '/' + i.filename] = z.read(i)
    return {'error': err, 'zips': small}


@app.local_entrypoint()
def main():
    assert SCRIPT_SHA, 'run bench/server/build.py first'
    out = HERE.parents[1] / 'results' / 'server-ab-modal-v3'
    out.mkdir(parents=True, exist_ok=True)
    with modal.Dict.ephemeral() as guard:
        r = run_ab.remote(guard, SCRIPT_SHA)
    for name, data in r['zips'].items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)
        print('saved', out / name, len(data), 'bytes')
    print('error:', r['error'])
