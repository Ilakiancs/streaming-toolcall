"""Build the self-contained Kaggle notebook bench/server/ServerAB.ipynb (sources embedded as a hashed zip)."""
import base64, hashlib, io, json, zipfile
from pathlib import Path
here = Path(__file__).resolve().parent
root = here.parents[1]
files = sorted(root.glob('earlystream/*.py')) + [here / f for f in ('workload.py', 'client.py', 'timed_plugin.py')]
buf = io.BytesIO()
with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        info = zipfile.ZipInfo(str(f.relative_to(root)), date_time=(2026, 1, 1, 0, 0, 0))
        z.writestr(info, f.read_bytes())
blob = buf.getvalue()
sha = hashlib.sha256(blob).hexdigest()
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
cells = [
    md("# In-server A/B: vLLM's hermes tool parser vs earlystream\n"
       "**Private · Kaggle GPU T4 x2 (GPU 0 only) · Internet on · vLLM 0.34.0 · Qwen3-0.6B**\n\n"
       "Use *Save Version → Save & Run All* so it runs headless. Output: `serverab-*.zip` in /kaggle/working "
       "(a `-partial` zip after each server). Synthetic prompts only; no secrets, tunnels or paid services."),
    code("import base64, hashlib, io, zipfile\nfrom pathlib import Path\n"
         f"SOURCES = base64.b64decode('{base64.b64encode(blob).decode()}')\nSOURCES_SHA = '{sha}'\n"
         "assert hashlib.sha256(SOURCES).hexdigest() == SOURCES_SHA\n\n"
         "def unpack_sources(dst):\n    zipfile.ZipFile(io.BytesIO(SOURCES)).extractall(dst)\n    print('sources', SOURCES_SHA[:16], 'to', dst)\n"),
    code((here / 'run.py').read_text()),
    code("run_kaggle()"),
]
for i, c in enumerate(cells):
    c['id'] = f'serverab-{i:02d}'
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')))
out = here / 'ServerAB.ipynb'
out.write_text(json.dumps(nb, indent=1))
print(out, out.stat().st_size, 'sources', sha[:16], [str(f.relative_to(root)) for f in files])
