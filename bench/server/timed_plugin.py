"""vLLM --tool-parser-plugin for the in-server A/B: registers earlystream and times vLLM's whole per-delta parse step.

DelegatingParser.parse_delta is wrapped, so the cost counted includes vLLM's own per-delta bookkeeping (StreamState
copies of previous_text and previous_token_ids for non-engine parsers), not only the tool parser. The same file is
loaded on the hermes and earlystream servers. Totals are written to $PARSER_STATS every 0.25 s by a daemon thread."""
import json, os, sys, threading, time
from pathlib import Path

sys.path.insert(0, os.environ.get('EARLYSTREAM_ROOT', str(Path(__file__).resolve().parents[2])))
import earlystream.vllm_plugin  # noqa: E402,F401  registers 'earlystream'
from vllm.parser.abstract_parser import DelegatingParser  # noqa: E402

STATS = Path(os.environ.get('PARSER_STATS', '/tmp/parser-stats.json'))
_s = dict(calls=0, seconds=0.0, max_s=0.0, over_1ms=0, over_10ms=0, pid=os.getpid())
_orig = DelegatingParser.parse_delta


def parse_delta(self, *a, **k):
    t = time.perf_counter()
    try:
        return _orig(self, *a, **k)
    finally:
        dt = time.perf_counter() - t
        _s['calls'] += 1
        _s['seconds'] += dt
        _s['over_1ms'] += dt > 1e-3
        _s['over_10ms'] += dt > 1e-2
        if dt > _s['max_s']:
            _s['max_s'] = dt


DelegatingParser.parse_delta = parse_delta


def _write():
    tmp = STATS.with_suffix('.tmp')
    tmp.write_text(json.dumps(_s))
    os.replace(tmp, STATS)


def _writer():
    while True:
        time.sleep(0.25)
        _write()


_write()
threading.Thread(target=_writer, daemon=True, name='parser-stats').start()
