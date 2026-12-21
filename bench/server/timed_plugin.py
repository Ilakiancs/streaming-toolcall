"""vLLM --tool-parser-plugin for the in-server A/B. One server, three arms chosen per request.

    --tool-call-parser ab_switch, and each request sends chat_template_kwargs {"parser_arm": ARM}:
      passthrough  engine-based no-op tool parser (text through as content): the floor of vLLM's parse path
      hermes       vLLM's Hermes2ProToolParser
      earlystream  earlystream/vllm_plugin.py (EARLYSTREAM_POLICY, default eager)
      earlystream_v0  bench/server/vllm_plugin_v0.py, the plugin as run on the H100 on 2026-12-21
The prompt is unaffected: vLLM drops chat_template_kwargs the template does not use before rendering, but the parser
receives them unfiltered. DelegatingParser.parse_delta is timed per arm, so the cost counted includes vLLM's own
per-delta bookkeeping (StreamState copies for non-engine parsers). Totals go to $PARSER_STATS every 0.25 s."""
import json, os, sys, threading, time
from pathlib import Path

sys.path.insert(0, os.environ.get('EARLYSTREAM_ROOT', str(Path(__file__).resolve().parents[2])))
from earlystream.vllm_plugin import EarlystreamToolParser  # noqa: E402  (also registers 'earlystream')
from bench.server.vllm_plugin_v0 import EarlystreamV0ToolParser  # noqa: E402  (the plugin as run on 2026-12-21)
from vllm.entrypoints.generate.base.protocol import DeltaMessage, ExtractedToolCallInformation  # noqa: E402
from vllm.parser.abstract_parser import DelegatingParser  # noqa: E402
from vllm.tool_parsers.abstract_tool_parser import ToolParser, ToolParserManager  # noqa: E402
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser  # noqa: E402

ARMS = ('passthrough', 'hermes', 'earlystream', 'earlystream_v0')
STATS = Path(os.environ.get('PARSER_STATS', '/tmp/parser-stats.json'))
_s = {a: dict(calls=0, seconds=0.0, max_s=0.0, over_1ms=0, over_10ms=0, parsers=0) for a in ARMS + ('unknown',)}
_s['pid'] = os.getpid()
_current_arm = ['unknown']


class PassthroughToolParser(ToolParser):
    engine_based_streaming = True

    def extract_tool_calls(self, model_output, request):
        return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)

    def extract_tool_calls_streaming(self, previous_text, current_text, delta_text, *a, **k):
        return DeltaMessage(content=delta_text) if delta_text else None


@ToolParserManager.register_module('ab_switch')
class SwitchToolParser(ToolParser):
    """Constructing it returns the chosen arm's parser itself, so vLLM talks to the real object (no forwarding)."""

    def __new__(cls, tokenizer, tools=None, *a, **k):
        arm = _current_arm[0]
        # No arm (vLLM's startup tokenizer check, or a request without parser_arm): Hermes, counted under 'unknown'.
        impl = {'passthrough': PassthroughToolParser, 'earlystream': EarlystreamToolParser,
                'earlystream_v0': EarlystreamV0ToolParser}.get(arm, Hermes2ProToolParser)
        return impl(tokenizer, tools)


_orig_init = DelegatingParser.__init__
_orig_parse_delta = DelegatingParser.parse_delta


def __init__(self, *a, **k):
    arm = ((k.get('chat_template_kwargs') or {}).get('parser_arm')) or 'unknown'
    _current_arm[0] = arm          # read by SwitchToolParser.__new__ during the original __init__ (synchronous)
    try:
        _orig_init(self, *a, **k)
    finally:
        _current_arm[0] = 'unknown'
    self._ab_arm = arm if arm in _s else 'unknown'
    _s[self._ab_arm]['parsers'] += 1


def parse_delta(self, *a, **k):
    t = time.perf_counter()
    try:
        return _orig_parse_delta(self, *a, **k)
    finally:
        dt = time.perf_counter() - t
        st = _s[getattr(self, '_ab_arm', 'unknown')]
        st['calls'] += 1
        st['seconds'] += dt
        st['over_1ms'] += dt > 1e-3
        st['over_10ms'] += dt > 1e-2
        if dt > st['max_s']:
            st['max_s'] = dt


DelegatingParser.__init__ = __init__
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
