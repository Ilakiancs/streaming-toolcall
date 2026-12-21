"""earlystream_v0: the vLLM plugin as run on the H100 on 2026-12-21 (commit 014cc9f), kept as a server A/B arm. It
builds DeltaFunctionCall, dumps it to a dict and has DeltaToolCall validate it again; earlystream/vllm_plugin.py now
passes the model. Otherwise identical.

Original docstring: earlystream as a vLLM tool parser plugin (vLLM 0.34).

    vllm serve MODEL --enable-auto-tool-choice --tool-parser-plugin earlystream/vllm_plugin.py --tool-call-parser earlystream

Environment: EARLYSTREAM_FORMAT = hermes (default) | qwen3_xml | deepseek_v31 | deepseek_v3 | glm | dsml,
EARLYSTREAM_POLICY = eager (default; streams arguments like vLLM's own parsers) | strict.

The parser sets ``engine_based_streaming``, so vLLM's ``StreamState`` hands it only the new delta instead of
rebuilding ``previous_text + delta`` and ``previous_token_ids + delta_ids`` on every token. End of stream arrives
through ``finish_streaming``. A call that ``eager`` committed early and that then ends unfinished cannot be
withdrawn in the OpenAI delta protocol; the non-streamed path drops it, as ``strict`` does.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from earlystream import formats  # noqa: E402

from vllm.entrypoints.generate.base.protocol import (  # noqa: E402
    DeltaFunctionCall, DeltaMessage, DeltaToolCall, ExtractedToolCallInformation, FunctionCall, ToolCall)
from vllm.renderers.chat_utils import make_tool_call_id  # noqa: E402
from vllm.tool_parsers.abstract_tool_parser import ToolParser, ToolParserManager  # noqa: E402

SPECS = {'hermes': formats.HERMES, 'qwen3_xml': formats.QWEN3_XML,
         'deepseek_v31': formats.DEEPSEEK_V31, 'deepseek_v3': formats.DEEPSEEK_V3,
         'glm': formats.GLM, 'dsml': formats.DSML_SPEC}


def _tool_dicts(tools):
    out = []
    for t in tools or []:
        d = t.model_dump() if hasattr(t, 'model_dump') else dict(t)
        out.append(d)
    return out


@ToolParserManager.register_module('earlystream_v0')
class EarlystreamV0ToolParser(ToolParser):
    engine_based_streaming = True

    def __init__(self, tokenizer, tools=None):
        super().__init__(tokenizer, tools)
        self.spec = SPECS[os.environ.get('EARLYSTREAM_FORMAT', 'hermes')]
        self.policy = os.environ.get('EARLYSTREAM_POLICY', 'eager')
        self._tools = _tool_dicts(tools)
        self._stream = None
        self._ids = {}

    # non-streaming -------------------------------------------------------------
    def extract_tool_calls(self, model_output, request):
        m = formats.parse_any(self.spec, model_output, None, 'strict', self._tools)
        calls = [ToolCall(type='function', function=FunctionCall(name=c.name, arguments=c.arguments))
                 for c in m.calls if c.complete]
        return ExtractedToolCallInformation(tools_called=bool(calls), tool_calls=calls, content=m.content or None)

    # streaming -----------------------------------------------------------------
    def _to_message(self, d):
        if d.empty():
            return None
        merged = {}
        for idx, name, args in d.calls:
            e = merged.setdefault(idx, [None, ''])
            if name is not None:
                e[0] = name
            e[1] += args
        tcs = []
        for idx, (name, args) in merged.items():
            if name is not None:
                self._ids[idx] = make_tool_call_id()
                tcs.append(DeltaToolCall(index=idx, id=self._ids[idx], type='function',
                                         function=DeltaFunctionCall(name=name, arguments=args or None).model_dump(exclude_none=True)))
            elif args:
                tcs.append(DeltaToolCall(index=idx, function=DeltaFunctionCall(arguments=args).model_dump(exclude_none=True)))
        if not (d.content or d.reasoning or tcs):
            return None
        return DeltaMessage(content=d.content or None, reasoning=d.reasoning or None, tool_calls=tcs)

    def extract_tool_calls_streaming(self, previous_text, current_text, delta_text, previous_token_ids,
                                     current_token_ids, delta_token_ids, request):
        if self._stream is None:
            self._stream = formats.make_stream(self.spec, None, self.policy, self._tools)
        return self._to_message(self._stream.feed(delta_text))

    def finish_streaming(self):
        if self._stream is None or self._stream.finished:
            return None
        return self._to_message(self._stream.finish())
