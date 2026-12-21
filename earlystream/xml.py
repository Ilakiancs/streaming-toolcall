"""Qwen3 XML tool calls (Qwen3-Coder, Qwen3.5+): raw parameter values, schema-driven types.

    <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>

Values are raw text (no escaping), so the parser decides where a value ends by lookahead:

* a value ends at ``</parameter>`` (one preceding newline is markup) only when what follows, after at most one
  newline, is ``<parameter=`` or ``</function>``; inline ``</parameter> and ...`` is text;
* recovery (CanIToolCall recovery contract, rule 1): an unclosed value also ends at a newline followed by
  ``<parameter=`` or ``</function>``.

Each rule is a fixed string, so the text that might still be a terminator is the longest suffix that is a prefix
of one of them, at most 26 characters. Everything before that suffix is released at once.

Types come from the tool's JSON schema. Under ``eager`` a string parameter streams its JSON-escaped characters as
they arrive (escaping is per character, so it is prefix-stable). A string-or-null parameter waits only while the
raw value is still a prefix of ``null``/``None``. Any other type is coerced and emitted when its value ends. A call
exists once ``</tool_call>`` arrives (``llamacpp-q35-reasoning-then-call-cut-before-outer-close`` expects a call
that is cut after ``</function>`` to be dropped).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .core import WS, _Builder, _Region, Message
from .jsonprefix import TypedViable, DeclaredValue, declared_mode

PARAM_OPEN, FUNC_OPEN, FUNC_CLOSE, PARAM_CLOSE = '<parameter=', '<function=', '</function>', '</parameter>'
TERMINATORS = [a + PARAM_CLOSE + b + c for a in ('', '\n') for b in ('', '\n') for c in (PARAM_OPEN, FUNC_CLOSE)] \
    + ['\n' + PARAM_OPEN, '\n' + FUNC_CLOSE]
NULLS = ('null', 'None')
import re as _re
_INT = _re.compile(r'[+-]?\d+')
_NUM = _re.compile(r'[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?')
PY_LITERALS = {'True': 'true', 'False': 'false', 'None': 'null'}


@dataclass(frozen=True)
class XmlSpec:
    name: str = 'qwen3-xml'
    call_open: str = '<tool_call>'
    call_close: str = '</tool_call>'
    think_open: str = '<think>'
    think_close: str = '</think>'


def schema_types(schema) -> set[str]:
    if not isinstance(schema, dict):
        return set()
    t = schema.get('type')
    out = {t} if isinstance(t, str) else set(t) if isinstance(t, list) else set()
    for k in ('anyOf', 'oneOf'):
        for s in schema.get(k) or []:
            out |= schema_types(s)
    return out


def _fits(v, types):
    return (('integer' in types and isinstance(v, int) and not isinstance(v, bool))
            or ('number' in types and isinstance(v, (int, float)) and not isinstance(v, bool))
            or ('boolean' in types and isinstance(v, bool))
            or ('object' in types and isinstance(v, dict))
            or ('array' in types and isinstance(v, list))
            or ('null' in types and v is None))


def coerce(raw: str, types: set[str]):
    if 'null' in types and raw in NULLS:
        return None
    if types - {'string', 'null'}:
        t = raw.strip()
        try:
            v = json.loads(PY_LITERALS.get(t, t))
            if _fits(v, types):
                return v
        except (json.JSONDecodeError, ValueError):
            pass
        # Numbers JSON rejects but the schema makes unambiguous: leading zeros ("00"), ".5", "+3".
        # Found on held-out Qwen3.5 output (minute = 00 with "type": "integer").
        if 'integer' in types and _INT.fullmatch(t):
            return int(t)
        if 'number' in types and _NUM.fullmatch(t):
            f = float(t)
            return int(f) if f.is_integer() and 'e' not in t.lower() and '.' not in t else f
    return raw


def value_mode(types: set[str]) -> str:
    if not types or types == {'string'}:
        return 'str'
    if types == {'string', 'null'}:
        return 'strnull'
    return 'typed'


def esc(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)[1:-1]


class XmlStream:
    def __init__(self, spec: XmlSpec, generation_prompt: str | None = None, policy: str = 'strict', tools=None,
                 contract: str = 'fallback'):
        assert policy in ('strict', 'eager') and contract in ('fallback', 'declared')
        self.spec, self.policy, self.contract = spec, policy, contract
        self.schemas = {t['function']['name']: ((t['function'].get('parameters') or {}).get('properties') or {})
                        for t in (tools or [])}
        self.b = _Builder()
        self.region = _Region()
        self.hold = ''
        self.finished = False
        gp = (generation_prompt or '').rstrip()
        self.mode = 'think' if gp.endswith(spec.think_open) else 'content'
        self.at_output_start = True
        self._reset_call()

    # ------------------------------------------------------------------ API (as core.Stream)
    def feed(self, text: str):
        assert not self.finished
        for ch in text:
            self._char(ch)
        return self.b.take_delta()

    def finish(self):
        assert not self.finished
        self.finished = True
        if self.mode in ('content', 'think', 'after_call'):
            for ch in self.hold:
                self._text(ch)
            self.hold = ''
        elif self.call_idx is not None:          # eager: committed call never reached </tool_call>
            self.b.set_complete(self.call_idx, False)
        return self.b.take_delta()

    @property
    def msg(self) -> Message:
        return self.b.message()

    # ------------------------------------------------------------------ text regions
    def _markers(self):
        s = self.spec
        if self.mode == 'think':
            return [s.think_close, s.call_open, FUNC_OPEN]
        if self.mode == 'after_call':
            return [s.call_close, s.call_open, FUNC_OPEN]
        ms = [s.call_open, FUNC_OPEN]
        if self.at_output_start:
            ms.append(s.think_open)
        return ms

    def _char(self, ch: str):
        m = self.mode
        if m in ('content', 'think', 'after_call'):
            return self._marked(ch)
        if m == 'pre_func':                  # after <tool_call>: whitespace, then <function=
            return self._expect(ch, [FUNC_OPEN])
        if m == 'name':
            if ch == '>':
                self._open_function(''.join(self.name_buf).strip())
            else:
                self.name_buf.append(ch)
            return
        if m == 'body':                      # between parameters
            return self._expect(ch, [PARAM_OPEN, FUNC_CLOSE])
        if m == 'key':
            if ch == '>':
                self._open_param(''.join(self.key_buf).strip())
            else:
                self.key_buf.append(ch)
            return
        if m == 'value':
            return self._value_char(ch)
        if m == 'post_func':                 # after </function>: whitespace, then </tool_call>
            return self._expect(ch, [self.spec.call_close])

    def _marked(self, ch: str):
        self.hold += ch
        while self.hold:
            ms = self._markers()
            hit = next((m for m in ms if self.hold == m), None)
            if hit:
                self.hold = ''
                return self._marker(hit)
            if any(m.startswith(self.hold) for m in ms):
                return
            c, self.hold = self.hold[0], self.hold[1:]
            self._text(c)

    def _text(self, ch: str):
        if ch not in WS:
            self.at_output_start = False
        if self.mode == 'after_call':        # text after </function> without </tool_call>: back to content
            self.mode = 'content'
        self.b.add_text('reasoning' if self.mode == 'think' else 'content', self.region.put(ch))

    def _marker(self, m: str):
        s = self.spec
        self.at_output_start = False
        if m == s.think_close:
            self.mode, self.region = 'content', _Region()
        elif m == s.think_open:
            self.mode, self.region = 'think', _Region()
        elif m == s.call_open:
            if self.mode == 'think':
                self.region = _Region()
            self._reset_call()
            self.mode = 'pre_func'
        elif m == FUNC_OPEN:
            if self.mode == 'think':
                self.region = _Region()
            self._reset_call()
            self.mode = 'name'
        elif m == s.call_close:              # after_call: the outer close of a malformed call; drop it
            self.mode, self.region = 'content', _Region()

    def _expect(self, ch: str, markers: list[str]):
        """Whitespace, then one of `markers`; anything else makes the call malformed."""
        if not self.hold and ch in WS:
            return
        self.hold += ch
        hit = next((m for m in markers if self.hold == m), None)
        if hit:
            self.hold = ''
            if hit == FUNC_OPEN:
                self.mode = 'name'
            elif hit == PARAM_OPEN:
                self._begin_key()
            elif hit == FUNC_CLOSE:
                self._close_function()
            else:                            # call_close
                self._release_call()
                self.mode, self.region = 'content', _Region()
            return
        if not any(m.startswith(self.hold) for m in markers):
            self._malformed()

    # ------------------------------------------------------------------ calls
    def _reset_call(self):
        self.name = None
        self.name_buf = []
        self.key_buf = []
        self.args = {}
        self.ok = True
        self.call_idx = None
        self.n_params = 0
        self.func_closed = False
        self.call_had_open = False

    def _open_function(self, name: str):
        if not name:
            return self._malformed()
        self.name = name
        self.props = self.schemas.get(name, {})
        self.mode = 'body'
        if self.policy == 'eager':
            self.call_idx = self.b.new_call(name, '{')

    def _begin_key(self):
        self.key_buf = []
        self.mode = 'key'

    def _open_param(self, key: str):
        if not key:
            return self._malformed()
        self.key = key
        types = schema_types(self.props.get(key))
        self.vmode = value_mode(types)
        if self.contract == 'declared' and declared_mode(types):
            self.vmode = 'json'              # streams as its JSON text (jsonprefix.DeclaredValue)
        self.raw = []                        # released value characters
        self.tv = TypedViable(types) if self.vmode == 'typed' else None
        self.dv = DeclaredValue(types) if self.vmode == 'json' else None
        self.vstarted = False                # first character seen (one leading newline is markup)
        self.pend = ''                       # strnull: text held while it could still be null
        self.decided = False
        self.vhold = ''
        self.mode = 'value'
        if self.call_idx is not None:
            self.b.add_args(self.call_idx, (', ' if self.n_params else '') + json.dumps(key, ensure_ascii=False) + ': ')
        self.n_params += 1

    def _value_char(self, ch: str):
        if not self.vstarted:
            self.vstarted = True
            if ch == '\n':
                return
        self.vhold += ch
        while self.vhold:
            hit = next((t for t in TERMINATORS if self.vhold == t), None)
            if hit:
                self.vhold = ''
                return self._close_param(hit)
            if any(t.startswith(self.vhold) for t in TERMINATORS):
                return
            c, self.vhold = self.vhold[0], self.vhold[1:]
            self._value_release(c)

    def _value_release(self, c: str):
        self.raw.append(c)
        if self.vmode == 'json':
            out = self.dv.feed(c)
            if out and self.call_idx is not None:
                self.b.add_args(self.call_idx, out)
            return
        if self.vmode == 'typed':
            if self.tv.feed(c) or self.call_idx is None:
                return
            # no continuation can coerce it any more: coerce returns the raw text, so it streams as a string
            self.vmode, self.decided = 'str', True
            self.b.add_args(self.call_idx, '"' + esc(''.join(self.raw)))
            return
        if self.call_idx is None:
            return
        if self.vmode == 'strnull' and not self.decided:
            self.pend += c
            if any(n.startswith(self.pend) for n in NULLS):
                return
            self.decided = True
            self.b.add_args(self.call_idx, '"' + esc(self.pend))
            return
        if not self.decided:
            self.decided = True
            self.b.add_args(self.call_idx, '"')
        self.b.add_args(self.call_idx, esc(c))

    def _close_param(self, terminator: str):
        raw = ''.join(self.raw)
        if self.vmode == 'json':
            ok, v, tail = self.dv.close()
            if tail and self.call_idx is not None:
                self.b.add_args(self.call_idx, tail)
            self.args[self.key] = v
            self.ok = self.ok and ok             # not JSON of a declared type: the call is malformed
            if terminator.endswith(PARAM_OPEN):
                self._begin_key()
            else:
                self._close_function()
            return
        v = coerce(raw, schema_types(self.props.get(self.key)))
        self.args[self.key] = v
        if self.call_idx is not None:
            if self.vmode == 'typed' or (self.vmode == 'strnull' and not self.decided):
                self.b.add_args(self.call_idx, json.dumps(v, ensure_ascii=False))
            elif not self.decided:            # empty string value
                self.b.add_args(self.call_idx, '""')
            else:
                self.b.add_args(self.call_idx, '"')
        if terminator.endswith(PARAM_OPEN):
            self._begin_key()
        else:
            self._close_function()

    def _close_function(self):
        self.func_closed = True
        if self.call_idx is not None:
            self.b.add_args(self.call_idx, '}')
        self.mode = 'post_func'

    def _release_call(self):
        if not self.func_closed or not self.ok:
            if self.call_idx is not None:
                self.b.set_complete(self.call_idx, False)
        elif self.call_idx is not None:
            self.b.set_complete(self.call_idx, True)
        else:
            self.b.new_call(self.name, json.dumps(self.args, ensure_ascii=False), complete=True)
        self._reset_call()

    def _malformed(self):
        """Not a well-formed call: strict drops it, eager flags it; resume scanning in after_call mode so a
        later </tool_call> is consumed and later text is content."""
        if self.call_idx is not None:
            self.b.set_complete(self.call_idx, False)
        self._reset_call()
        self.hold = ''
        self.mode, self.region = 'after_call', _Region()
