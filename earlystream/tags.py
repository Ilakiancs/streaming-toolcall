"""Tag-delimited tool calls with raw values: GLM (4.5-5.x) and DeepSeek DSML (V3.2, V4, V4.1).

    GLM   <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>       (4.5/4.6 add newlines)
    DSML  <｜DSML｜function_calls>                                  (V4: tool_calls; V4.1: "<｜DSML｜ calls>", and
            <｜DSML｜invoke name="NAME">                             every DSML tag gets a leading space)
              <｜DSML｜parameter name="K" string="true">V</｜DSML｜parameter>
            </｜DSML｜invoke>                                       (or self-closing <｜DSML｜invoke name="NAME"/>)
          </｜DSML｜function_calls>

String values are raw (no escaping); other values are JSON. GLM types come from the tool schema; DSML types from
``string="true|false"``. Marker formats are copied from CanIToolCall's docs/formats/glm.md and deepseek.md.

Where a value ends:
* at the value's own close tag (``</arg_value>``, ``</｜DSML｜parameter>``). Any other marker inside a value is text
  (fixtures ``*-marker-in-arguments``);
* recovery (CanIToolCall recovery contract, rule 1): if the call's close or the next parameter's open appears inside
  a value and the value's own close never follows, the value ends at that marker. Everything after such a marker is
  held, never emitted, until the value's close arrives (it was text) or the stream ends (recover at the marker and
  re-read the held text as markup). If the value's close arrives but the held text contains a value-open marker, the
  close belonged to a later parameter, so recovery applies too.

A call exists once its own close arrives: ``</tool_call>`` (GLM) or ``</｜DSML｜invoke>`` / ``/>`` (DSML; the outer
block may be cut, ``deepseek/v32-truncated-second-parallel-call``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .core import WS, _Builder, _Region, Message
from .xml import coerce, esc, schema_types, value_mode
from .jsonprefix import TypedViable, typed_viable, DeclaredValue, declared_mode

DSML = '｜DSML｜'
DSML_BLOCKS = {'<' + DSML + 'function_calls>': ('<' + DSML, 'function_calls'),
               '<' + DSML + 'tool_calls>': ('<' + DSML, 'tool_calls'),
               '<' + DSML + ' calls>': ('<' + DSML + ' ', 'calls')}


@dataclass(frozen=True)
class TagSpec:
    name: str                    # 'glm' or 'dsml'
    think_open: str = '<think>'
    think_close: str = '</think>'


GLM = TagSpec('glm')
DSML_SPEC = TagSpec('dsml')


class TagStream:
    def __init__(self, spec: TagSpec, generation_prompt: str | None = None, policy: str = 'strict', tools=None,
                 contract: str = 'fallback'):
        assert policy in ('strict', 'eager') and spec.name in ('glm', 'dsml') and contract in ('fallback', 'declared')
        self.spec, self.policy, self.glm, self.contract = spec, policy, spec.name == 'glm', contract
        self.schemas = {t['function']['name']: ((t['function'].get('parameters') or {}).get('properties') or {})
                        for t in (tools or [])}
        self.b = _Builder()
        self.region = _Region()
        self.hold = ''
        self.finished = False
        gp = (generation_prompt or '').rstrip()
        self.mode = 'think' if gp.endswith(spec.think_open) else 'content'
        self.at_output_start = True
        self.P = None                # DSML tag prefix of the open block: '<｜DSML｜' or '<｜DSML｜ '
        self.CALL_OPEN = self.CALL_CLOSE = self.BLOCK_CLOSE = self.PARAM_OPEN = self.VAL_CLOSE = None
        self._set_markers()
        self._reset_call()

    # ------------------------------------------------------------------ API (as core.Stream)
    def feed(self, text: str):
        assert not self.finished
        for ch in text:
            self._char(ch)
        return self.b.take_delta()

    def finish(self):
        assert not self.finished
        while self.mode == 'value' and self.susp is not None:
            self._recover()          # replays held text through _char, which may suspend again
        self.finished = True
        if self.mode in ('content', 'think'):
            for ch in self.hold:
                self._text(ch)
        self.hold = ''
        if self.mode not in ('content', 'think', 'after_call') and self.call_idx is not None:          # eager: committed call never closed
            self.b.set_complete(self.call_idx, False)
        return self.b.take_delta()

    @property
    def msg(self) -> Message:
        return self.b.message()

    # ------------------------------------------------------------------ markers
    def _set_markers(self):
        if self.glm:
            self.CALL_OPEN, self.CALL_CLOSE = '<tool_call>', '</tool_call>'
            self.KEY_OPEN, self.KEY_CLOSE = '<arg_key>', '</arg_key>'
            self.VAL_OPEN, self.VAL_CLOSE = '<arg_value>', '</arg_value>'
            self.PARAM_OPEN = self.KEY_OPEN
        elif self.P:
            P, C = self.P, '</' + self.P[1:]
            self.CALL_OPEN, self.CALL_CLOSE = P + 'invoke name="', C + 'invoke>'
            self.PARAM_OPEN, self.VAL_CLOSE = P + 'parameter name="', C + 'parameter>'
            self.VAL_OPEN = self.PARAM_OPEN
            self.BLOCK_CLOSE = C + self.block_tag + '>'
        # recovery markers inside a value; the value's own close is decisive
        self.VTERMS = [self.VAL_CLOSE, self.CALL_CLOSE, self.PARAM_OPEN] if (self.glm or self.P) else []

    def _text_markers(self):
        s = self.spec
        opens = [self.CALL_OPEN] if self.glm else list(DSML_BLOCKS)
        if self.mode == 'think':
            return [s.think_close] + opens
        if self.mode == 'after_call':
            closes = [self.CALL_CLOSE] if self.glm else [self.CALL_CLOSE, self.BLOCK_CLOSE, self.CALL_OPEN]
            return closes + opens
        return opens + ([s.think_open] if self.at_output_start else [])

    # ------------------------------------------------------------------ dispatch
    def _char(self, ch: str):
        m = self.mode
        if m in ('content', 'think', 'after_call'):
            return self._marked(ch)
        if m == 'glm_name':
            if ch in '<\n':
                self._open_call(''.join(self.buf).strip())
                self._body()
                if ch == '<':
                    self._char(ch)
            else:
                self.buf.append(ch)
            return
        if m == 'until':                      # capture up to a literal, then continue
            self.buf.append(ch)
            if ''.join(self.buf[-len(self.until):]) == self.until:
                text = ''.join(self.buf[:-len(self.until)])
                self.buf = []
                return self.until_then(text)
            return
        if m == 'lit':                         # exact literal(s), no whitespace
            self.hold += ch
            hit = next((x for x in self.lits if self.hold == x), None)
            if hit is not None:
                self.hold = ''
                return self.lit_then(hit)
            if not any(x.startswith(self.hold) for x in self.lits):
                self.hold = ''
                self._malformed()
            return
        if m == 'expect':                      # whitespace, then one of self.lits
            if not self.hold and ch in WS:
                return
            self.mode = 'lit'
            return self._char(ch)
        if m == 'value':
            return self._value_char(ch)

    def _expect(self, lits, then, ws=True):
        self.lits, self.lit_then, self.hold = lits, then, ''
        self.mode = 'expect' if ws else 'lit'

    def _until(self, lit, then):
        self.until, self.until_then, self.buf = lit, then, []
        self.mode = 'until'

    # ------------------------------------------------------------------ text regions
    def _marked(self, ch: str):
        self.hold += ch
        while self.hold:
            ms = self._text_markers()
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
        if self.mode == 'after_call':        # the rest of a malformed call is markup, not content
            return
        self.b.add_text('reasoning' if self.mode == 'think' else 'content', self.region.put(ch))

    def _marker(self, m: str):
        s = self.spec
        was = self.mode
        self.at_output_start = False
        if m == s.think_close:
            self.mode, self.region = 'content', _Region()
        elif m == s.think_open:
            self.mode, self.region = 'think', _Region()
        elif self.glm and m == self.CALL_OPEN:
            if was == 'think':
                self.region = _Region()
            self._reset_call()
            self.buf, self.mode = [], 'glm_name'
        elif self.glm and m == self.CALL_CLOSE:          # outer close of a malformed call: drop it
            self.mode, self.region = 'content', _Region()
        elif m in DSML_BLOCKS:
            if was == 'think':
                self.region = _Region()
            self.P, self.block_tag = DSML_BLOCKS[m]
            self._set_markers()
            self._block()
        elif m == self.CALL_CLOSE:                       # DSML after_call: malformed invoke ended
            self._block()
        elif m == self.CALL_OPEN:                        # DSML after_call: next invoke
            self._invoke_name()
        elif m == self.BLOCK_CLOSE:
            self.mode, self.region = 'content', _Region()

    # ------------------------------------------------------------------ DSML structure
    def _block(self):
        self._reset_call()
        self._expect([self.CALL_OPEN, self.BLOCK_CLOSE], self._block_item)

    def _block_item(self, hit):
        if hit == self.CALL_OPEN:
            return self._invoke_name()
        self.mode, self.region = 'content', _Region()     # block close

    def _invoke_name(self):
        self._reset_call()
        self._until('"', self._invoke_named)

    def _invoke_named(self, name):
        self._expect(['>', '/>'], lambda hit: self._invoke_opened(name.strip(), hit), ws=False)

    def _invoke_opened(self, name, hit):
        self._open_call(name)
        if hit == '/>':
            self._close_args()
            return self._release_and(self._block)
        self._body()

    # ------------------------------------------------------------------ call bodies (both formats)
    def _body(self):
        self._expect([self.PARAM_OPEN, self.CALL_CLOSE], self._body_item)

    def _body_item(self, hit):
        if hit == self.CALL_CLOSE:
            self._close_args()
            return self._release_and(self._after_call)
        if self.glm:
            self._until(self.KEY_CLOSE, lambda key: self._glm_key(key.strip()))
        else:
            self._until('"', self._dsml_key)

    def _glm_key(self, key):
        if not key:
            return self._malformed()
        self._expect([self.VAL_OPEN], lambda _: self._open_value(key, None))

    def _dsml_key(self, key):
        if not key.strip():
            return self._malformed()
        self._expect([' string="true">', ' string="false">'],
                     lambda hit: self._open_value(key.strip(), 'true' in hit), ws=False)

    def _after_call(self):
        if self.glm:
            self.mode, self.region = 'content', _Region()
        else:
            self._block()

    # ------------------------------------------------------------------ calls
    def _reset_call(self):
        self.name = None
        self.ok = True               # declared contract: a value that is not JSON of a declared type spoils the call
        self.args = {}
        self.call_idx = None
        self.n_params = 0
        self.buf = []
        self.susp = None

    def _open_call(self, name):
        """An empty name is parsed like any call, so markup in its values stays text, and dropped at its close."""
        self.name = name
        self.props = self.schemas.get(name, {})
        if self.policy == 'eager' and name:
            self.call_idx = self.b.new_call(name, '{')

    def _close_args(self):
        if self.call_idx is not None:
            self.b.add_args(self.call_idx, '}')

    def _release_and(self, then):
        if not self.ok:
            if self.call_idx is not None:
                self.b.set_complete(self.call_idx, False)
        elif self.call_idx is not None:
            self.b.set_complete(self.call_idx, True)
        elif self.name:
            self.b.new_call(self.name, json.dumps(self.args, ensure_ascii=False), complete=True)
        then()

    def _malformed(self):
        """Not a well-formed call: strict drops it, eager flags it. Skip the rest of it in after_call mode until its
        close (GLM </tool_call>; DSML </invoke>), the next call's open, or the DSML block close. Unlike Qwen XML,
        where text after a malformed call is content, skipped text is dropped: it is the call's markup, and a
        DSML block would otherwise lose every later invoke (eval/fuzz_tags.py P5)."""
        if self.call_idx is not None:
            self.b.set_complete(self.call_idx, False)
        self._reset_call()
        self.hold = ''
        self.mode, self.region = 'after_call', _Region()

    # ------------------------------------------------------------------ values
    def _open_value(self, key, is_string):
        self.key = key
        if is_string is None:                          # GLM: schema decides
            self.types = schema_types(self.props.get(key))
            self.vmode = value_mode(self.types)
        else:                                          # DSML: the string attribute decides
            self.types = {'string'} if is_string else {'object', 'array', 'number', 'integer', 'boolean', 'null'}
            self.vmode = 'str' if is_string else 'typed'
        if self.contract == 'declared' and declared_mode(self.types):
            self.vmode = 'json'                        # streams as its JSON text (jsonprefix.DeclaredValue)
        self.raw = []
        self.tv = TypedViable(self.types) if self.vmode == 'typed' else None
        self.dv = DeclaredValue(self.types) if self.vmode == 'json' else None
        self.vhold = ''
        self.susp = None              # text held after a recovery marker: (marker, [chars])
        self.pend = ''
        self.decided = False
        self.mode = 'value'
        if self.call_idx is not None:
            self.b.add_args(self.call_idx, (', ' if self.n_params else '') + json.dumps(key, ensure_ascii=False) + ': ')
        self.n_params += 1

    def _value_char(self, ch: str):
        if self.susp is not None:
            marker, held = self.susp
            held.append(ch)
            if ''.join(held[-len(self.VAL_OPEN):]) == self.VAL_OPEN:
                return self._recover()                     # a value opened after the marker: the value ended there
            if ''.join(held[-len(self.VAL_CLOSE):]) == self.VAL_CLOSE:
                text = ''.join(held[:-len(self.VAL_CLOSE)])
                if self.VAL_OPEN in text:                  # the close belongs to a later parameter
                    return self._recover(extra=self.VAL_CLOSE)
                self.susp = None
                for c in marker + text:                    # the marker was text after all
                    self._value_release(c)
                return self._close_value()
            return
        self.vhold += ch
        while self.vhold:
            hit = next((t for t in self.VTERMS if self.vhold == t), None)
            if hit == self.VAL_CLOSE:
                self.vhold = ''
                return self._close_value()
            if hit:
                self.vhold = ''
                self.susp = (hit, [])
                if self.call_idx is not None and not self.decided:
                    self._decide_at_suspension(hit)
                return
            if any(t.startswith(self.vhold) for t in self.VTERMS):
                return
            c, self.vhold = self.vhold[0], self.vhold[1:]
            self._value_release(c)

    def _decide_at_suspension(self, marker):
        """The value either ends here (recovery: raw so far) or goes on with the marker as text (raw + marker + ...).
        If both are strings, the string is decided now."""
        raw = ''.join(self.raw)
        if self.vmode == 'str':
            self.decided = True
            self.b.add_args(self.call_idx, '"')
        elif self.vmode == 'strnull':
            if self.pend not in ('null', 'None'):        # 'nu' + marker cannot become null either
                self.decided = True
                self.b.add_args(self.call_idx, '"' + esc(self.pend))
        elif self.vmode == 'typed':
            if isinstance(coerce(raw, self.types), str) and not typed_viable(raw + marker, self.types):
                self.vmode, self.decided = 'str', True
                self.b.add_args(self.call_idx, '"' + esc(raw))

    def _recover(self, extra=''):
        """End the value at the held recovery marker and re-read everything after it as markup."""
        marker, held = self.susp
        self.susp = None
        replay = marker + ''.join(held) + extra
        self._close_value(then=False)
        if marker == self.CALL_CLOSE:
            self._close_args()
            self._release_and(self._after_call)
            replay = replay[len(marker):]
        else:
            self._body()
        for c in replay:
            self._char(c)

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
            # no continuation can coerce it any more: the value is its raw text (coerce falls back to it), so it
            # streams as a string from here on
            self.vmode, self.decided = 'str', True
            self.b.add_args(self.call_idx, '"' + esc(''.join(self.raw)))
            return
        if self.call_idx is None:
            return
        if self.vmode == 'strnull' and not self.decided:
            self.pend += c
            if any(n.startswith(self.pend) for n in ('null', 'None')):
                return
            self.decided = True
            self.b.add_args(self.call_idx, '"' + esc(self.pend))
            return
        if not self.decided:
            self.decided = True
            self.b.add_args(self.call_idx, '"')
        self.b.add_args(self.call_idx, esc(c))

    def _close_value(self, then=True):
        raw = ''.join(self.raw)
        if self.vmode == 'json':
            ok, v, tail = self.dv.close()
            if tail and self.call_idx is not None:
                self.b.add_args(self.call_idx, tail)
            self.args[self.key] = v
            self.ok = self.ok and ok
            if then:
                self._body()
            return
        if self.vmode == 'typed' and self.types != {'string'}:
            v = coerce(raw, self.types)
        elif self.vmode == 'strnull':
            v = coerce(raw, self.types)
        else:
            v = raw
        self.args[self.key] = v
        if self.call_idx is not None:
            if self.vmode == 'typed' or (self.vmode == 'strnull' and not self.decided):
                self.b.add_args(self.call_idx, json.dumps(v, ensure_ascii=False))
            elif not self.decided:
                self.b.add_args(self.call_idx, '""')
            else:
                self.b.add_args(self.call_idx, '"')
        if then:
            self._body()
