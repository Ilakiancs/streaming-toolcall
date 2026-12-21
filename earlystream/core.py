"""Earliest-sound streaming of tool-call output, driven by a small format spec.

The parser reads text one character at a time, so its state after any prefix
depends on that prefix alone: chunk boundaries cannot change the result. It
emits a piece of output only once every allowed completion of the prefix agrees
on it, under the chosen policy:

* ``strict``: an unfinished or malformed call is not a call (CanIToolCall's recovery
  contract). A call is released, whole, when its own close marker arrives.
* ``eager``: a call is committed once its name is complete, and its argument text is
  streamed as it arrives. A call that ends unfinished or malformed is kept and flagged
  ``complete=False``; nothing already sent is retracted.

The non-streaming parse is the same machine run over the whole text, so the streamed
result equals the non-streamed one for every chunking. Work per character is O(1)
amortised (plus marker-length terms), so a stream costs time linear in its length.
"""
from __future__ import annotations

import json

from .jsonprefix import JsonPrefix
from dataclasses import dataclass, field

WS = ' \t\r\n'


@dataclass(frozen=True)
class Spec:
    name: str
    call_open: str | None = None
    call_close: str | None = None
    section_open: str | None = None
    section_close: str | None = None
    think_open: str | None = None
    think_close: str | None = None
    # Call body layout between call_open and call_close:
    #   'json'      {"name": ..., "arguments": {...}}          (Hermes)
    #   'name_sep'  NAME <sep> {json}                          (DeepSeek V3.1)
    #   'type_sep'  TYPE <sep> NAME \n```json\n {json} \n```    (DeepSeek V3)
    body: str = 'json'
    name_sep: str | None = None
    # Llama JSON: output is one call object (or `;`-separated objects) or plain content.
    whole_json: bool = False
    whole_prefix: str | None = None   # also starts a call after prose; the call runs to the end
    keep_ws_before_call: bool = False


@dataclass
class Call:
    name: str
    arguments: str
    complete: bool = True


@dataclass
class Message:
    content: str = ''
    reasoning: str = ''
    calls: list[Call] = field(default_factory=list)

    def copy(self) -> 'Message':
        return Message(self.content, self.reasoning, [Call(c.name, c.arguments, c.complete) for c in self.calls])


@dataclass
class Delta:
    """What became known during one feed() call (OpenAI-style)."""
    content: str = ''
    reasoning: str = ''
    calls: list[tuple[int, str | None, str]] = field(default_factory=list)   # (index, name if new, argument text)
    completed: list[int] = field(default_factory=list)
    incomplete: list[int] = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.content or self.reasoning or self.calls or self.completed or self.incomplete)


class _Builder:
    """Append-only message; fields are kept as part lists so appends are O(1)."""

    def __init__(self):
        self.content, self.reasoning = [], []
        self.calls = []                 # [name, [arg parts], complete]
        self.delta = Delta()

    def add_text(self, kind: str, s: str):
        if not s:
            return
        (self.content if kind == 'content' else self.reasoning).append(s)
        if kind == 'content':
            self.delta.content += s
        else:
            self.delta.reasoning += s

    def new_call(self, name: str, args: str = '', complete: bool = False) -> int:
        self.calls.append([name, [args] if args else [], complete])
        i = len(self.calls) - 1
        self.delta.calls.append((i, name, args))
        if complete:
            self.delta.completed.append(i)
        return i

    def add_args(self, i: int, s: str):
        if s:
            self.calls[i][1].append(s)
            self.delta.calls.append((i, None, s))

    def set_complete(self, i: int, ok: bool):
        self.calls[i][2] = ok
        (self.delta.completed if ok else self.delta.incomplete).append(i)

    def take_delta(self) -> Delta:
        d, self.delta = self.delta, Delta()
        return d

    def message(self) -> Message:
        return Message(''.join(self.content), ''.join(self.reasoning),
                       [Call(n, ''.join(a), c) for n, a, c in self.calls])


class _Region:
    """Free text (content or reasoning) with leading and trailing whitespace removed,
    released as early as that allows: trailing whitespace waits for a non-space."""

    __slots__ = ('started', 'pending_ws')

    def __init__(self):
        self.started = False
        self.pending_ws = ''

    def put(self, ch: str) -> str:
        if ch in WS:
            if self.started:
                self.pending_ws += ch          # bounded by the whitespace run
            return ''
        out = self.pending_ws + ch
        self.pending_ws = ''
        self.started = True
        return out


_BAD_KEY = object()


class _Json:
    """Lexical JSON state plus depth-1 key tracking (for {"name":..., "arguments":...})."""

    __slots__ = ('depth', 'in_str', 'esc', 'done', 'key_state', 'key', 'buf', 'val_start_depth', 'val_kind')

    def __init__(self):
        self.depth = 0
        self.in_str = self.esc = self.done = False
        self.key_state = 'key?'          # key? -> key -> colon -> value
        self.key = None
        self.buf = []                    # characters of the current depth-1 key or string value
        self.val_kind = None             # 'obj', 'str', 'other' for the current depth-1 value

    def step(self, ch: str):
        """Advance by one character. Returns an event or None:
        ('key', k) | ('str_value', key, text) | ('value_open', key) | ('value_close', key)."""
        ev = None
        if self.in_str:
            if self.esc:
                self.esc = False
            elif ch == '\\':
                self.esc = True
            elif ch == '"':
                self.in_str = False
                if self.depth == 1 and self.key_state == 'key':
                    try:
                        self.key = json.loads('"' + ''.join(self.buf) + '"')
                    except json.JSONDecodeError:      # raw control character or bad escape: matches no key,
                        self.key = _BAD_KEY           # and the body cannot parse at the close either
                    self.key_state = 'colon'
                    return ('key', self.key)
                if self.depth == 1 and self.key_state == 'value' and self.val_kind == 'str':
                    return ('str_value', self.key, '"' + ''.join(self.buf) + '"')
                return None
            if self.depth == 1 and (self.key_state == 'key' or (self.key_state == 'value' and self.val_kind == 'str')):
                self.buf.append(ch)
            return None
        if ch == '"':
            self.in_str = True
            if self.depth == 1 and self.key_state == 'key?':
                self.key_state, self.buf = 'key', []
            elif self.depth == 1 and self.key_state == 'value' and self.val_kind is None:
                self.val_kind, self.buf = 'str', []
        elif ch in '{[':
            self.depth += 1
            if self.depth == 2 and self.key_state == 'value' and self.val_kind is None:
                self.val_kind = 'obj' if ch == '{' else 'other'
                ev = ('value_open', self.key)
        elif ch in '}]':
            self.depth -= 1
            if self.depth == 1 and self.key_state == 'value' and self.val_kind in ('obj', 'other'):
                ev = ('value_close', self.key)
            if self.depth == 0:
                self.done = True
        elif ch == ':' and self.depth == 1 and self.key_state == 'colon':
            self.key_state, self.val_kind = 'value', None
        elif ch == ',' and self.depth == 1:
            self.key_state, self.key, self.val_kind = 'key?', None, None
        elif self.depth == 1 and self.key_state == 'value' and self.val_kind is None and ch not in WS:
            self.val_kind = 'other'
        return ev


class Stream:
    def __init__(self, spec: Spec, generation_prompt: str | None = None, policy: str = 'strict'):
        assert policy in ('strict', 'eager')
        self.spec, self.policy = spec, policy
        self.b = _Builder()
        self.hold = ''
        self.region = _Region()
        self.finished = False
        gp = (generation_prompt or '').rstrip()
        if spec.whole_json:
            self.mode = 'whole_start'
        elif spec.think_open and spec.think_close and gp.endswith(spec.think_open):
            self.mode = 'think'
        else:
            self.mode = 'content'
        self.at_output_start = True
        self.in_section = False
        self.whole = []
        self.maxlen = max([len(m) for m in (spec.call_close, spec.name_sep) if m] + [1])
        self._reset_call()

    # ------------------------------------------------------------------ public API
    def feed(self, text: str) -> Delta:
        assert not self.finished
        for ch in text:
            self._char(ch)
        return self.b.take_delta()

    def finish(self) -> Delta:
        assert not self.finished
        self.finished = True
        if self.mode in ('content', 'think', 'section'):
            for ch in self.hold:
                self._text(ch)
            self.hold = ''
        elif self.mode == 'call':
            if self.call_idx is not None:          # eager: committed call ends unfinished
                self.b.set_complete(self.call_idx, False)
        elif self.mode == 'whole_json':
            self._finish_whole()
        return self.b.take_delta()

    @property
    def msg(self) -> Message:
        return self.b.message()

    # ------------------------------------------------------------------ text regions
    def _char(self, ch: str):
        if self.mode == 'whole_start':
            if ch in WS:
                self.whole.append(ch)
                return
            if ch == '{' or (self.spec.whole_prefix and self.spec.whole_prefix.startswith(ch)):
                self.mode = 'whole_json'
                self._whole_reset()
            else:
                self.mode, self.whole = 'content', []
        if self.mode == 'whole_json':
            self.whole.append(ch)
            self._whole_step(ch)
            return
        if self.mode == 'whole_text':
            self.b.add_text('content', self.region.put(ch))
            return
        if self.mode == 'call':
            self._call_char(ch)
            return
        self.hold += ch                            # bounded by the longest marker
        while self.hold:
            ms = self._markers()
            hit = next((m for m in ms if self.hold == m), None)
            if hit:
                self.hold = ''
                self._marker(hit)
                return
            if any(m.startswith(self.hold) for m in ms):
                if (self.spec.keep_ws_before_call and self.region.pending_ws and self.hold[0] not in WS
                        and all(m == self.spec.whole_prefix for m in ms if m.startswith(self.hold))):
                    # every marker this hold can become keeps the whitespace before it, and if the hold turns
                    # out to be text the whitespace is inside the text: it is decided now
                    self.b.add_text('content', self.region.pending_ws)
                    self.region.pending_ws = ''
                return
            c, self.hold = self.hold[0], self.hold[1:]
            self._text(c)

    def _markers(self):
        s = self.spec
        if self.mode == 'think':
            return [s.think_close]
        if self.mode == 'section':
            return [m for m in (s.call_open, s.section_close) if m]
        ms = [m for m in (s.call_open, s.section_open) if m]
        if s.whole_json and s.whole_prefix:
            ms.append(s.whole_prefix)
        if s.think_open and s.think_close and self.at_output_start:
            ms.append(s.think_open)
        return ms

    def _text(self, ch: str):
        if ch not in WS:
            self.at_output_start = False
        if self.mode == 'section':
            return                                 # text between calls in a section is not content
        self.b.add_text('reasoning' if self.mode == 'think' else 'content', self.region.put(ch))

    def _marker(self, m: str):
        s = self.spec
        self.at_output_start = False
        if self.mode == 'think' and m == s.think_close:
            self.mode, self.region = 'content', _Region()
        elif self.mode == 'content' and m == s.think_open:
            self.mode, self.region = 'think', _Region()
        elif m == s.section_open:
            self.mode, self.in_section = 'section', True
        elif m == s.section_close:
            self.mode, self.in_section, self.region = 'content', False, _Region()
        elif m == s.call_open:
            self.mode = 'call'
            self._reset_call()
        elif s.whole_json and m == s.whole_prefix:
            if s.keep_ws_before_call and self.region.pending_ws:
                self.b.add_text('content', self.region.pending_ws)
                self.region.pending_ws = ''
            self.mode, self.whole = 'whole_json', list(m)
            self._whole_reset()

    # ------------------------------------------------------------------ calls
    def _reset_call(self):
        self.body = []                   # all characters of the call body
        self.tail = ''                   # last `maxlen` characters, for marker checks
        self.j = None                    # _Json once the argument/body JSON has started
        self.sep_at = None               # body index just after name_sep
        self.name = None
        self.name_buf = []
        self.call_idx = None             # eager: index of the committed call
        self.args_buf = []               # eager: argument text not yet sent (before the name is known)
        self.args_hold = ''              # eager: possible close-marker prefix outside strings
        self.in_args = False
        self.args_span = [None, None]    # body indices of the argument JSON value

    def _call_char(self, ch: str):
        s = self.spec
        i = len(self.body)
        self.body.append(ch)
        self.tail = (self.tail + ch)[-self.maxlen:]
        j = self.j
        if j is not None and not j.done:
            in_str_before = j.in_str
            ev = j.step(ch)
            self._json_event(ev, ch, i, in_str_before)
        elif j is None and ch == '{' and self._json_may_start():
            self.j = j = _Json()
            j.step(ch)
            if s.body != 'json':
                self.args_span[0] = i
                self._args_start()
                self._args_char(ch, False)
        else:
            self._pre_json_char(ch)
        if not (self.j and self.j.in_str) and s.call_close and self.tail.endswith(s.call_close):
            del self.body[-len(s.call_close):]
            self._close_call()

    def _json_may_start(self) -> bool:
        s = self.spec
        if s.body == 'json':
            return True
        if self.sep_at is None:
            return False
        return s.body == 'name_sep' or self.name is not None

    def _pre_json_char(self, ch: str):
        """Characters before the JSON value: the name and separators."""
        s = self.spec
        if s.body == 'json':
            return
        if self.sep_at is None:
            if self.tail.endswith(s.name_sep):
                self.sep_at = len(self.body)
                if s.body == 'name_sep':
                    raw = ''.join(self.body[:-len(s.name_sep)]).strip()
                    self._commit_name(raw)
            return
        if s.body == 'type_sep' and self.name is None:
            if ch == '\n':
                self._commit_name(''.join(self.name_buf).strip())
            else:
                self.name_buf.append(ch)

    def _commit_name(self, name: str):
        if not name:
            return
        self.name = name
        if self.policy == 'eager' and self.call_idx is None:
            self.call_idx = self.b.new_call(name)
            if self.args_buf:
                self.b.add_args(self.call_idx, ''.join(self.args_buf))
                self.args_buf = []

    def _json_event(self, ev, ch, i, in_str_before):
        s = self.spec
        if s.body != 'json':
            self._args_char(ch, in_str_before or self.j.in_str)
            if self.j.done:
                self.args_span[1] = i + 1
                self._args_flush()
            return
        # Hermes: name and arguments live inside the JSON object
        if self.in_args:
            self._args_char(ch, in_str_before or self.j.in_str)
        if ev is None:
            return
        kind = ev[0]
        if kind == 'str_value' and ev[1] == 'name' and self.name is None:
            try:
                name = json.loads(ev[2])
            except json.JSONDecodeError:              # not a valid JSON string: the call is malformed at its close
                return
            self._commit_name(name)
        elif kind == 'value_open' and ev[1] == 'arguments' and self.j.val_kind == 'obj':
            self.in_args = True
            self.args_span[0] = i
            self._args_start()
            self._args_char(ch, False)
        elif kind == 'value_close' and ev[1] == 'arguments' and self.in_args:
            self.in_args = False
            self.args_span[1] = i + 1
            self._args_flush()

    # eager argument streaming ------------------------------------------------
    def _args_start(self):
        pass

    def _args_char(self, ch: str, in_string: bool):
        if self.policy != 'eager':
            return
        if in_string:
            self._args_flush()
            self._send_args(ch)
            return
        self.args_hold += ch
        close = self.spec.call_close or ''
        if close and close.startswith(self.args_hold):
            return                                    # might be the close marker
        self._args_flush()

    def _args_flush(self):
        if self.args_hold:
            h, self.args_hold = self.args_hold, ''
            self._send_args(h)

    def _send_args(self, s: str):
        if self.call_idx is None:
            self.args_buf.append(s)                   # name not known yet
        else:
            self.b.add_args(self.call_idx, s)

    # close ---------------------------------------------------------------------
    def _parse_body(self):
        s, b = self.spec, ''.join(self.body)
        a0, a1 = self.args_span
        try:
            if s.body == 'json':
                obj = json.loads(b.strip())
                if not isinstance(obj, dict) or not isinstance(obj.get('name'), str):
                    return None
                args = obj.get('arguments', {})
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    return None
                raw = b[a0:a1] if a0 is not None and a1 is not None else json.dumps(args, ensure_ascii=False)
                return obj['name'], raw
            head, sep, rest = b.partition(s.name_sep)
            if not sep:
                return None
            if s.body == 'name_sep':
                name, raw = head.strip(), rest.strip()
            else:
                name, nl, raw = rest.partition('\n')
                name, raw = name.strip(), raw.strip()
                if not nl or not raw.startswith('```json') or not raw.endswith('```'):
                    return None
                raw = raw[len('```json'):-3].strip()
            if not name or not isinstance(json.loads(raw), dict):
                return None
            return name, raw
        except (json.JSONDecodeError, ValueError):
            return None

    def _close_call(self):
        parsed = self._parse_body()
        if self.call_idx is not None:                 # eager: already committed
            self.args_hold = ''                        # held text was the close marker itself
            sent = ''.join(self.b.calls[self.call_idx][1])
            ok = parsed is not None and parsed[0] == self.name and parsed[1] == sent
            self.b.set_complete(self.call_idx, ok)
        elif parsed:
            self.b.new_call(parsed[0], parsed[1], complete=True)
        self.mode = 'section' if self.in_section else 'content'
        self.region = _Region()
        self._reset_call()

    # ------------------------------------------------------------------ whole-JSON formats
    # The output (after an optional prefix) is calls only if every top-level ';'-separated part is a JSON object
    # with a string "name" and an object "parameters"/"arguments"; otherwise all of it is content. Content is
    # decided, and streamed from then on, as soon as no completion can make every part a call: a part that does
    # not start with '{', a part that is no longer a JSON prefix, a closed part that is not a call, or anything but
    # whitespace or ';' after a closed part.
    def _whole_reset(self):
        self.w_phase, self.w_depth, self.w_str, self.w_esc, self.w_part, self.w_closed = 'lead', 0, False, False, [], False
        self.w_json = None
        self._whole_lead()

    def _whole_lead(self):
        raw, P = ''.join(self.whole).lstrip(), self.spec.whole_prefix
        if not raw or (P and P.startswith(raw) and raw != P):
            return                                   # still possibly the prefix
        self.w_phase = 'scan'
        if not (P and raw.startswith(P)):
            for c in raw:
                if self._whole_scan(c):
                    return

    def _whole_step(self, ch: str):
        if self.w_phase == 'lead':
            self._whole_lead()
        else:
            self._whole_scan(ch)

    def _whole_scan(self, c: str) -> bool:
        if self.w_closed:
            if c in WS:
                return False
            if c == ';':
                self.w_closed = False
                return False
            return self._whole_to_text()
        if not self.w_part:
            if c in WS or c == ';':
                return False
            if c != '{':
                return self._whole_to_text()
            self.w_json = JsonPrefix()
        self.w_part.append(c)
        if not self.w_json.feed(c):                  # no continuation makes this part valid JSON: content
            return self._whole_to_text()
        if self.w_str:
            if self.w_esc: self.w_esc = False
            elif c == '\\': self.w_esc = True
            elif c == '"': self.w_str = False
        elif c == '"': self.w_str = True
        elif c in '{[': self.w_depth += 1
        elif c in '}]':
            self.w_depth -= 1
            if self.w_depth == 0:
                try:
                    o = json.loads(''.join(self.w_part))
                    args = o.get('parameters', o.get('arguments')) if isinstance(o, dict) else None
                    ok = isinstance(o, dict) and isinstance(o.get('name'), str) and isinstance(args, dict)
                except json.JSONDecodeError:
                    ok = False
                if not ok:
                    return self._whole_to_text()
                self.w_closed, self.w_part = True, []
        return False

    def _whole_to_text(self) -> bool:
        raw, self.whole = ''.join(self.whole), []
        self.mode, self.region = 'whole_text', _Region()
        self.b.add_text('content', ''.join(self.region.put(c) for c in raw))
        return True

    def _finish_whole(self):
        raw = ''.join(self.whole)
        t = raw.strip()
        if self.spec.whole_prefix and t.startswith(self.spec.whole_prefix):
            t = t[len(self.spec.whole_prefix):].strip()
        calls = []
        try:
            for o in (json.loads(p) for p in _split_semicolon(t)):
                args = o.get('parameters', o.get('arguments')) if isinstance(o, dict) else None
                if not (isinstance(o, dict) and isinstance(o.get('name'), str) and isinstance(args, dict)):
                    raise ValueError
                calls.append((o['name'], json.dumps(args, ensure_ascii=False)))
        except (json.JSONDecodeError, ValueError):
            calls = []
        if calls:
            for n, a in calls:
                self.b.new_call(n, a, complete=True)
        else:
            self.b.add_text('content', raw.strip())


def _split_semicolon(t: str) -> list[str]:
    out, depth, in_str, esc, start = [], 0, False, False, 0
    for i, ch in enumerate(t):
        if in_str:
            if esc: esc = False
            elif ch == '\\': esc = True
            elif ch == '"': in_str = False
        elif ch == '"': in_str = True
        elif ch in '{[': depth += 1
        elif ch in '}]': depth -= 1
        elif ch == ';' and depth == 0:
            out.append(t[start:i]); start = i + 1
    out.append(t[start:])
    return [p.strip() for p in out if p.strip()]


def parse(spec: Spec, text: str, generation_prompt: str | None = None, policy: str = 'strict') -> Message:
    """Non-streaming parse: the same machine over the whole text."""
    s = Stream(spec, generation_prompt, policy)
    s.feed(text)
    s.finish()
    return s.msg
