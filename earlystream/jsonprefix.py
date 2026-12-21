"""Is a text still a prefix of some valid JSON text? An incremental pushdown automaton, one character at a time.

Used to decide, as early as the input allows, that something can no longer become the JSON it would need to be:
a whole-output llama call (then it is content), or a typed tool-call value (then it is the raw string). It must
never reject a viable prefix, or the parser would be unsound; when unsure it accepts, which can only make the
parser late (eval/earliest.py would show that).
"""
from __future__ import annotations

import json

WS = ' \t\r\n'
ESCAPES = '"\\/bfnrtu'
HEX = '0123456789abcdefABCDEF'
LITERALS = ('true', 'false', 'null')


class JsonPrefix:
    __slots__ = ('ok', 'stack', 'state', 'lit', 'num', 'uhex', 'kind', 'integral', 'done', '_key')

    def __init__(self):
        self.ok = True
        self.stack = []            # '{' or '['
        self.state = 'value'       # value | key_or_end | key | colon | comma_or_end | arr_value_or_end | str | esc | uhex | num | lit | done
        self.lit = ''
        self.num = ''
        self.uhex = 0
        self.kind = None           # kind of the top-level value: object | array | string | number | boolean | null
        self.integral = True       # top-level number has no fraction or exponent so far
        self.done = False          # a complete top-level value has been read
        self._key = False

    def feed(self, text: str) -> bool:
        for ch in text:
            if not self.ok:
                return False
            self._ch(ch)
        return self.ok

    # ------------------------------------------------------------------
    def _value_done(self):
        if not self.stack:
            self.state, self.done = 'done', True
        else:
            self.state = 'comma_or_end'

    def _start_value(self, ch):
        top = not self.stack
        if ch == '{':
            if top: self.kind = 'object'
            self.stack.append('{'); self.state = 'key_or_end'
        elif ch == '[':
            if top: self.kind = 'array'
            self.stack.append('['); self.state = 'arr_value_or_end'
        elif ch == '"':
            if top: self.kind = 'string'
            self.state = 'str'; self._key = False
        elif ch == '-' or ch.isdigit() and ch.isascii():
            if top: self.kind = 'number'
            self.state, self.num = 'num', ch
        elif ch in 'tfn':
            if top: self.kind = 'null' if ch == 'n' else 'boolean'
            self.state, self.lit = 'lit', ch
        else:
            self.ok = False

    def _ch(self, ch):
        st = self.state
        if st == 'str':
            if ch == '\\': self.state = 'esc'
            elif ch == '"': self._after_string()
            elif ord(ch) < 0x20: self.ok = False
            return
        if st == 'esc':
            if ch not in ESCAPES: self.ok = False; return
            if ch == 'u': self.state, self.uhex = 'uhex', 0
            else: self.state = 'str'
            return
        if st == 'uhex':
            if ch not in HEX: self.ok = False; return
            self.uhex += 1
            if self.uhex == 4: self.state = 'str'
            return
        if st == 'lit':
            cand = [l for l in LITERALS if l.startswith(self.lit + ch)]
            if cand:
                self.lit += ch
                if self.lit in LITERALS: self._value_done()
                return
            self.ok = False
            return
        if st == 'num':
            n = self.num + ch
            if _num_prefix(n):
                self.num = n
                if not self.stack and ch in '.eE': self.integral = False
                return
            if not _num_complete(self.num):
                self.ok = False; return
            self._value_done()
            return self._ch(ch)              # the character after a number belongs to the next token
        if ch in WS:
            return
        if st == 'done':
            self.ok = False
        elif st == 'value':
            self._start_value(ch)
        elif st == 'arr_value_or_end':
            if ch == ']': self.stack.pop(); self._value_done()
            else: self._start_value(ch)
        elif st == 'key_or_end':
            if ch == '}': self.stack.pop(); self._value_done()
            elif ch == '"': self.state = 'str'; self._key = True
            else: self.ok = False
        elif st == 'key':
            if ch == '"': self.state = 'str'; self._key = True
            else: self.ok = False
        elif st == 'colon':
            if ch == ':': self.state = 'value'
            else: self.ok = False
        elif st == 'comma_or_end':
            c = self.stack[-1]
            if ch == ',': self.state = 'key' if c == '{' else 'value'
            elif (ch == '}' and c == '{') or (ch == ']' and c == '['): self.stack.pop(); self._value_done()
            else: self.ok = False

    def _after_string(self):
        if self._key:
            self._key = False
            self.state = 'colon'
        else:
            self._value_done()

    def complete(self) -> bool:
        """A full JSON text has been read (allowing a number that is still open at the end)."""
        if not self.ok: return False
        if self.done: return True
        return self.state == 'num' and not self.stack and _num_complete(self.num)



def _num_prefix(s: str) -> bool:
    """s is a prefix of a JSON number."""
    i, n = 0, len(s)
    if i < n and s[i] == '-': i += 1
    if i == n: return True
    if s[i] == '0':
        i += 1
    elif s[i].isascii() and s[i].isdigit():
        while i < n and s[i].isascii() and s[i].isdigit(): i += 1
    else:
        return False
    if i < n and s[i] == '.':
        i += 1
        if i == n: return True
        if not (s[i].isascii() and s[i].isdigit()): return False
        while i < n and s[i].isascii() and s[i].isdigit(): i += 1
    if i < n and s[i] in 'eE':
        i += 1
        if i < n and s[i] in '+-': i += 1
        if i == n: return True
        if not (s[i].isascii() and s[i].isdigit()): return False
        while i < n and s[i].isascii() and s[i].isdigit(): i += 1
    return i == n


def _num_complete(s: str) -> bool:
    return _num_prefix(s) and s[-1:].isdigit()


def json_viable(t: str) -> JsonPrefix:
    j = JsonPrefix(); j.feed(t); return j


# ---------------------------------------------------------------------- typed values (xml.coerce semantics)
_PY = {'True': 'boolean', 'False': 'boolean', 'None': 'null'}


def _regex_int_viable(t: str, closed: bool) -> bool:
    s = t[1:] if t[:1] in '+-' else t
    ok = s == '' or (s.isascii() and s.isdigit())
    return ok and (not closed or bool(s))


def _regex_num_viable(t: str, closed: bool) -> bool:
    import re
    full = re.fullmatch(r'[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?', t, re.ASCII)
    if closed: return bool(full)
    return bool(full) or bool(re.fullmatch(r'[+-]?(\d+\.?\d*|\.\d*)?([eE][+-]?\d*)?', t, re.ASCII))


def typed_viable(raw: str, types: set) -> bool:
    """Can some continuation of raw still coerce (xml.coerce) to a value that fits types, rather than fall back to
    the raw string? Over-approximates: True when unsure."""
    if 'null' in types and any(n.startswith(raw) for n in ('null', 'None')):
        return True
    if not (types - {'string', 'null'}):
        return False
    t = raw.lstrip()
    if not t:
        return True
    closed = t != t.rstrip()           # trailing whitespace: only whitespace may follow and still parse
    core = t.rstrip()
    for lit, kind in _PY.items():       # Python literals are mapped before json.loads, after strip
        if (lit == core if closed else lit.startswith(core)) and kind in types:
            return True
    j = json_viable(t)
    if j.ok and (not closed or j.complete() or j.stack or j.state in ('str', 'esc', 'uhex')):
        k = j.kind
        if k == 'object' and 'object' in types: return True
        if k == 'array' and 'array' in types: return True
        if k == 'boolean' and 'boolean' in types: return True
        if k == 'null' and 'null' in types: return True
        if k == 'number' and ('number' in types or ('integer' in types and j.integral)): return True
        if k is None: return True
    if 'integer' in types and _regex_int_viable(core, closed): return True
    if 'number' in types and _regex_num_viable(core, closed): return True
    return False


class TypedViable:
    """typed_viable, fed one character at a time in O(1) amortised. Exact (typed_viable) on the first SHORT
    characters; beyond that only the incremental JSON automaton and a "still only number characters" check
    (an over-approximation of the number patterns), so it may say viable for longer than necessary but never
    rejects a viable value. Rejection is final: no continuation of a rejected value is viable."""
    SHORT = 256
    NUMCH = set('+-.eE0123456789')

    def __init__(self, types):
        self.types, self.raw, self.alive = set(types), [], True
        self.j, self.lead, self.numeric = JsonPrefix(), True, True

    def feed(self, ch: str) -> bool:
        self.raw.append(ch)
        if not self.alive:
            return False
        if self.lead and ch in WS:
            pass
        else:
            self.lead = False
            self.j.feed(ch)
            if ch not in self.NUMCH and ch not in WS: self.numeric = False
        if len(self.raw) <= self.SHORT:
            self.alive = typed_viable(''.join(self.raw), self.types)
        else:
            k, t = self.j.kind, self.types
            json_ok = self.j.ok and ((k == 'object' and 'object' in t) or (k == 'array' and 'array' in t)
                                     or (k == 'number' and ('number' in t or 'integer' in t)))
            self.alive = json_ok or (self.numeric and bool(t & {'number', 'integer'}))
        return self.alive


_KIND = {'object': 'object', 'array': 'array', 'boolean': 'boolean', 'null': 'null', 'number': 'number', 'integer': 'number'}
_LITS = {'true': 'true', 'false': 'false', 'null': 'null', 'True': 'true', 'False': 'false', 'None': 'null'}
_DIG = '0123456789'


class DeclaredValue:
    """A typed value under the 'declared' contract (formats.make_stream, paper §3.4): the declared type alone decides
    the rendering, and a value that is not of a declared type makes the call malformed instead of falling back to the
    raw string. The value then streams as canonical JSON text.

    Accepted forms are those coerce() accepts for a typed value:
    - JSON objects and arrays;
    - true/false/null and the Python spellings True/False/None (held until complete: at most 5 characters);
    - numbers, also with a leading '+', leading zeros, '.5' or '1.'. They are rendered as JSON numbers, and digits
      stream as they arrive: only a '+', a run of leading zeros, or a '.' waiting for its next character is held.
    Surrounding whitespace is dropped.

    feed(c) returns the text to emit now; close() returns (ok, value)."""
    __slots__ = ('types', 'mode', 'j', 'ws', 'bad', 'text', 'lit', 'ns', 'zeros', 'had_int', 'ended',
                 'allow_frac')

    def __init__(self, types):
        self.types = set(types)
        self.mode = None             # None (nothing yet) | json | lit | num
        self.j = None
        self.ws = ''
        self.bad = False
        self.text = []
        self.lit = ''
        self.ns = 'sign'
        self.zeros = False           # leading zeros held, no other integer digit yet
        self.had_int = False
        self.ended = False           # whitespace after a literal or number: only whitespace may follow
        self.allow_frac = 'number' in self.types

    def _out(self, t):
        self.text.append(t)
        return t

    def feed(self, c: str) -> str:
        if self.bad:
            return ''
        ws = c in ' \t\r\n'
        if self.mode is None:
            if ws:
                return ''
            if c in '{[':
                self.mode, self.j = 'json', JsonPrefix()
            elif c.isalpha():
                self.mode = 'lit'
            elif c in _DIG or c in '+-.':
                self.mode = 'num'
            else:                    # a JSON string, or anything else: never of a non-string declared type
                self.bad = True
                return ''
        if self.mode == 'json':
            if ws:
                self.ws += c
                return ''
            out, self.ws = self.ws + c, ''
            if not self.j.feed(out):
                self.bad = True
                return ''
            return self._out(out)
        if ws:
            self.ended = True
            return ''
        if self.ended:
            self.bad = True
            return ''
        if self.mode == 'lit':
            self.lit += c
            if not any(l.startswith(self.lit) for l in _LITS):
                self.bad = True
            elif self.lit in _LITS:
                return self._out(_LITS[self.lit])
            return ''
        return self._num(c)

    def _flush_int(self):
        """Before '.' or 'e': the integer part, if it was only held zeros or empty, is '0'."""
        if self.zeros or not self.had_int:
            self.zeros = False
            return self._out('0')
        return ''

    def _num(self, c):
        s, d = self.ns, c in _DIG
        if s == 'sign':
            if c == '-':
                self.ns = 'int'
                return self._out('-')
            self.ns = s = 'int'
            if c == '+':
                return ''
        if s == 'int':
            if d:
                if c == '0' and (self.zeros or not self.had_int):
                    self.zeros = self.had_int = True
                    return ''
                self.zeros, self.had_int = False, True
                return self._out(c)
            if c == '.' and self.allow_frac:
                pre = self._flush_int()
                self.ns = 'dot'
                return pre
            if c in 'eE' and self.allow_frac and self.had_int:
                pre = self._flush_int()
                self.ns = 'exp0'
                return pre + self._out('e')
        elif s == 'dot':
            if d:
                self.ns = 'frac'
                return self._out('.' + c)
            if c in 'eE' and self.had_int:
                self.ns = 'exp0'
                return self._out('.0e')
        elif s == 'frac':
            if d:
                return self._out(c)
            if c in 'eE':
                self.ns = 'exp0'
                return self._out('e')
        elif s == 'exp0':
            if c in '+-':
                self.ns = 'exp1'
                return self._out(c)
            if d:
                self.ns = 'exp'
                return self._out(c)
        elif s in ('exp1', 'exp'):
            if d:
                self.ns = 'exp'
                return self._out(c)
        self.bad = True
        return ''

    def close(self):
        """(ok, value, tail): tail is text still to emit ('0' for held zeros, '.0' after '1.')."""
        n = len(self.text)
        ok, v = self._close()
        return ok, v, ''.join(self.text[n:]) if ok else ''

    def _close(self):
        if self.bad or self.mode is None:
            return False, None
        if self.mode == 'json':
            if not self.j.complete():
                return False, None
            kind = self.j.kind
        elif self.mode == 'lit':
            if self.lit not in _LITS:
                return False, None
            kind = 'boolean' if _LITS[self.lit] in ('true', 'false') else 'null'
        else:
            if self.ns == 'int' and self.zeros:
                self._out('0')
                self.zeros = False
            elif self.ns == 'dot' and self.had_int:
                self._out('.0')
            elif self.ns not in ('int', 'frac', 'exp') or not self.had_int and self.ns == 'int':
                return False, None
            kind = 'number'
        v = json.loads(''.join(self.text))
        if not any(_KIND.get(t) == kind for t in self.types):
            return False, None
        if kind == 'number' and 'number' not in self.types and not (isinstance(v, int) and not isinstance(v, bool)):
            return False, None
        return True, v


def declared_mode(types) -> bool:
    """The declared contract applies to values whose declared types do not include string."""
    return bool(types) and 'string' not in types
