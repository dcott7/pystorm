"""Helpers for declaring an input file's grammar.

Each helper stands for one construct of the simulation's Bison grammars, so a
grammar file can be translated almost line by line:

==================================  =============================================
Bison                               pystorm
==================================  =============================================
``x: a b c ;``                      ``seq(a, b, c)``
``x: a | b | c ;``                  ``alt(a, b, c)`` or ``a | b | c``
``xs: x | xs x ;``                  ``many(x, min=1)``
``xs: x | xs ',' x ;``              ``seq(x, many(seq(lit(","), x)))``, see below
``x: /* empty */ | a ;``            ``opt(a)``
``';'`` and other punctuation       ``lit(";")``
``"Begin"`` and other words         ``kw("Begin")`` (any letter case)
``NUMBER``, ``STRING`` ...          ``number``, ``string``, ``ident`` ...
``{ action }``                      ``rule.map(fn)``
a named rule, ``x``                 ``g.define("x", ...)`` and ``g.ref("x")``
a grammar header (``.gh``)          a function ``header(g, arg)``
``INCLUDE_GRAMMAR("car", "h.gh")``  ``g.include(h, "car")``
==================================  =============================================

Nothing is optional unless the grammar says so: a ``;`` must be in the input
exactly where ``lit(";")`` is, and nowhere else.

Results are nested dicts. A rule produces one of three kinds of result:

* **nothing**: ``lit`` and ``kw`` match text and produce no value.
* **a value**: ``number``, ``string``, ``seq(number, number)`` (a list) ...
* **fields**: ``field``, ``entry``, ``block`` and ``record`` produce named
  values. Fields from a sequence or a repetition merge into one dict, and a
  name that appears twice is an error.

A sequence may not mix values with fields (that would leave the values with no
name), and the alternatives of an ``alt`` must all produce the same kind. Both
mistakes raise :class:`GrammarError` as soon as they can be seen: when the
rule is declared, or, for rules that refer to other rules by name, when the
:class:`Grammar` is built.

The common shapes of the simulation's files have their own helpers::

    speeds = seq(field("highway", number), field("city", number))

    CAR_FILE = block("Car_File",
        block("Default_Params", entry("Default_Icon", string)),
        block("Type_Car_List", many(record("ID",
            entry("Icon", string),
            block("Speed_Profile", many(record("ID", speeds))),
        ))),
    )

    CAR_FILE.parse_file("car.dat")
    # {"car_file": {"default_params": {"default_icon": "Dot"},
    #               "type_car_list": {"Accord": {"icon": "square",
    #                   "speed_profile": {"V8": {"highway": 65, "city": 35}}}}}}

Block and entry names are lower-cased to make keys; pass ``key=`` to choose a
different one. Record names (``"Accord"``) are data and are kept as written.

**Headers and overrides.** A grammar header is a function that takes the grammar and the ``$$ARG$$``
text. It declares *defaults*; the grammar file that includes it can
*define* any of the same names to override them::

    def basic(g: Grammar, arg: str) -> None:              # basic.gh
        g.default(arg + "_thisgrammar", number | none)
        g.default(arg + "_section", block(arg, entry("Value", g.ref(arg + "_thisgrammar"))))

    car = Grammar(start="car_section")                     # car.g
    car.include(basic, "car")                              # INCLUDE_GRAMMAR("car", "basic.gh")
    car.define("car_thisgrammar", string)                  # overrides the default

``g.ref(name)`` is looked up when the grammar is built, so ``car_section``,
although written in the header, uses car.g's ``car_thisgrammar``. Headers can
include other headers; including the same header with the same argument
twice has no further effect.

When a file does not match, the error points at the furthest place any
alternative reached and lists everything that would have been accepted there.

**Translating a Bison grammar.** Most rules translate directly with the table
above. Where this parser and Bison differ:

1. *The first alternative that matches wins, and is kept.* Bison weighs every
   alternative at once; ``alt`` tries them in order and, once one matches,
   never goes back to try the others, even if what follows then fails. So
   when one alternative is the start of another, list the longer first::

       seq(alt(a, seq(a, b)), c)     # "a b c" fails: alt takes "a", then c finds "b"
       seq(alt(seq(a, b), a), c)     # "a b c" and "a c" both parse

2. *Lists must use* ``many``. Bison writes lists recursively
   (``xs: xs x | x ;``). A rule that refers to itself before reading a token
   would call itself forever here, so :meth:`Grammar.build` rejects it and
   says so. Write ``many(x, min=1)``. A list with separators,
   ``xs: x | xs ',' x ;``, is ``x`` followed by any number of ``, x``, which
   one ``map`` turns into a flat list::

       seq(x, many(seq(lit(","), x))).map(lambda r: [r[0]] + r[1])
       # "1, 2, 3" -> [1, 2, 3];  "7" -> [7]

   Recursion *after* a token is fine, such as nesting:
   ``g.define("expr", number | seq(lit("("), g.ref("expr"), lit(")")))``.

3. *Factor out long shared beginnings.* Alternatives that start the same way
   are correct in any order that respects point 1, but when one fails after
   a long shared part, the next one reads that part again. If the shared part
   is large (a whole block, say), match it once::

       # x: header body_a | header body_b ;
       seq(header, alt(body_a, body_b))

   Short shared beginnings, like ``ID: "name"``, are not worth it.

4. *Actions see values, not positions.* In Bison, ``$1``, ``$2`` ... count
   every symbol. Here ``lit`` and ``kw`` produce nothing, so a ``map`` on
   ``seq(kw("D"), lit("+"), integer)`` receives just the integer, and a
   ``seq`` with several values passes them as a list in order.

5. *Fields that may appear more than once* need ``repeat=True`` on their
   ``entry``, ``block`` or ``field``; their value is then a list. Without
   it, a name given twice in one dict is an error, which catches files that
   repeat something by mistake.

6. *An empty alternative* (``x: /* empty */ | a ;``) is ``opt(a)``. Put
   ``opt`` and ``many`` alternatives last: they always match (possibly
   nothing), so anything listed after them is never tried.

7. *Words are matched in any letter case* with ``kw``. ``ident`` never matches
   ``Begin``, ``End`` or ``NONE``, which the lexer reads as keywords; match
   them with ``kw("Begin")``, ``kw("End")`` and ``none``.

The grammar is checked when it is built, before any file is read: names that
do not exist, misspelt overrides, left recursion and mixed result kinds are
all reported then, with the name of the rule.
"""

from __future__ import annotations

from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Sequence,
    TYPE_CHECKING,
    Set,
    Tuple,
    Union,
)

from pystorm._parser.lexer import ParseError, Token, TokenType, describe, tokenize
from pystorm.errors import PystormError, close_matches

if TYPE_CHECKING:  # pragma: no cover
    from pystorm._parser.cache import CacheOption

#: The kinds of result a rule can produce. See the module docstring.
NOTHING = "nothing"
VALUE = "value"
FIELDS = "fields"
# Internal: the kind of a rule reached again while its own kind is being
# worked out (recursion). It is compatible with every kind.
_ANY = "any"


class GrammarError(PystormError, TypeError):
    """A grammar was declared in a way that cannot work."""


class Fields(Dict[str, Any]):
    """The dict produced by field-producing rules."""


_NOTHING = object()  # what a rule of kind NOTHING returns internally


class _Fail(Exception):
    """Internal: this rule does not match here. Callers may backtrack."""


class _Unresolved(Exception):
    """Internal: a kind depends on a grammar rule that is not defined yet."""


# Above zero while rules are being declared: unresolved references then mean
# "check later" instead of "build the grammar now".
_declaring = 0


class _Stream:
    def __init__(self, tokens: Sequence[Token], source: str) -> None:
        self.tokens = tokens
        self.source = source
        self.pos = 0
        self.furthest = 0
        self.expected: Set[str] = set()

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def fail(self, expected: str) -> _Fail:
        """Note what would have been accepted here and return the failure."""
        if self.pos > self.furthest:
            self.furthest = self.pos
            self.expected = set()
        if self.pos == self.furthest:
            self.expected.add(expected)
        return _Fail()

    def error(self, message: str, token: Token) -> ParseError:
        return ParseError(message, token.line, token.col, self.source)


def _one_of(names: Set[str]) -> str:
    ordered = sorted(names)
    if len(ordered) == 1:
        return ordered[0]
    return "{} or {}".format(", ".join(ordered[:-1]), ordered[-1])


def _parse(rule: "Rule", text: str, source: str) -> Any:
    stream = _Stream(tokenize(text, source), source)
    try:
        result = rule.match(stream)
        if stream.peek().type is not TokenType.EOF:
            raise stream.fail("end of file")
    except _Fail:
        token = stream.tokens[stream.furthest]
        raise stream.error(
            "expected {} but found {}".format(_one_of(stream.expected), describe(token)),
            token,
        ) from None
    return None if result is _NOTHING else result


class Rule:
    """A piece of grammar. Build rules with the functions in this module."""

    _kind: Optional[str] = None

    @property
    def kind(self) -> str:
        """What the rule produces: :data:`NOTHING`, :data:`VALUE` or :data:`FIELDS`."""
        if self._kind is None:
            kind = self._compute_kind()
            if kind == _ANY:  # depends on a recursion still being worked out
                return kind
            self._kind = kind
        return self._kind

    def _compute_kind(self) -> str:
        return VALUE

    # The next three describe the rule's shape for Grammar.build, which uses
    # them to find left recursion.

    def _children(self) -> Sequence["Rule"]:
        """Every rule this one is made of."""
        return ()

    def _nullable(self, nullable: Callable[["Rule"], bool]) -> bool:
        """Whether this rule can match without reading a token."""
        return False

    def _leading(self, nullable: Callable[["Rule"], bool]) -> Iterable["Rule"]:
        """The rules this one may try before reading any token."""
        return self._children()

    def _check(self) -> None:
        """Check the kinds now if they can be known, otherwise leave it for later."""
        global _declaring
        _declaring += 1
        try:
            self.kind
        except _Unresolved:
            pass
        finally:
            _declaring -= 1

    def match(self, stream: _Stream) -> Any:
        """Parse at the stream's position, or raise ``_Fail`` (internal)."""
        raise NotImplementedError

    def map(self, fn: Callable[[Any], Any]) -> "Rule":
        """Pass this rule's result through ``fn``, like a Bison action."""
        return _Map(self, fn)

    def __or__(self, other: "Rule") -> "Rule":
        return alt(self, other)

    def parse(self, text: str, source: str = "") -> Any:
        """Parse a whole input text with this rule.

        Args:
            text: The file contents.
            source: The file name, used only in error messages.

        Raises:
            ParseError: If the text does not match. The message gives the
                line, the column, what was found and what was expected.
            GrammarError: If the rule refers to a grammar that cannot be built.
        """
        return _parse(self, text, source)

    def parse_file(
        self, path: Union[str, Path], encoding: str = "utf-8", cache: "CacheOption" = False
    ) -> Any:
        """Read a file and parse it with this rule. Errors name the file.

        Args:
            path: The file.
            encoding: Its text encoding.
            cache: Reuse the result saved by an earlier parse of the same
                file with the same rule: True for the default cache folder,
                or a folder. See :mod:`pystorm._parser.cache`.
        """
        from pystorm._parser.cache import parse_cached

        return parse_cached(self.parse, [("", self)], path, encoding, cache)


# -- tokens -----------------------------------------------------------------


class _Token(Rule):
    def __init__(
        self,
        name: str,
        types: FrozenSet[TokenType],
        text: Optional[str] = None,
        kind: str = VALUE,
    ) -> None:
        self.name = name
        self.types = types
        self.text = text
        self._kind = kind

    def match(self, stream: _Stream) -> Any:
        token = stream.tokens[stream.pos]
        if token.type not in self.types or (
            self.text is not None and str(token.value).lower() != self.text
        ):
            raise stream.fail(self.name)
        stream.pos += 1
        return _NOTHING if self._kind == NOTHING else token.value


class _Words(Rule):
    def __init__(self, words: Dict[str, Any]) -> None:
        self.words = words

    def match(self, stream: _Stream) -> Any:
        token = stream.tokens[stream.pos]
        word = str(token.value).lower()
        if token.type is not TokenType.IDENT or word not in self.words:
            for expected in self.words:
                stream.fail(repr(expected))
            raise _Fail()
        stream.pos += 1
        return self.words[word]


_WORDS = frozenset({TokenType.IDENT, TokenType.BEGIN, TokenType.END})
_PUNCT_TYPES = frozenset(
    {
        TokenType.COLON,
        TokenType.QUESTION,
        TokenType.LBRACE,
        TokenType.RBRACE,
        TokenType.SEMICOLON,
        TokenType.PUNCT,
    }
)

number = _Token("a number", frozenset({TokenType.INT, TokenType.FLOAT}))
"""An integer or decimal number (``65``, ``-1.5e3``)."""

integer = _Token("an integer", frozenset({TokenType.INT}))
"""A whole number."""

string = _Token("a string", frozenset({TokenType.STRING}))
"""A quoted string, without its quotes."""

ident = _Token("a name", frozenset({TokenType.IDENT}))
"""An unquoted word such as ``Accord`` or ``V8``."""

none = _Token("NONE", frozenset({TokenType.NONE}))
"""The word ``NONE`` in any letter case, as ``None``."""

boolean = _Words({"true": True, "false": False})
"""``true`` or ``false`` in any letter case, as a ``bool``."""

yes_no = _Words({"yes": True, "y": True, "no": False, "n": False})
"""``yes``, ``y``, ``no`` or ``n`` in any letter case, as a ``bool``."""


def lit(text: str) -> Rule:
    """Punctuation that must appear here, such as ``lit(";")``. Produces nothing."""
    return _Token(repr(text), _PUNCT_TYPES, text, kind=NOTHING)


def kw(word: str) -> Rule:
    """A word that must appear here, in any letter case. Produces nothing."""
    return _Token(repr(word), _WORDS, word.lower(), kind=NOTHING)


# -- combinators ------------------------------------------------------------


class _Repeated(List[Any]):
    """The list a ``repeat=True`` field collects its values in."""


def _merge(target: Fields, part: Fields, stream: _Stream, at: Token) -> None:
    for key, value in part.items():
        if key in target:
            existing = target[key]
            if type(existing) is _Repeated and type(value) is _Repeated:
                existing.extend(value)
                continue
            raise stream.error("{!r} is given more than once".format(key), at)
        target[key] = value


class _Seq(Rule):
    def __init__(self, rules: Sequence[Rule]) -> None:
        self.rules = rules
        self._kinds: Optional[Tuple[str, ...]] = None
        self._check()

    def _compute_kind(self) -> str:
        kinds = {r.kind for r in self.rules} - {NOTHING}
        if {VALUE, FIELDS} <= kinds:
            raise GrammarError(
                "a sequence cannot mix unnamed values with fields; "
                "wrap each value in field(name, ...)"
            )
        kinds.discard(_ANY)
        if kinds:
            return kinds.pop()
        return _ANY if any(r.kind == _ANY for r in self.rules) else NOTHING

    def _children(self) -> Sequence[Rule]:
        return self.rules

    def _nullable(self, nullable: Callable[[Rule], bool]) -> bool:
        return all(nullable(r) for r in self.rules)

    def _leading(self, nullable: Callable[[Rule], bool]) -> Iterable[Rule]:
        for rule in self.rules:
            yield rule
            if not nullable(rule):
                return

    def match(self, stream: _Stream) -> Any:
        kinds = self._kinds
        if kinds is None:
            kinds = self._kinds = tuple(r.kind for r in self.rules)
        kind = self._kind or self.kind
        values: List[Any] = []
        fields = Fields()
        for rule, rule_kind in zip(self.rules, kinds):
            start = stream.tokens[stream.pos]
            result = rule.match(stream)
            if rule_kind == FIELDS:
                _merge(fields, result, stream, start)
            elif result is not _NOTHING:
                values.append(result)
        if kind == FIELDS:
            return fields
        if kind == NOTHING:
            return _NOTHING
        return values[0] if len(values) == 1 else values


def seq(*rules: Rule) -> Rule:
    """Each rule in order (Bison ``x: a b c ;``).

    The result is the merged fields, or the single value, or a list of the
    values when there are several.
    """
    return _Seq(rules)


class _Alt(Rule):
    def __init__(self, rules: Sequence[Rule]) -> None:
        if not rules:
            raise GrammarError("alt() needs at least one alternative")
        self.rules = rules
        self._check()

    def _compute_kind(self) -> str:
        kinds = {r.kind for r in self.rules} - {_ANY}
        if len(kinds) > 1:
            raise GrammarError(
                "the alternatives of alt() must all produce the same kind of result, "
                "not {}".format(_one_of(kinds))
            )
        return kinds.pop() if kinds else _ANY

    def _children(self) -> Sequence[Rule]:
        return self.rules

    def _nullable(self, nullable: Callable[[Rule], bool]) -> bool:
        return any(nullable(r) for r in self.rules)

    def _candidates(self, stream: _Stream) -> Tuple[Rule, ...]:
        """The alternatives worth trying at the stream's position, in order.

        They are worked out from the next two tokens and remembered for that
        pair: alternatives that cannot start with those tokens are skipped.
        """
        tokens = stream.tokens
        pos = stream.pos
        pair = (_token_key(tokens[pos]), _token_key(tokens[min(pos + 1, len(tokens) - 1)]))
        try:
            return self._by_pair[pair]
        except KeyError:
            pass
        except AttributeError:
            self._by_pair: Dict[Tuple[_Key, _Key], Tuple[Rule, ...]] = {}
            self._prefixes = [_prefixes(rule, set()) for rule in self.rules]
        found = self._by_pair[pair] = tuple(
            rule
            for rule, prefixes in zip(self.rules, self._prefixes)
            if prefixes is None or any(_starts(prefix, pair) for prefix in prefixes)
        )
        return found

    def match(self, stream: _Stream) -> Any:
        start = stream.pos
        if len(self.rules) <= _TRY_ALL:
            for rule in self.rules:
                try:
                    return rule.match(stream)
                except _Fail:
                    stream.pos = start
            raise _Fail()
        candidates = self._candidates(stream)
        for rule in candidates:
            try:
                return rule.match(stream)
            except _Fail:
                stream.pos = start
        # Nothing matched. Try the skipped alternatives too: they fail, but
        # where they fail and what they expected there makes the error message.
        for rule in self.rules:
            if rule not in candidates:
                try:
                    return rule.match(stream)
                except _Fail:
                    stream.pos = start
        raise _Fail()


# A token as alternatives are chosen by it: its type, plus its text for words
# and punctuation (None for numbers, strings ..., and in a prefix for "any").
_Key = Tuple[TokenType, Any]
_Prefix = Tuple[_Key, ...]
_LOOKAHEAD = 2  # how many tokens alt() looks at to choose
_TRY_ALL = 3  # alt() simply tries this many alternatives or fewer, which is faster


def _token_key(token: Token) -> _Key:
    ttype = token.type
    if ttype in _WORDS:
        return ttype, token.value.lower()  # type: ignore[union-attr]  # words are str
    if ttype in _PUNCT_TYPES:
        return ttype, token.value
    return ttype, None


def _starts(prefix: _Prefix, keys: Tuple[_Key, ...]) -> bool:
    """Whether tokens with ``keys`` can begin something that begins with ``prefix``."""
    for (ptype, pvalue), (ttype, tvalue) in zip(prefix, keys):
        if ptype is not ttype or (pvalue is not None and pvalue != tvalue):
            return False
    return True


def _concat(heads: Set[_Prefix], tails: Set[_Prefix]) -> Set[_Prefix]:
    out: Set[_Prefix] = set()
    for head in heads:
        if len(head) >= _LOOKAHEAD:
            out.add(head)
        else:
            out.update((head + tail)[:_LOOKAHEAD] for tail in tails)
    return out


def _prefixes(rule: Rule, visiting: Set[int]) -> Optional[Set[_Prefix]]:
    """The first ``_LOOKAHEAD`` tokens of everything ``rule`` can match.

    A shorter prefix means the rule can end there (``()`` means it can match
    nothing). None means it could start with anything, which is assumed when
    a rule recurses: that only means it is always tried.
    """
    if isinstance(rule, _Token):
        return {((ttype, rule.text),) for ttype in rule.types}
    if isinstance(rule, _Words):
        return {((TokenType.IDENT, word),) for word in rule.words}
    if id(rule) in visiting:
        return None
    visiting.add(id(rule))
    try:
        if isinstance(rule, _Ref):
            return _prefixes(rule._resolve(), visiting)
        if isinstance(rule, (_Seq, _Keyed)):
            current: Set[_Prefix] = {()}
            for child in rule._children():
                if all(len(p) >= _LOOKAHEAD for p in current):
                    break
                more = _prefixes(child, visiting)
                if more is None:
                    return None
                current = _concat(current, more)
            return current
        if isinstance(rule, _Alt):
            union: Set[_Prefix] = set()
            for child in rule.rules:
                more = _prefixes(child, visiting)
                if more is None:
                    return None
                union |= more
            return union
        child_prefixes = _prefixes(rule._children()[0], visiting)
        if child_prefixes is None:
            return None
        if isinstance(rule, _Many):
            repeated = child_prefixes | _concat(child_prefixes, child_prefixes)
            return repeated | {()} if rule.min == 0 else repeated
        if isinstance(rule, _Opt):
            return child_prefixes | {()}
        return child_prefixes  # _Map and _Field match exactly what their rule does
    finally:
        visiting.discard(id(rule))


def alt(*rules: Rule) -> Rule:
    """The first of ``rules`` that matches (Bison ``x: a | b | c ;``).

    ``a | b | c`` means the same. Order matters: put longer alternatives
    before shorter ones that start the same way.

    Only the alternatives that can start with the next two tokens are tried,
    so choosing among many section types (``Begin Section_1``, ``Begin
    Section_2`` ...) costs about the same as choosing between two.
    """
    flat: List[Rule] = []
    for rule in rules:
        flat.extend(rule.rules if isinstance(rule, _Alt) else [rule])
    return _Alt(flat)


class _Many(Rule):
    def __init__(self, rule: Rule, min: int) -> None:
        self.rule = rule
        self.min = min
        self._check()

    def _compute_kind(self) -> str:
        return self.rule.kind

    def _children(self) -> Sequence[Rule]:
        return (self.rule,)

    def _nullable(self, nullable: Callable[[Rule], bool]) -> bool:
        return self.min == 0 or nullable(self.rule)

    def match(self, stream: _Stream) -> Any:
        kind = self._kind or self.kind
        rule = self.rule
        values: List[Any] = []
        fields = Fields()
        count = 0
        while True:
            start = stream.pos
            token = stream.tokens[start]
            try:
                result = rule.match(stream)
            except _Fail:
                stream.pos = start
                break
            if stream.pos == start:  # matched nothing; repeating would loop forever
                break
            count += 1
            if kind == FIELDS:
                _merge(fields, result, stream, token)
            elif result is not _NOTHING:
                values.append(result)
        if count < self.min:
            raise _Fail()
        if kind == FIELDS:
            return fields
        return _NOTHING if kind == NOTHING else values


def many(rule: Rule, min: int = 0) -> Rule:
    """``rule`` repeated, at least ``min`` times.

    Fields from each repetition merge into one dict (so many records give
    ``{name: ..., name: ...}``); values give a list.
    """
    return _Many(rule, min)


class _Opt(Rule):
    def __init__(self, rule: Rule, default: Any) -> None:
        self.rule = rule
        self.default = default
        self._check()

    def _compute_kind(self) -> str:
        return self.rule.kind

    def _children(self) -> Sequence[Rule]:
        return (self.rule,)

    def _nullable(self, nullable: Callable[[Rule], bool]) -> bool:
        return True

    def match(self, stream: _Stream) -> Any:
        start = stream.pos
        try:
            return self.rule.match(stream)
        except _Fail:
            stream.pos = start
        kind = self.kind
        if kind == FIELDS:
            return Fields()
        return _NOTHING if kind == NOTHING else self.default


def opt(rule: Rule, default: Any = None) -> Rule:
    """``rule`` or nothing (Bison ``x: /* empty */ | a ;``).

    A missing value becomes ``default``; missing fields are left out.
    """
    return _Opt(rule, default)


class _Map(Rule):
    def __init__(self, rule: Rule, fn: Callable[[Any], Any]) -> None:
        self.rule = rule
        self.fn = fn
        self._kind = VALUE

    def _children(self) -> Sequence[Rule]:
        return (self.rule,)

    def _nullable(self, nullable: Callable[[Rule], bool]) -> bool:
        return nullable(self.rule)

    def match(self, stream: _Stream) -> Any:
        start = stream.tokens[stream.pos]
        result = self.rule.match(stream)
        try:
            return self.fn(None if result is _NOTHING else result)
        except ParseError:
            raise
        except (ValueError, TypeError, ArithmeticError) as error:
            # Give the failure the file, line and column of the text it was about.
            raise stream.error(str(error), start) from error


# -- fields -----------------------------------------------------------------


class _Field(Rule):
    def __init__(self, name: str, rule: Rule, repeat: bool = False) -> None:
        self.name = name
        self.rule = rule
        self.repeat = repeat
        self._kind = FIELDS

    def _children(self) -> Sequence[Rule]:
        return (self.rule,)

    def _nullable(self, nullable: Callable[[Rule], bool]) -> bool:
        return nullable(self.rule)

    def match(self, stream: _Stream) -> Any:
        result = self.rule.match(stream)
        if result is _NOTHING:
            result = Fields()
        return Fields({self.name: _Repeated([result]) if self.repeat else result})


def field(name: str, rule: Rule, repeat: bool = False) -> Rule:
    """Name the result of ``rule``. Fields nest: ``field("a", seq(field("b", ...)))``.

    Args:
        name: The dict key.
        rule: The rule for the value.
        repeat: Allow the field more than once in the same dict. Its value is
            then always a list, in the order the file gives them (one
            occurrence gives a one-item list). Without it, a second
            occurrence is an error.
    """
    return _Field(name, rule, repeat)


class _Keyed(Rule):
    def __init__(self, name: Rule, rule: Rule) -> None:
        self.name = name
        self.rule = rule
        self._kind = FIELDS
        self._checked = False
        self._check_name()

    def _check_name(self) -> None:
        global _declaring
        _declaring += 1
        try:
            if self.name.kind not in (VALUE, _ANY):
                raise GrammarError("the name rule of keyed() must produce a value")
            self._checked = True
        except _Unresolved:
            pass
        finally:
            _declaring -= 1

    def _children(self) -> Sequence[Rule]:
        return (self.name, self.rule)

    def _nullable(self, nullable: Callable[[Rule], bool]) -> bool:
        return nullable(self.name) and nullable(self.rule)

    def _leading(self, nullable: Callable[[Rule], bool]) -> Iterable[Rule]:
        return (self.name, self.rule) if nullable(self.name) else (self.name,)

    def match(self, stream: _Stream) -> Any:
        if not self._checked:
            self._check_name()
        key = self.name.match(stream)
        result = self.rule.match(stream)
        return Fields({str(key): Fields() if result is _NOTHING else result})


def keyed(name: Rule, rule: Rule) -> Rule:
    """A field whose name is read from the file: ``keyed(ident, string)`` reads
    ``TypeAirAsset "./typeaa.dat"`` as ``{"TypeAirAsset": "./typeaa.dat"}``."""
    return _Keyed(name, rule)


def _separator(sep: Union[str, Sequence[str], None]) -> List[Rule]:
    if sep is None:
        return []
    if isinstance(sep, str):
        return [lit(sep)]
    return [alt(*(lit(s) for s in sep))]


def entry(
    name: str,
    value: Rule,
    key: Optional[str] = None,
    sep: Union[str, Sequence[str], None] = ":",
    repeat: bool = False,
) -> Rule:
    """``Name: value``, as ``{"name": value}``.

    Args:
        name: The word in the file, matched in any letter case.
        value: The rule for the value.
        key: The dict key; defaults to ``name`` lower-cased.
        sep: The separator: one string, several accepted ones such as
            ``(":", "?")``, or None for none at all.
        repeat: The entry may appear more than once; its value is a list
            (see :func:`field`).
    """
    return seq(kw(name), *_separator(sep), field(key or name.lower(), value, repeat))


def block(name: str, *body: Rule, key: Optional[str] = None, repeat: bool = False) -> Rule:
    """``Begin Name body End [Name]``, as ``{"name": {...body}}``.

    The name after ``End`` may be left out, as the simulation allows. With
    ``repeat=True`` the block may appear more than once, and its value is a
    list of dicts (see :func:`field`).
    """
    return seq(
        kw("Begin"),
        kw(name),
        field(key or name.lower(), seq(*body), repeat),
        kw("End"),
        opt(kw(name)),
    )


def record(
    word: str,
    *body: Rule,
    name: Rule = string,
    sep: Union[str, Sequence[str], None] = ":",
) -> Rule:
    """``Word: "Name" { body }``, as ``{"Name": {...body}}``.

    Args:
        word: The word before the separator, usually ``"ID"``.
        body: The rules for what is inside the braces.
        name: The rule for the record's name; a quoted string by default.
        sep: The separator, as for :func:`entry`.
    """
    return seq(kw(word), *_separator(sep), keyed(name, seq(lit("{"), *body, lit("}"))))


# -- named rules, headers and overrides ---------------------------------------


class _Ref(Rule):
    def __init__(self, grammar: "Grammar", name: str) -> None:
        self.grammar = grammar
        self.name = name
        self.target: Optional[Rule] = None
        self._visiting = False

    def _resolve(self) -> Rule:
        if self.target is None:
            if _declaring:
                raise _Unresolved()
            self.grammar.build()
        assert self.target is not None
        return self.target

    def _children(self) -> Sequence[Rule]:
        return () if self.target is None else (self.target,)

    def _nullable(self, nullable: Callable[[Rule], bool]) -> bool:
        return self.target is not None and nullable(self.target)

    def _compute_kind(self) -> str:
        target = self._resolve()
        if self._visiting:  # this rule refers back to itself
            return _ANY
        self._visiting = True
        try:
            return target.kind
        finally:
            self._visiting = False

    def match(self, stream: _Stream) -> Any:
        target = self.target
        if target is None:
            target = self._resolve()
        return target.match(stream)


Header = Callable[["Grammar", str], None]
"""A grammar header: a function ``header(grammar, arg)`` that declares rules."""


class Grammar:
    """A set of named rules, built from a grammar file and the headers it includes.

    Args:
        start: The name of the rule a whole file must match.

    Example::

        car = Grammar(start="car_file")
        car.include(basic, "car")            # INCLUDE_GRAMMAR("car", "basic.gh")
        car.define("car_thisgrammar", ...)   # overrides basic's default
        car.define("car_file", block("Car_File", car.ref("car_section")))
        car.parse_file("car.dat")

    The grammar is built (references resolved and every rule checked) the
    first time it is used to parse, or by calling :meth:`build`. Rules cannot
    be added after that.
    """

    def __init__(self, start: str) -> None:
        self.start = start
        self._defined: Dict[str, Rule] = {}
        self._defaults: Dict[str, Rule] = {}
        self._refs: Dict[str, _Ref] = {}
        self._included: Set[Tuple[Header, str]] = set()
        self._rules: Optional[Dict[str, Rule]] = None
        self._building = False

    def _check_open(self, name: str) -> None:
        if self._rules is not None or self._building:
            raise GrammarError(
                "cannot add rule {!r}: the grammar is already built".format(name)
            )

    def define(self, name: str, rule: Rule) -> None:
        """Define rule ``name``, overriding any header's default for it."""
        self._check_open(name)
        if name in self._defined:
            raise GrammarError("rule {!r} is defined twice".format(name))
        self._defined[name] = rule

    def default(self, name: str, rule: Rule) -> None:
        """Give rule ``name`` a default, used unless the grammar defines it. For headers."""
        self._check_open(name)
        if name in self._defaults:
            raise GrammarError("rule {!r} is given a default twice".format(name))
        self._defaults[name] = rule

    def ref(self, name: str) -> Rule:
        """Refer to rule ``name``. It is looked up when the grammar is built,
        so it may be defined later, overridden, or refer back to itself."""
        found = self._refs.get(name)
        if found is None:
            found = self._refs[name] = _Ref(self, name)
        return found

    def include(self, header: Header, arg: str) -> None:
        """Run ``header`` with ``arg`` as its ``$$ARG$$`` (``INCLUDE_GRAMMAR(arg, header)``).

        Including the same header with the same argument again does nothing,
        so headers can safely include the headers they need.
        """
        if (header, arg) not in self._included:
            self._included.add((header, arg))
            header(self, arg)

    @property
    def names(self) -> List[str]:
        """Every rule name, defined or default, sorted."""
        return sorted(set(self._defaults) | set(self._defined))

    def build(self) -> "Grammar":
        """Resolve every reference and check every rule. Returns ``self``.

        Raises:
            GrammarError: A reference or the start rule names no rule, a
                ``define`` overrides no default and is never referred to
                (usually a misspelt override), or a rule mixes kinds.
        """
        if self._rules is not None or self._building:
            return self
        rules = dict(self._defaults)
        rules.update(self._defined)
        for name in sorted(set(self._refs) | {self.start}):
            if name not in rules:
                raise GrammarError(self._unknown(name, rules))
        for name in sorted(self._defined):
            if name not in self._defaults and name not in self._refs and name != self.start:
                message = "rule {!r} is defined but overrides no default and is never used".format(
                    name
                )
                raise GrammarError(self._suggest(message, name, self._defaults))
        for name, ref in self._refs.items():
            ref.target = rules[name]
        self._building = True
        try:
            self._check_left_recursion(rules)
            for name, rule in sorted(rules.items()):
                try:
                    kind = rule.kind
                except GrammarError as error:
                    raise GrammarError("in rule {!r}: {}".format(name, error)) from None
                if kind == _ANY:
                    raise GrammarError("rule {!r} only ever refers to itself".format(name))
        except GrammarError:
            for ref in self._refs.values():
                ref.target = None
            raise
        finally:
            self._building = False
        self._rules = rules
        return self

    def _check_left_recursion(self, rules: Dict[str, Rule]) -> None:
        """Raise if a rule can reach itself without reading a token.

        A recursive-descent parser would call such a rule forever. Bison
        handles it (``xs: xs x | x ;`` is how Bison spells a list), so it
        comes up when translating grammars; here it is ``many(x, min=1)``.
        """
        # Every rule node reachable from the grammar's rules.
        nodes: List[Rule] = []
        seen: Set[int] = set()
        stack: List[Rule] = list(rules.values())
        while stack:
            node = stack.pop()
            if id(node) not in seen:
                seen.add(id(node))
                nodes.append(node)
                stack.extend(node._children())

        # Which nodes can match without reading a token, worked out by
        # repeating until nothing changes (rules can be recursive).
        empty: Set[int] = set()

        def nullable(rule: Rule) -> bool:
            return id(rule) in empty

        changed = True
        while changed:
            changed = False
            for node in nodes:
                if id(node) not in empty and node._nullable(nullable):
                    empty.add(id(node))
                    changed = True

        # A cycle among "may try before reading a token" links is left recursion.
        done: Set[int] = set()
        path: List[Rule] = []
        on_path: Dict[int, int] = {}

        def visit(node: Rule) -> None:
            on_path[id(node)] = len(path)
            path.append(node)
            for nxt in node._leading(nullable):
                if id(nxt) in on_path:
                    # Only references can close a cycle; the last one leads
                    # back to where the cycle starts.
                    refs = [r.name for r in path[on_path[id(nxt)]:] if isinstance(r, _Ref)]
                    raise GrammarError(
                        "rule {!r} is left-recursive ({}): it would call itself "
                        "forever. Write a Bison list like 'xs: xs x | x ;' as "
                        "many(x, min=1)".format(refs[-1], " -> ".join(refs[-1:] + refs))
                    )
                if id(nxt) not in done:
                    visit(nxt)
            path.pop()
            del on_path[id(node)]
            done.add(id(node))

        for name in sorted(rules):
            if id(rules[name]) not in done:
                visit(rules[name])

    def _unknown(self, name: str, rules: Dict[str, Rule]) -> str:
        return self._suggest("no rule named {!r}".format(name), name, rules)

    @staticmethod
    def _suggest(message: str, name: str, names: Dict[str, Rule]) -> str:
        suggestions = close_matches(name, names)
        if suggestions:
            message += ". Did you mean {}?".format(" or ".join(repr(s) for s in suggestions))
        return message

    def __getitem__(self, name: str) -> Rule:
        """The rule ``name`` as built: the override if there is one, else the default."""
        rules = self.build()._rules
        assert rules is not None
        if name not in rules:
            raise KeyError(self._unknown(name, rules))
        return rules[name]

    def parse(self, text: str, source: str = "") -> Any:
        """Parse a whole input text with the start rule."""
        return _parse(self[self.start], text, source)

    def parse_file(
        self, path: Union[str, Path], encoding: str = "utf-8", cache: "CacheOption" = False
    ) -> Any:
        """Read a file and parse it with the start rule. Errors name the file.

        Args:
            path: The file.
            encoding: Its text encoding.
            cache: Reuse the result saved by an earlier parse of the same
                file with the same grammar: True for the default cache
                folder, or a folder. See :mod:`pystorm._parser.cache`.
        """
        from pystorm._parser.cache import parse_cached

        rules = self.build()._rules
        assert rules is not None
        roots = [("start", self[self.start])] + sorted(rules.items())
        return parse_cached(self.parse, roots, path, encoding, cache)


__all__ = [
    "FIELDS",
    "NOTHING",
    "VALUE",
    "Fields",
    "Grammar",
    "GrammarError",
    "Header",
    "Rule",
    "alt",
    "block",
    "boolean",
    "entry",
    "field",
    "ident",
    "integer",
    "keyed",
    "kw",
    "lit",
    "many",
    "none",
    "number",
    "opt",
    "record",
    "seq",
    "string",
    "yes_no",
]
