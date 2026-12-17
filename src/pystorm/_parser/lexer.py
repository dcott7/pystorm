"""Split simulation input text into tokens.

The lexer knows nothing about any particular input file. It recognizes the
pieces every file is made of: words, quoted strings, numbers, the keywords
``Begin``, ``End`` and ``NONE`` (in any letter case), and punctuation.
Whitespace and C-style comments (``// ...`` and ``/* ... */``) are skipped.
With ``keep_comments=True`` each comment is kept on the token that follows
it, so a formatter can put the comments back.

Every token records the line and column it started on, so errors can point
at the exact place in the file.

The lexer is written for speed (a 3-million-line file is millions of tokens):
one regex match per token, with the whitespace and comments before a token
matched as part of it, and tokens built as plain tuples.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Callable, Dict, List, NamedTuple, Tuple, Union, cast

from pystorm.errors import PystormError

Scalar = Union[str, int, float, None]


class TokenType(Enum):
    """The kinds of token the lexer produces."""

    BEGIN = "Begin"
    END = "End"
    NONE = "NONE"
    IDENT = "identifier"
    STRING = "string"
    INT = "integer"
    FLOAT = "number"
    COLON = "':'"
    QUESTION = "'?'"
    LBRACE = "'{'"
    RBRACE = "'}'"
    SEMICOLON = "';'"
    PUNCT = "punctuation"
    EOF = "end of file"


class Token(NamedTuple):
    """One token of input.

    Attributes:
        type: What kind of token this is.
        value: The token's value. Strings are unquoted and unescaped,
            numbers are ``int`` or ``float``, ``NONE`` is ``None``, and
            keywords and punctuation keep their text as written.
        line: The 1-based line the token starts on.
        col: The 1-based column the token starts on.
        comments: The comments between the previous token and this one,
            as written (including ``//`` or ``/* */``) but without trailing
            whitespace, so a ``\\r`` from Windows line endings is dropped.
            Empty unless the text was tokenized with ``keep_comments=True``.
    """

    type: TokenType
    value: Scalar
    line: int
    col: int
    comments: Tuple[str, ...] = ()


class ParseError(PystormError, ValueError):
    """The input could not be read.

    Attributes:
        message: What went wrong, without the location.
        line: The 1-based line of the problem.
        col: The 1-based column of the problem.
        source: The file name, when the text came from a file.
    """

    def __init__(self, message: str, line: int, col: int, source: str = "") -> None:
        self.message = message
        self.line = line
        self.col = col
        self.source = source
        super().__init__(
            "{}{}:{}: {}".format(source + ":" if source else "", line, col, message)
        )


def describe(token: Token) -> str:
    """Describe a token for an error message: ``string 'x'``, ``'End'``, ``end of file``."""
    if token.type in (TokenType.EOF, TokenType.NONE):
        return token.type.value
    if token.type in (TokenType.STRING, TokenType.INT, TokenType.FLOAT):
        return "{} {!r}".format(token.type.value, token.value)
    return repr(token.value)


def _casings(word: str) -> List[str]:
    """Every upper/lower-case spelling of ``word``."""
    spellings = [""]
    for char in word:
        spellings = [s + c for s in spellings for c in {char.lower(), char.upper()}]
    return spellings


# Every spelling is listed so the lexer can look a word up without lower-casing it.
_KEYWORDS: Dict[str, TokenType] = {
    spelling: ttype
    for word, ttype in (("begin", TokenType.BEGIN), ("end", TokenType.END), ("none", TokenType.NONE))
    for spelling in _casings(word)
}

_PUNCTUATION: Dict[str, TokenType] = {
    ":": TokenType.COLON,
    "?": TokenType.QUESTION,
    "{": TokenType.LBRACE,
    "}": TokenType.RBRACE,
    ";": TokenType.SEMICOLON,
}

# The pieces of the token regex. Each is a plain pattern with no capturing
# groups, so it can be tested on its own.

_COMMENT = r"//[^\n]*|/\*[\s\S]*?\*/"
"""A ``// line`` comment or a ``/* block */`` comment (which may span lines)."""

_SKIP = r"(?:[ \t\r\n]+|{})*".format(_COMMENT)
"""The whitespace and comments before a token."""

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
"""An identifier, or a keyword such as ``Begin`` (told apart after matching)."""

_PUNCT = r"[:?{}()\[\],;=]|[+-](?!\.?\d)"
"""Punctuation. A ``+`` or ``-`` directly before a digit is the number's sign
(``-120.5``, and ``D+5`` is ``D`` then ``+5``); anywhere else it is
punctuation (``D + 5``, ``a - b``)."""

_FLOAT = r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+"
"""A number with a decimal point or an exponent: ``30.0``, ``.5``, ``1e3``."""

_INT = r"[+-]?\d+"
"""A whole number."""

_STRING = r'"(?:[^"\\\n]|\\.)*"'
"""A double-quoted string on one line; a backslash escapes the next character,
so ``"\\"a\\""`` and ``"ends with \\\\"`` are each one string."""

# Group 1 is _SKIP; the group number of the token itself says its kind
# (groups are numbered because looking a number up is faster than a name).
# The kinds are tried in this order: _FLOAT must come before _INT so "30.0"
# is one token. Strings may not span lines, so only group 1 can hold
# newlines. Everything is one regex so each token costs one match.
_TOKEN_KINDS = (
    _IDENT,  # 2 identifier or keyword
    _PUNCT,  # 3 punctuation
    _FLOAT,  # 4 float
    _INT,  # 5 integer
    _STRING,  # 6 string
    r"\Z",  # 7 end of text
    r".",  # 8 anything else: an error
)
_TOKEN_RE = re.compile(
    "({})(?:{})".format(_SKIP, "|".join("({})".format(kind) for kind in _TOKEN_KINDS))
)
_COMMENT_RE = re.compile(_COMMENT)

_ESCAPE_RE = re.compile(r"\\(.)")
_ESCAPES = {"n": "\n", "t": "\t"}


def _unescape(body: str) -> str:
    return _ESCAPE_RE.sub(lambda m: _ESCAPES.get(m.group(1), m.group(1)), body)


def tokenize(text: str, source: str = "", keep_comments: bool = False) -> List[Token]:
    """Split ``text`` into tokens.

    Args:
        text: The contents of an input file.
        source: The file name, used only in error messages.
        keep_comments: Keep each comment on the token after it
            (``Token.comments``). Off by default because it is slower.

    Returns:
        The tokens in order. The last one is always ``TokenType.EOF``.

    Raises:
        ParseError: On a character no token can start with, such as an
            unclosed string or a stray ``@``.
    """
    tokens: List[Token] = []
    append = tokens.append
    # tuple.__new__ skips NamedTuple's slower Python-level __new__.
    new = cast(Callable[[Any, Tuple[Any, ...]], Token], tuple.__new__)
    keywords = _KEYWORDS
    punctuation = _PUNCTUATION
    ident = TokenType.IDENT
    line = 1
    line_start = 0  # offset of the first character of the current line
    comments: Tuple[str, ...] = ()
    for match in _TOKEN_RE.finditer(text):
        before = match.group(1)
        if before:
            newlines = before.count("\n")
            if newlines:
                line += newlines
                line_start = match.start() + before.rindex("\n") + 1
            if keep_comments:
                comments = tuple(c.rstrip() for c in _COMMENT_RE.findall(before))
        kind = match.lastindex
        raw = match.group(kind)  # type: ignore[arg-type]  # always set: one group matches
        col = match.end(1) - line_start + 1
        value: Scalar = raw
        if kind == 2:
            ttype = keywords.get(raw, ident)
            if ttype is TokenType.NONE:
                value = None
        elif kind == 3:
            ttype = punctuation.get(raw, TokenType.PUNCT)
        elif kind == 4:
            ttype, value = TokenType.FLOAT, float(raw)
        elif kind == 5:
            ttype, value = TokenType.INT, int(raw)
        elif kind == 6:
            ttype = TokenType.STRING
            value = _unescape(raw[1:-1]) if "\\" in raw else raw[1:-1]
        elif kind == 7:
            append(new(Token, (TokenType.EOF, None, line, col, comments)))
            return tokens
        elif raw == '"':
            raise ParseError("unterminated string", line, col, source)
        elif text.startswith("/*", match.end(1)):
            raise ParseError("unterminated comment", line, col, source)
        else:
            raise ParseError("unexpected character {!r}".format(raw), line, col, source)
        append(new(Token, (ttype, value, line, col, comments)))
        if comments:
            comments = ()
    raise AssertionError("unreachable: the end of the text always matches")  # pragma: no cover
