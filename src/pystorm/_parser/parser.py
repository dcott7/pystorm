"""Read any simulation input file into a generic tree, without a grammar.

Use this to look inside a file whose grammar has not been declared yet (see
:mod:`pystorm._parser.grammar` for declaring one). It accepts the loose
syntax most of the simulation's files share::

    Begin Car_File                      Block("Car_File", [...])
    Default_Icon: "Dot"                 Entry("Default_Icon", ":", "Dot")
    Is_Fast? NONE                       Entry("Is_Fast", "?", None)
    Position: 35.2 -120.5               Entry("Position", ":", [35.2, -120.5])
    ID: "Accord" { ... }                Record("ID", "Accord", [...])
    TypeAirAsset "./typeaa.dat"         Pair("TypeAirAsset", "./typeaa.dat")
    65  35.0                            Row([65, 35.0])
    End Car_File

Grammar::

    document : item* EOF
    item     : block | keyed | pair | row
    block    : BEGIN IDENT item* END [IDENT]       the name after End is optional,
                                                   but must match when given
    keyed    : IDENT [(':' | '?') scalar*] ['{' item* '}']
    pair     : IDENT scalar                        the value ends its line
    row      : scalar+                             all on one line
    scalar   : STRING | INT | FLOAT | IDENT | NONE

A ``keyed`` item with braces is a :class:`Record`, otherwise an
:class:`Entry`. Several values on one line after a separator become a list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

from pystorm._parser.grammar import ident, keyed, many, string
from pystorm._parser.lexer import ParseError, Scalar, Token, TokenType, describe, tokenize

Value = Union[Scalar, List[Scalar]]

_SCALARS = frozenset(
    {TokenType.STRING, TokenType.INT, TokenType.FLOAT, TokenType.IDENT, TokenType.NONE}
)
_SEPARATORS = frozenset({TokenType.COLON, TokenType.QUESTION})


@dataclass
class Entry:
    """``Key: value`` or ``Key? value``. ``value`` is a list when a line holds several."""

    key: str
    sep: str
    value: Value
    line: int

    def to_dict(self) -> Dict[str, Any]:
        return {self.key: self.value}


@dataclass
class Pair:
    """``Key value`` with no separator, as in ``paths.dat``."""

    key: str
    value: Scalar
    line: int

    def to_dict(self) -> Dict[str, Any]:
        return {self.key: self.value}


@dataclass
class Row:
    """Bare values on one line, such as a table row ``65  35``."""

    values: List[Scalar]
    line: int

    def to_dict(self) -> List[Scalar]:
        return list(self.values)


@dataclass
class _Container:
    items: List["Node"]

    def find_all(self, key: str) -> Iterator["Node"]:
        """Yield the direct children named ``key`` (block name or entry key)."""
        for item in self.items:
            if not isinstance(item, Row) and _name(item) == key:
                yield item

    def find(self, key: str) -> Optional["Node"]:
        """Return the first direct child named ``key``, or None."""
        return next(self.find_all(key), None)

    def rows(self) -> List[List[Scalar]]:
        """The values of every direct child :class:`Row`."""
        return [item.values for item in self.items if isinstance(item, Row)]

    def _items_dict(self) -> List[Any]:
        return [item.to_dict() for item in self.items]


@dataclass
class Record(_Container):
    """``Key: value { ... }``, most often ``ID: "name" { ... }``."""

    key: str = ""
    value: Value = None
    line: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "value": self.value, "items": self._items_dict()}


@dataclass
class Block(_Container):
    """``Begin Name ... End Name``."""

    name: str = ""
    line: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {self.name: self._items_dict()}


@dataclass
class Document(_Container):
    """A whole file."""

    source: str = field(default="")

    def to_dict(self) -> Dict[str, Any]:
        return {"items": self._items_dict()}


Node = Union[Block, Record, Entry, Pair, Row]


def _name(node: Union[Block, Record, Entry, Pair]) -> str:
    return node.name if isinstance(node, Block) else node.key


class _Parser:
    def __init__(self, tokens: Sequence[Token], source: str) -> None:
        self.tokens = tokens
        self.pos = 0
        self.source = source

    # -- token helpers -------------------------------------------------------

    def peek(self, offset: int = 0) -> Token:
        return self.tokens[min(self.pos + offset, len(self.tokens) - 1)]

    def advance(self) -> Token:
        token = self.peek()
        self.pos += 1
        return token

    def error(self, message: str, token: Token) -> ParseError:
        return ParseError(message, token.line, token.col, self.source)

    def expect(self, ttype: TokenType, what: str) -> Token:
        token = self.peek()
        if token.type is not ttype:
            raise self.error("expected {} but found {}".format(what, describe(token)), token)
        return self.advance()

    def starts_key(self, offset: int = 0) -> bool:
        """True if the token at ``offset`` is an identifier used as a key."""
        return (
            self.peek(offset).type is TokenType.IDENT
            and self.peek(offset + 1).type in _SEPARATORS | {TokenType.LBRACE}
        )

    def same_line_scalars(self, line: int) -> List[Scalar]:
        """Consume scalars on ``line``, stopping before any that start a key."""
        values: List[Scalar] = []
        while (
            self.peek().type in _SCALARS and self.peek().line == line and not self.starts_key()
        ):
            values.append(self.advance().value)
        return values

    # -- grammar rules -------------------------------------------------------

    def document(self) -> Document:
        items = self.items(TokenType.EOF)
        return Document(items, source=self.source)

    def items(self, until: TokenType) -> List[Node]:
        items: List[Node] = []
        while self.peek().type is not until:
            items.append(self.item())
        return items

    def item(self) -> Node:
        token = self.peek()
        if token.type is TokenType.BEGIN:
            return self.block()
        if self.starts_key():
            return self.keyed()
        if token.type is TokenType.IDENT and self.is_pair():
            self.advance()
            return Pair(str(token.value), self.advance().value, token.line)
        if token.type in _SCALARS:
            return Row(self.same_line_scalars(token.line), token.line)
        raise self.error("unexpected {}".format(describe(token)), token)

    def is_pair(self) -> bool:
        """``IDENT scalar`` where the scalar is the last thing on its line."""
        value, after = self.peek(1), self.peek(2)
        return (
            value.type in _SCALARS
            and not self.starts_key(1)
            and (after.line != value.line or after.type is TokenType.EOF)
        )

    def block(self) -> Block:
        begin = self.advance()
        name = str(self.expect(TokenType.IDENT, "a block name after Begin").value)
        items: List[Node] = []
        while self.peek().type is not TokenType.END:
            if self.peek().type in (TokenType.EOF, TokenType.RBRACE):
                raise self.error(
                    "expected End {} (Begin at line {}) but found {}".format(
                        name, begin.line, describe(self.peek())
                    ),
                    self.peek(),
                )
            items.append(self.item())
        end = self.advance()
        closing = self.peek()
        if closing.type is TokenType.IDENT and closing.line == end.line:
            self.advance()
            if closing.value != name:
                raise self.error(
                    "expected End {} (Begin at line {}) but found End {}".format(
                        name, begin.line, closing.value
                    ),
                    closing,
                )
        return Block(items, name=name, line=begin.line)

    def keyed(self) -> Union[Entry, Record]:
        key_token = self.advance()
        key = str(key_token.value)
        sep = ""
        values: List[Scalar] = []
        if self.peek().type in _SEPARATORS:
            sep_token = self.advance()
            sep = str(sep_token.value)
            values = self.same_line_scalars(sep_token.line)
            if not values and self.peek().type in _SCALARS and not self.starts_key():
                # The value sits on the line after the separator.
                values = self.same_line_scalars(self.peek().line)
        value: Value = values[0] if len(values) == 1 else (values or None)
        if self.peek().type is not TokenType.LBRACE:
            return Entry(key, sep, value, key_token.line)
        brace = self.advance()
        items: List[Node] = []
        while self.peek().type is not TokenType.RBRACE:
            if self.peek().type in (TokenType.EOF, TokenType.END):
                raise self.error(
                    "expected '}}' to close {} at line {} but found {}".format(
                        key, brace.line, describe(self.peek())
                    ),
                    self.peek(),
                )
            items.append(self.item())
        self.advance()
        return Record(items, key=key, value=value, line=key_token.line)


def parse(text: str, source: str = "") -> Document:
    """Parse the text of an input file.

    Args:
        text: The file contents.
        source: The file name, used only in error messages.

    Raises:
        ParseError: If the text does not follow the shared syntax. The
            message gives the line and column.
    """
    return _Parser(tokenize(text, source), source).document()


def parse_file(path: Union[str, Path], encoding: str = "utf-8") -> Document:
    """Read and parse an input file. Errors name the file."""
    path = Path(path)
    return parse(path.read_text(encoding=encoding), source=str(path))


PATHS = many(keyed(ident, string))
"""The grammar of ``paths.dat``: ``Name "path"`` lines."""


def parse_paths(
    path: Union[str, Path], base: Union[str, Path, None] = None, encoding: str = "utf-8"
) -> Dict[str, Path]:
    """Read a ``paths.dat`` file into ``{name: full path}``.

    Relative paths are resolved against ``base``, which defaults to the
    folder holding ``paths.dat``. ``..`` parts are collapsed, but symbolic
    links are left alone and the files do not have to exist.

    Args:
        path: The ``paths.dat`` file.
        base: The folder relative paths start from, if the simulation
            resolves them from somewhere other than the ``paths.dat`` folder
            (such as the folder it was run in).
        encoding: The file's text encoding.

    Raises:
        ParseError: If a line is anything other than ``Name "path"``, or a
            name is given twice.
    """
    path = Path(path)
    start = Path(base) if base is not None else path.parent
    names: Dict[str, str] = PATHS.parse_file(path, encoding)
    return {name: Path(os.path.abspath(str(start / value))) for name, value in names.items()}
