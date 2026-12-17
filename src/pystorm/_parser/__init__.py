"""Read simulation input files (``.dat``).

Declare a file's grammar with the helpers in :mod:`pystorm._parser.grammar`
(one helper per Bison construct) and parse it into nested dicts::

    from pystorm._parser import block, entry, many, number, record, seq, field, string

    speeds = seq(field("highway", number), field("city", number))
    CAR_FILE = block("Car_File",
        block("Default_Params", entry("Default_Icon", string)),
        block("Type_Car_List", many(record("ID",
            entry("Icon", string),
            block("Speed_Profile", many(record("ID", speeds))),
        ))),
    )
    CAR_FILE.parse_file("car.dat")

Grammars made of named rules, with headers whose defaults a grammar file can
override, are built with :class:`Grammar`.

A run's input files are found through its ``paths.dat`` and parsed on first
use with :func:`load_inputs`; parse results can be cached on disk
(``cache=True``).

To look inside a file whose grammar has not been declared yet, use
:func:`parse_file`, which reads the syntax most files share into a generic
tree.
"""

from __future__ import annotations

from pystorm._parser.cache import CacheOption, clear_cache, default_cache_dir
from pystorm._parser.grammar import (
    FIELDS,
    NOTHING,
    VALUE,
    Fields,
    Grammar,
    GrammarError,
    Header,
    Rule,
    alt,
    block,
    boolean,
    entry,
    field,
    ident,
    integer,
    keyed,
    kw,
    lit,
    many,
    none,
    number,
    opt,
    record,
    seq,
    string,
    yes_no,
)
from pystorm._parser.inputs import InputFiles, Parser, load_inputs
from pystorm._parser.lexer import ParseError, Token, TokenType, tokenize
from pystorm._parser.parser import (
    PATHS,
    Block,
    Document,
    Entry,
    Node,
    Pair,
    Record,
    Row,
    parse,
    parse_file,
    parse_paths,
)

__all__ = [
    "CacheOption",
    "FIELDS",
    "NOTHING",
    "PATHS",
    "VALUE",
    "Block",
    "Document",
    "Entry",
    "Fields",
    "Grammar",
    "GrammarError",
    "Header",
    "InputFiles",
    "Node",
    "Pair",
    "ParseError",
    "Parser",
    "Record",
    "Row",
    "Rule",
    "Token",
    "TokenType",
    "alt",
    "block",
    "boolean",
    "clear_cache",
    "default_cache_dir",
    "entry",
    "field",
    "ident",
    "integer",
    "keyed",
    "kw",
    "lit",
    "load_inputs",
    "many",
    "none",
    "number",
    "opt",
    "parse",
    "parse_file",
    "parse_paths",
    "record",
    "seq",
    "string",
    "tokenize",
    "yes_no",
]
