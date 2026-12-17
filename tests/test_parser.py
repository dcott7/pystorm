"""Tests for the generic input-file lexer and parser."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, List

import pytest

from pystorm._parser import (
    Block,
    Entry,
    Pair,
    ParseError,
    Record,
    Row,
    TokenType,
    parse,
    parse_file,
    parse_paths,
    tokenize,
)
from pystorm._parser import lexer

DATA = Path(__file__).parent / "data"


def types(text: str) -> List[TokenType]:
    return [t.type for t in tokenize(text)]


@pytest.mark.parametrize(
    "pattern, matches, rejects",
    [
        (lexer._COMMENT, ["// a b", "/* a\nb */", "/**/"], ["/ a", "/* open"]),
        (lexer._SKIP, ["", " \t\r\n", "// a\n /* b */ "], ["x", "/ a"]),
        (lexer._IDENT, ["a", "_x1", "Begin", "V8"], ["8V", "a-b", ""]),
        (lexer._PUNCT, [":", "?", "{", "=", "+", "-"], ["-5", "+.5", "@"]),
        (lexer._FLOAT, ["30.0", "30.", ".5", "-1.5e3", "2E-4", "+1e3"], ["30", "e3", "."]),
        (lexer._INT, ["7", "-120", "+5"], ["7.0", "-", ""]),
        (
            lexer._STRING,
            ['""', '"a b"', r'"\"a\""', r'"ends with \\"'],
            ['"open', '"a\nb"', r'"ends with \"'],
        ),
    ],
)
def test_token_patterns(pattern: str, matches: List[str], rejects: List[str]) -> None:
    for text in matches:
        assert re.fullmatch(pattern, text), text
    for text in rejects:
        assert not re.fullmatch(pattern, text), text


# -- lexer ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("65", 65),
        ("-3", -3),
        ("+7", 7),
        ("30.0", 30.0),
        ("30.", 30.0),
        (".5", 0.5),
        ("-1.5e3", -1500.0),
        ("2E-2", 0.02),
    ],
)
def test_numbers(text: str, expected: float) -> None:
    token = tokenize(text)[0]
    assert token.value == expected
    assert type(token.value) is type(expected)


def test_strings_are_unquoted_and_unescaped() -> None:
    token = tokenize(r'"a \"b\" c\\d\n\t"')[0]
    assert token.type is TokenType.STRING
    assert token.value == 'a "b" c\\d\n\t'


def test_keywords_ignore_case() -> None:
    tokens = tokenize("Begin BEGIN end End none NONE Beginning")
    assert [t.type for t in tokens] == [
        TokenType.BEGIN,
        TokenType.BEGIN,
        TokenType.END,
        TokenType.END,
        TokenType.NONE,
        TokenType.NONE,
        TokenType.IDENT,
        TokenType.EOF,
    ]
    assert tokens[4].value is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("D+5", [(TokenType.IDENT, "D"), (TokenType.INT, 5)]),
        ("D + 5", [(TokenType.IDENT, "D"), (TokenType.PUNCT, "+"), (TokenType.INT, 5)]),
        ("D - 5", [(TokenType.IDENT, "D"), (TokenType.PUNCT, "-"), (TokenType.INT, 5)]),
        ("a-b", [(TokenType.IDENT, "a"), (TokenType.PUNCT, "-"), (TokenType.IDENT, "b")]),
        ("-120.5 -.5 +3", [(TokenType.FLOAT, -120.5), (TokenType.FLOAT, -0.5), (TokenType.INT, 3)]),
        ("- 5", [(TokenType.PUNCT, "-"), (TokenType.INT, 5)]),
        ("+-1", [(TokenType.PUNCT, "+"), (TokenType.INT, -1)]),
    ],
)
def test_plus_and_minus(text: str, expected: List[Any]) -> None:
    assert [(t.type, t.value) for t in tokenize(text)][:-1] == expected


def test_punctuation() -> None:
    assert types(": ? { } ( ) [ ] , ; = + -") == [
        TokenType.COLON,
        TokenType.QUESTION,
        TokenType.LBRACE,
        TokenType.RBRACE,
    ] + [TokenType.PUNCT] * 5 + [TokenType.SEMICOLON] + [TokenType.PUNCT] * 3 + [TokenType.EOF]


def test_comments_skipped_and_lines_tracked() -> None:
    tokens = tokenize('// one\n/* two\nthree */ A\n  "b" // end')
    assert [(t.type, t.value, t.line, t.col) for t in tokens] == [
        (TokenType.IDENT, "A", 3, 10),
        (TokenType.STRING, "b", 4, 3),
        (TokenType.EOF, None, 4, 13),
    ]
    assert [t.comments for t in tokens] == [(), (), ()]
    kept = tokenize('// one\n/* two\nthree */ A\n  "b" // end', keep_comments=True)
    assert [t.comments for t in kept] == [("// one", "/* two\nthree */"), (), ("// end",)]
    crlf = tokenize("// one  \r\n/* two */\t\r\nA", keep_comments=True)
    assert crlf[0].comments == ("// one", "/* two */")
    assert kept[:2] == tokens[:2] or [t[:4] for t in kept] == [t[:4] for t in tokens]


def test_empty_input() -> None:
    assert types("") == [TokenType.EOF]


@pytest.mark.parametrize(
    "text, message, line, col",
    [
        ("A\n  @", "unexpected character '@'", 2, 3),
        ('A "open\n', "unterminated string", 1, 3),
        ("A\n /* open", "unterminated comment", 2, 2),
        ("A / B", "unexpected character '/'", 1, 3),
        ("A * B", "unexpected character '*'", 1, 3),
    ],
)
def test_lexer_errors(text: str, message: str, line: int, col: int) -> None:
    with pytest.raises(ParseError) as info:
        tokenize(text, source="x.dat")
    assert (info.value.message, info.value.line, info.value.col) == (message, line, col)
    assert str(info.value) == "x.dat:{}:{}: {}".format(line, col, message)


def test_error_without_source() -> None:
    assert str(ParseError("bad", 1, 2)) == "1:2: bad"


# -- parser --------------------------------------------------------------------


def test_paths_are_made_full() -> None:
    paths = parse_paths(DATA / "paths_example.dat")
    assert paths == {
        "TypeAirAsset": DATA.resolve() / "typeaa.dat",
        "Squadron": Path("/full/path/to/squadron.dat"),
        "SideC2": DATA.resolve().parents[2] / "sidec2.dat",
    }
    assert all(p.is_absolute() for p in paths.values())


def test_paths_with_base(tmp_path: Path) -> None:
    paths_dat = tmp_path / "input" / "paths.dat"
    paths_dat.parent.mkdir()
    paths_dat.write_text('A "a.dat"\nB "../b.dat"\n')
    assert parse_paths(str(paths_dat), base=tmp_path / "run") == {
        "A": tmp_path / "run" / "a.dat",
        "B": tmp_path / "b.dat",
    }


@pytest.mark.parametrize(
    "text, message",
    [
        ('A: "x"', "1:2: expected a string but found ':'"),
        ("A 5", "1:3: expected a string but found integer 5"),
        ('A "x"\nB "y"\nA "z"', "3:1: 'A' is given more than once"),
        ('A "x";', "1:6: expected a name or end of file but found ';'"),
    ],
)
def test_parse_paths_errors(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "paths.dat"
    path.write_text(text)
    with pytest.raises(ParseError) as info:
        parse_paths(path)
    assert str(info.value) == "{}:{}".format(path, message)


def test_semicolons_are_not_optional() -> None:
    with pytest.raises(ParseError, match="1:5: unexpected ';'$"):
        parse("A: 1;")


def test_car_file() -> None:
    doc = parse_file(DATA / "car_ex.dat")
    car_file = doc.find("Car_File")
    assert isinstance(car_file, Block)
    defaults = car_file.find("Default_Params")
    assert isinstance(defaults, Block)
    assert defaults.items == [Entry("Default_Icon", ":", "Dot", 5)]

    cars = car_file.find("Type_Car_List")
    assert isinstance(cars, Block)
    (accord,) = cars.items
    assert isinstance(accord, Record)
    assert (accord.key, accord.value, accord.line) == ("ID", "Accord", 8)
    speed = accord.find("Speed_Profile")
    assert isinstance(speed, Block)
    engines = list(speed.find_all("ID"))
    assert [(e.value, e.rows()) for e in engines if isinstance(e, Record)] == [
        ("V8", [[65, 35]]),
        ("V6", [[60, 30.0]]),
    ]
    assert accord.find("Missing") is None

    as_json = json.loads(json.dumps(doc.to_dict()))
    mpg = as_json["items"][0]["Car_File"][1]["Type_Car_List"][0]["items"][2]
    assert mpg["MPG_Profile"][0] == {"key": "ID", "value": "V8", "items": [[21, 17]]}


def test_entries() -> None:
    doc = parse(
        """
        A: "x"
        B? NONE
        C: 1 2.5 three
        D:
           "next line"
        E:
        F: 1 G: 2
        """
    )
    assert [(e.key, e.sep, e.value) for e in doc.items if isinstance(e, Entry)] == [
        ("A", ":", "x"),
        ("B", "?", None),
        ("C", ":", [1, 2.5, "three"]),
        ("D", ":", "next line"),
        ("E", ":", None),
        ("F", ":", 1),
        ("G", ":", 2),
    ]


def test_records() -> None:
    doc = parse('ID: NONE { X: 1 }\nThing { 1 2 }\nKey:\n{ }')
    assert [(r.key, r.value, len(r.items)) for r in doc.items if isinstance(r, Record)] == [
        ("ID", None, 1),
        ("Thing", None, 1),
        ("Key", None, 0),
    ]
    assert doc.to_dict()["items"][0] == {"key": "ID", "value": None, "items": [{"X": 1}]}


def test_pairs_and_rows() -> None:
    doc = parse('Name "v"\nFlag NONE\n1 2 3\nx y z\nlast 4')
    assert doc.items == [
        Pair("Name", "v", 1),
        Pair("Flag", None, 2),
        Row([1, 2, 3], 3),
        Row(["x", "y", "z"], 4),
        Pair("last", 4, 5),
    ]
    assert doc.rows() == [[1, 2, 3], ["x", "y", "z"]]
    assert doc.items[0].to_dict() == {"Name": "v"}


def test_rows_split_by_line() -> None:
    doc = parse("Begin T\n1 2\n3 4\nEnd")
    block = doc.items[0]
    assert isinstance(block, Block)
    assert block.rows() == [[1, 2], [3, 4]]


def test_end_name_is_optional() -> None:
    doc = parse("Begin A\nEnd\nB: 1")
    assert doc.items == [Block([], name="A", line=1), Entry("B", ":", 1, 3)]


def test_empty_document() -> None:
    doc = parse("// nothing here\n")
    assert doc.items == []
    assert doc.to_dict() == {"items": []}


@pytest.mark.parametrize(
    "text, message",
    [
        ("Begin A\nEnd B", "2:5: expected End A (Begin at line 1) but found End B"),
        ("Begin A\nX: 1", "2:5: expected End A (Begin at line 1) but found end of file"),
        ("Begin A\n}", "2:1: expected End A (Begin at line 1) but found '}'"),
        ("Begin 5", "1:7: expected a block name after Begin but found integer 5"),
        ("ID: 1 {\nX: 2", "2:5: expected '}' to close ID at line 1 but found end of file"),
        ("ID: 1 { End", "1:9: expected '}' to close ID at line 1 but found 'End'"),
        ("End", "1:1: unexpected 'End'"),
        ("= A", "1:1: unexpected '='"),
    ],
)
def test_parse_errors(text: str, message: str) -> None:
    with pytest.raises(ParseError) as info:
        parse(text, source="f.dat")
    assert str(info.value) == "f.dat:" + message


def test_parse_file_names_source(tmp_path: Path) -> None:
    path = tmp_path / "bad.dat"
    path.write_text("Begin A\n")
    with pytest.raises(ParseError, match=r"bad\.dat:2:1:"):
        parse_file(path)
    path.write_text("A: 1")
    assert parse_file(str(path)).source == str(path)
