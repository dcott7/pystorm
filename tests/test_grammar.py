"""Tests for the grammar helpers, with the car file as the worked example."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

import pytest

from pystorm._parser import (
    FIELDS,
    NOTHING,
    VALUE,
    GrammarError,
    ParseError,
    Rule,
    alt,
    block,
    boolean,
    entry,
    Grammar,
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

DATA = Path(__file__).parent / "data"

# The worked example: tests/data/car_ex.dat.
SPEEDS = seq(field("highway", number), field("city", number))

CAR_FILE = block(
    "Car_File",
    block("Default_Params", entry("Default_Icon", string)),
    block(
        "Type_Car_List",
        many(
            record(
                "ID",
                entry("Icon", string),
                block("Speed_Profile", many(record("ID", SPEEDS))),
                block("MPG_Profile", many(record("ID", SPEEDS))),
            )
        ),
    ),
)


def error(rule: Rule, text: str) -> str:
    with pytest.raises(ParseError) as info:
        rule.parse(text)
    return str(info.value)


# -- the car file --------------------------------------------------------------


def test_car_file() -> None:
    result = CAR_FILE.parse_file(DATA / "car_ex.dat")
    assert result == {
        "car_file": {
            "default_params": {"default_icon": "Dot"},
            "type_car_list": {
                "Accord": {
                    "icon": "square",
                    "speed_profile": {
                        "V8": {"highway": 65, "city": 35},
                        "V6": {"highway": 60, "city": 30.0},
                    },
                    "mpg_profile": {
                        "V8": {"highway": 21, "city": 17},
                        "V6": {"highway": 23, "city": 19},
                    },
                }
            },
        }
    }
    assert json.loads(json.dumps(result)) == result


def test_car_file_errors_name_the_file(tmp_path: Path) -> None:
    path = tmp_path / "car.dat"
    path.write_text("Begin Car_File\nBegin Default_Params\nDefault_Icon \"x\"")
    with pytest.raises(ParseError) as info:
        CAR_FILE.parse_file(str(path))
    assert str(info.value) == "{}:3:14: expected ':' but found string 'x'".format(path)


def test_duplicate_record_names() -> None:
    text = """
    Begin Car_File
      Begin Default_Params Default_Icon: "Dot" End Default_Params
      Begin Type_Car_List
        ID: "A" { Icon: "s"
          Begin Speed_Profile ID: "V8" { 1 2 } ID: "V8" { 3 4 } End
          Begin MPG_Profile End MPG_Profile }
      End Type_Car_List
    End Car_File
    """
    assert error(CAR_FILE, text) == "6:48: 'V8' is given more than once"


# -- tokens --------------------------------------------------------------------


@pytest.mark.parametrize(
    "rule, text, expected",
    [
        (number, "65", 65),
        (number, "-1.5", -1.5),
        (integer, "7", 7),
        (string, '"a b"', "a b"),
        (ident, "V8", "V8"),
        (none, "None", None),
        (boolean, "TRUE", True),
        (boolean, "false", False),
        (yes_no, "Yes", True),
        (yes_no, "NO", False),
        (yes_no, "y", True),
        (yes_no, "N", False),
    ],
)
def test_token_rules(rule: Rule, text: str, expected: Any) -> None:
    assert rule.parse(text) == expected


@pytest.mark.parametrize(
    "rule, text, message",
    [
        (integer, "6.5", "1:1: expected an integer but found number 6.5"),
        (boolean, "yes", "1:1: expected 'false' or 'true' but found 'yes'"),
        (yes_no, '"yes"', "1:1: expected 'n', 'no', 'y' or 'yes' but found string 'yes'"),
        (number, "", "1:1: expected a number but found end of file"),
        (number, "1 2", "1:3: expected end of file but found integer 2"),
        (none, "1", "1:1: expected NONE but found integer 1"),
    ],
)
def test_token_errors(rule: Rule, text: str, message: str) -> None:
    assert error(rule, text) == message


def test_kw_and_lit_produce_nothing() -> None:
    assert seq(kw("Begin"), kw("Thing"), lit(";")).parse("BEGIN thing ;") is None
    assert kw("x").kind == lit(";").kind == NOTHING
    assert error(lit(";"), ":") == "1:1: expected ';' but found ':'"
    assert error(kw("End"), "Begin") == "1:1: expected 'End' but found 'Begin'"


# -- combinators ---------------------------------------------------------------


def test_seq_results() -> None:
    assert seq(number, number).parse("1 2") == [1, 2]
    assert seq(lit("("), number, lit(")")).parse("( 1 )") == 1
    assert seq(field("a", number), lit(";"), field("b", number)).parse("1 ; 2") == {"a": 1, "b": 2}
    assert seq().parse("") is None
    assert seq(number, number).kind == VALUE
    assert seq(field("a", number)).kind == FIELDS


def test_seq_rejects_mixed_kinds() -> None:
    with pytest.raises(GrammarError, match="cannot mix unnamed values with fields"):
        seq(number, field("a", number))


def test_alt() -> None:
    value = alt(number, string, none)
    assert [value.parse(t) for t in ("1", '"x"', "NONE")] == [1, "x", None]
    assert error(value, ";") == "1:1: expected NONE, a number or a string but found ';'"
    assert (number | string).parse('"y"') == "y"
    # Nested alts flatten, so the error lists every choice.
    assert error(number | (string | boolean), ";").endswith(
        "expected 'false', 'true', a number or a string but found ';'"
    )


def test_alt_reports_furthest_failure() -> None:
    rule = alt(seq(kw("A"), number, number), seq(kw("A"), string))
    assert error(rule, "A 1 ;") == "1:5: expected a number but found ';'"


def test_alt_checks_kinds() -> None:
    with pytest.raises(GrammarError, match="needs at least one alternative"):
        alt()
    with pytest.raises(GrammarError, match="must all produce the same kind"):
        alt(number, field("a", number))


def test_many() -> None:
    assert many(number).parse("1 2 3") == [1, 2, 3]
    assert many(number).parse("") == []
    assert many(entry("A", number) | entry("B", number)).parse("B: 2 A: 1") == {"a": 1, "b": 2}
    assert many(lit(";")).parse("; ;") is None
    assert error(many(number, min=2), "1") == "1:2: expected a number but found end of file"
    # A rule that matches without consuming anything does not loop forever.
    assert many(opt(number)).parse("") == []


def test_opt() -> None:
    assert opt(number).parse("") is None
    assert opt(number, default=0).parse("") == 0
    assert opt(number).parse("5") == 5
    assert seq(field("a", number), opt(entry("B", number))).parse("1") == {"a": 1}
    assert seq(kw("A"), opt(lit(";"))).parse("A") is None


def test_map() -> None:
    assert number.map(lambda x: x * 2).parse("4") == 8
    assert lit(";").map(lambda x: "semicolon" if x is None else x).parse(";") == "semicolon"
    assert seq(kw("D"), lit("+"), integer).map(lambda d: ("D", d)).kind == VALUE


def test_base_rule_is_abstract() -> None:
    with pytest.raises(NotImplementedError):
        Rule().parse("")


# -- fields --------------------------------------------------------------------


def test_field_nesting() -> None:
    rule = field("outer", seq(field("a", number), field("b", number)))
    assert rule.parse("1 2") == {"outer": {"a": 1, "b": 2}}
    assert field("empty", kw("X")).parse("x") == {"empty": {}}


def test_keyed() -> None:
    assert many(keyed(ident, string)).parse('A "x" B "y"') == {"A": "x", "B": "y"}
    assert keyed(integer, kw("X")).parse("5 X") == {"5": {}}
    with pytest.raises(GrammarError, match="must produce a value"):
        keyed(kw("x"), number)


def test_entry_options() -> None:
    assert entry("Max_Speed", number).parse("max_speed: 5") == {"max_speed": 5}
    assert entry("Max_Speed", number, key="speed").parse("Max_Speed: 5") == {"speed": 5}
    either = entry("On", yes_no, sep=(":", "?"))
    assert [either.parse(t) for t in ("On: yes", "On? no")] == [{"on": True}, {"on": False}]
    assert entry("Path", string, sep=None).parse('Path "x"') == {"path": "x"}
    assert error(entry("A", number), "A? 1") == "1:2: expected ':' but found '?'"


def test_block_options() -> None:
    assert block("Empty").parse("Begin Empty End Empty") == {"empty": {}}
    assert block("Empty", key="e").parse("begin empty end") == {"e": {}}
    assert block("Rows", many(seq(number, number))).parse("Begin Rows 1 2 3 4 End") == {
        "rows": [[1, 2], [3, 4]]
    }
    assert error(block("A"), "Begin A End B") == "1:13: expected 'A' or end of file but found 'B'"


def test_record_options() -> None:
    rule = many(record("Type", entry("N", number), name=ident, sep=None))
    assert rule.parse("Type F16 { N: 1 } Type F22 { N: 2 }") == {"F16": {"n": 1}, "F22": {"n": 2}}
    assert record("ID").parse('ID: "x" { }') == {"x": {}}
    assert record("ID", SPEEDS).parse('ID: NONE_ { 1 2 }'.replace("NONE_", '"n"')) == {
        "n": {"highway": 1, "city": 2}
    }


# -- grammars, headers and overrides -------------------------------------------


def units(g: Grammar, arg: str) -> None:
    """A header included by ``basic``: ``$$ARG$$_unit``."""
    g.default(arg + "_unit", kw("mph").map(lambda _: "mph") | kw("kph").map(lambda _: "kph"))


def basic(g: Grammar, arg: str) -> None:
    """Stands for basic.gh: ``$$ARG$$_thisgrammar`` and ``$$ARG$$_section``."""
    g.include(units, arg)
    g.default(arg + "_thisgrammar", number | none)
    g.default(
        arg + "_section",
        block(
            arg,
            entry("Value", g.ref(arg + "_thisgrammar")),
            opt(entry("Unit", g.ref(arg + "_unit"))),
        ),
    )


def test_header_default_is_used() -> None:
    g = Grammar(start="car_section")
    g.include(basic, "car")
    assert g.parse("Begin car Value: 5 Unit: MPH End car") == {"car": {"value": 5, "unit": "mph"}}
    assert g.parse("Begin car Value: NONE End") == {"car": {"value": None}}


@pytest.mark.parametrize("define_first", [False, True])
def test_define_overrides_default_even_inside_header_rules(define_first: bool) -> None:
    g = Grammar(start="car_section")
    if define_first:
        g.define("car_thisgrammar", string)
    g.include(basic, "car")
    if not define_first:
        g.define("car_thisgrammar", string)
    assert g.parse('Begin car Value: "fast" End car') == {"car": {"value": "fast"}}
    assert "expected a string but found integer 5" in error(g["car_section"], "Begin car Value: 5 End")


def test_same_header_with_two_args() -> None:
    g = Grammar(start="file")
    g.include(basic, "car")
    g.include(basic, "truck")
    g.include(basic, "car")  # already included: no "default given twice" error
    g.define("truck_unit", kw("tons").map(lambda _: "tons"))
    g.define("file", seq(g.ref("car_section"), g.ref("truck_section")))
    text = "Begin car Value: 1 Unit: kph End Begin truck Value: 2 Unit: tons End"
    assert g.parse(text) == {"car": {"value": 1, "unit": "kph"}, "truck": {"value": 2, "unit": "tons"}}
    assert g.names == [
        "car_section",
        "car_thisgrammar",
        "car_unit",
        "file",
        "truck_section",
        "truck_thisgrammar",
        "truck_unit",
    ]


def test_recursive_rules(tmp_path: Path) -> None:
    g = Grammar(start="expr")
    g.define("expr", number | seq(lit("("), g.ref("expr"), lit(")")))
    assert g.parse("((3))") == 3
    path = tmp_path / "x.dat"
    path.write_text("(4)")
    assert g.parse_file(path) == 4
    # A rule using a reference builds its grammar on first use.
    other = Grammar(start="list")
    other.define("list", seq(lit("["), many(other.ref("item")), lit("]")))
    other.define("item", number | other.ref("list"))
    assert other.ref("list").parse("[1 [2 3] []]") == [1, [2, 3], []]


def test_record_named_by_a_rule() -> None:
    g = Grammar(start="cars")
    g.define("cars", many(record("ID", entry("N", number), name=g.ref("car_name"))))
    g.define("car_name", string | ident)
    assert g.parse('ID: "A" { N: 1 } ID: B { N: 2 }') == {"A": {"n": 1}, "B": {"n": 2}}

    bad = Grammar(start="r")
    bad.define("r", record("ID", name=bad.ref("nothing")))
    bad.define("nothing", kw("x"))
    with pytest.raises(GrammarError, match="name rule of keyed"):
        bad.parse('ID: x { }')


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda g: g.define("start", g.ref("car_thisgramar")),
         "no rule named 'car_thisgramar'. Did you mean 'car_thisgrammar'?"),
        (lambda g: g.define("other", number), "no rule named 'start'"),
        (lambda g: (g.define("start", number), g.define("car_thisgramar", string)),
         "rule 'car_thisgramar' is defined but overrides no default and is never used. "
         "Did you mean 'car_thisgrammar'?"),
        (lambda g: g.define("start", seq(number, g.ref("car_section"))),
         "in rule 'start': a sequence cannot mix unnamed values with fields"),
        (lambda g: g.define("start", g.ref("start")), "rule 'start' is left-recursive"),
        # Recursion with no way out: "( ( ( ..." never ends.
        (lambda g: g.define("start", seq(lit("("), g.ref("start"), lit(")"))),
         "rule 'start' only ever refers to itself"),
        (lambda g: g.define("start", seq(lit("("), g.ref("start") | g.ref("start"))),
         "rule 'start' only ever refers to itself"),
    ],
)
def test_build_errors(build: Any, message: str) -> None:
    g = Grammar(start="start")
    g.include(basic, "car")
    build(g)
    with pytest.raises(GrammarError) as info:
        g.build()
    assert str(info.value).startswith(message)


def test_declaration_errors() -> None:
    g = Grammar(start="a")
    g.define("a", number)
    with pytest.raises(GrammarError, match="rule 'a' is defined twice"):
        g.define("a", string)
    g.default("b", number)
    with pytest.raises(GrammarError, match="rule 'b' is given a default twice"):
        g.default("b", string)
    with pytest.raises(GrammarError, match="no rule named 'zzz'$"):
        Grammar(start="zzz").build()


def test_grammar_is_fixed_once_built() -> None:
    g = Grammar(start="a")
    g.define("a", number)
    assert g.build().build() is g
    with pytest.raises(GrammarError, match="cannot add rule 'b': the grammar is already built"):
        g.define("b", number)
    with pytest.raises(KeyError, match="no rule named 'b'"):
        g["b"]


def test_failed_build_can_be_fixed() -> None:
    g = Grammar(start="a")
    g.define("a", seq(lit("("), g.ref("b"), lit(")")))
    with pytest.raises(GrammarError, match="no rule named 'b'"):
        g.parse("(1)")
    g.define("b", number)
    assert g.parse("(1)") == 1


@pytest.mark.parametrize(
    "define, cycle",
    [
        # Bison's list idiom, translated directly.
        (lambda g: g.define("start", seq(g.ref("start"), number) | number), "start -> start"),
        # Through another rule, after parts that can match nothing.
        (
            lambda g: (
                g.define("start", seq(opt(lit(";")), g.ref("b")) | number),
                g.define("b", seq(many(lit(",")), field("x", g.ref("start")))),
            ),
            "b -> start -> b",
        ),
        # A record whose name rule can be empty, then the body recurses.
        (
            lambda g: (
                g.define("start", keyed(g.ref("name"), g.ref("start")) | field("n", number)),
                g.define("name", opt(ident)),
            ),
            "start -> start",
        ),
    ],
)
def test_left_recursion_is_reported(define: Any, cycle: str) -> None:
    g = Grammar(start="start")
    define(g)
    with pytest.raises(GrammarError) as info:
        g.build()
    assert str(info.value) == (
        "rule {!r} is left-recursive ({}): it would call itself forever. "
        "Write a Bison list like 'xs: xs x | x ;' as many(x, min=1)".format(cycle.split()[0], cycle)
    )


def test_recursion_after_a_token_is_fine() -> None:
    g = Grammar(start="start")
    g.define("start", seq(lit("("), opt(g.ref("start")), lit(")")) | many(number, min=1))
    g.define("unused_name", keyed(ident, number))
    g.default("unused_name", keyed(ident, number))
    g.default("all_optional", seq(opt(lit(";")), many(lit(","))))
    assert g.parse("(())") is None
    assert g.parse("(1 2)") == [1, 2]


def test_left_recursion_of_the_list_kind_written_with_many() -> None:
    g = Grammar(start="xs")
    g.define("xs", many(number, min=1))
    assert g.parse("1 2 3") == [1, 2, 3]


def test_action_errors_get_a_location(tmp_path: Path) -> None:
    def dms(parts: List[int]) -> float:
        d, m, s = parts
        if not 0 <= m < 60:
            raise ValueError("invalid coordinate {}:{:02}:{:02}".format(d, m, s))
        return d + m / 60 + s / 3600

    coordinate = seq(integer, lit(":"), integer, lit(":"), integer).map(dms)
    rule = many(entry("Lat", coordinate))
    assert rule.parse("Lat: 10:30:00") == {"lat": 10.5}
    path = tmp_path / "pos.dat"
    path.write_text("Lat: 10:30:00\n  Lat: 12:61:00")
    with pytest.raises(ParseError) as info:
        many(seq(kw("Lat"), lit(":"), coordinate)).parse_file(path)
    assert str(info.value) == "{}:2:8: invalid coordinate 12:61:00".format(path)
    assert isinstance(info.value.__cause__, ValueError)


@pytest.mark.parametrize("fail", [lambda v: v + "x", lambda v: v / 0])
def test_type_and_arithmetic_errors_get_a_location(fail: Any) -> None:
    assert error(number.map(fail), "5").startswith("1:1: ")


def test_parse_errors_from_actions_pass_through() -> None:
    inner = many(number)
    rule = string.map(lambda text: inner.parse(text, source="inner"))
    assert rule.parse('"1 2"') == [1, 2]
    assert error(rule, '"1 x"') == "inner:1:3: expected a number or end of file but found 'x'"


# -- choosing among many alternatives --------------------------------------------

SECTIONS = alt(*(block("Section_%d" % i, entry("Value", number)) for i in range(20)))


def test_big_alt_picks_by_the_first_two_tokens() -> None:
    rule = many(SECTIONS)
    text = "Begin Section_7 Value: 1 End Begin Section_19 Value: 2 End Begin section_7 Value: 3 End"
    with pytest.raises(ParseError, match="'section_7' is given more than once"):
        rule.parse(text)
    assert rule.parse(text.replace("section_7 Value: 3", "Section_0 Value: 3")) == {
        "section_7": {"value": 1},
        "section_19": {"value": 2},
        "section_0": {"value": 3},
    }


def test_big_alt_errors_are_unchanged() -> None:
    message = error(SECTIONS, "Begin Unknown Value: 1 End")
    assert message.startswith("1:7: expected 'Section_0', 'Section_1', 'Section_10'")
    assert message.endswith("or 'Section_9' but found 'Unknown'")
    assert error(SECTIONS, "Begin Section_3 Value: x End") == (
        "1:24: expected a number but found 'x'"
    )
    assert error(SECTIONS, "") == "1:1: expected 'Begin' but found end of file"


def test_big_alt_keeps_first_match_order() -> None:
    # Several alternatives fit; the first one listed wins, as without lookahead.
    rule = alt(
        seq(kw("A"), number).map(lambda v: ("first", v)),
        seq(kw("A"), integer).map(lambda v: ("second", v)),
        number.map(lambda v: ("number", v)),
        string.map(lambda v: ("string", v)),
    )
    assert rule.parse("A 1") == ("first", 1)
    assert rule.parse("7") == ("number", 7)
    assert rule.parse('"s"') == ("string", "s")


@pytest.mark.parametrize(
    "choice, text, expected",
    [
        # Every kind of rule can be an alternative, and is chosen correctly.
        (record("ID", entry("N", number)).map(dict), 'ID: "r" { N: 1 }', {"r": {"n": 1}}),
        (keyed(opt(ident), number).map(lambda d: d), "x 5", {"x": 5}),
        (many(lit(","), min=1).map(lambda _: "commas"), ", , ,", "commas"),
        (seq(many(lit("=")), kw("eq")).map(lambda _: "eq"), "= = eq", "eq"),
        (many(seq(kw("x"), kw("y")), min=1).map(lambda _: "xy"), "x y x y", "xy"),
        (seq(opt(lit("!")), kw("not")).map(lambda _: "not"), "not", "not"),
        (field("y", yes_no).map(lambda d: d), "yes", {"y": True}),
        (seq(alt(kw("p"), kw("q")), number).map(lambda v: ("pq", v)), "q 2", ("pq", 2)),
        (seq(kw("long"), kw("sequence"), kw("of"), kw("words")).map(lambda _: "w"),
         "long sequence of words", "w"),
    ],
)
def test_each_kind_of_rule_as_an_alternative(choice: Rule, text: str, expected: Any) -> None:
    others = [kw("filler%d" % i).map(lambda _: "filler") for i in range(4)]
    assert alt(*others, choice).parse(text) == expected
    assert alt(choice, *others).parse("filler2") == "filler"


def test_big_alt_with_recursive_rules() -> None:
    g = Grammar(start="expr")
    g.define(
        "expr",
        alt(
            number,
            seq(lit("("), g.ref("expr"), lit(")")),
            seq(lit("["), many(g.ref("expr")), lit("]")).map(len),
            seq(kw("neg"), g.ref("expr")).map(lambda v: -v),
            seq(kw("wrapped"), g.ref("wrapper")),
        ),
    )
    # A rule that starts with a recursive reference may start with anything.
    g.define("wrapper", seq(g.ref("expr"), opt(lit(";"))) | seq(lit("{"), g.ref("expr"), lit("}")))
    assert g.parse("neg (5)") == -5
    assert g.parse("[1 2 (3)]") == 3
    assert g.parse("wrapped { 4 }") == 4
    assert g.parse("wrapped 6 ;") == 6


# -- fields that may repeat ------------------------------------------------------


def test_repeated_entries_collect_a_list() -> None:
    rule = many(entry("Waypoint", number, repeat=True) | entry("Name", string))
    assert rule.parse('Waypoint: 1 Name: "a" Waypoint: 2 Waypoint: 3') == {
        "waypoint": [1, 2, 3],
        "name": "a",
    }
    assert rule.parse("Waypoint: 1") == {"waypoint": [1]}
    assert rule.parse('Name: "a"') == {"name": "a"}
    assert error(rule, 'Name: "a" Name: "b"') == "1:11: 'name' is given more than once"
    assert json.loads(json.dumps(rule.parse("Waypoint: 1 Waypoint: 2"))) == {"waypoint": [1, 2]}


def test_repeated_blocks_and_fields() -> None:
    rule = many(block("Leg", entry("Speed", number), repeat=True))
    assert rule.parse("Begin Leg Speed: 1 End Leg Begin Leg Speed: 2 End") == {
        "leg": [{"speed": 1}, {"speed": 2}]
    }
    flags = seq(field("flag", kw("on"), repeat=True), field("flag", kw("off"), repeat=True))
    assert flags.parse("on off") == {"flag": [{}, {}]}


def test_repeated_and_single_fields_with_the_same_name_clash() -> None:
    rule = seq(entry("A", number), entry("A", number, repeat=True))
    assert error(rule, "A: 1 A: 2") == "1:6: 'a' is given more than once"


# -- the examples in the "Translating a Bison grammar" guide ---------------------


def test_guide_longer_alternative_first() -> None:
    a, b, c = kw("a"), kw("b"), kw("c")
    short_first = seq(alt(a, seq(a, b)), c)
    assert short_first.parse("a c") is None
    assert error(short_first, "a b c") == "1:3: expected 'c' but found 'b'"
    long_first = seq(alt(seq(a, b), a), c)
    assert long_first.parse("a b c") is None
    assert long_first.parse("a c") is None


def test_guide_separated_list() -> None:
    xs = seq(number, many(seq(lit(","), number))).map(lambda r: [r[0]] + r[1])
    assert xs.parse("1, 2, 3") == [1, 2, 3]
    assert xs.parse("7") == [7]


def test_guide_factored_shared_beginning() -> None:
    header = seq(kw("Begin"), kw("Thing"), entry("Name", string))
    body_a = entry("Size", number)
    body_b = entry("Color", string)
    factored = seq(header, alt(body_a, body_b))
    unfactored = alt(seq(header, body_a), seq(header, body_b))
    for text in ('Begin Thing Name: "x" Size: 3', 'Begin Thing Name: "x" Color: "red"'):
        assert factored.parse(text) == unfactored.parse(text)


def test_guide_actions_see_values_only() -> None:
    assert seq(kw("D"), lit("+"), integer).map(lambda days: days * 2).parse("D + 5") == 10
    assert seq(number, lit(","), number).map(lambda pair: pair).parse("1, 2") == [1, 2]


def test_guide_opt_and_many_go_last() -> None:
    assert alt(opt(number), string).parse("") is None
    assert error(alt(opt(number), string), '"s"') == (
        "1:1: expected a number or end of file but found string 's'"
    )
    assert alt(string, opt(number)).parse('"s"') == "s"
