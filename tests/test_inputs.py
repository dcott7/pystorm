"""Tests for caching parse results and loading a run's input files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List

import pytest

import pystorm._parser.grammar as grammar_module
from pystorm._parser import (
    Grammar,
    InputFiles,
    ParseError,
    Rule,
    block,
    clear_cache,
    default_cache_dir,
    entry,
    field,
    kw,
    load_inputs,
    many,
    number,
    seq,
    string,
)
from pystorm._parser.cache import fingerprint
from pystorm.errors import UnknownNameError


def car_grammar(unit: str = "mph") -> Grammar:
    g = Grammar(start="file")
    g.define("file", block("Car", many(g.ref("speed"))))
    g.define("speed", entry("Speed", seq(number, kw(unit)), repeat=True))
    return g


@pytest.fixture
def car_file(tmp_path: Path) -> Path:
    path = tmp_path / "car.dat"
    path.write_text("Begin Car Speed: 65 mph Speed: 30 mph End Car")
    return path


def entries(folder: Path) -> List[Path]:
    return sorted(folder.glob("*.pystorm-parse"))


# -- caching -------------------------------------------------------------------


def test_cache_is_off_by_default(car_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYSTORM_CACHE_DIR", str(tmp_path / "cache"))
    assert car_grammar().parse_file(car_file) == {"car": {"speed": [65, 30]}}
    assert not (tmp_path / "cache").exists()


def test_second_parse_comes_from_the_cache(
    car_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    first = car_grammar().parse_file(car_file, cache=cache)
    assert len(entries(cache)) == 1
    # A separately built but identical grammar (as in a new session) hits the cache.
    monkeypatch.setattr(grammar_module, "_parse", lambda *a: pytest.fail("parsed again"))
    assert car_grammar().parse_file(str(car_file), cache=str(cache)) == first


@pytest.mark.parametrize(
    "change",
    [
        lambda path: path.write_text("Begin Car Speed: 66 mph End Car"),  # the file
        lambda path: path.write_text("Begin Car Speed: 65 kph End Car"),  # the file and grammar
    ],
)
def test_changed_file_is_parsed_again(car_file: Path, tmp_path: Path, change: Any) -> None:
    cache = tmp_path / "cache"
    car_grammar().parse_file(car_file, cache=cache)
    change(car_file)
    unit = "kph" if "kph" in car_file.read_text() else "mph"
    result = car_grammar(unit).parse_file(car_file, cache=cache)
    assert result["car"]["speed"][0] in (66, 65)
    assert len(entries(cache)) == 2


def test_rule_parse_file_uses_the_cache(car_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rule = block("Car", many(entry("Speed", seq(number, kw("mph")), repeat=True)))
    rule.parse_file(car_file, cache=tmp_path)
    monkeypatch.setattr(grammar_module, "_parse", lambda *a: pytest.fail("parsed again"))
    assert rule.parse_file(car_file, cache=tmp_path) == {"car": {"speed": [65, 30]}}


def test_default_cache_folder(car_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYSTORM_CACHE_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert default_cache_dir() == tmp_path / "home" / ".cache" / "pystorm" / "parsed"
    car_grammar().parse_file(car_file, cache=True)
    assert len(entries(default_cache_dir())) == 1
    monkeypatch.setenv("PYSTORM_CACHE_DIR", str(tmp_path / "mine"))
    assert default_cache_dir() == tmp_path / "mine"
    assert clear_cache() == 0
    monkeypatch.delenv("PYSTORM_CACHE_DIR")
    assert clear_cache(True) == 1


def test_clear_cache(car_file: Path, tmp_path: Path) -> None:
    car_grammar().parse_file(car_file, cache=tmp_path)
    kph = tmp_path / "kph.dat"
    kph.write_text("Begin Car Speed: 5 kph End")
    car_grammar("kph").parse_file(kph, cache=tmp_path)
    (tmp_path / "unrelated.txt").write_text("kept")
    assert clear_cache(tmp_path) == 2
    assert entries(tmp_path) == []
    assert (tmp_path / "unrelated.txt").exists()
    assert clear_cache(False) == 0
    assert clear_cache(tmp_path / "nowhere") == 0


def test_damaged_entry_is_replaced(car_file: Path, tmp_path: Path) -> None:
    car_grammar().parse_file(car_file, cache=tmp_path)
    (entry_path,) = entries(tmp_path)
    entry_path.write_bytes(b"not a pickle")
    assert car_grammar().parse_file(car_file, cache=tmp_path) == {"car": {"speed": [65, 30]}}
    assert entry_path.read_bytes() != b"not a pickle"


def test_cache_problems_only_warn(car_file: Path, tmp_path: Path) -> None:
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("")
    with pytest.warns(UserWarning, match="could not save the parse result"):
        assert car_grammar().parse_file(car_file, cache=not_a_folder) == {"car": {"speed": [65, 30]}}
    unpicklable = block("Car", many(entry("Speed", seq(number, kw("mph")).map(lambda v: lambda: v))))
    car_file.write_text("Begin Car Speed: 65 mph End Car")
    with pytest.warns(UserWarning, match="could not save"):
        result = unpicklable.parse_file(car_file, cache=tmp_path / "c")
    assert result["car"]["speed"]() == 65
    assert os.listdir(str(tmp_path / "c")) == []  # no half-written file left behind


def test_parse_errors_are_not_cached(tmp_path: Path) -> None:
    path = tmp_path / "bad.dat"
    path.write_text("Begin Car Speed: x End")
    with pytest.raises(ParseError, match="bad.dat:1:18"):
        car_grammar().parse_file(path, cache=tmp_path / "c")
    assert not (tmp_path / "c").exists()


# -- fingerprints ----------------------------------------------------------------


def fp(rule: Rule) -> str:
    return fingerprint([("", rule)])


def test_fingerprint_sees_every_difference() -> None:
    base = entry("Speed", number)
    assert fp(base) == fp(entry("Speed", number))
    different = [
        entry("Speed", string),
        entry("Speed", number, key="v"),
        entry("Speed", number, repeat=True),
        entry("Speed", number, sep="?"),
        entry("Speed", number.map(lambda v: v)),
        entry("Pace", number),
    ]
    prints = {fp(rule) for rule in different}
    assert len(prints) == len(different) and fp(base) not in prints


def test_fingerprint_of_actions() -> None:
    assert fp(number.map(lambda v: v * 2)) == fp(number.map(lambda v: v * 2))
    assert fp(number.map(lambda v: v * 2)) != fp(number.map(lambda v: v * 3))
    assert fp(number.map(len)) == fp(number.map(len)) != fp(number.map(abs))

    def scaled(factor: float) -> Rule:
        return number.map(lambda v: v * factor)

    # Values an action reads from outside are compared too.
    assert fp(scaled(2)) == fp(scaled(2)) != fp(scaled(3))
    nested = number.map(lambda v: [(lambda w: w)(x) for x in [v]])
    assert fp(nested) == fp(nested)
    table = {"a": 1, "b": [1, 2], "c": {3}}
    assert fp(number.map(lambda v: table.get(v))) == fp(number.map(lambda v: table.get(v)))
    inner = many(number)
    assert fp(string.map(lambda t: inner.parse(t))) != fp(string.map(lambda t: many(number).parse(t)))


def test_fingerprint_of_grammars() -> None:
    one = car_grammar()
    two = car_grammar()
    one.build()
    two.build()
    rules_one = sorted((n, one[n]) for n in one.names)
    rules_two = sorted((n, two[n]) for n in two.names)
    assert fingerprint(rules_one) == fingerprint(rules_two)
    assert fingerprint(rules_one) != fingerprint(sorted((n, car_grammar("kph")[n]) for n in one.names))
    recursive = Grammar(start="e")
    recursive.define("e", seq(kw("("), field("e", recursive.ref("e")), kw(")")) | field("n", number))
    recursive.build()
    assert fingerprint([("e", recursive["e"])]) == fingerprint([("e", recursive["e"])])


# -- loading a run's input files ---------------------------------------------------


@pytest.fixture
def run(tmp_path: Path) -> Path:
    (tmp_path / "input").mkdir()
    (tmp_path / "input" / "car.dat").write_text("Begin Car Speed: 65 mph End Car")
    (tmp_path / "input" / "names.dat").write_text('Name: "Accord"')
    paths = tmp_path / "input" / "paths.dat"
    paths.write_text('CAR "car.dat"\nNames "names.dat"\nSquadron "sq.dat"\n')
    return paths


def test_load_inputs(run: Path) -> None:
    inputs = load_inputs(run, {"Car": car_grammar(), "Names": entry("Name", string), "Radar": number})
    assert isinstance(inputs, InputFiles)
    assert list(inputs) == ["Car", "Names"] and len(inputs) == 2
    assert inputs.paths == {"Car": run.parent / "car.dat", "Names": run.parent / "names.dat"}
    assert inputs.missing == ["Radar"]
    assert inputs.unparsed == ["Squadron"]
    assert repr(inputs) == "InputFiles(['Car', 'Names'], parsed: [])"
    assert inputs["Car"] == {"car": {"speed": [65]}}
    assert inputs["Car"] is inputs["Car"]  # parsed once, then kept
    assert repr(inputs) == "InputFiles(['Car', 'Names'], parsed: ['Car'])"
    assert dict(inputs.items()) == {"Car": {"car": {"speed": [65]}}, "Names": {"name": "Accord"}}


def test_load_inputs_unknown_names(run: Path) -> None:
    inputs = load_inputs(run, {"Car": car_grammar(), "Radar": number})
    with pytest.raises(UnknownNameError, match="no input file named 'Radar' .it is not listed in paths.dat."):
        inputs["Radar"]
    with pytest.raises(UnknownNameError, match="no input file named 'car'. Did you mean 'Car'?"):
        inputs["car"]
    assert "Squadron" not in inputs


def test_load_inputs_options(run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "car.dat").write_text("Begin Car Speed: 30 mph End")
    inputs = load_inputs(run, {"Car": car_grammar()}, base=other, cache=tmp_path / "c")
    assert inputs["Car"] == {"car": {"speed": [30]}}
    real_parse = grammar_module._parse

    def parse_paths_only(rule: Rule, text: str, source: str) -> Any:
        assert source.endswith("paths.dat"), "parsed {} again".format(source)
        return real_parse(rule, text, source)

    monkeypatch.setattr(grammar_module, "_parse", parse_paths_only)
    again = load_inputs(run, {"Car": car_grammar()}, base=str(other), cache=tmp_path / "c")
    assert again["Car"] == {"car": {"speed": [30]}}


def test_load_inputs_errors_name_the_file(run: Path) -> None:
    (run.parent / "car.dat").write_text("Begin Car Speed: fast End")
    with pytest.raises(ParseError, match=r"car\.dat:1:18: expected a number"):
        load_inputs(run, {"Car": car_grammar()})["Car"]
    with pytest.raises(FileNotFoundError):
        load_inputs(run, {"Squadron": number})["Squadron"]
