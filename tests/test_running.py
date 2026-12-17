from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import pandas as pd
import pytest

import pystorm as ps
from pystorm.backends import SQLiteBackend
from pystorm.running import state_name

from conftest import build_sqlite, load_schema_mapping, sample_rows

TABLE = "AirDefenseElementStatus"
ELEMENT = "AirDefenseElementName"
TEL, RADAR = "SA-10 TEL", "SA-10 Radar"


@pytest.fixture
def db(sample_db: Path) -> Iterator[ps.Database]:
    with ps.Database(SQLiteBackend(sample_db)) as database:
        yield database


def rows(frame: pd.DataFrame, columns: List[str]) -> List[Tuple[Any, ...]]:
    """Rows as tuples, in frame order, missing values as None and numbers as float."""
    out = []
    for record in frame[columns].astype(object).itertuples(index=False, name=None):
        out.append(tuple(
            None if pd.isnull(v) else float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
            for v in record
        ))
    return out


COLUMNS = ["Scenario", "Rep", ELEMENT, "SimTime", "Number"]


def test_state_names() -> None:
    assert state_name("DeltaNumber") == "Number"
    assert state_name("InFlightDelta") == "InFlight"
    assert state_name("Losses") == "CumulativeLosses"
    assert state_name("Delta") == "CumulativeDelta"


def test_full_history(db: ps.Database) -> None:
    frame = db.state(TABLE, "DeltaNumber", by=ELEMENT)
    assert list(frame.columns) == ["Database"] + COLUMNS
    # Two changes at 1.5 make one row; groups come out sorted.
    assert rows(frame, COLUMNS) == [
        ("Base", 1.0, RADAR, 0.0, 2.0), ("Base", 1.0, RADAR, 2.0, 1.0),
        ("Base", 1.0, TEL, 0.0, 4.0), ("Base", 1.0, TEL, 1.5, 2.0),
        ("Base", 1.0, TEL, 3.0, 3.0), ("Base", 1.0, TEL, 4.0, 2.0),
        ("Base", 3.0, TEL, 0.0, 4.0), ("Base", 3.0, TEL, 2.0, 2.0),
        ("Surge", 1.0, TEL, 1.0, 3.0), ("Surge", 1.0, TEL, 2.0, 2.0),
    ]


def state_at(full: pd.DataFrame, keys: List[str], time: float) -> pd.DataFrame:
    """The state of each group at ``time``, from an unfiltered result."""
    before = full[full.SimTime <= time]
    return before.groupby(keys, as_index=False).last()


@pytest.mark.parametrize("window, start, strict", [
    (ps.ge(1.5), 1.5, False), (ps.gt(1.5), 1.5, True), (ps.between(1.0, 3.0), 1.0, False),
    (ps.eq(2.0), 2.0, False), (ps.ge(10.0), 10.0, False),
])
def test_window_matches_unfiltered_history(db: ps.Database, window: ps.Filter, start: float, strict: bool) -> None:
    keys = ["Scenario", "Rep", ELEMENT]
    full = db.state(TABLE, "DeltaNumber", by=ELEMENT)
    windowed = db.state(TABLE, "DeltaNumber", by=ELEMENT, SimTime=window)
    # Each total starts at the window start with its state there...
    first = windowed[windowed.SimTime == start]
    expected_first = state_at(full, keys, start)
    assert rows(first, keys + ["Number"]) == rows(expected_first, keys + ["Number"])
    # ...and every later row equals the unfiltered row at the same time.
    inside = full[window.matches(full.SimTime) & (full.SimTime > start)]
    later = windowed[windowed.SimTime > start]
    assert rows(later, COLUMNS) == rows(inside, COLUMNS)


def test_upper_bound_only_runs_in_database(db: ps.Database) -> None:
    query = db.query(TABLE).where(SimTime=ps.le(2.0)).state("DeltaNumber", by=ELEMENT)
    sql = query.to_sql()
    assert sql.startswith("-- changes per time\n")
    assert "f.SimTime <= 2.0" in sql
    assert rows(query.fetch(), COLUMNS)[:2] == [("Base", 1.0, RADAR, 0.0, 2.0), ("Base", 1.0, RADAR, 2.0, 1.0)]


def test_window_sql(db: ps.Database) -> None:
    query = db.query(TABLE).where(SimTime=ps.gt(1.0), Rep=1).where(SimTime=ps.ge(1.5)).state("DeltaNumber")
    sql = query.to_sql()
    start, window = sql.split("\n\n")
    assert start.startswith("-- starting state\n")
    assert "WHERE Source.Rep = 1\n  AND f.SimTime < 1.5\nGROUP BY Source.Scenario, Source.Rep\n" in start
    assert window.startswith("-- changes in the window\n")
    assert "WHERE Source.Rep = 1\n  AND f.SimTime >= 1.5\n" in window
    assert "SUM(f.DeltaNumber) AS DeltaNumber" in window
    with pytest.raises(ps.InvalidQueryError, match="see to_sql"):
        query.statement
    # Base rep 1, all elements together: 6 at the start, then 5 at 2.0, 6 at 3.0, 5 at 4.0.
    assert rows(query.fetch(), ["Scenario", "SimTime", "Number"]) == [
        ("Base", 1.5, 4.0), ("Base", 2.0, 3.0), ("Base", 3.0, 4.0), ("Base", 4.0, 3.0),
        ("Surge", 1.5, 3.0), ("Surge", 2.0, 2.0),
    ]


def test_group_filters_and_missing_group_values(db: ps.Database) -> None:
    frame = db.state(TABLE, "DeltaNumber", by=["SideName", ELEMENT], Scenario="Surge", AirDefenseElementName=TEL)
    assert rows(frame, ["SideName", "SimTime", "Number"]) == [(None, 1.0, 3.0), (None, 2.0, 2.0)]
    by_side = db.state(TABLE, "DeltaNumber", by="SideName", Rep=3)
    assert rows(by_side, ["SideName", "Number"]) == [("Red", 4.0), ("Red", 2.0)]


def test_no_rows(db: ps.Database) -> None:
    cases: List[Dict[str, Any]] = [{"Rep": 2}, {"Rep": 2, "SimTime": ps.gt(1.0)}]
    for filters in cases:
        frame = db.state(TABLE, "DeltaNumber", by=ELEMENT, **filters)
        assert frame.empty
        assert list(frame.columns) == ["Database"] + COLUMNS


def test_other_aggregates_replace_state(db: ps.Database) -> None:
    query = db.query(TABLE).state("DeltaNumber")
    assert list(query.sum("DeltaNumber").fetch().DeltaNumber) == [3, 2, 2]
    assert query.sum("DeltaNumber").limit(1).fetch().shape[0] == 1


# -- refused -----------------------------------------------------------------------


@pytest.mark.parametrize("filters, message", [
    ({"EventName": "RECEIVE_SHOT"}, "a filter on EventName would drop changes from the middle"),
    ({"Day": 1}, "Add Day to by="),
    ({"SimTime": ps.isin([1.5, 2.0])}, "filter SimTime with a time range"),
    ({"SimTime": None}, "filter SimTime with a time range"),
])
def test_filters_that_break_totals_are_refused(db: ps.Database, filters: Dict[str, Any], message: str) -> None:
    with pytest.raises(ps.InvalidQueryError, match=message):
        db.state(TABLE, "DeltaNumber", by=ELEMENT, **filters)
    with pytest.raises(ps.InvalidQueryError, match=message):
        db.query(TABLE).state("DeltaNumber", by=ELEMENT).where(**filters)


def test_event_column_in_by_is_allowed(db: ps.Database) -> None:
    frame = db.state(TABLE, "DeltaNumber", by="EventName", EventName="RECEIVE_SHOT", Rep=1)
    assert rows(frame, ["SimTime", "Number"]) == [(1.5, -2.0), (2.0, -3.0), (4.0, -4.0), (2.0, -1.0)]


def test_invalid_state_queries(db: ps.Database) -> None:
    query = db.query(TABLE)
    with pytest.raises(ps.InvalidQueryError, match="leave it out of by"):
        query.state("DeltaNumber", by="SimTime")
    with pytest.raises(ps.InvalidQueryError, match="numeric time column"):
        query.state("DeltaNumber", time=ELEMENT)
    with pytest.raises(ps.InvalidQueryError, match="remove the limit"):
        query.limit(5).state("DeltaNumber")
    with pytest.raises(ps.InvalidQueryError, match="limit does not apply"):
        query.state("DeltaNumber").limit(5)
    assert query.state("DeltaNumber").limit(None).to_sql()
    with pytest.raises(ps.InvalidQueryError, match="cannot sum text column"):
        query.state(ELEMENT)
    with pytest.raises(ps.InvalidQueryError, match="only fact tables"):
        db.query("AirDefenseElement").state("TrkRadarCapable")


def test_state_name_clash(tmp_path: Path) -> None:
    mapping = copy.deepcopy(load_schema_mapping())
    mapping[TABLE]["Number"] = "int(11)"
    path = build_sqlite(tmp_path / "clash.sqlite", mapping=mapping)
    with ps.Database(SQLiteBackend(path)) as db:
        with pytest.raises(ps.InvalidQueryError, match="state of DeltaNumber would be called Number"):
            db.query(TABLE).state("DeltaNumber")


# -- several databases ---------------------------------------------------------------


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Path]:
    base = tmp_path_factory.mktemp("running")
    no_table = load_schema_mapping()
    del no_table[TABLE]
    older = sample_rows()
    del older[TABLE]
    return {
        "dp02": build_sqlite(base / "dp02.sqlite", sample_rows()),
        "dp01": build_sqlite(base / "dp01.sqlite", sample_rows()),
        "older": build_sqlite(base / "older.sqlite", older, mapping=no_table),
    }


def test_set_state_keeps_database_order(paths: Dict[str, Path]) -> None:
    dbs = ps.DatabaseSet([ps.Database(SQLiteBackend(paths[n])) for n in ("dp02", "dp01", "older")],
                         on_mismatch="ignore")
    with dbs:
        frame = dbs.state(TABLE, "DeltaNumber", by=ELEMENT, SimTime=ps.ge(1.5))
        assert list(frame.Database.unique()) == ["dp02", "dp01"]
        single = ps.Database(SQLiteBackend(paths["dp01"])).state(TABLE, "DeltaNumber", by=ELEMENT, SimTime=ps.ge(1.5))
        mine = frame[frame.Database == "dp01"].reset_index(drop=True)
        assert rows(mine, COLUMNS) == rows(single, COLUMNS)
        statements = dbs.query(TABLE).where(SimTime=ps.ge(1.5)).state("DeltaNumber").statements()
        assert set(statements) == {"dp02", "dp01"}
        assert statements["dp01"].startswith("-- starting state\n")
        assert "\n\n-- changes in the window\n" in statements["dp01"]
