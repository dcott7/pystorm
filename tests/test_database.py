from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pandas as pd
import pytest

import pystorm
import pystorm.database
from pystorm.backends import SQLiteBackend
from pystorm.connection import ConnectionSpec
from pystorm.info import DatabaseInfo, ProcessingStep, duration, rep_ranges
from pystorm.schema import TableKind

from conftest import build_sqlite

EXPECTED_SUMMARY = """\
Connected to exp1_dp07 ({path})
  Runs           : 2 scenarios, 6 reps
      Base   reps 1-3  Keys Complete 2, Processing Load 1 (reps 2)
      Surge  reps 1-3  Keys Complete 2, Processing Load 1 (reps 3); no output: reps 3
  Simulated days : 30
  Sim CPU time   : Base   avg 41m 41s per rep (38m 02s - 45m 51s), 2h 05m 03s total
                 : Surge  52m 47s (1 rep)
  Loading        : Load trans files into data warehouse: 2 times, 30m 34s
                 : Failed load cleanup: 1 time, 2m 11s  <- a load failed
                 : last action started 11/01/2026 09:15:30
  Tables         : 226 fact, 272 dimension, 5 doe, 13 grouping, 49 metadata"""


def test_connect_prints_summary(sample_db: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    specs = []

    def fake_backend(spec: ConnectionSpec) -> SQLiteBackend:
        specs.append(spec)
        return SQLiteBackend(sample_db)

    monkeypatch.setattr(pystorm.database, "MariaDBBackend", fake_backend)
    with pystorm.connect("exp1_dp07", host="simdb01", port=3310) as db:
        assert db.name == "exp1_dp07"
    assert specs[0].host == "simdb01" and specs[0].port == 3310
    assert capsys.readouterr().out == EXPECTED_SUMMARY.format(path=sample_db) + "\n"
    assert db.backend.closed


def test_connect_quietly(sample_db: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(pystorm.database, "MariaDBBackend", lambda spec: SQLiteBackend(sample_db))
    db = pystorm.connect("exp1_dp07", show_info=False)
    db.close()
    assert capsys.readouterr().out == ""


def test_info_runs_table(sample_db: Path) -> None:
    with pystorm.Database(SQLiteBackend(sample_db)) as db:
        info = db.info()
        assert repr(db) == "<Database 'exp1_dp07' at {}>".format(sample_db)
    runs = info.runs
    assert list(runs.columns) == ["Scenario", "Rep", "State", "HasOutput", "CPUSeconds"]
    assert list(runs["CPUSeconds"].fillna(-1)) == [2282.0, 2470.0, 2751.0, 3167.0, -1, -1]
    assert list(runs["Scenario"]) == ["Base"] * 3 + ["Surge"] * 3
    assert list(runs["State"]) == ["Keys Complete", "Processing Load", "Keys Complete", "Keys Complete", "Keys Complete", "Processing Load"]
    assert list(runs["HasOutput"]) == [True] * 5 + [False]
    assert info.sim_days == 30
    assert info.processing == [
        ProcessingStep("Load trans files into data warehouse", "11/01/2026 08:00:12", 1234.5),
        ProcessingStep("Failed load cleanup", "11/01/2026 09:10:00", 131.0),
        ProcessingStep("Load trans files into data warehouse", "11/01/2026 09:15:30", 600.0),
    ]


def test_schema_is_cached_until_refreshed(sample_db: Path) -> None:
    with pystorm.Database(SQLiteBackend(sample_db)) as db:
        first = db.schema
        assert db.schema is first
        assert db.refresh_schema() is not first
        assert db.schema.table("Source").kind is TableKind.DIMENSION


def test_info_on_empty_database(empty_db: Path) -> None:
    with pystorm.Database(SQLiteBackend(empty_db)) as db:
        info = db.info()
    assert info.runs.empty
    assert info.sim_days is None
    assert info.processing == []
    text = str(info)
    assert "Runs           : none" in text
    assert "Simulated days : unknown" in text
    assert "Sim CPU time   : unknown" in text
    assert "Loading        : unknown" in text


def test_info_when_status_tables_are_missing(tmp_path: Path) -> None:
    """An older or newer schema without the status tables still connects."""
    path = build_sqlite(
        tmp_path / "minimal.sqlite",
        {"Source": [{"PKEY": 1, "Scenario": "Base", "Rep": 1}]},
        mapping={"Source": {"PKEY": "int(11)", "Scenario": "varchar(255)", "Rep": "int(11)"}},
    )
    with pystorm.Database(SQLiteBackend(path)) as db:
        info = db.info()
    assert list(info.runs["State"]) == [None]
    assert "Base  reps 1  state unknown 1" in str(info)
    assert info.sim_days is None and info.processing == []


def test_info_with_partial_processing_tables(tmp_path: Path) -> None:
    path = build_sqlite(
        tmp_path / "partial.sqlite",
        {
            "DwManager": [{"PKEY": 1, "DwManagerType_PKEY": 9, "StartTime": None}],
            "ExcursionStatus": [{"Scenario": "Base", "Rep": 4, "ExcursionState_PKEY": 1}],
            "ExcursionState": [{"PKEY": 1, "Name": "Failed"}],
        },
        mapping={
            "DwManager": {"PKEY": "int(11)", "DwManagerType_PKEY": "int(11)", "StartTime": "varchar(255)"},
            "ExcursionStatus": {"Scenario": "varchar(255)", "Rep": "int(11)", "ExcursionState_PKEY": "int(11)"},
            "ExcursionState": {"PKEY": "int(11)", "Name": "varchar(255)"},
        },
    )
    with pystorm.Database(SQLiteBackend(path)) as db:
        info = db.info()
    assert info.processing == [ProcessingStep(None, None, None)]
    text = str(info)
    assert "Loading        : unknown action: 1 time, time unknown\n  Tables" in text
    assert "Base  reps 4  Failed 1; no output: reps 4" in text


def make_info(**overrides: Any) -> DatabaseInfo:
    values = dict(
        database="db", location="here",
        runs=pd.DataFrame({"Scenario": ["A"], "Rep": [1], "State": ["Keys Complete"], "HasOutput": [True],
                           "CPUSeconds": [None]}),
        sim_days=1, processing=[], table_counts={TableKind.FACT: 1},
    )
    values.update(overrides)
    return DatabaseInfo(**values)


def test_summary_totals_each_loading_action() -> None:
    steps = [ProcessingStep("Load", "t{}".format(i), 60.0) for i in range(5)]
    steps += [ProcessingStep("Consolidate", None, None), ProcessingStep("Load", None, 5.0)]
    lines = str(make_info(processing=steps)).splitlines()
    assert lines[-4:-1] == [
        "  Loading        : Load: 6 times, 5m 05s",
        "                 : Consolidate: 1 time, time unknown",
        "                 : last action started t4",
    ]
    assert "1 fact, 0 dimension" in lines[-1]


def test_summary_cpu_time_skips_scenarios_without_it() -> None:
    runs = pd.DataFrame({
        "Scenario": ["A", "LongName", "LongName"], "Rep": [1, 1, 2], "State": None,
        "HasOutput": True, "CPUSeconds": [None, 60.0, 120.0],
    })
    assert "  Sim CPU time   : LongName  avg 1m 30s per rep (1m 00s - 2m 00s), 3m 00s total" in str(make_info(runs=runs))


def test_duration() -> None:
    assert [duration(s) for s in (4.4, 1234.5, 3725)] == ["4s", "20m 34s", "1h 02m 05s"]


def test_summary_single_scenario_wording() -> None:
    assert "Runs           : 1 scenario, 1 reps" in str(make_info())


@pytest.mark.parametrize(
    "reps, expected",
    [([], ""), ([3], "3"), ([3, 1, 2], "1-3"), ([1, 2, 4, 6, 7, 7], "1-2, 4, 6-7")],
)
def test_rep_ranges(reps: List[int], expected: str) -> None:
    assert rep_ranges(reps) == expected


def test_info_without_any_run_tables(tmp_path: Path) -> None:
    path = build_sqlite(tmp_path / "bare.sqlite", mapping={"Side": {"PKEY": "int(11)"}})
    with pystorm.Database(SQLiteBackend(path)) as db:
        info = db.info()
    assert list(info.runs.columns) == ["Scenario", "Rep", "State", "HasOutput", "CPUSeconds"]
    assert "Runs           : none" in str(info)
