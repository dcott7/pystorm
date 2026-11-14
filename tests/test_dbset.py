from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pandas as pd
import pytest

import pystorm as ps
import pystorm.dbset
from pystorm.backends import SQLiteBackend
from pystorm.connection import ConnectionSpec
from pystorm.schema import TableKind

from conftest import build_sqlite, load_schema_mapping, refuel, sample_rows


def v101_mapping() -> Dict[str, Dict[str, str]]:
    """A 'newer sim version': AirRefueling gains NewFuel, loses ConsumedFuel,
    MaxDelivery changes type, and table Supply is gone."""
    mapping = copy.deepcopy(load_schema_mapping())
    refueling = mapping["AirRefueling"]
    del refueling["ConsumedFuel"]
    refueling["NewFuel"] = "int(11)"
    refueling["MaxDelivery"] = "decimal(18,6)"
    del mapping["Supply"]
    return mapping


def dp02_rows() -> Dict[str, List[Dict[str, Any]]]:
    rows = sample_rows()
    rows["Mission"].append({"PKEY": 3, "MissionName": "Escort"})
    rows["AirRefueling"] = [refuel(1, mission=3, side=1, fuel=7, pct=0.5)]
    return rows


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Path]:
    base = tmp_path_factory.mktemp("dbset")
    v101_rows = sample_rows()
    for row in v101_rows["AirRefueling"]:
        row["NewFuel"] = row["DeliveredFuel"] * 2
    return {
        "dp01": build_sqlite(base / "dp01.sqlite", sample_rows()),
        "dp02": build_sqlite(base / "dp02.sqlite", dp02_rows()),
        "v101": build_sqlite(base / "v101.sqlite", v101_rows, mapping=v101_mapping()),
    }


def open_set(paths: Dict[str, Path], names: List[str], on_mismatch: str = "raise") -> ps.DatabaseSet:
    return ps.DatabaseSet([ps.Database(SQLiteBackend(paths[n])) for n in names], on_mismatch)


@pytest.fixture
def doe(paths: Dict[str, Path]) -> Iterator[ps.DatabaseSet]:
    with open_set(paths, ["dp01", "dp02"]) as dbs:
        yield dbs


@pytest.fixture
def mixed(paths: Dict[str, Path]) -> Iterator[ps.DatabaseSet]:
    with open_set(paths, ["dp01", "v101"]) as dbs:
        yield dbs


# -- container ---------------------------------------------------------------------


def test_container(doe: ps.DatabaseSet) -> None:
    assert doe.names == ["dp01", "dp02"]
    assert len(doe) == 2
    assert [db.name for db in doe] == ["dp01", "dp02"]
    assert doe["dp02"].name == "dp02"
    assert repr(doe) == "<DatabaseSet of 2 databases: dp01, dp02>"
    with pytest.raises(ps.UnknownNameError) as caught:
        doe["dp03"]
    assert sorted(caught.value.suggestions) == ["dp01", "dp02"]


def test_invalid_sets(paths: Dict[str, Path]) -> None:
    with pytest.raises(ps.PystormError, match="at least one"):
        ps.DatabaseSet([])
    with pytest.raises(ps.PystormError, match="repeated: dp01"):
        open_set(paths, ["dp01", "dp01"])
    with pytest.raises(ValueError, match="on_mismatch"):
        open_set(paths, ["dp01"], on_mismatch="sometimes")


def test_close(paths: Dict[str, Path]) -> None:
    dbs = open_set(paths, ["dp01", "dp02"])
    dbs.close()
    assert all(db.backend.closed for db in dbs)


# -- queries on identical schemas ----------------------------------------------


def test_table_stacks_results(doe: ps.DatabaseSet) -> None:
    frame = doe.table("AirRefueling", columns=["MissionName", "DeliveredFuel"])
    assert list(frame.columns) == ["Database", "Scenario", "Rep", "MissionName", "DeliveredFuel"]
    assert frame.groupby("Database").size().to_dict() == {"dp01": 6, "dp02": 1}
    assert frame[frame["Database"] == "dp02"]["MissionName"].tolist() == ["Escort"]


def test_limit_is_per_database(doe: ps.DatabaseSet) -> None:
    assert len(doe.table("AirRefueling", limit=1)) == 2


def test_aggregates(doe: ps.DatabaseSet) -> None:
    sums = doe.sum("AirRefueling", "DeliveredFuel", by="SideName", Rep=1, Scenario="Base")
    assert sums[["Database", "SideName", "DeliveredFuel"]].values.tolist() == [
        ["dp01", "Blue", 150], ["dp02", "Blue", 7],
    ]
    assert doe.count("AirRefueling")["count"].sum() == 7
    assert doe.min("AirRefueling", "DeliveredFuel", Rep=1, Scenario="Base")["DeliveredFuel"].tolist() == [50, 7]
    assert doe.max("AirRefueling", "DeliveredFuel", Rep=1, Scenario="Base")["DeliveredFuel"].tolist() == [100, 7]


def test_filter_values_may_exist_in_only_some_databases(doe: ps.DatabaseSet) -> None:
    frame = doe.table("AirRefueling", MissionName="Escort")
    assert frame["Database"].tolist() == ["dp02"]
    with pytest.raises(ps.InvalidFilterError) as caught:
        doe.table("AirRefueling", MissionName="Escrt")
    assert caught.value.suggestions == ["Escort"]


def test_sql_and_statements(doe: ps.DatabaseSet) -> None:
    frame = doe.sql('SELECT COUNT(*) AS n FROM "AirRefueling"')
    assert frame.values.tolist() == [["dp01", 6], ["dp02", 1]]
    query = doe.query("AirRefueling").where(SideName="Red").count()
    assert list(query.statements()) == ["dp01", "dp02"]
    assert query.to_sql().startswith("-- dp01\nSELECT")
    assert "\n\n-- dp02\n" in query.to_sql()
    assert repr(query).startswith("<MultiQuery on 2 databases, table AirRefueling>\n-- dp01")


def test_identical_schemas(doe: ps.DatabaseSet) -> None:
    assert doe.schema_differences().empty
    assert doe.tables(TableKind.DOE)[0] == "DoeExcursion"
    assert set(doe.describe("AirRefueling")["MissingIn"]) == {""}


# -- schema differences --------------------------------------------------------------


def test_mismatch_raises_by_default(mixed: ps.DatabaseSet) -> None:
    with pytest.raises(ps.SchemaMismatchError) as caught:
        mixed.table("AirRefueling")
    assert caught.value.differences == [
        "column MaxDelivery has different types: dp01 integer, v101 decimal",
        "column ConsumedFuel is missing in v101",
        "column NewFuel is missing in dp01",
    ]
    assert "on_mismatch='warn'" in str(caught.value)


def test_queries_on_unaffected_columns_just_work(mixed: ps.DatabaseSet) -> None:
    frame = mixed.sum("AirRefueling", "DeliveredFuel", by="SideName")
    assert set(frame["Database"]) == {"dp01", "v101"}


def test_warn_fills_missing_columns(mixed: ps.DatabaseSet) -> None:
    mixed.on_mismatch = "warn"
    with pytest.warns(ps.SchemaMismatchWarning, match="column NewFuel is missing in dp01"):
        frame = mixed.table("AirRefueling", columns=["NewFuel", "ConsumedFuel"])
    assert list(frame.columns) == ["Database", "Scenario", "Rep", "NewFuel", "ConsumedFuel"]
    dp01 = frame[frame["Database"] == "dp01"]
    v101 = frame[frame["Database"] == "v101"]
    assert dp01["NewFuel"].isnull().all() and v101["ConsumedFuel"].isnull().all()
    assert sorted(v101["NewFuel"]) == [10, 20, 80, 100, 200, 500]


def test_ignore_is_silent(mixed: ps.DatabaseSet) -> None:
    mixed.on_mismatch = "ignore"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = mixed.sum("AirRefueling", ["DeliveredFuel", "NewFuel"], by="SideName")
    assert frame[frame["Database"] == "dp01"]["NewFuel"].isnull().all()
    assert frame[frame["Database"] == "v101"]["NewFuel"].sum() == 910


def test_missing_filter_or_value_column_skips_database(mixed: ps.DatabaseSet) -> None:
    mixed.on_mismatch = "ignore"
    assert set(mixed.table("AirRefueling", NewFuel=ps.gt(0))["Database"]) == {"v101"}
    assert set(mixed.sum("AirRefueling", "NewFuel")["Database"]) == {"v101"}
    assert "dp01" not in mixed.query("AirRefueling").sum("NewFuel").statements()


def test_missing_group_column_becomes_empty(paths: Dict[str, Path], tmp_path: Path) -> None:
    mapping = load_schema_mapping()
    del mapping["AirRefueling"]["Mission_PKEY"]
    del mapping["Mission"]
    rows = sample_rows()
    del rows["Mission"]
    for row in rows["AirRefueling"]:
        del row["Mission_PKEY"]
    no_mission = build_sqlite(tmp_path / "nomission.sqlite", rows, mapping=mapping)
    dbs = ps.DatabaseSet([ps.Database(SQLiteBackend(paths["dp01"])), ps.Database(SQLiteBackend(no_mission))],
                         on_mismatch="ignore")
    with dbs:
        frame = dbs.count("AirRefueling", by="MissionName", Rep=1, Scenario="Base")
        assert frame[frame["Database"] == "nomission"]["MissionName"].isnull().all()
        assert frame[frame["Database"] == "nomission"]["count"].tolist() == [2]
        # The dimension is only checked where it exists; nomission is skipped.
        assert set(dbs.table("AirRefueling", MissionName="CAP")["Database"]) == {"dp01"}


def test_missing_table(mixed: ps.DatabaseSet) -> None:
    with pytest.raises(ps.SchemaMismatchError, match="table Supply is missing in v101"):
        mixed.table("Supply")
    mixed.on_mismatch = "ignore"
    assert mixed.table("Supply").empty
    assert list(mixed.query("Supply").statements()) == ["dp01"]
    with pytest.raises(ps.UnknownTableError) as caught:
        mixed.table("Suply")
    assert "Supply" in caught.value.suggestions


def test_schema_differences(mixed: ps.DatabaseSet) -> None:
    diff = mixed.schema_differences()
    rows = {(r.table, r.column): (r.missing_in, r.types) for r in diff.itertuples()}
    assert rows[("Supply", "")] == ("v101", "")
    assert rows[("AirRefueling", "ConsumedFuel")] == ("v101", "dp01: int(11)")
    assert rows[("AirRefueling", "MaxDelivery")] == ("", "dp01: int(11), v101: decimal(18,6)")
    assert rows[("AirRefueling", "NewFuel")] == ("dp01", "v101: int(11)")
    assert len(rows) == 4
    described = mixed.describe("AirRefueling").set_index("Column")["MissingIn"]
    assert described["NewFuel"] == "dp01" and described["ConsumedFuel"] == "v101"


# -- info and connect_many ---------------------------------------------------------


def test_info(doe: ps.DatabaseSet) -> None:
    info = doe.info()
    assert list(info.columns) == [
        "Database", "Location", "Scenarios", "Reps", "States", "NoOutput", "SimDays",
        "AvgCPUSeconds", "LoadSeconds", "FailedLoads",
    ]
    first = info.iloc[0]
    assert (first["AvgCPUSeconds"], first["LoadSeconds"], first["FailedLoads"]) == (2667.5, 1965.5, 1)
    assert (first["Scenarios"], first["Reps"], first["States"], first["NoOutput"]) == (
        "Base, Surge", 6, "Keys Complete 4, Processing Load 2", "Surge 3",
    )


def test_format_info() -> None:
    frame = pd.DataFrame({"Database": ["a"], "SimDays": [None]})
    same = pystorm.dbset.format_info(frame, pd.DataFrame(columns=["table"]))
    assert same.splitlines()[0] == "Connected to 1 databases"
    assert same.endswith("  Schemas are identical")
    one = pystorm.dbset.format_info(frame, pd.DataFrame({"table": ["T", "T"]}))
    assert one.endswith("Schemas differ in 1 table — see dbs.schema_differences()")
    two = pystorm.dbset.format_info(frame, pd.DataFrame({"table": ["T", "U"]}))
    assert "differ in 2 tables" in two


@pytest.fixture
def fake_mariadb(paths: Dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> List[ConnectionSpec]:
    specs: List[ConnectionSpec] = []

    def backend(spec: ConnectionSpec) -> SQLiteBackend:
        specs.append(spec)
        if spec.database not in paths:
            raise OSError("unknown database")
        return SQLiteBackend(paths[spec.database])

    monkeypatch.setattr(pystorm.dbset, "MariaDBBackend", backend)
    return specs


def test_connect_many(fake_mariadb: List[ConnectionSpec], capsys: pytest.CaptureFixture[str]) -> None:
    with ps.connect_many(["dp01", "v101"], host="simdb01", on_mismatch="warn") as dbs:
        assert dbs.on_mismatch == "warn"
    assert [s.location for s in fake_mariadb] == ["simdb01:3306", "simdb01:3306"]
    out = capsys.readouterr().out
    assert out.startswith("Connected to 2 databases\n")
    assert "Schemas differ in 2 tables" in out


def test_connect_many_with_hosts_per_database(fake_mariadb: List[ConnectionSpec]) -> None:
    dbs = ps.connect_many({"dp01": "h1", "dp02": "h2:3310"}, port=3307, show_info=False)
    dbs.close()
    assert [s.location for s in fake_mariadb] == ["h1:3307", "h2:3310"]


def test_connect_many_failure_closes_opened(fake_mariadb: List[ConnectionSpec], monkeypatch: pytest.MonkeyPatch) -> None:
    closed: List[str] = []
    monkeypatch.setattr(ps.Database, "close", lambda self: closed.append(self.name))
    with pytest.raises(ps.PystormError, match="could not connect to nope at localhost:3306: unknown database"):
        ps.connect_many(["dp01", "nope"], host="localhost", show_info=False)
    assert closed == ["dp01"]


def test_connect_many_rejects_bad_policy() -> None:
    with pytest.raises(ValueError, match="on_mismatch"):
        ps.connect_many(["a"], on_mismatch="never")


def test_every_database_skipped_gives_empty_result(mixed: ps.DatabaseSet) -> None:
    mixed.on_mismatch = "ignore"
    frame = mixed.sum("AirRefueling", "NewFuel", ConsumedFuel=ps.gt(0))
    assert frame.empty
    assert list(frame.columns) == ["Database", "Scenario", "Rep", "NewFuel"]
