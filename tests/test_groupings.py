from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pandas as pd
import pytest

import pystorm as ps
from pystorm.backends import MARIADB, SQLiteBackend
from pystorm.groupings import build_grouped_view, grouping_tables
from pystorm.schema import Schema
from pystorm.sqlgen import render

from conftest import build_sqlite, load_schema_mapping, sample_rows

Mapping = Dict[str, Dict[str, str]]


@pytest.fixture
def db(sample_db: Path) -> Iterator[ps.Database]:
    with ps.Database(SQLiteBackend(sample_db)) as database:
        yield database


def schema_with(change: Optional[Dict[str, Optional[Dict[str, str]]]] = None) -> Schema:
    """The real schema with some tables replaced (``None`` drops a table)."""
    mapping: Mapping = copy.deepcopy(load_schema_mapping())
    for table, columns in (change or {}).items():
        if columns is None:
            del mapping[table]
        else:
            mapping[table] = columns
    return Schema.from_mapping(mapping)


def rows(frame: pd.DataFrame, columns: List[str]) -> List[Tuple[object, ...]]:
    """Rows as tuples, sorted, with missing values as None."""
    frame = frame[columns].astype(object).where(frame[columns].notna(), None)
    return sorted((tuple(r) for r in frame.itertuples(index=False)), key=repr)


# -- which columns appear -------------------------------------------------------------


def test_base_name_takes_every_role(db: ps.Database) -> None:
    described = db.describe("AirToAirShotSummary", groupings="Aircraft")
    added = described[described.SourceTable == "AircraftUserDefined"]
    assert list(added.Column) == ["KillerAircraftClass", "VictimAircraftClass"]
    assert set(added.SourceColumn) == {"AircraftClass"}
    assert "KillerAircraftClass" not in list(db.describe("AirToAirShotSummary").Column)


def test_one_role_only(db: ps.Database) -> None:
    names = db.query("AirToAirShotSummary", groupings=["KillerAircraft", "Mission"]).columns
    assert {"KillerAircraftClass", "KillerMetaMission", "VictimMetaMission"} <= set(names)
    assert "VictimAircraftClass" not in names


def test_own_table_columns_and_stable_clash_names() -> None:
    schema = schema_with()
    both = build_grouped_view(schema, "GroundToGroundShot", ["Equipment"])
    assert both.names[-2:] == ["VictimEquipmentTypes", "KillerEquipmentTypes"]
    killer = build_grouped_view(schema, "GroundToGroundShot", ["KillerEquipment"])
    assert killer.names[-1] == "KillerEquipmentTypes"
    statement = render(killer, MARIADB, [], [("KillerEquipmentTypes", ps.eq("Tank"))])
    assert (
        "LEFT JOIN KillerEquipmentUserDefined ON "
        "KillerEquipmentUserDefined.KillerEquipment_PKEY = f.KillerEquipment_PKEY"
    ) in statement.sql
    assert grouping_tables(both) == ["VictimEquipmentUserDefined", "KillerEquipmentUserDefined"]


def test_clash_with_fact_column_gets_dimension_prefix() -> None:
    refueling = dict(load_schema_mapping()["AirRefueling"], MetaMission="varchar(255)")
    view = build_grouped_view(schema_with({"AirRefueling": refueling}), "AirRefueling", ["Mission"])
    assert {"MetaMission", "MissionMetaMission"} <= set(view.names)
    assert view.column("MissionMetaMission").table == "MissionUserDefined"


def test_role_falls_back_to_its_own_table() -> None:
    unnamed = {"PKEY": "int(11)", "Label": "varchar(255)"}
    # Only KillerAircraft lacks a name: Victim still borrows, nothing clashes.
    view = build_grouped_view(schema_with({"KillerAircraft": unnamed}), "AirToAirShotSummary", ["Aircraft"])
    assert view.column("AircraftClass").table == "KillerAircraftUserDefined"
    assert view.column("VictimAircraftClass").table == "AircraftUserDefined"
    assert "AC1" in view.names
    # Aircraft lacks a name: both roles use their own tables, whose columns clash.
    view = build_grouped_view(schema_with({"Aircraft": unnamed}), "AirToAirShotSummary", ["KillerAircraft"])
    assert view.column("KillerAircraftAircraftClass").table == "KillerAircraftUserDefined"


# -- results -----------------------------------------------------------------------


def test_sum_by_role_groupings(db: ps.Database) -> None:
    frame = db.sum(
        "AirToAirShotSummary", "KillerShots", by=["KillerAircraftClass", "VictimAircraftClass"],
        groupings="Aircraft",
    )
    # F-16C is stored twice in Aircraft; matching by name must not double it.
    assert rows(frame, ["Rep", "KillerAircraftClass", "VictimAircraftClass", "KillerShots"]) == sorted([
        (1, "Fighter", "Bomber", 5), (1, "Fighter", "Fighter", 6), (1, "Fighter", None, 3),
        (3, "Fighter", "Fighter", 1),
    ], key=repr)


def test_filter_on_grouping_runs_in_database(db: ps.Database) -> None:
    query = db.query("AirToAirShotSummary", groupings="Aircraft").where(VictimAircraftClass="Bomber")
    assert "WHERE VictimAircraft_AircraftUserDefined.AircraftClass = 'Bomber'" in query.to_sql()
    assert list(query.sum("KillerShots").fetch().KillerShots) == [5]
    unmapped = db.count("AirToAirShotSummary", groupings="VictimAircraft", VictimAircraftClass=None)
    assert list(unmapped["count"]) == [1]
    assert list(db.max("AirToAirShotSummary", "KillerShots", groupings="Mission",
                       KillerMetaMission="Ground").KillerShots) == [3]
    assert list(db.min("AirToAirShotSummary", "KillerShots", by="KillerMetaMission",
                       groupings="KillerMission").KillerShots) == [2, 3, 1]


def test_unknown_group_value_suggests(db: ps.Database) -> None:
    query = db.query("AirToAirShotSummary", groupings="Aircraft")
    with pytest.raises(ps.InvalidFilterError, match="Did you mean 'Bomber'"):
        query.where(KillerAircraftClass="Bombr")


def test_direct_grouping_and_table(db: ps.Database) -> None:
    frame = db.sum("AirRefueling", "DeliveredFuel", by="MetaMission", groupings="Mission")
    assert rows(frame, ["Scenario", "Rep", "MetaMission", "DeliveredFuel"]) == sorted([
        ("Base", 1, "Air", 100), ("Base", 1, "Ground", 50), ("Base", 2, "Air", 250),
        ("Base", 3, "Air", 10), ("Surge", 1, "Ground", 40), ("Surge", 2, None, 5),
    ], key=repr)
    table = db.table("AirRefueling", columns=["MissionName", "MetaMission"], groupings="Mission", Rep=3)
    assert rows(table, ["MissionName", "MetaMission"]) == [("CAP", "Air")]


def test_lookup_sql(db: ps.Database) -> None:
    query = db.query("AirToAirShotSummary", groupings="VictimAircraft").count(by="VictimAircraftClass")
    assert query.to_sql() == (
        "SELECT\n"
        "    Source.Scenario,\n"
        "    Source.Rep,\n"
        "    VictimAircraft_AircraftUserDefined.AircraftClass AS VictimAircraftClass,\n"
        "    COUNT(*) AS count\n"
        "FROM AirToAirShotSummary f\n"
        "LEFT JOIN Source ON Source.PKEY = f.Source_PKEY\n"
        "LEFT JOIN VictimAircraft ON VictimAircraft.PKEY = f.VictimAircraft_PKEY\n"
        "LEFT JOIN (\n"
        "    SELECT Aircraft.AircraftName, MAX(AircraftUserDefined.AircraftClass) AS AircraftClass\n"
        "    FROM Aircraft\n"
        "    JOIN AircraftUserDefined ON AircraftUserDefined.Aircraft_PKEY = Aircraft.PKEY\n"
        "    GROUP BY Aircraft.AircraftName\n"
        ") VictimAircraft_AircraftUserDefined ON "
        "VictimAircraft_AircraftUserDefined.AircraftName = VictimAircraft.VictimAircraftName\n"
        "GROUP BY Source.Scenario, Source.Rep, VictimAircraft_AircraftUserDefined.AircraftClass\n"
        "ORDER BY Source.Scenario, Source.Rep, VictimAircraft_AircraftUserDefined.AircraftClass"
    )


# -- errors ------------------------------------------------------------------------


def test_unknown_dimension_suggests(db: ps.Database) -> None:
    with pytest.raises(ps.UnknownNameError, match="no dimension named 'Aircrft' in AirToAirShotSummary. "
                                                  "Did you mean 'Aircraft'"):
        db.query("AirToAirShotSummary", groupings="Aircrft")


def test_groupings_need_a_fact_table(db: ps.Database) -> None:
    with pytest.raises(ps.InvalidQueryError, match="Aircraft is a dimension table"):
        db.query("Aircraft", groupings="Aircraft")


def test_dimension_without_grouping_table(db: ps.Database) -> None:
    with pytest.raises(ps.GroupingMissingError, match="no usable grouping table KillerSideUserDefined"):
        db.query("AirToAirShotSummary", groupings="KillerSide")
    keys_only = schema_with({
        "AircraftUserDefined": {"Aircraft_PKEY": "int(11)"},
        "KillerAircraftUserDefined": {"KillerAircraft_PKEY": "int(11)"},
    })
    with pytest.raises(ps.GroupingMissingError, match="AircraftUserDefined or KillerAircraftUserDefined"):
        build_grouped_view(keys_only, "AirToAirShotSummary", ["KillerAircraft"])


def test_empty_grouping_table_after_rerun(empty_db: Path) -> None:
    with ps.Database(SQLiteBackend(empty_db)) as db:
        db.describe("AirToAirShotSummary", groupings="Aircraft")  # columns are known
        with pytest.raises(ps.GroupingMissingError, match="AircraftUserDefined is empty in empty: a sim rerun"):
            db.query("AirToAirShotSummary", groupings="Aircraft")
        db.query("AirToAirShotSummary")  # without groupings nothing is checked


# -- several databases ---------------------------------------------------------------


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Path]:
    base = tmp_path_factory.mktemp("groupings")
    wiped = sample_rows()
    del wiped["AircraftUserDefined"]
    no_table = load_schema_mapping()
    del no_table["AirToAirShotSummary"]
    older = sample_rows()
    del older["AirToAirShotSummary"]
    return {
        "dp01": build_sqlite(base / "dp01.sqlite", sample_rows()),
        "dp02": build_sqlite(base / "dp02.sqlite", sample_rows()),
        "wiped": build_sqlite(base / "wiped.sqlite", wiped),
        "older": build_sqlite(base / "older.sqlite", older, mapping=no_table),
    }


def open_set(paths: Dict[str, Path], names: List[str]) -> ps.DatabaseSet:
    return ps.DatabaseSet([ps.Database(SQLiteBackend(paths[n])) for n in names], on_mismatch="ignore")


def test_set_sums_by_grouping(paths: Dict[str, Path]) -> None:
    with open_set(paths, ["dp01", "dp02", "older"]) as dbs:
        frame = dbs.sum("AirToAirShotSummary", "KillerShots", by="VictimAircraftClass",
                        groupings="Aircraft", KillerAircraftClass="Fighter")
        assert list(frame.Database.unique()) == ["dp01", "dp02"]
        assert frame.KillerShots.sum() == 2 * 15
        query = dbs.query("AirToAirShotSummary", groupings="Aircraft").where(VictimAircraftClass="Bomber")
        assert set(query.statements()) == {"dp01", "dp02"}
        assert "VictimAircraft_AircraftUserDefined" in query.to_sql()
        assert list(query.count().fetch()["count"]) == [1, 1]
        for method, args in (("count", ()), ("min", ("KillerShots",)), ("max", ("KillerShots",))):
            result = getattr(dbs, method)("AirToAirShotSummary", *args, by="KillerMetaMission",
                                          groupings="KillerMission")
            assert set(result.KillerMetaMission) == {"Air", "Ground"}
        table = dbs.table("AirToAirShotSummary", columns=["KillerAircraftClass"], groupings="Aircraft", limit=1)
        assert list(table.KillerAircraftClass) == ["Fighter", "Fighter"]
        described = dbs.describe("AirToAirShotSummary", groupings="Aircraft")
        assert list(described[described.Column == "KillerAircraftClass"].MissingIn) == ["older"]


def test_set_reports_every_database_missing_groupings(paths: Dict[str, Path]) -> None:
    with open_set(paths, ["dp01", "wiped"]) as dbs:
        with pytest.raises(ps.GroupingMissingError, match="wiped: AircraftUserDefined is empty in wiped"):
            dbs.query("AirToAirShotSummary", groupings="Aircraft")
        with pytest.raises(ps.GroupingMissingError, match="dp01: KillerSide has no groupings.*\n"
                                                          "wiped: KillerSide has no groupings"):
            dbs.describe("AirToAirShotSummary", groupings="KillerSide")
