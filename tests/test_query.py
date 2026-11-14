from __future__ import annotations

import decimal
from pathlib import Path
from typing import Any, Dict, Iterator, List

import numpy as np
import pytest

import pystorm as ps
from pystorm.backends import MARIADB, SQLiteBackend
from pystorm.filters import Filter, as_filter, is_number
from pystorm.schema import Schema, TableKind
from pystorm.sqlgen import Aggregate, Statement, inline, render
from pystorm.views import build_view

from conftest import build_sqlite


@pytest.fixture
def db(sample_db: Path) -> Iterator[ps.Database]:
    with ps.Database(SQLiteBackend(sample_db)) as database:
        yield database


@pytest.fixture(scope="module")
def schema(schema_mapping: Dict[str, Dict[str, str]]) -> Schema:
    return Schema.from_mapping(schema_mapping)


# -- result column naming ------------------------------------------------------


def test_fact_view_replaces_keys_with_dimension_columns(schema: Schema) -> None:
    names = build_view(schema, "AirRefueling").names
    assert names[:2] == ["Scenario", "Rep"]
    assert not [n for n in names if n.endswith("_PKEY") or n == "PKEY"]
    assert names[2:8] == ["CycleId", "StartTime", "EndTime", "AirCommandName", "MissionName", "AutoPlanIndex"]
    assert "ARRefuelPoolName" in names


def test_clash_with_fact_column_renames_dimension_column(schema: Schema) -> None:
    names = build_view(schema, "AirPlanSorties").names
    assert {"SimTime", "StartTime", "EndTime"} <= set(names)
    assert {"AirPlanCycleSimTime", "AirPlanCycleStartTime", "AirPlanCycleEndTime"} <= set(names)


def test_owning_dimension_keeps_clashing_name(schema: Schema) -> None:
    names = build_view(schema, "MaritimeMineClearingArea").names
    assert "SideName" in names
    assert "NavalMineClearingAreaSideName" in names


def test_clash_between_two_dimensions(schema: Schema) -> None:
    names = build_view(schema, "AirToAirKill").names
    assert "KillerAircraftMinLandingRunwayLength" in names
    assert "VictimAircraftMinLandingRunwayLength" in names
    assert "MinLandingRunwayLength" not in names


def test_every_fact_view_has_unique_names(schema: Schema) -> None:
    for table in schema.tables(TableKind.FACT):
        names = build_view(schema, table.name).names
        assert len(names) == len(set(names)), table.name


def test_owning_column_clashing_with_fact_column_is_renamed() -> None:
    schema = Schema.from_mapping({
        "Source": {"PKEY": "int", "Scenario": "text", "Rep": "int"},
        "Side": {"PKEY": "int", "SideName": "text"},
        "F": {"Source_PKEY": "int", "Side_PKEY": "int", "SideName": "text"},
    })
    assert build_view(schema, "F").names == ["Scenario", "Rep", "SideSideName", "SideName"]


def test_non_fact_view_is_unchanged(schema: Schema) -> None:
    view = build_view(schema, "Side")
    assert view.names[:2] == ["PKEY", "SideName"]
    assert not view.is_fact


def test_describe(db: ps.Database) -> None:
    frame = db.describe("AirRefueling")
    assert list(frame.columns) == ["Column", "ColumnType", "SourceTable", "SourceColumn"]
    row = frame[frame["Column"] == "AirCommandName"].iloc[0]
    assert list(row) == ["AirCommandName", "text", "AirCommand", "Name"]


def test_tables(db: ps.Database) -> None:
    assert db.tables(TableKind.DOE)[0] == "DoeExcursion"
    assert len(db.tables()) == 565


# -- fetching rows ---------------------------------------------------------------


def test_table_joins_dimensions(db: ps.Database) -> None:
    frame = db.table("AirRefueling")
    assert list(frame.columns[:3]) == ["Database", "Scenario", "Rep"]
    assert len(frame) == 6
    first = frame.iloc[0]
    assert (first["Database"], first["Scenario"], first["Rep"]) == ("exp1_dp07", "Base", 1)
    assert (first["MissionName"], first["SideName"], first["AirCommandName"]) == ("CAP", "Blue", "ACC")
    # Rows whose key has no match keep the fact row (LEFT JOIN).
    assert frame["MissionName"].isnull().sum() == 1


def test_selected_columns_only_join_what_is_needed(db: ps.Database) -> None:
    query = db.query("AirRefueling").select("MissionName", "DeliveredFuel")
    sql = query.to_sql()
    assert "JOIN Mission " in sql and "JOIN Side " not in sql
    frame = query.fetch()
    assert list(frame.columns) == ["Database", "Scenario", "Rep", "MissionName", "DeliveredFuel"]
    assert db.table("AirRefueling", columns=["Rep", "DeliveredFuel"]).shape == (6, 4)


def test_limit(db: ps.Database) -> None:
    assert len(db.table("AirRefueling", limit=2)) == 2
    assert db.query("AirRefueling").limit(2).limit(None).to_sql().count("LIMIT") == 0
    for bad in (-1, 1.5, True):
        with pytest.raises(ps.InvalidQueryError, match="limit"):
            db.query("AirRefueling").limit(bad)  # type: ignore[arg-type]


def test_non_fact_table(db: ps.Database) -> None:
    frame = db.table("Side", SideName="Red")
    assert list(frame.columns) == ["Database", "PKEY", "SideName"] + list(frame.columns[3:])
    assert list(frame["PKEY"]) == [2]


@pytest.mark.parametrize(
    "filters, fuels",
    [
        ({"SideName": "Blue"}, [100, 50, 10, 5]),
        ({"MissionName": ["Strike"]}, [50, 40]),
        ({"MissionName": ps.notin(["CAP"])}, [50, 40]),
        ({"MissionName": None}, [5]),
        ({"MissionName": ps.ne(None)}, [100, 50, 250, 10, 40]),
        ({"MissionName": ps.ne("CAP")}, [50, 40]),
        ({"Rep": ps.le(1), "Scenario": "Base"}, [100, 50]),
        ({"Rep": range(2, 4)}, [250, 10, 5]),
        ({"DeliveredFuel": ps.between(40, 100)}, [100, 50, 40]),
        ({"DeliveredFuel": ps.gt(np.int64(99))}, [100, 250]),
        ({"DeliveredFuel": ps.ge(250)}, [250]),
        ({"AllocationPct": ps.lt(decimal.Decimal("0.1"))}, [5]),
        ({"Scenario": {"Surge"}}, [40, 5]),
        ({"MissionName": ps.isin([])}, []),
        ({"MissionName": ps.notin([])}, [100, 50, 250, 10, 40, 5]),
        ({"SideName": ps.eq("Red"), "MissionName": "CAP"}, [250]),
        ({"MissionName": ps.like("str%")}, [50, 40]),
        ({"MissionName": ps.notlike("C_P")}, [50, 40]),
        ({"Scenario": ps.like("%URG%")}, [40, 5]),
    ],
)
def test_filters(db: ps.Database, filters: Dict[str, Any], fuels: List[int]) -> None:
    frame = db.table("AirRefueling", **filters)
    # Raw rows come back in no particular order.
    assert sorted(frame["DeliveredFuel"]) == sorted(fuels)


# -- invalid filters -------------------------------------------------------------


def test_unknown_filter_column_suggests(db: ps.Database) -> None:
    with pytest.raises(ps.UnknownNameError) as caught:
        db.table("AirRefueling", SideNme="Blue")
    assert caught.value.suggestions[0] == "SideName"
    assert str(caught.value).startswith("no column named 'SideNme' in AirRefueling. Did you mean 'SideName'")


def test_unknown_dimension_value_suggests(db: ps.Database) -> None:
    with pytest.raises(ps.InvalidFilterError) as caught:
        db.table("AirRefueling", MissionName=["CAP", "Strik"])
    assert caught.value.suggestions == ["Strike"]
    assert caught.value.column == "MissionName"
    assert str(caught.value) == (
        "filter on MissionName: 'Strik' does not exist in Mission.MissionName. Did you mean 'Strike'?"
    )


def test_wrong_types(db: ps.Database) -> None:
    with pytest.raises(ps.InvalidFilterError, match="is not a number"):
        db.table("AirRefueling", Rep="1")
    with pytest.raises(ps.InvalidFilterError, match="is not text"):
        db.table("AirRefueling", SideName=1)
    with pytest.raises(ps.InvalidFilterError, match="None only works"):
        db.table("AirRefueling", Rep=ps.lt(None))
    with pytest.raises(ps.InvalidFilterError, match="like only works on text columns, but Rep is integer"):
        db.table("AirRefueling", Rep=ps.like("1%"))


def test_like_pattern_matching_no_dimension_value(db: ps.Database) -> None:
    with pytest.raises(ps.InvalidFilterError, match="'Bomb%' matches no value in Mission.MissionName"):
        db.table("AirRefueling", MissionName=ps.like("Bomb%"))
    # notlike is not checked: matching nothing just means keeping every row.
    assert len(db.table("AirRefueling", MissionName=ps.notlike("Bomb%"))) == 5


def test_like_sql(db: ps.Database) -> None:
    sql = db.query("AirRefueling").where(MissionName=ps.like("C%"), SideName=ps.notlike("R%")).to_sql()
    assert "WHERE Mission.MissionName LIKE 'C%'\n  AND Side.SideName NOT LIKE 'R%'" in sql


def test_unknown_table_suggests(db: ps.Database) -> None:
    with pytest.raises(ps.UnknownTableError) as caught:
        db.table("AirRefuelling")
    assert caught.value.suggestions[0] == "AirRefueling"


def test_text_values_on_fact_columns_are_not_looked_up(db: ps.Database) -> None:
    query = db.query("FlightStatus").where(AtoFileName="anything")
    assert "anything" in query.to_sql()


# -- aggregation -----------------------------------------------------------------


def test_sum_per_rep_and_group(db: ps.Database) -> None:
    frame = db.sum("AirRefueling", "DeliveredFuel", by="SideName")
    assert list(frame.columns) == ["Database", "Scenario", "Rep", "SideName", "DeliveredFuel"]
    assert frame.values.tolist() == [
        ["exp1_dp07", "Base", 1, "Blue", 150],
        ["exp1_dp07", "Base", 2, "Red", 250],
        ["exp1_dp07", "Base", 3, "Blue", 10],
        ["exp1_dp07", "Surge", 1, "Red", 40],
        ["exp1_dp07", "Surge", 2, "Blue", 5],
    ]


def test_sum_several_values_with_filter(db: ps.Database) -> None:
    frame = db.sum("AirRefueling", ["DeliveredFuel", "AllocationPct"], SideName="Blue", Rep=1)
    assert frame[["Rep", "DeliveredFuel", "AllocationPct"]].values.tolist() == [[1, 150, 0.75]]


def test_count_min_max(db: ps.Database) -> None:
    assert list(db.count("AirRefueling", by=["Rep"])["count"]) == [2, 1, 1, 1, 1]
    assert list(db.min("AirRefueling", "DeliveredFuel")["DeliveredFuel"]) == [50, 250, 10, 40, 5]
    assert list(db.max("AirRefueling", "DeliveredFuel")["DeliveredFuel"]) == [100, 250, 10, 40, 5]
    assert list(db.max("AirRefueling", "MissionName")["MissionName"])[0] == "Strike"


def test_aggregation_errors(db: ps.Database) -> None:
    query = db.query("AirRefueling")
    with pytest.raises(ps.InvalidQueryError, match="only fact tables"):
        db.query("Side").sum("PKEY")
    with pytest.raises(ps.InvalidQueryError, match="needs at least one"):
        query.sum([])
    with pytest.raises(ps.InvalidQueryError, match="cannot sum text"):
        query.sum("MissionName")
    with pytest.raises(ps.InvalidQueryError, match="both a value and a group"):
        query.sum("DeliveredFuel", by="DeliveredFuel")
    with pytest.raises(ps.InvalidQueryError, match="both a value and a group"):
        query.min("Rep")
    with pytest.raises(ps.UnknownNameError):
        query.sum("DeliveredFuel", by="Sidename")


# -- SQL text ----------------------------------------------------------------------


def test_to_sql_and_repr(db: ps.Database) -> None:
    query = db.query("AirRefueling").where(SideName="Blue").sum("DeliveredFuel", by="MissionName")
    expected = (
        "SELECT\n"
        "    Source.Scenario,\n"
        "    Source.Rep,\n"
        "    Mission.MissionName,\n"
        "    SUM(f.DeliveredFuel) AS DeliveredFuel\n"
        "FROM AirRefueling f\n"
        "LEFT JOIN Source ON Source.PKEY = f.Source_PKEY\n"
        "LEFT JOIN Mission ON Mission.PKEY = f.Mission_PKEY\n"
        "LEFT JOIN Side ON Side.PKEY = f.Side_PKEY\n"
        "WHERE Side.SideName = 'Blue'\n"
        "GROUP BY Source.Scenario, Source.Rep, Mission.MissionName\n"
        "ORDER BY Source.Scenario, Source.Rep, Mission.MissionName"
    )
    assert query.to_sql() == expected
    assert query.statement.params == ("Blue",)
    assert repr(query) == "<Query on exp1_dp07.AirRefueling>\n" + expected
    assert "DeliveredFuel" in query.columns


def test_mariadb_dialect_sql(schema: Schema) -> None:
    view = build_view(schema, "AirRefueling")
    statement = render(view, MARIADB, ["Scenario", "Rep"], [("Rep", ps.isin([1, 2])), ("DeliveredFuel", ps.gt(0))], limit=5)
    assert statement.sql == (
        "SELECT\n"
        "    Source.Scenario,\n"
        "    Source.Rep\n"
        "FROM AirRefueling f\n"
        "LEFT JOIN Source ON Source.PKEY = f.Source_PKEY\n"
        "WHERE Source.Rep IN (%s, %s)\n"
        "  AND f.DeliveredFuel > %s\n"
        "LIMIT 5"
    )
    assert statement.params == (1, 2, 0)
    count = render(view, MARIADB, [], [], Aggregate("count", (), ("Scenario", "Rep")))
    assert "COUNT(*) AS count" in count.sql


def test_replaced_key_explained(db: ps.Database) -> None:
    with pytest.raises(ps.UnknownNameError, match="Source_PKEY is replaced by the columns of Source: Scenario, Rep"):
        db.table("AirRefueling", columns=["Source_PKEY"])
    with pytest.raises(ps.UnknownNameError) as error:
        db.query("AirRefueling").select("NoSuchColumn")
    assert "replaced" not in str(error.value)


def test_duplicate_result_columns_rejected(schema: Schema) -> None:
    from pystorm.views import View

    column = build_view(schema, "AirRefueling").columns[0]
    with pytest.raises(ValueError, match="duplicate result columns: Scenario"):
        View("AirRefueling", TableKind.FACT, [column, column])


def test_inline_literals() -> None:
    statement = Statement("a = ? b = ? c = ? d = ? e = ?", (True, decimal.Decimal("1.50"), 2.5, "O'Neil", 7))
    assert inline(statement, "?") == "a = 1 b = 1.50 c = 2.5 d = 'O''Neil' e = 7"


def test_filter_helpers() -> None:
    assert as_filter(ps.gt(1)) == Filter(">", (1,))
    assert as_filter({"b", "a"}) == Filter("in", ("a", "b"))
    assert as_filter((1, 2)) == Filter("in", (1, 2))
    assert ps.between(0, 48).describe() == "between 0 and 48"
    assert ps.isin([1]).describe() == "in [1]"
    assert ps.le(3).describe() == "<= 3"
    assert ps.like("F-%").describe() == "like 'F-%'"
    assert ps.notlike("F-%").describe() == "not like 'F-%'"
    assert is_number(np.float32(1.5)) and is_number(decimal.Decimal(1)) and not is_number("1")


# -- custom SQL ------------------------------------------------------------------


def test_custom_sql(db: ps.Database) -> None:
    assert db.placeholder == "?"
    frame = db.sql('SELECT "SideName" FROM "Side" WHERE "PKEY" = ?', [1])
    assert frame.values.tolist() == [["exp1_dp07", "Blue"]]
    assert len(db.sql("SELECT * FROM \"Side\" WHERE \"SideName\" LIKE '%e%'")) == 2


def test_custom_sql_with_run_info(db: ps.Database) -> None:
    frame = db.sql(
        'SELECT "Source_PKEY", SUM("DeliveredFuel") AS fuel FROM "AirRefueling" '
        'GROUP BY "Source_PKEY" ORDER BY "Source_PKEY"',
        add_run_info=True,
    )
    assert list(frame.columns) == ["Database", "Scenario", "Rep", "fuel"]
    assert frame["fuel"].tolist() == [150, 250, 10, 40, 5]
    assert frame["Scenario"].tolist() == ["Base", "Base", "Base", "Surge", "Surge"]


def test_custom_sql_errors(db: ps.Database) -> None:
    with pytest.raises(ps.InvalidQueryError, match="needs a Source_PKEY"):
        db.sql('SELECT "SideName" FROM "Side"', add_run_info=True)
    with pytest.raises(ps.InvalidQueryError, match="already has a 'Database' column"):
        db.sql('SELECT "SideName" AS "Database" FROM "Side"')
    with pytest.raises(ps.InvalidQueryError, match="already has a 'Rep' column"):
        db.sql('SELECT "Source_PKEY", 1 AS "Rep" FROM "AirRefueling"', add_run_info=True)


def test_dimension_values_are_cached_until_refresh(tmp_path: Path) -> None:
    path = build_sqlite(
        tmp_path / "small.sqlite",
        {"Side": [{"PKEY": 1, "SideName": "Blue"}]},
        mapping={
            "Source": {"PKEY": "int(11)", "Scenario": "varchar(255)", "Rep": "int(11)"},
            "Side": {"PKEY": "int(11)", "SideName": "varchar(255)"},
            "F": {"Source_PKEY": "int(11)", "Side_PKEY": "int(11)"},
        },
    )
    with ps.Database(SQLiteBackend(path)) as db:
        db.query("F").where(SideName="Blue")
        db.backend.connection.execute("INSERT INTO \"Side\" VALUES (2, 'Red')")
        with pytest.raises(ps.InvalidFilterError):
            db.query("F").where(SideName="Red")
        db.refresh_schema()
        db.query("F").where(SideName="Red")
