from __future__ import annotations

from typing import Dict, List

import pytest

from pystorm.errors import UnknownNameError, UnknownTableError, close_matches
from pystorm.schema import Column, ColumnType, ForeignKey, Schema, Table, TableKind, classify


@pytest.fixture(scope="module")
def schema(schema_mapping: Dict[str, Dict[str, str]]) -> Schema:
    return Schema.from_mapping(schema_mapping)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("int(11)", ColumnType.INTEGER),
        ("INTEGER", ColumnType.INTEGER),
        ("bigint unsigned", ColumnType.INTEGER),
        ("decimal(18,6)", ColumnType.DECIMAL),
        ("DECIMAL(18,6)", ColumnType.DECIMAL),
        ("double", ColumnType.FLOAT),
        ("varchar(255)", ColumnType.TEXT),
        ("char(50)", ColumnType.TEXT),
        ("VARCHAR", ColumnType.TEXT),
        ("blob", ColumnType.OTHER),
        ("", ColumnType.OTHER),
    ],
)
def test_column_type_from_sql(raw: str, expected: ColumnType) -> None:
    assert ColumnType.from_sql(raw) is expected


@pytest.mark.parametrize(
    "name, columns, expected",
    [
        ("FlightStatus", ["Source_PKEY", "Side_PKEY"], TableKind.FACT),
        ("Side", ["PKEY", "SideName"], TableKind.DIMENSION),
        ("DoeExperimentData", ["Source_PKEY", "DoeFactor_PKEY"], TableKind.DOE),
        ("DoeFactor", ["PKEY", "FactorName"], TableKind.DOE),
        ("AircraftUserDefined", ["Aircraft_PKEY", "AircraftClass"], TableKind.GROUPING),
        ("UserDefinedDimensionValue", ["PKEY", "FieldValue"], TableKind.GROUPING),
        ("DwManagerSource", ["DwManager_PKEY", "Source_PKEY"], TableKind.METADATA),
        ("ExcursionState", ["PKEY", "Name"], TableKind.METADATA),
        ("FactTableDimensions", ["PKEY", "FactTable_PKEY"], TableKind.METADATA),
        ("UserName", ["Name"], TableKind.METADATA),
        ("Unrecognized", ["Something"], TableKind.METADATA),
    ],
)
def test_classify(name: str, columns: List[str], expected: TableKind) -> None:
    assert classify(name, columns) is expected


def test_real_schema_counts(schema: Schema) -> None:
    assert len(schema) == 565
    assert schema.counts() == {
        TableKind.FACT: 226,
        TableKind.DIMENSION: 272,
        TableKind.DOE: 5,
        TableKind.GROUPING: 13,
        TableKind.METADATA: 49,
    }


def test_every_fact_and_dimension_key_resolves(schema: Schema) -> None:
    """The <X>_PKEY convention holds for every output table."""
    for table in schema.tables(TableKind.FACT) + schema.tables(TableKind.DIMENSION):
        keys = {fk.column for fk in schema.foreign_keys(table.name)}
        expected = {c for c in table.column_names if c.endswith("_PKEY")}
        assert keys == expected, table.name


def test_foreign_keys(schema: Schema) -> None:
    assert schema.foreign_keys("AirRefueling") == [
        ForeignKey("Source_PKEY", "Source"),
        ForeignKey("AirRefuelCycle_PKEY", "AirRefuelCycle"),
        ForeignKey("AirCommand_PKEY", "AirCommand"),
        ForeignKey("Mission_PKEY", "Mission"),
        ForeignKey("Side_PKEY", "Side"),
        ForeignKey("ARRefuelPool_PKEY", "ARRefuelPool"),
    ]


def test_foreign_key_to_missing_table_is_ignored() -> None:
    schema = Schema.from_mapping({"F": {"Source_PKEY": "int(11)", "Gone_PKEY": "int(11)"}})
    assert schema.foreign_keys("F") == []


def test_table_lookup_and_suggestions(schema: Schema) -> None:
    assert schema.table("Side").kind is TableKind.DIMENSION
    assert "Side" in schema
    with pytest.raises(UnknownTableError) as caught:
        schema.table("FlightStatu")
    assert caught.value.suggestions[0] == "FlightStatus"
    assert "Did you mean 'FlightStatus'" in str(caught.value)


def test_tables_sorted_and_filtered(schema: Schema) -> None:
    names = [t.name for t in schema.tables(TableKind.DOE)]
    assert names == sorted(names)
    assert names[0] == "DoeExcursion"
    assert len(schema.tables()) == len(list(schema)) == 565


def test_table_columns(schema: Schema) -> None:
    table = schema.table("AirRefueling")
    assert table.column("AllocationPct") == Column("AllocationPct", ColumnType.DECIMAL, "decimal(18,6)")
    assert "DeliveredFuel" in table
    assert table.column_names[0] == "Source_PKEY"
    assert repr(table) == "Table('AirRefueling', kind=fact, 18 columns)"
    with pytest.raises(UnknownNameError) as caught:
        table.column("DeliverdFuel")
    assert caught.value.suggestions[0] == "DeliveredFuel"
    assert isinstance(caught.value, KeyError)


def test_explicit_kind() -> None:
    assert Table("X", [], kind=TableKind.FACT).kind is TableKind.FACT


def test_unknown_name_without_suggestions() -> None:
    error = UnknownNameError("zzz", "table")
    assert str(error) == "no table named 'zzz'"
    assert error.suggestions == []


def test_close_matches_ignores_case() -> None:
    assert close_matches("flightstatus", ["FlightStatus", "Side"]) == ["FlightStatus"]
    assert close_matches("qqq", ["FlightStatus"]) == []
