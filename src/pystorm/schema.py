"""Schema model: tables, columns, table kinds and foreign keys.

The simulation's databases follow a star schema:

* a **fact table** has a ``Source_PKEY`` column (one row per event or state
  record of a rep);
* a **dimension table** has a ``PKEY`` column and is shared by every rep in
  the database;
* a column ``<X>_PKEY`` is a foreign key to ``<X>.PKEY``.

Some tables belong to the data-warehouse tooling rather than to the
simulation output. They are classified separately so analysts do not see
them mixed in with the output tables.
"""

from __future__ import annotations

import enum
import re
from typing import Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from pystorm.errors import UnknownNameError, UnknownTableError, close_matches

SOURCE_TABLE = "Source"
"""Table holding one row per rep: ``PKEY``, ``Scenario``, ``Rep``."""

PKEY = "PKEY"
FK_SUFFIX = "_PKEY"


class ColumnType(enum.Enum):
    """Backend-independent column type.

    MariaDB, SQLite and DuckDB spell types differently (``int(11)`` vs
    ``INTEGER``); pystorm reasons about this normalized type instead.
    """

    INTEGER = "integer"
    DECIMAL = "decimal"
    FLOAT = "float"
    TEXT = "text"
    OTHER = "other"

    @classmethod
    def from_sql(cls, raw: str) -> "ColumnType":
        """Normalize a type name as reported by a database, e.g. ``int(11)``."""
        base = re.split(r"[\s(]", raw.strip().lower(), maxsplit=1)[0]
        for kind, names in _TYPE_NAMES:
            if base in names:
                return kind
        return cls.OTHER


_TYPE_NAMES: Tuple[Tuple[ColumnType, Tuple[str, ...]], ...] = (
    (ColumnType.INTEGER, ("int", "integer", "tinyint", "smallint", "mediumint", "bigint",
                          "hugeint", "ubigint", "uinteger", "usmallint", "utinyint")),
    (ColumnType.DECIMAL, ("decimal", "numeric", "dec", "fixed")),
    (ColumnType.FLOAT, ("float", "double", "real", "float4", "float8")),
    (ColumnType.TEXT, ("char", "varchar", "text", "tinytext", "mediumtext", "longtext",
                       "string", "bpchar")),
)


class TableKind(enum.Enum):
    """What role a table plays in the database."""

    FACT = "fact"
    """Simulation output rows, keyed to a rep by ``Source_PKEY``."""
    DIMENSION = "dimension"
    """Lookup table with a ``PKEY``, shared by all reps."""
    DOE = "doe"
    """DOE design tables (``Doe*``)."""
    GROUPING = "grouping"
    """User-defined groupings (``*UserDefined``, ``UserDefinedDimension*``)."""
    METADATA = "metadata"
    """Data-warehouse bookkeeping and anything else."""


_METADATA_PREFIXES = (
    "DwManager", "DwQuery", "DataWarehouse", "DataDict",
    "FactTable", "FactField", "DimensionTable", "DimensionField", "Excursion",
)
_METADATA_NAMES = frozenset({"FieldType", "UserName", "ProcDataDict", "AccumulatedDay"})


def classify(name: str, column_names: Iterable[str]) -> TableKind:
    """Decide the :class:`TableKind` of a table from its name and columns."""
    columns = set(column_names)
    if name.startswith("Doe"):
        return TableKind.DOE
    if name.endswith("UserDefined") or name.startswith("UserDefinedDimension"):
        return TableKind.GROUPING
    if name.startswith(_METADATA_PREFIXES) or name in _METADATA_NAMES:
        return TableKind.METADATA
    if SOURCE_TABLE + FK_SUFFIX in columns:
        return TableKind.FACT
    if PKEY in columns:
        return TableKind.DIMENSION
    return TableKind.METADATA


class Column(NamedTuple):
    """One column of a table."""

    name: str
    type: ColumnType
    raw_type: str
    """The type exactly as the database reported it, e.g. ``decimal(18,6)``."""


class ForeignKey(NamedTuple):
    """A ``<X>_PKEY`` column pointing at table ``X``."""

    column: str
    target: str


class Table:
    """A table's name, kind and ordered columns."""

    def __init__(self, name: str, columns: Sequence[Column], kind: Optional[TableKind] = None) -> None:
        self.name = name
        self._by_name: Dict[str, Column] = {c.name: c for c in columns}
        self.kind = kind if kind is not None else classify(name, self._by_name)

    @property
    def columns(self) -> Tuple[Column, ...]:
        """Columns in table order."""
        return tuple(self._by_name.values())

    @property
    def column_names(self) -> List[str]:
        """Column names in table order."""
        return list(self._by_name)

    def column(self, name: str) -> Column:
        """Return the column called ``name``.

        Raises:
            UnknownNameError: if there is no such column; the error lists
                similar column names.
        """
        try:
            return self._by_name[name]
        except KeyError:
            raise UnknownNameError(name, "column", close_matches(name, self._by_name), self.name) from None

    def __contains__(self, column_name: object) -> bool:
        return column_name in self._by_name

    def __repr__(self) -> str:
        return "Table({!r}, kind={}, {} columns)".format(self.name, self.kind.value, len(self._by_name))


class Schema:
    """All tables of one database.

    Build it from the column listing a backend returns
    (:meth:`from_columns`), or from a ``{table: {column: type}}`` mapping such
    as the JSON exported from ``information_schema`` (:meth:`from_mapping`).
    """

    def __init__(self, tables: Iterable[Table]) -> None:
        self._tables: Dict[str, Table] = {t.name: t for t in tables}

    @classmethod
    def from_columns(cls, rows: Iterable[Tuple[str, str, str]]) -> "Schema":
        """Build from ``(table, column, raw_type)`` rows in column order."""
        grouped: Dict[str, List[Column]] = {}
        for table, column, raw_type in rows:
            grouped.setdefault(table, []).append(
                Column(column, ColumnType.from_sql(raw_type), raw_type)
            )
        return cls(Table(name, columns) for name, columns in grouped.items())

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Mapping[str, str]]) -> "Schema":
        """Build from ``{table: {column: raw_type}}``."""
        return cls.from_columns(
            (table, column, raw_type)
            for table, columns in mapping.items()
            for column, raw_type in columns.items()
        )

    def __iter__(self) -> Iterator[Table]:
        return iter(self._tables.values())

    def __len__(self) -> int:
        return len(self._tables)

    def __contains__(self, name: object) -> bool:
        return name in self._tables

    def table(self, name: str) -> Table:
        """Return the table called ``name``.

        Raises:
            UnknownTableError: if there is no such table; the error lists
                similar table names.
        """
        try:
            return self._tables[name]
        except KeyError:
            raise UnknownTableError(name, close_matches(name, self._tables)) from None

    def tables(self, kind: Optional[TableKind] = None) -> List[Table]:
        """Tables sorted by name, optionally only those of one kind."""
        return sorted(
            (t for t in self._tables.values() if kind is None or t.kind is kind),
            key=lambda t: t.name,
        )

    def counts(self) -> Dict[TableKind, int]:
        """Number of tables of each kind (every kind present, possibly 0)."""
        result = {kind: 0 for kind in TableKind}
        for table in self._tables.values():
            result[table.kind] += 1
        return result

    def foreign_keys(self, name: str) -> List[ForeignKey]:
        """The ``<X>_PKEY`` columns of a table that point at an existing table ``X``."""
        keys = []
        for column in self.table(name).column_names:
            if column.endswith(FK_SUFFIX):
                target = column[: -len(FK_SUFFIX)]
                if target in self._tables:
                    keys.append(ForeignKey(column, target))
        return keys
