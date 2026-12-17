"""How a table looks once its dimensions are joined in.

A *view* lists the result columns of a table and where each one comes from.
For a fact table:

* ``Source_PKEY`` becomes ``Scenario`` and ``Rep`` (always the first columns);
* every other ``<X>_PKEY`` is replaced by the columns of dimension ``X``
  (its ``PKEY`` is dropped);
* a dimension column called ``Name`` becomes ``<X>Name``;
* when two result columns would have the same name, the fact column keeps
  it, and so does a dimension column that "belongs" to its dimension
  (``Side.SideName``). Every other clashing dimension column is renamed
  ``<X><column>``, e.g. ``AirPlanCycleSimTime``.

Names depend only on the schema, never on which columns a query selects, so
the same column always has the same name.

Any other table (dimension, DOE, metadata...) is shown as it is stored.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

from pystorm.errors import UnknownNameError, close_matches
from pystorm.schema import FK_SUFFIX, PKEY, SOURCE_TABLE, ColumnType, Schema, TableKind

FACT_ALIAS = "f"
SOURCE_ALIAS = SOURCE_TABLE
"""Joined tables are referred to by their own name (``Mission.MissionName``);
each ``<X>_PKEY`` points at a different table, so the names never collide."""


class NameLookup(NamedTuple):
    """Groups of a base dimension's members, keyed by member name.

    Rendered as a derived table, one row per name::

        SELECT <base>.<name_column>, MAX(<table>.<column>) AS <column>, ...
        FROM <base> JOIN <table> ON <table>.<key> = <base>.PKEY
        GROUP BY <base>.<name_column>

    Grouping by name means a name stored twice in ``base`` can never
    duplicate fact rows.
    """

    base: str
    name_column: str
    key: str
    columns: Tuple[str, ...]


class Join(NamedTuple):
    """``LEFT JOIN <table> <alias> ON <alias>.<key> = <left>.<fact_column>``.

    The alias is left out of the SQL when it equals the table name.
    """

    table: str
    alias: str
    fact_column: str
    """Column of ``left`` that the join matches on."""
    key: str = PKEY
    """Column of the joined table that the join matches on."""
    left: str = FACT_ALIAS
    """Alias of the table holding ``fact_column``."""
    lookup: Optional[NameLookup] = None
    """When set, join this derived table instead of ``table`` itself."""


class ResultColumn(NamedTuple):
    """One column of a view."""

    name: str
    """Name in the result."""
    alias: str
    """Alias of the table it is read from: ``f`` for the main table, otherwise
    the joined table's name."""
    column: str
    """Column name in that table."""
    table: str
    """Name of that table."""
    type: ColumnType
    join: Optional[Join]
    """The join needed to read it; ``None`` for columns of the main table."""
    parent: Optional[Join] = None
    """A join that must come before :attr:`join` (whose ``left`` it provides)."""

    @property
    def from_dimension(self) -> bool:
        """Whether the column comes from a small lookup table."""
        return self.alias != FACT_ALIAS


class View:
    """The result columns of one table, in order."""

    def __init__(self, table: str, kind: TableKind, columns: List[ResultColumn]) -> None:
        self.table = table
        self.kind = kind
        self._by_name: Dict[str, ResultColumn] = {c.name: c for c in columns}
        if len(self._by_name) != len(columns):
            duplicates = sorted(n for n, k in Counter(c.name for c in columns).items() if k > 1)
            raise ValueError("{} has duplicate result columns: {}".format(table, ", ".join(duplicates)))

    @property
    def columns(self) -> List[ResultColumn]:
        """Result columns, in order."""
        return list(self._by_name.values())

    @property
    def is_fact(self) -> bool:
        """Whether this is a fact table (has ``Scenario`` and ``Rep``)."""
        return self.kind is TableKind.FACT

    @property
    def names(self) -> List[str]:
        """Result column names, in order."""
        return list(self._by_name)

    def column(self, name: str) -> ResultColumn:
        """Look up a result column, suggesting close names if it is unknown."""
        try:
            return self._by_name[name]
        except KeyError:
            raise UnknownNameError(
                name, "column", close_matches(name, self._by_name), self.table, self._replaced_key_hint(name)
            ) from None

    def _replaced_key_hint(self, name: str) -> str:
        """Explain that a ``<X>_PKEY`` column was swapped for the columns of ``X``."""
        replacing = [c.name for c in self.columns if c.join is not None and c.join.fact_column == name]
        if not replacing:
            return ""
        return "{} is replaced by the columns of {}: {}".format(
            name, name[: -len(FK_SUFFIX)], ", ".join(replacing)
        )


def build_view(schema: Schema, table_name: str) -> View:
    """Work out the result columns of ``table_name``."""
    table = schema.table(table_name)
    if table.kind is not TableKind.FACT:
        return View(table.name, table.kind, [
            ResultColumn(c.name, FACT_ALIAS, c.name, table.name, c.type, None) for c in table.columns
        ])

    source = schema.table(SOURCE_TABLE)
    source_join = Join(SOURCE_TABLE, SOURCE_ALIAS, SOURCE_TABLE + FK_SUFFIX)
    candidates: List[ResultColumn] = [
        ResultColumn(name, SOURCE_ALIAS, name, SOURCE_TABLE, source.column(name).type, source_join)
        for name in ("Scenario", "Rep")
    ]
    targets = {fk.column: fk.target for fk in schema.foreign_keys(table.name)}
    for column in table.columns:
        if column.name == source_join.fact_column:
            continue
        target = targets.get(column.name)
        if target is None:
            candidates.append(ResultColumn(column.name, FACT_ALIAS, column.name, table.name, column.type, None))
            continue
        join = Join(target, target, column.name)
        for dim_column in schema.table(target).columns:
            if dim_column.name == PKEY:
                continue
            name = target + "Name" if dim_column.name == "Name" else dim_column.name
            candidates.append(ResultColumn(name, join.alias, dim_column.name, target, dim_column.type, join))
    return View(table.name, table.kind, _resolve_clashes(candidates))


def _resolve_clashes(candidates: List[ResultColumn]) -> List[ResultColumn]:
    resolved = _prefix_clashing(candidates, lambda c: not _belongs(c))
    # A second pass catches the rare case where two "belonging" columns clash,
    # or where a prefixed name hits an existing one.
    return _prefix_clashing(resolved, lambda c: c.alias != SOURCE_ALIAS)


def _prefix_clashing(
    columns: List[ResultColumn], may_rename: Callable[[ResultColumn], bool]
) -> List[ResultColumn]:
    """Rename clashing dimension columns allowed by ``may_rename`` to ``<X><column>``."""
    counts = Counter(c.name for c in columns)
    return [
        c._replace(name=c.table + c.column)
        if counts[c.name] > 1 and c.from_dimension and may_rename(c) else c
        for c in columns
    ]


def _belongs(column: ResultColumn) -> bool:
    return column.alias == SOURCE_ALIAS or column.column.startswith(column.table)
