"""Join the groupings made in the sim GUI (``<Dim>UserDefined`` tables) into a query.

A grouping table holds one row per member of a dimension and one ``char(50)``
column per grouping, e.g. ``AircraftUserDefined(Aircraft_PKEY,
AircraftClass)``. Ask for the groupings of a dimension when starting a
query, then filter and aggregate on them like any other column; the join,
the filter and the aggregation all run in the database::

    shots = db.query("AirToAirShotSummary", groupings="Aircraft")
    shots.where(KillerAircraftClass="Fighter").sum("KillerShots", by="VictimAircraftClass")

Which table is used
-------------------
``groupings`` names dimensions the table points at, either exactly
(``"KillerAircraft"``) or by their base dimension (``"Aircraft"``), which
takes every role of it: ``Aircraft``, ``KillerAircraft``, ``VictimAircraft``...

* A dimension with its own grouping table (``Aircraft`` → ``AircraftUserDefined``)
  joins it on its key. The grouping columns keep their stored names.
* A role (``KillerAircraft``) uses the grouping table of its base dimension
  (``AircraftUserDefined``), matching members by name
  (``KillerAircraft.KillerAircraftName`` = ``Aircraft.AircraftName``), so the
  role tables never need their own groupings. The columns are named after the
  role: ``KillerAircraftClass``, ``KillerMetaMission``.
* A role whose base has no grouping table falls back to its own
  (``KillerEquipmentUserDefined``).

A name that would clash with another result column, or with another
grouping column of the table, gets the dimension name in front
(``KillerEquipmentTypes`` and ``VictimEquipmentTypes``). Names depend only
on the schema, never on which groupings a query asks for. Members without a group get a missing
value.

A sim rerun empties the grouping tables, so a query asking for groupings
raises :class:`~pystorm.errors.GroupingMissingError` when the table it
needs is missing or empty.
"""

from __future__ import annotations

from collections import Counter
from typing import List, NamedTuple, Optional, Sequence

from pystorm.errors import GroupingMissingError, InvalidQueryError, UnknownNameError, close_matches
from pystorm.schema import FK_SUFFIX, SOURCE_TABLE, Column, Schema, Table
from pystorm.views import Join, NameLookup, ResultColumn, View, build_view

GROUPING_SUFFIX = "UserDefined"


def grouping_table_name(dimension: str) -> str:
    """``Aircraft`` → ``AircraftUserDefined``."""
    return dimension + GROUPING_SUFFIX


def build_grouped_view(schema: Schema, table_name: str, groupings: Sequence[str] = ()) -> View:
    """The view of ``table_name`` plus the grouping columns of ``groupings``.

    Raises:
        InvalidQueryError: groupings were asked for on a table that is not a
            fact table.
        UnknownNameError: a name is not a dimension of the table.
        GroupingMissingError: a dimension has no grouping table.
    """
    view = build_view(schema, table_name)
    if not groupings:
        return view
    if not view.is_fact:
        raise InvalidQueryError(
            "{} is a {} table; groupings only work on fact tables".format(view.table, view.kind.value)
        )
    dimensions = [
        fk.target for fk in schema.foreign_keys(table_name) if fk.target != SOURCE_TABLE
    ]
    chosen: List[str] = []
    for name in groupings:
        matches = [d for d in dimensions if d == name or (d.endswith(name) and name[:1].isupper())]
        if not matches:
            known = sorted(set(dimensions) | {b for b in (_base(schema, d) for d in dimensions) if b})
            raise UnknownNameError(name, "dimension", close_matches(name, known), table_name)
        chosen += [d for d in matches if d not in chosen]
    sources = {d: _source(schema, d) for d in dimensions}
    for dimension in chosen:
        if sources[dimension] is None:
            raise GroupingMissingError(_missing_message(schema, dimension))
    # Names are worked out over every dimension that has groupings, not only
    # the chosen ones, so a column's name never depends on what was asked for.
    candidates = [
        (dimension, source, column, source.prefix + column.name)
        for dimension, source in sources.items() if source is not None
        for column in source.columns
    ]
    counts = Counter(view.names + [name for *_, name in candidates])
    added = [
        ResultColumn(
            name if counts[name] == 1 else dimension + column.name,
            source.join.alias, column.name, source.join.table, column.type, source.join, source.parent,
        )
        for dimension, source, column, name in candidates if dimension in chosen
    ]
    return View(view.table, view.kind, view.columns + added)


def grouping_tables(view: View) -> List[str]:
    """The grouping tables a view reads, in first-use order."""
    return list(dict.fromkeys(
        c.table for c in view.columns if c.join is not None and c.table.endswith(GROUPING_SUFFIX)
    ))


def _base(schema: Schema, dimension: str) -> Optional[str]:
    """The base dimension whose grouping table a role borrows, if any.

    The longest proper ending of ``dimension`` that starts a word and has a
    grouping table: ``KillerAircraft`` → ``Aircraft``.
    """
    for start in range(1, len(dimension)):
        base = dimension[start:]
        if base[0].isupper() and base in schema and grouping_table_name(base) in schema:
            return base
    return None


def _name_column(table: Table) -> Optional[str]:
    for name in (table.name + "Name", "Name"):
        if name in table:
            return name
    return None


class _Source(NamedTuple):
    """Where a dimension's grouping columns come from."""

    columns: List[Column]
    prefix: str
    join: Join
    parent: Optional[Join]


def _group_columns(table: Table, key: str) -> List[Column]:
    return [c for c in table.columns if c.name != key]


def _source(schema: Schema, dimension: str) -> Optional[_Source]:
    base = _base(schema, dimension)
    role_name = _name_column(schema.table(dimension))
    if base is not None and role_name is not None:
        base_name = _name_column(schema.table(base))
        group_table = grouping_table_name(base)
        key = base + FK_SUFFIX
        groups = _group_columns(schema.table(group_table), key)
        if base_name is not None and groups:
            join = Join(
                group_table, "{}_{}".format(dimension, group_table), role_name,
                key=base_name, left=dimension,
                lookup=NameLookup(base, base_name, key, tuple(c.name for c in groups)),
            )
            parent = Join(dimension, dimension, dimension + FK_SUFFIX)
            return _Source(groups, dimension[: -len(base)], join, parent)
    own = grouping_table_name(dimension)
    if own in schema:
        key = dimension + FK_SUFFIX
        groups = _group_columns(schema.table(own), key)
        if groups:
            return _Source(groups, "", Join(own, own, key, key=key), None)
    return None


def _missing_message(schema: Schema, dimension: str) -> str:
    base = _base(schema, dimension)
    looked = [grouping_table_name(base)] if base is not None else []
    return (
        "{} has no groupings: no usable grouping table {} in this database. Groupings are "
        "made in the sim GUI".format(dimension, " or ".join(looked + [grouping_table_name(dimension)]))
    )


__all__ = ["GROUPING_SUFFIX", "build_grouped_view", "grouping_table_name", "grouping_tables"]
