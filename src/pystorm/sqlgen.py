"""Turn a query description into SQL for one dialect.

All values go to the database as bound parameters. :func:`inline` exists only
to *show* a query (e.g. to paste into a SQL client); pystorm never runs
inlined SQL.
"""

from __future__ import annotations

import decimal
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from pystorm.backends.base import Dialect
from pystorm.filters import Filter
from pystorm.schema import PKEY
from pystorm.views import FACT_ALIAS, Join, ResultColumn, View

AGGREGATES = ("sum", "count", "min", "max")
COUNT_COLUMN = "count"
INDENT = "    "


class Aggregate(NamedTuple):
    """``func`` of ``values``, per rep and per ``by`` column."""

    func: str
    values: Tuple[str, ...]
    by: Tuple[str, ...]


class Statement(NamedTuple):
    """SQL text with placeholders, and the values to bind."""

    sql: str
    params: Tuple[Any, ...]


def render(
    view: View,
    dialect: Dialect,
    select: Sequence[str],
    filters: Sequence[Tuple[str, Filter]],
    aggregate: Optional[Aggregate] = None,
    limit: Optional[int] = None,
) -> Statement:
    """Build the SQL for a query on ``view``.

    Args:
        select: Result columns to return (ignored when aggregating).
        filters: ``(result column, filter)`` pairs, combined with AND.
        aggregate: Group and aggregate instead of returning rows.
        limit: Return at most this many rows.
    """
    q = dialect.quote
    params: List[Any] = []

    def ref(column: ResultColumn) -> str:
        return "{}.{}".format(q(column.alias), q(column.column))

    def output(column: ResultColumn) -> str:
        # ``AS`` only when the result name differs from the stored one.
        if column.name == column.column:
            return ref(column)
        return "{} AS {}".format(ref(column), q(column.name))

    if aggregate is None:
        out = [view.column(n) for n in select]
        select_sql = [output(c) for c in out]
        group_sql: List[str] = []
        used = list(out)
    else:
        keys = [view.column(n) for n in aggregate.by]
        values = [view.column(n) for n in aggregate.values]
        select_sql = [output(c) for c in keys]
        if aggregate.func == "count":
            select_sql.append("COUNT(*) AS {}".format(q(COUNT_COLUMN)))
        else:
            select_sql += [
                "{}({}) AS {}".format(aggregate.func.upper(), ref(c), q(c.name)) for c in values
            ]
        group_sql = [ref(c) for c in keys]
        used = keys + values

    where_sql = []
    for name, condition in filters:
        column = view.column(name)
        used.append(column)
        where_sql.append(_condition(ref(column), condition, dialect, params))

    parts = ["SELECT\n" + ",\n".join(INDENT + c for c in select_sql), "FROM {} {}".format(q(view.table), FACT_ALIAS)]
    parts += [_join(j, q) for j in _joins(used)]
    if where_sql:
        parts.append("WHERE " + "\n  AND ".join(where_sql))
    if group_sql:
        parts.append("GROUP BY " + ", ".join(group_sql))
        parts.append("ORDER BY " + ", ".join(group_sql))
    if limit is not None:
        parts.append("LIMIT {:d}".format(int(limit)))
    return Statement("\n".join(parts), tuple(params))


def _joins(columns: Sequence[ResultColumn]) -> List[Join]:
    seen: Dict[str, Join] = {}
    for column in columns:
        for join in (column.parent, column.join):
            if join is not None:
                seen.setdefault(join.alias, join)
    return list(seen.values())


def _join(join: Join, q: Callable[[str], str]) -> str:
    lookup = join.lookup
    if lookup is not None:
        base, table = q(lookup.base), q(join.table)
        name = "{}.{}".format(base, q(lookup.name_column))
        selected = [name] + [
            "MAX({}.{c}) AS {c}".format(table, c=q(column)) for column in lookup.columns
        ]
        source = "(\n{i}SELECT {}\n{i}FROM {}\n{i}JOIN {t} ON {t}.{} = {}.{}\n{i}GROUP BY {}\n)".format(
            ", ".join(selected), base, q(lookup.key), base, q(PKEY), name, i=INDENT, t=table
        )
    else:
        source = q(join.table)
    alias = q(join.alias)
    if join.alias != join.table:
        source += " " + alias
    return "LEFT JOIN {} ON {}.{} = {}.{}".format(
        source, alias, q(join.key), q(join.left), q(join.fact_column)
    )


def _condition(ref: str, condition: Filter, dialect: Dialect, params: List[Any]) -> str:
    op, values, placeholder = condition.op, condition.values, dialect.placeholder
    if op in ("=", "!=") and values[0] is None:
        return "{} IS {}NULL".format(ref, "NOT " if op == "!=" else "")
    if op in ("in", "not in"):
        if not values:
            # "any of nothing" matches no rows; "none of nothing" matches all.
            return "1 = 0" if op == "in" else "1 = 1"
        params.extend(_native(v) for v in values)
        return "{} {} ({})".format(ref, op.upper(), ", ".join([placeholder] * len(values)))
    if op == "between":
        params.extend(_native(v) for v in values)
        return "{} BETWEEN {p} AND {p}".format(ref, p=placeholder)
    params.append(_native(values[0]))
    if op in ("like", "not like"):
        return "{} {}{} {}".format(ref, "NOT " if op == "not like" else "", dialect.like, placeholder)
    return "{} {} {}".format(ref, "<>" if op == "!=" else op, placeholder)


def _native(value: Any) -> Any:
    """Convert values every driver accepts: numpy scalars to Python numbers,
    ``Decimal`` to ``float`` (SQLite cannot bind ``Decimal``)."""
    if isinstance(value, decimal.Decimal):
        return float(value)
    item = getattr(value, "item", None)
    if item is not None and type(value).__module__ == "numpy":
        return item()
    return value


def inline(statement: Statement, placeholder: str) -> str:
    """Return the SQL with values written in, for display only."""
    pieces = statement.sql.split(placeholder)
    out = [pieces[0]]
    for value, piece in zip(statement.params, pieces[1:]):
        out.append(_literal(value))
        out.append(piece)
    return "".join(out)


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float, decimal.Decimal)):
        return repr(value) if not isinstance(value, decimal.Decimal) else str(value)
    return "'" + str(value).replace("'", "''") + "'"
