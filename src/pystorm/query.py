"""The query builder behind :meth:`Database.table` and friends.

A query is immutable: every method returns a new query, so partial queries
can be kept and reused::

    blue = db.query("FlightStatus").where(SideName="Blue")
    print(blue.sum("Destroyed", by="MissionName").to_sql())
    by_mission = blue.sum("Destroyed", by="MissionName").fetch()

Filters are checked as soon as they are added, before anything runs.

Tables that record changes (``DeltaNumber``...) are turned into the state
they add up to with :meth:`BaseQuery.state`, which keeps the running totals
right whatever filters are used (see :mod:`pystorm.running`)::

    sites = db.query("AirDefenseElementStatus").where(SimTime=ps.between(2, 5))
    sites.state("DeltaNumber", by="AirDefenseElementName").fetch()

The same builder works on one database (:class:`Query`) and on a set of
databases (:class:`pystorm.dbset.MultiQuery`).
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple, TypeVar, Union

import pandas as pd

from pystorm.errors import InvalidFilterError, InvalidQueryError, close_matches
from pystorm.filters import Filter, as_filter, is_number, like_matches
from pystorm.running import Running, check_filter, plan, running_frame, state_name
from pystorm.schema import ColumnType
from pystorm.sqlgen import COUNT_COLUMN, Aggregate, Statement, inline, render
from pystorm.views import ResultColumn, View

if TYPE_CHECKING:  # pragma: no cover
    from pystorm.database import Database

RUN_COLUMNS = ("Scenario", "Rep")
DATABASE_COLUMN = "Database"
NUMERIC_TYPES = (ColumnType.INTEGER, ColumnType.DECIMAL, ColumnType.FLOAT)

Names = Union[str, Sequence[str]]
Q = TypeVar("Q", bound="BaseQuery")


def names_of(value: Optional[Names]) -> Tuple[str, ...]:
    """One name or several, as a tuple."""
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


class QueryState(NamedTuple):
    """What a query asks for, independent of any database."""

    select: Tuple[str, ...] = ()
    filters: Tuple[Tuple[str, Filter], ...] = ()
    aggregate: Optional[Aggregate] = None
    limit: Optional[int] = None
    running: Optional[Running] = None

    def output_columns(self, view: View) -> List[str]:
        """Result columns, in order, without ``Database`` (not for running totals,
        whose columns :func:`~pystorm.running.running_frame` sets)."""
        if self.aggregate is not None:
            values = [COUNT_COLUMN] if self.aggregate.func == "count" else list(self.aggregate.values)
            return list(self.aggregate.by) + values
        select = list(self.select or view.names)
        if view.is_fact:
            select = list(dict.fromkeys(RUN_COLUMNS + tuple(select)))
        return select

    def used_columns(self, view: View) -> List[str]:
        """Every result column the query reads (output, filters, groups, values)."""
        if self.running is not None:
            run = self.running
            names = list(RUN_COLUMNS + run.by + run.values) + [run.time]
        elif self.aggregate is not None:
            names = list(self.aggregate.by + self.aggregate.values)
        else:
            names = self.output_columns(view)
        names += [name for name, _ in self.filters]
        return list(dict.fromkeys(names))


class BaseQuery(abc.ABC):
    """Builder methods shared by single- and multi-database queries."""

    def __init__(self, view: View, state: Optional[QueryState] = None) -> None:
        self._view = view
        self._state = state or QueryState()

    @abc.abstractmethod
    def _with_state(self: Q, state: QueryState) -> Q:
        """A copy of this query with a different state."""

    @abc.abstractmethod
    def _known_values(self, column: ResultColumn) -> FrozenSet[str]:
        """Values that exist in a dimension text column."""

    @abc.abstractmethod
    def _fetch_state(self, state: QueryState) -> pd.DataFrame:
        """Run one plain (non-running) state; the first column is ``Database``."""

    @abc.abstractmethod
    def _database_names(self) -> List[str]:
        """The databases this query runs on, in order."""

    def _plain_states(self) -> List[Tuple[str, QueryState]]:
        """The database queries to run, each with a label (empty for a single query)."""
        state = self._state
        if state.running is None:
            return [("", state)]
        run = state.running
        steps = plan(state.filters, run)
        keys = RUN_COLUMNS + run.by
        window = QueryState(filters=steps.window, aggregate=Aggregate("sum", run.values, keys + (run.time,)))
        if steps.start is None:
            return [("changes per time", window)]
        start = QueryState(filters=steps.start, aggregate=Aggregate("sum", run.values, keys))
        return [("starting state", start), ("changes in the window", window)]

    def fetch(self) -> pd.DataFrame:
        """Run the query. The first column is ``Database``."""
        state = self._state
        if state.running is None:
            return self._fetch_state(state)
        frames = [self._fetch_state(s) for _, s in self._plain_states()]
        start = frames[0] if len(frames) == 2 else None
        start_time = plan(state.filters, state.running).start_time
        return running_frame(
            state.running, RUN_COLUMNS, DATABASE_COLUMN, start_time, start, frames[-1], self._database_names()
        )

    def _copy(self: Q, **changes: Any) -> Q:
        return self._with_state(self._state._replace(**changes))

    @property
    def columns(self) -> List[str]:
        """Every column this table can return."""
        return self._view.names

    def select(self: Q, *columns: str) -> Q:
        """Return only these columns (``Scenario`` and ``Rep`` are always kept)."""
        for name in columns:
            self._view.column(name)
        return self._copy(select=tuple(columns))

    def where(self: Q, **filters: Any) -> Q:
        """Add filters, combined with AND. See :mod:`pystorm.filters`.

        Raises:
            UnknownNameError: a column does not exist (similar names are suggested).
            InvalidFilterError: a value has the wrong type, or does not exist
                in the dimension (similar values are suggested).
        """
        added = []
        for name, value in filters.items():
            column = self._view.column(name)
            condition = as_filter(value)
            self._check(column, condition)
            if self._state.running is not None:
                check_filter(name, condition, self._state.running, RUN_COLUMNS)
            added.append((name, condition))
        return self._copy(filters=self._state.filters + tuple(added))

    def limit(self: Q, rows: Optional[int]) -> Q:
        """Return at most ``rows`` rows (per database) — ``None`` removes the limit."""
        if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int) or rows < 0):
            raise InvalidQueryError("limit must be a whole number >= 0, not {!r}".format(rows))
        if rows is not None and self._state.running is not None:
            raise InvalidQueryError("state() returns every change; limit does not apply to it")
        return self._copy(limit=rows)

    def sum(self: Q, values: Names, by: Optional[Names] = None) -> Q:
        """Sum numeric ``values`` per rep and per ``by`` column, in the database."""
        return self._aggregated("sum", names_of(values), names_of(by))

    def min(self: Q, values: Names, by: Optional[Names] = None) -> Q:
        """Smallest of ``values`` per rep and per ``by`` column, in the database."""
        return self._aggregated("min", names_of(values), names_of(by))

    def max(self: Q, values: Names, by: Optional[Names] = None) -> Q:
        """Largest of ``values`` per rep and per ``by`` column, in the database."""
        return self._aggregated("max", names_of(values), names_of(by))

    def count(self: Q, by: Optional[Names] = None) -> Q:
        """Number of rows per rep and per ``by`` column, in a column called ``count``."""
        return self._aggregated("count", (), names_of(by))

    def state(self: Q, values: Names, by: Optional[Names] = None, time: str = "SimTime") -> Q:
        """Running totals of change columns: the state they add up to over time.

        For each rep and ``by`` group, returns one row per ``time`` value at
        which something changed, with the total of ``values`` up to and
        including that time. ``DeltaNumber`` becomes ``Number``,
        ``InFlightDelta`` becomes ``InFlight``, other names get
        ``Cumulative`` in front.

        Filters on ``Scenario``, ``Rep`` and the ``by`` columns are allowed;
        a filter on ``time`` picks a window, with each total starting from
        its state at the window start. Any other filter is refused, because
        dropping changes from the middle of a total makes it wrong. See
        :mod:`pystorm.running`.

        Raises:
            InvalidQueryError: a filter, value or limit that cannot work with
                running totals.
        """
        names, groups = names_of(values), names_of(by)
        if time in groups:
            raise InvalidQueryError("{} is the time column of state(); leave it out of by".format(time))
        checked = self._aggregated("sum", names, groups + (time,))
        if self._view.column(time).type not in NUMERIC_TYPES:
            raise InvalidQueryError("state() needs a numeric time column, but {} is text".format(time))
        if self._state.limit is not None:
            raise InvalidQueryError("state() returns every change; remove the limit first")
        clash = [state_name(v) for v in names if state_name(v) in self._view.names]
        if clash:
            raise InvalidQueryError(
                "state of {} would be called {}, which is already a column".format(
                    names[[state_name(v) for v in names].index(clash[0])], clash[0])
            )
        running = Running(names, tuple(dict.fromkeys(groups)), time)
        for name, condition in self._state.filters:
            check_filter(name, condition, running, RUN_COLUMNS)
        return checked._copy(aggregate=None, running=running)

    def _aggregated(self: Q, func: str, values: Tuple[str, ...], by: Tuple[str, ...]) -> Q:
        view = self._view
        if not view.is_fact:
            raise InvalidQueryError(
                "{} is a {} table; only fact tables (with Scenario and Rep) can be "
                "aggregated".format(view.table, view.kind.value)
            )
        if func != "count" and not values:
            raise InvalidQueryError("{}() needs at least one value column".format(func))
        for name in values + by:
            view.column(name)
        if func == "sum":
            for name in values:
                if view.column(name).type not in NUMERIC_TYPES:
                    raise InvalidQueryError("cannot sum text column {!r}".format(name))
        overlap = [n for n in values if n in by or n in RUN_COLUMNS]
        if overlap:
            raise InvalidQueryError("{} cannot be both a value and a group".format(overlap[0]))
        keys = tuple(dict.fromkeys(RUN_COLUMNS + by))
        return self._copy(aggregate=Aggregate(func, values, keys), running=None)

    def _check(self, column: ResultColumn, condition: Filter) -> None:
        is_like = condition.op in ("like", "not like")
        if is_like and column.type is not ColumnType.TEXT:
            raise InvalidFilterError(
                column.name, condition.values[0], "like only works on text columns, but {} is {}".format(
                    column.name, column.type.value)
            )
        for value in condition.values:
            if value is None:
                if condition.op in ("=", "!="):
                    continue
                raise InvalidFilterError(column.name, value, "None only works with equal / not equal")
            if column.type in NUMERIC_TYPES and (isinstance(value, str) or not is_number(value)):
                raise InvalidFilterError(
                    column.name, value, "{!r} is not a number, but {} is numeric".format(value, column.name)
                )
            if column.type is ColumnType.TEXT and not isinstance(value, str):
                raise InvalidFilterError(
                    column.name, value, "{!r} is not text, but {} is a text column".format(value, column.name)
                )
        if column.type is ColumnType.TEXT and column.from_dimension and condition.op in ("=", "!=", "in", "not in"):
            known = self._known_values(column)
            for value in condition.values:
                if value is not None and value not in known:
                    raise InvalidFilterError(
                        column.name, value,
                        "{!r} does not exist in {}.{}".format(value, column.table, column.column),
                        close_matches(value, known),
                    )
        if condition.op == "like" and column.from_dimension:
            # Dimension tables are small, so a pattern that matches nothing
            # (usually a typo) can be caught before the query runs.
            pattern = condition.values[0]
            if not any(like_matches(pattern, value) for value in self._known_values(column)):
                raise InvalidFilterError(
                    column.name, pattern,
                    "{!r} matches no value in {}.{}".format(pattern, column.table, column.column),
                )


def statement_for(view: View, dialect_db: "Database", state: QueryState) -> Statement:
    """Render ``state`` against one database's view."""
    select = state.output_columns(view) if state.aggregate is None else []
    return render(view, dialect_db.backend.dialect, select, state.filters, state.aggregate, state.limit)


class Query(BaseQuery):
    """A query on one table of one database. Create it with :meth:`Database.query`."""

    def __init__(self, db: "Database", view: View, state: Optional[QueryState] = None) -> None:
        super().__init__(view, state)
        self._db = db

    def _with_state(self, state: QueryState) -> "Query":
        return Query(self._db, self._view, state)

    def _known_values(self, column: ResultColumn) -> FrozenSet[str]:
        return self._db._distinct(column.table, column.column)

    def _database_names(self) -> List[str]:
        return [self._db.name]

    @property
    def statement(self) -> Statement:
        """The SQL with placeholders, and its parameters.

        Raises:
            InvalidQueryError: for :meth:`state`, which runs one or two
                queries; use :meth:`to_sql` to see them.
        """
        if self._state.running is not None:
            raise InvalidQueryError("state() can run two queries; see to_sql() for both")
        return statement_for(self._view, self._db, self._state)

    def to_sql(self) -> str:
        """The SQL with values written in, to read or paste into a SQL client.

        pystorm itself always sends values separately (as bound parameters).
        :meth:`state` queries show each query under a ``--`` comment.
        """
        placeholder = self._db.backend.dialect.placeholder
        parts = []
        for label, state in self._plain_states():
            sql = inline(statement_for(self._view, self._db, state), placeholder)
            parts.append("-- {}\n{}".format(label, sql) if label else sql)
        return "\n\n".join(parts)

    def _fetch_state(self, state: QueryState) -> pd.DataFrame:
        statement = statement_for(self._view, self._db, state)
        frame = self._db.backend.fetch(statement.sql, statement.params)
        frame.insert(0, DATABASE_COLUMN, self._db.name)
        return frame

    def __repr__(self) -> str:
        return "<Query on {}.{}>\n{}".format(self._db.name, self._view.table, self.to_sql())


__all__ = ["BaseQuery", "COUNT_COLUMN", "DATABASE_COLUMN", "Query", "QueryState", "RUN_COLUMNS", "names_of"]
