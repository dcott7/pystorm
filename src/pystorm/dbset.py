"""Several databases queried as one: :class:`DatabaseSet` and :func:`connect_many`.

Typical use is a DOE, where each design point writes its own database::

    doe = ps.connect_many(["exp1_dp{:02d}".format(i) for i in range(1, 41)], host="simdb01")
    doe.sum("FlightStatus", "Destroyed", by="SideName")

Every query runs on each database in turn; the results are stacked into one
DataFrame whose first column, ``Database``, says where each row came from.

Schema differences
------------------
Before a query runs, pystorm compares the columns it uses across the
databases. If a table or column is missing, or has a different type,
somewhere, the set's ``on_mismatch`` setting decides what happens:

* ``"raise"`` (default) — raise :class:`~pystorm.errors.SchemaMismatchError`
  listing the differences;
* ``"warn"`` — issue a :class:`~pystorm.errors.SchemaMismatchWarning` and
  carry on;
* ``"ignore"`` — carry on silently.

When carrying on, a database that lacks the table, or lacks a column used in
a filter, contributes no rows; a database that lacks a returned column gets
missing values (NaN/None) in it.
"""

from __future__ import annotations

import warnings
from collections import Counter, OrderedDict
from types import TracebackType
from typing import (
    Any, Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Tuple, Type, Union,
)

import pandas as pd

from pystorm.database import DESCRIBE_COLUMNS, Database
from pystorm.backends.mariadb import MariaDBBackend
from pystorm.connection import ConnectionSpec
from pystorm.errors import (
    GroupingMissingError, PystormError, SchemaMismatchError, SchemaMismatchWarning, UnknownNameError, UnknownTableError,
    close_matches,
)
from pystorm.info import DatabaseInfo, rep_ranges
from pystorm.query import (
    DATABASE_COLUMN, BaseQuery, Names, QueryState, names_of, statement_for,
)
from pystorm.sqlgen import Aggregate, inline
from pystorm.schema import TableKind
from pystorm.views import ResultColumn, View

MISMATCH_POLICIES = ("raise", "warn", "ignore")

Databases = Union[Sequence[str], Mapping[str, str]]
"""Database names on one server, or ``{name: "host"}`` / ``{name: "host:port"}``."""


class DatabaseSet:
    """Several databases that are queried together.

    Create it with :func:`connect_many`, or from open
    :class:`~pystorm.database.Database` objects:
    ``DatabaseSet([db1, db2])``. Database names must be unique.

    Index it by name (``dbs["exp1_dp07"]``) or iterate over it to reach the
    individual databases.
    """

    def __init__(self, databases: Sequence[Database], on_mismatch: str = "raise") -> None:
        names = [db.name for db in databases]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise PystormError("database names must be unique; repeated: {}".format(", ".join(duplicates)))
        if not databases:
            raise PystormError("a DatabaseSet needs at least one database")
        self._dbs: "OrderedDict[str, Database]" = OrderedDict((db.name, db) for db in databases)
        self.on_mismatch = on_mismatch

    @property
    def on_mismatch(self) -> str:
        """What to do when databases differ: ``"raise"``, ``"warn"`` or ``"ignore"``."""
        return self._on_mismatch

    @on_mismatch.setter
    def on_mismatch(self, value: str) -> None:
        if value not in MISMATCH_POLICIES:
            raise ValueError("on_mismatch must be one of {}, not {!r}".format(MISMATCH_POLICIES, value))
        self._on_mismatch = value

    # -- container -----------------------------------------------------------

    @property
    def names(self) -> List[str]:
        """Database names, in the order given."""
        return list(self._dbs)

    def __getitem__(self, name: str) -> Database:
        try:
            return self._dbs[name]
        except KeyError:
            raise UnknownNameError(name, "database", close_matches(name, self._dbs)) from None

    def __iter__(self) -> Iterator[Database]:
        return iter(self._dbs.values())

    def __len__(self) -> int:
        return len(self._dbs)

    def close(self) -> None:
        """Close every connection."""
        for db in self._dbs.values():
            db.close()

    def __enter__(self) -> "DatabaseSet":
        return self

    def __exit__(
        self, exc_type: Optional[Type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return "<DatabaseSet of {} databases: {}>".format(len(self), ", ".join(self.names))

    # -- browsing ------------------------------------------------------------

    def tables(self, kind: Optional[TableKind] = None) -> List[str]:
        """Table names found in any of the databases, sorted."""
        return sorted({name for db in self for name in db.tables(kind)})

    def describe(self, table: str, groupings: Optional[Names] = None) -> pd.DataFrame:
        """Like :meth:`Database.describe`, plus a ``MissingIn`` column listing
        the databases that lack each column."""
        grouped = names_of(groupings)
        view = self._merged_view(table, grouped)
        rows = []
        for column in view.columns:
            missing = [db.name for db in self if column.name not in self._view_names(db, table, grouped)]
            rows.append((column.name, column.type.value, column.table, column.column, ", ".join(missing)))
        return pd.DataFrame(rows, columns=DESCRIBE_COLUMNS + ["MissingIn"])

    def schema_differences(self) -> pd.DataFrame:
        """Every table or column that is not identical in all databases.

        Columns: ``table``, ``column`` (empty when the whole table differs),
        ``missing_in`` and ``types`` (``database: type`` for each database
        that has it).
        """
        rows = []
        for table in self.tables():
            have = [db for db in self if table in db.schema]
            missing = [db.name for db in self if table not in db.schema]
            if missing:
                rows.append((table, "", ", ".join(missing), ""))
            columns = list(OrderedDict.fromkeys(c for db in have for c in db.schema.table(table).column_names))
            for column in columns:
                types = OrderedDict(
                    (db.name, db.schema.table(table).column(column).raw_type)
                    for db in have if column in db.schema.table(table)
                )
                lacking = [db.name for db in have if db.name not in types]
                if lacking or len(set(types.values())) > 1:
                    rows.append((
                        table, column, ", ".join(lacking),
                        ", ".join("{}: {}".format(k, v) for k, v in types.items()),
                    ))
        return pd.DataFrame(rows, columns=["table", "column", "missing_in", "types"])

    def info(self) -> pd.DataFrame:
        """One row per database: scenarios, rep count, rep states, reps
        without output, simulated days, average sim CPU seconds per rep, total
        data-warehouse loading seconds and number of failed loads."""
        return pd.DataFrame(
            [_info_row(db.info()) for db in self],
            columns=["Database", "Location", "Scenarios", "Reps", "States", "NoOutput", "SimDays",
                     "AvgCPUSeconds", "LoadSeconds", "FailedLoads"],
        )

    # -- queries -------------------------------------------------------------

    def query(self, table: str, groupings: Optional[Names] = None) -> "MultiQuery":
        """Start a query that runs on every database. Same arguments as
        :meth:`Database.query`, and same methods as :class:`~pystorm.query.Query`.

        Raises:
            GroupingMissingError: a grouping table is missing or empty in any
                database (the message lists them all).
        """
        grouped = names_of(groupings)
        return MultiQuery(self, self._merged_view(table, grouped, check=True), groupings=grouped)

    def table(
        self,
        table: str,
        columns: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        groupings: Optional[Names] = None,
        **filters: Any
    ) -> pd.DataFrame:
        """:meth:`Database.table` on every database, stacked. ``limit`` is per database."""
        query = self.query(table, groupings).where(**filters).limit(limit)
        if columns is not None:
            query = query.select(*columns)
        return query.fetch()

    def sum(
        self, table: str, values: Names, by: Optional[Names] = None, groupings: Optional[Names] = None, **filters: Any
    ) -> pd.DataFrame:
        """:meth:`Database.sum` on every database, stacked."""
        return self.query(table, groupings).where(**filters).sum(values, by).fetch()

    def count(
        self, table: str, by: Optional[Names] = None, groupings: Optional[Names] = None, **filters: Any
    ) -> pd.DataFrame:
        """:meth:`Database.count` on every database, stacked."""
        return self.query(table, groupings).where(**filters).count(by).fetch()

    def min(
        self, table: str, values: Names, by: Optional[Names] = None, groupings: Optional[Names] = None, **filters: Any
    ) -> pd.DataFrame:
        """:meth:`Database.min` on every database, stacked."""
        return self.query(table, groupings).where(**filters).min(values, by).fetch()

    def max(
        self, table: str, values: Names, by: Optional[Names] = None, groupings: Optional[Names] = None, **filters: Any
    ) -> pd.DataFrame:
        """:meth:`Database.max` on every database, stacked."""
        return self.query(table, groupings).where(**filters).max(values, by).fetch()

    def state(
        self,
        table: str,
        values: Names,
        by: Optional[Names] = None,
        time: str = "SimTime",
        groupings: Optional[Names] = None,
        **filters: Any
    ) -> pd.DataFrame:
        """:meth:`Database.state` on every database, stacked."""
        return self.query(table, groupings).where(**filters).state(values, by, time).fetch()

    def sql(self, text: str, params: Sequence[Any] = (), add_run_info: bool = False) -> pd.DataFrame:
        """:meth:`Database.sql` on every database, stacked.

        The databases must all use the same SQL dialect for the text to work.
        """
        frames = [db.sql(text, params, add_run_info) for db in self]
        return _concat(frames, list(frames[0].columns))

    # -- internals -------------------------------------------------------------

    def _view_names(self, db: Database, table: str, groupings: Tuple[str, ...] = ()) -> FrozenSet[str]:
        return frozenset(db._view(table, groupings).names) if table in db.schema else frozenset()

    def _merged_view(self, table: str, groupings: Tuple[str, ...] = (), check: bool = False) -> View:
        """Every result column of ``table`` found in any database, in first-seen order.

        With ``check``, also make sure every grouping table has rows.
        """
        if not any(table in db.schema for db in self):
            raise UnknownTableError(table, close_matches(table, self.tables()))
        views = []
        problems = []
        for db in self:
            if table not in db.schema:
                continue
            try:
                view = db._view(table, groupings)
                if check:
                    db._check_groupings(view)
            except GroupingMissingError as error:
                problems.append("{}: {}".format(db.name, error))
                continue
            views.append(view)
        if problems:
            raise GroupingMissingError("\n".join(problems))
        columns: "OrderedDict[str, ResultColumn]" = OrderedDict()
        for view in views:
            for column in view.columns:
                columns.setdefault(column.name, column)
        return View(table, views[0].kind, list(columns.values()))

    def _differences(self, table: str, used: Sequence[str], groupings: Tuple[str, ...] = ()) -> List[str]:
        """Human-readable differences in ``table`` affecting the ``used`` columns."""
        lines = []
        missing_table = [db.name for db in self if table not in db.schema]
        if missing_table:
            lines.append("table {} is missing in {}".format(table, ", ".join(missing_table)))
        have = [db for db in self if table in db.schema]
        for name in used:
            views = {db.name: db._view(table, groupings) for db in have}
            columns = {db: view.column(name) for db, view in views.items() if name in view.names}
            lacking = [db.name for db in have if db.name not in columns]
            if lacking:
                lines.append("column {} is missing in {}".format(name, ", ".join(lacking)))
            types = {c.type for c in columns.values()}
            if len(types) > 1:
                lines.append("column {} has different types: {}".format(
                    name, ", ".join("{} {}".format(db, c.type.value) for db, c in columns.items())))
        return lines

    def _handle_mismatch(self, table: str, differences: List[str]) -> None:
        if not differences or self.on_mismatch == "ignore":
            return
        message = "{} differs between databases:\n  - {}".format(table, "\n  - ".join(differences))
        if self.on_mismatch == "raise":
            raise SchemaMismatchError(
                message + "\nTo continue anyway, set on_mismatch='warn' (connect_many(..., "
                "on_mismatch='warn') or dbs.on_mismatch = 'warn'); missing columns come back empty.",
                differences,
            )
        warnings.warn(SchemaMismatchWarning(message), stacklevel=4)


class MultiQuery(BaseQuery):
    """A query that runs on every database of a :class:`DatabaseSet`.

    Create it with :meth:`DatabaseSet.query`.
    """

    def __init__(
        self,
        dbs: DatabaseSet,
        view: View,
        state: Optional[QueryState] = None,
        groupings: Tuple[str, ...] = (),
    ) -> None:
        super().__init__(view, state)
        self._dbs = dbs
        self._groupings = groupings

    def _with_state(self, state: QueryState) -> "MultiQuery":
        return MultiQuery(self._dbs, self._view, state, self._groupings)

    def _db_view(self, db: Database) -> View:
        return db._view(self._view.table, self._groupings)

    def _known_values(self, column: ResultColumn) -> FrozenSet[str]:
        """Values found in that dimension column in *any* database."""
        known: FrozenSet[str] = frozenset()
        for db in self._dbs:
            if column.table in db.schema and column.column in db.schema.table(column.table):
                known |= db._distinct(column.table, column.column)
        return known

    def _database_names(self) -> List[str]:
        return self._dbs.names

    def _plans(self, state: QueryState) -> List[Tuple[Database, Optional[QueryState]]]:
        """For each database, ``state`` adapted to its columns (``None`` = skip it)."""
        table = self._view.table
        used = self._state.used_columns(self._view)
        self._dbs._handle_mismatch(table, self._dbs._differences(table, used, self._groupings))
        plans: List[Tuple[Database, Optional[QueryState]]] = []
        for db in self._dbs:
            plans.append((db, _adapt(state, self._db_view(db)) if table in db.schema else None))
        return plans

    def statements(self) -> Dict[str, str]:
        """The SQL each database will run (values written in), by database name.

        Databases that will be skipped are left out. :meth:`state` queries
        show each query under a ``--`` comment.
        """
        result: Dict[str, List[str]] = {}
        for label, plain in self._plain_states():
            for db, state in self._plans(plain):
                if state is not None:
                    statement = statement_for(self._db_view(db), db, state)
                    sql = inline(statement, db.backend.dialect.placeholder)
                    result.setdefault(db.name, []).append("-- {}\n{}".format(label, sql) if label else sql)
        return {name: "\n\n".join(parts) for name, parts in result.items()}

    def to_sql(self) -> str:
        """The SQL for every database, each headed by a ``-- database`` comment."""
        return "\n\n".join("-- {}\n{}".format(name, sql) for name, sql in self.statements().items())

    def _fetch_state(self, plain: QueryState) -> pd.DataFrame:
        frames = []
        for db, state in self._plans(plain):
            if state is None:
                continue
            statement = statement_for(self._db_view(db), db, state)
            frame = db.backend.fetch(statement.sql, statement.params)
            frame.insert(0, DATABASE_COLUMN, db.name)
            frames.append(frame)
        return _concat(frames, [DATABASE_COLUMN] + plain.output_columns(self._view))

    def __repr__(self) -> str:
        return "<MultiQuery on {} databases, table {}>\n{}".format(len(self._dbs), self._view.table, self.to_sql())


def _adapt(state: QueryState, view: View) -> Optional[QueryState]:
    """Drop the columns ``view`` lacks; ``None`` if the database cannot answer."""
    names = set(view.names)
    if any(name not in names for name, _ in state.filters):
        return None
    if state.aggregate is not None:
        agg = state.aggregate
        values = tuple(v for v in agg.values if v in names)
        if agg.values and not values:
            return None
        aggregate: Optional[Aggregate] = Aggregate(agg.func, values, tuple(b for b in agg.by if b in names))
        return state._replace(aggregate=aggregate)
    select = tuple(c for c in state.output_columns(view) if c in names)
    return state._replace(select=select)


def _concat(frames: List[pd.DataFrame], columns: List[str]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=columns)
    combined = pd.concat(frames, ignore_index=True, sort=False)
    return combined.reindex(columns=columns)


def _info_row(info: DatabaseInfo) -> Tuple[Any, ...]:
    runs = info.runs
    states = Counter("unknown" if s is None else str(s) for s in runs["State"])
    no_output = runs[~runs["HasOutput"].astype(bool)]
    times = [step.total_time for step in info.processing if step.total_time is not None]
    return (
        info.database,
        info.location,
        ", ".join(str(s) for s in dict.fromkeys(runs["Scenario"])),
        len(runs),
        ", ".join("{} {}".format(label, n) for label, n in states.most_common()),
        ", ".join(
            "{} {}".format(scenario, rep_ranges(group["Rep"]))
            for scenario, group in no_output.groupby("Scenario", sort=False)
        ),
        info.sim_days,
        _mean(runs["CPUSeconds"]),
        sum(times) if times else None,
        sum(1 for step in info.processing if step.action and "fail" in step.action.lower()),
    )


def _mean(values: pd.Series) -> Optional[float]:
    known = values.dropna()
    return float(known.astype(float).mean()) if len(known) else None


def format_info(frame: pd.DataFrame, differences: pd.DataFrame) -> str:
    """The summary :func:`connect_many` prints."""
    lines = ["Connected to {} databases".format(len(frame))]
    shown = frame.fillna("").astype(str)
    lines += ["  " + line for line in shown.to_string(index=False).splitlines()]
    tables = differences["table"].nunique() if len(differences) else 0
    if tables:
        lines.append("  Schemas differ in {} table{} — see dbs.schema_differences()".format(
            tables, "" if tables == 1 else "s"))
    else:
        lines.append("  Schemas are identical")
    return "\n".join(lines)


def connect_many(
    databases: Databases,
    host: Optional[str] = None,
    port: Optional[int] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    *,
    on_mismatch: str = "raise",
    show_info: bool = True,
) -> DatabaseSet:
    """Connect to several MariaDB databases at once.

    Args:
        databases: Database names on one server (``host``/``port``), or a
            mapping ``{name: "host"}`` or ``{name: "host:port"}`` when they
            live on different servers.
        host, port, user, password: As for :func:`~pystorm.connect`;
            used for every database unless the mapping overrides host/port.
        on_mismatch: ``"raise"``, ``"warn"`` or ``"ignore"``; see
            :mod:`pystorm.dbset`.
        show_info: Print one summary line per database, and whether the
            schemas differ.

    If any connection fails, the ones already opened are closed and the
    error says which database failed.
    """
    if on_mismatch not in MISMATCH_POLICIES:
        raise ValueError("on_mismatch must be one of {}, not {!r}".format(MISMATCH_POLICIES, on_mismatch))
    targets: List[Tuple[str, Optional[str], Optional[int]]] = []
    if isinstance(databases, Mapping):
        for name, where in databases.items():
            where_host, _, where_port = where.partition(":")
            targets.append((name, where_host or host, int(where_port) if where_port else port))
    else:
        targets = [(name, host, port) for name in databases]

    opened: List[Database] = []
    try:
        for name, db_host, db_port in targets:
            spec = ConnectionSpec.resolve(name, db_host, db_port, user, password)
            try:
                opened.append(Database(MariaDBBackend(spec)))
            except Exception as error:
                raise PystormError("could not connect to {} at {}: {}".format(name, spec.location, error)) from error
        dbs = DatabaseSet(opened, on_mismatch)
    except Exception:
        for db in opened:
            db.close()
        raise
    if show_info:
        print(format_info(dbs.info(), dbs.schema_differences()))
    return dbs
