"""The :class:`Database` handle and :func:`connect`."""

from __future__ import annotations

from types import TracebackType
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Type

import pandas as pd

from pystorm.backends.base import Backend
from pystorm.backends.mariadb import MariaDBBackend
from pystorm.connection import ConnectionSpec
from pystorm.errors import GroupingMissingError, InvalidQueryError
from pystorm.info import DatabaseInfo, collect_info
from pystorm.groupings import build_grouped_view, grouping_tables
from pystorm.query import DATABASE_COLUMN, RUN_COLUMNS, Names, Query, names_of
from pystorm.schema import FK_SUFFIX, PKEY, SOURCE_TABLE, Schema, TableKind
from pystorm.views import View

SOURCE_KEY = SOURCE_TABLE + FK_SUFFIX
DESCRIBE_COLUMNS = ["Column", "ColumnType", "SourceTable", "SourceColumn"]


class Database:
    """One simulation output database.

    Create it with :func:`connect`, or wrap any :class:`~pystorm.backends.Backend`
    directly, e.g. ``Database(SQLiteBackend("copy.sqlite"))``.

    Use it as a context manager, or call :meth:`close`, to release the
    connection.
    """

    def __init__(self, backend: Backend) -> None:
        self.backend = backend
        self._schema: Optional[Schema] = None
        self._views: Dict[Tuple[str, Tuple[str, ...]], View] = {}
        self._distinct_values: Dict[Tuple[str, str], FrozenSet[str]] = {}

    @property
    def name(self) -> str:
        """The database name."""
        return self.backend.database

    @property
    def schema(self) -> Schema:
        """The database's tables, read once from the server and then cached."""
        if self._schema is None:
            self._schema = Schema.from_columns(self.backend.columns())
        return self._schema

    def refresh_schema(self) -> Schema:
        """Forget the cached schema (and dimension values) and read it again."""
        self._schema = None
        self._views.clear()
        self._distinct_values.clear()
        return self.schema

    # -- browsing -----------------------------------------------------------

    def tables(self, kind: Optional[TableKind] = None) -> List[str]:
        """Table names, sorted; pass e.g. ``TableKind.FACT`` for one kind only."""
        return [t.name for t in self.schema.tables(kind)]

    def describe(self, table: str, groupings: Optional[Names] = None) -> pd.DataFrame:
        """The columns :meth:`table` returns, with their type and origin.

        Columns: ``Column``, ``ColumnType``, ``SourceTable``, ``SourceColumn``.
        Pass ``groupings`` to see the grouping columns they add.
        """
        view = self._view(table, names_of(groupings))
        return pd.DataFrame(
            [(c.name, c.type.value, c.table, c.column) for c in view.columns],
            columns=DESCRIBE_COLUMNS,
        )

    # -- builder queries ----------------------------------------------------

    def query(self, table: str, groupings: Optional[Names] = None) -> Query:
        """Start a :class:`~pystorm.query.Query` on ``table``.

        Args:
            table: Table name.
            groupings: Dimensions whose groupings (``<Dim>UserDefined``
                columns) to join in, e.g. ``"Aircraft"`` or
                ``["KillerAircraft", "Mission"]``. They can then be selected,
                filtered and aggregated by, all in the database. See
                :mod:`pystorm.groupings`.

        Raises:
            UnknownTableError: if there is no such table (similar names are suggested).
            GroupingMissingError: a grouping table is missing or empty (a
                sim rerun empties them).
        """
        view = self._view(table, names_of(groupings))
        self._check_groupings(view)
        return Query(self, view)

    def table(
        self,
        table: str,
        columns: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
        groupings: Optional[Names] = None,
        **filters: Any
    ) -> pd.DataFrame:
        """Rows of ``table`` with every dimension joined in.

        For a fact table each ``<X>_PKEY`` column is replaced by the columns
        of dimension ``X``, and ``Scenario`` and ``Rep`` come first. Other
        tables are returned as stored. A ``Database`` column is always added.

        Args:
            table: Table name.
            columns: Return only these columns (see :meth:`describe`).
            limit: Return at most this many rows.
            groupings: Dimensions whose groupings to join in (see :meth:`query`).
            **filters: Column filters, e.g. ``SideName="Blue"`` or
                ``Rep=ps.le(10)``; see :mod:`pystorm.filters`.
        """
        query = self.query(table, groupings).where(**filters).limit(limit)
        if columns is not None:
            query = query.select(*columns)
        return query.fetch()

    def sum(
        self, table: str, values: Names, by: Optional[Names] = None, groupings: Optional[Names] = None, **filters: Any
    ) -> pd.DataFrame:
        """Sum ``values`` per rep (and per ``by`` column) in the database.

        The result has ``Database``, ``Scenario``, ``Rep``, the ``by``
        columns, then the sums. ``by`` and the filters may use grouping
        columns when ``groupings`` names their dimensions (see :meth:`query`).
        """
        return self.query(table, groupings).where(**filters).sum(values, by).fetch()

    def count(
        self, table: str, by: Optional[Names] = None, groupings: Optional[Names] = None, **filters: Any
    ) -> pd.DataFrame:
        """Count rows per rep (and per ``by`` column), in a ``count`` column."""
        return self.query(table, groupings).where(**filters).count(by).fetch()

    def min(
        self, table: str, values: Names, by: Optional[Names] = None, groupings: Optional[Names] = None, **filters: Any
    ) -> pd.DataFrame:
        """Smallest ``values`` per rep (and per ``by`` column)."""
        return self.query(table, groupings).where(**filters).min(values, by).fetch()

    def max(
        self, table: str, values: Names, by: Optional[Names] = None, groupings: Optional[Names] = None, **filters: Any
    ) -> pd.DataFrame:
        """Largest ``values`` per rep (and per ``by`` column)."""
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
        """Running totals of change columns such as ``DeltaNumber``, per rep
        and per ``by`` group, at every time something changed.

        A filter on ``time`` picks a window (each total starts from its state
        at the window start); filters on other columns must be on ``Scenario``,
        ``Rep`` or a ``by`` column. See :meth:`pystorm.query.BaseQuery.state`.

        Example:
            >>> db.state("AirDefenseElementStatus", "DeltaNumber", by="AirDefenseElementName",
            ...          SimTime=ps.ge(3))  # doctest: +SKIP
        """
        return self.query(table, groupings).where(**filters).state(values, by, time).fetch()

    # -- custom SQL -----------------------------------------------------------

    @property
    def placeholder(self) -> str:
        """Parameter marker for :meth:`sql`: ``%s`` for MariaDB, ``?`` for SQLite."""
        return self.backend.dialect.placeholder

    def sql(self, text: str, params: Sequence[Any] = (), add_run_info: bool = False) -> pd.DataFrame:
        """Run your own SQL. The result gets a ``Database`` column first.

        Args:
            text: The query. Write values as placeholders (see
                :attr:`placeholder`) and pass them in ``params``.
            params: Values for the placeholders.
            add_run_info: Replace a ``Source_PKEY`` result column by
                ``Scenario`` and ``Rep``.
        """
        frame = self.backend.fetch(text, params)
        taken = [c for c in (DATABASE_COLUMN,) + (RUN_COLUMNS if add_run_info else ()) if c in frame]
        if taken:
            raise InvalidQueryError(
                "the result already has a {!r} column; rename it with AS".format(taken[0])
            )
        if add_run_info:
            if SOURCE_KEY not in frame:
                raise InvalidQueryError("add_run_info needs a {} column in the result".format(SOURCE_KEY))
            q = self.backend.dialect.quote
            source = self.backend.fetch("SELECT {}, {}, {} FROM {}".format(
                q(PKEY), q("Scenario"), q("Rep"), q(SOURCE_TABLE)))
            source = source.rename(columns={PKEY: SOURCE_KEY})
            rest = [c for c in frame.columns if c != SOURCE_KEY]
            frame = frame.merge(source, on=SOURCE_KEY, how="left")[list(RUN_COLUMNS) + rest]
        frame.insert(0, DATABASE_COLUMN, self.name)
        return frame

    # -- internals ------------------------------------------------------------

    def _view(self, table: str, groupings: Tuple[str, ...] = ()) -> View:
        key = (table, groupings)
        view = self._views.get(key)
        if view is None:
            view = self._views[key] = build_grouped_view(self.schema, table, groupings)
        return view

    def _check_groupings(self, view: View) -> None:
        """Raise if a grouping table the view reads is empty (read fresh each time)."""
        q = self.backend.dialect.quote
        for table in grouping_tables(view):
            _, rows = self.backend.execute("SELECT 1 FROM {} LIMIT 1".format(q(table)))
            if not rows:
                raise GroupingMissingError(
                    "{} is empty in {}: a sim rerun empties the grouping tables. Set the "
                    "groupings up again in the sim GUI".format(table, self.name)
                )

    def _distinct(self, table: str, column: str) -> FrozenSet[str]:
        """Distinct non-missing values of a (small) dimension column, cached."""
        key = (table, column)
        if key not in self._distinct_values:
            q = self.backend.dialect.quote
            frame = self.backend.fetch("SELECT DISTINCT {} FROM {}".format(q(column), q(table)))
            self._distinct_values[key] = frozenset(str(v) for v in frame[column].dropna())
        return self._distinct_values[key]

    def info(self) -> DatabaseInfo:
        """Reps and their state, simulated length and processing steps.

        This is read fresh on every call; ``print(db.info())`` shows the
        same summary :func:`connect` prints.
        """
        return collect_info(self.backend, self.schema)

    def close(self) -> None:
        """Close the connection. Safe to call more than once."""
        self.backend.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return "<Database {!r} at {}>".format(self.name, self.backend.location)


def connect(
    database: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    *,
    show_info: bool = True,
) -> Database:
    """Connect to a simulation output database on a MariaDB server.

    Unset arguments come from the ``PYSTORM_HOST``, ``PYSTORM_PORT``,
    ``PYSTORM_USER`` and ``PYSTORM_PASSWORD`` environment variables, then
    from the defaults (``localhost:3306``, no login).

    Args:
        database: Database (schema) name.
        host: Server name or address.
        port: Server port.
        user: Login name, if the server needs one.
        password: Password, if the server needs one.
        show_info: Print a summary of the database (reps and their state,
            simulated days, processing time, table counts) after connecting.

    Example:
        >>> db = pystorm.connect("exp1_dp07", host="simdb01")  # doctest: +SKIP
        Connected to exp1_dp07 (simdb01:3306)
          Runs           : 2 scenarios, 60 reps
          ...
    """
    spec = ConnectionSpec.resolve(database, host, port, user, password)
    db = Database(MariaDBBackend(spec))
    if show_info:
        print(db.info())
    return db
