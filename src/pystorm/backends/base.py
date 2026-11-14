"""The backend interface every database engine implements.

Everything that differs between engines (how identifiers are quoted, how
query parameters are written, how the schema is listed, how to connect)
lives behind this interface. The rest of pystorm never talks to a database
driver directly, so adding DuckDB later means adding one backend module.
"""

from __future__ import annotations

import abc
import decimal
import re
from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

import pandas as pd

from pystorm.backends.keywords import RESERVED


class Dialect(NamedTuple):
    """How one SQL engine spells identifiers and parameters."""

    name: str
    quote_char: str
    """Character that wraps identifiers: a backtick for MariaDB, ``"`` otherwise."""
    placeholder: str
    """Bound-parameter marker: ``%s`` (PyMySQL) or ``?`` (SQLite, DuckDB)."""
    like: str = "LIKE"
    """Case-insensitive pattern match. MariaDB's and SQLite's ``LIKE`` already
    ignore case; DuckDB will need ``ILIKE``."""

    def quote(self, identifier: str) -> str:
        """Write a table or column name so the engine reads it as a name.

        Plain names (letters, digits and ``_``, not a SQL keyword) are left
        bare so generated SQL stays readable; anything else is wrapped in
        :attr:`quote_char`, escaping that character.
        """
        if _BARE_NAME.match(identifier) and identifier.upper() not in RESERVED:
            return identifier
        q = self.quote_char
        return q + identifier.replace(q, q + q) + q


_BARE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


ColumnRow = Tuple[str, str, str]
"""``(table, column, raw_type)``, as returned by :meth:`Backend.columns`."""


class Backend(abc.ABC):
    """An open connection to one database.

    Subclasses open a DB-API 2 connection and store it in ``self._conn``,
    and implement :meth:`columns`. Running queries is shared.
    """

    dialect: Dialect
    """SQL dialect of this engine."""

    def __init__(self, database: str, location: str, conn: Any) -> None:
        self.database = database
        """Database name (MariaDB schema name or file name)."""
        self.location = location
        """Where the database lives, for display: ``host:port`` or a file path."""
        self._conn: Optional[Any] = conn

    @abc.abstractmethod
    def columns(self) -> List[ColumnRow]:
        """Every column of every table, ordered by table then column position."""

    def fetch(self, sql: str, params: Sequence[Any] = ()) -> pd.DataFrame:
        """Run a query with bound parameters and return the rows as a DataFrame.

        ``DECIMAL`` values are converted to ``float``, because pandas
        cannot do arithmetic on ``decimal.Decimal`` efficiently.
        """
        names, rows = self.execute(sql, params)
        frame = pd.DataFrame.from_records(rows, columns=names)
        for name in names:
            series = frame[name]
            if series.dtype == object:
                first = series.dropna()
                if len(first) and isinstance(first.iloc[0], decimal.Decimal):
                    frame[name] = series.astype(float)
        return frame

    def execute(self, sql: str, params: Sequence[Any] = ()) -> Tuple[List[str], List[Tuple[Any, ...]]]:
        """Run a query and return ``(column names, rows)``."""
        cursor = self.connection.cursor()
        try:
            # Without parameters, call execute(sql) alone: PyMySQL would
            # otherwise %-format the text and choke on literals like '%x%'.
            if params:
                cursor.execute(sql, tuple(params))
            else:
                cursor.execute(sql)
            names = [d[0] for d in cursor.description or ()]
            rows = [tuple(r) for r in cursor.fetchall()]
        finally:
            cursor.close()
        return names, rows

    @property
    def connection(self) -> Any:
        """The underlying DB-API connection.

        Raises:
            RuntimeError: if the backend has been closed.
        """
        if self._conn is None:
            raise RuntimeError("database {!r} is closed".format(self.database))
        return self._conn

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has been called."""
        return self._conn is None

    def close(self) -> None:
        """Close the connection. Safe to call more than once."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __repr__(self) -> str:
        return "{}({!r} at {})".format(type(self).__name__, self.database, self.location)
