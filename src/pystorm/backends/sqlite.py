"""SQLite backend, using the standard library ``sqlite3`` module.

Used for the test databases and handy for small local copies. SQLite keeps
the declared column types (e.g. ``int(11)``) verbatim, so a SQLite copy of a
simulation database reports the same raw types as MariaDB.
"""

from __future__ import annotations

import os
import sqlite3
from typing import List, Union

from pystorm.backends.base import Backend, ColumnRow, Dialect

SQLITE = Dialect(name="sqlite", quote_char='"', placeholder="?")


class SQLiteBackend(Backend):
    """A connection to one SQLite database file."""

    dialect = SQLITE

    def __init__(self, path: Union[str, "os.PathLike[str]"]) -> None:
        """Open ``path``. The file must already exist (nothing is created)."""
        path = os.fspath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError("no SQLite database at {!r}".format(path))
        name = os.path.splitext(os.path.basename(path))[0]
        super().__init__(name, path, sqlite3.connect(path))

    def columns(self) -> List[ColumnRow]:
        """List columns using ``sqlite_master`` and ``PRAGMA table_info``."""
        _, tables = self.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        )
        rows: List[ColumnRow] = []
        for (table,) in tables:
            _, info = self.execute("PRAGMA table_info({})".format(self.dialect.quote(table)))
            # PRAGMA table_info rows: (cid, name, type, notnull, default, pk)
            rows.extend((table, name, raw_type) for _, name, raw_type, _, _, _ in info)
        return rows
