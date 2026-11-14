"""MariaDB backend, using PyMySQL."""

from __future__ import annotations

from typing import Any, Callable, List, Optional

from pystorm.backends.base import Backend, ColumnRow, Dialect
from pystorm.connection import ConnectionSpec

MARIADB = Dialect(name="mariadb", quote_char="`", placeholder="%s")

_COLUMNS_SQL = (
    "SELECT TABLE_NAME, COLUMN_NAME, COLUMN_TYPE "
    "FROM information_schema.COLUMNS "
    "WHERE TABLE_SCHEMA = %s "
    "ORDER BY TABLE_NAME, ORDINAL_POSITION"
)


def _pymysql_connect(**kwargs: Any) -> Any:
    import pymysql

    return pymysql.connect(**kwargs)


class MariaDBBackend(Backend):
    """A connection to one database (schema) on a MariaDB server."""

    dialect = MARIADB

    def __init__(self, spec: ConnectionSpec, connect: Optional[Callable[..., Any]] = None) -> None:
        """Open the connection.

        Args:
            spec: Server, database and optional login.
            connect: Replacement for ``pymysql.connect``; for tests.
        """
        kwargs = {"host": spec.host, "port": spec.port, "database": spec.database, "charset": "utf8mb4"}
        if spec.user is not None:
            kwargs["user"] = spec.user
        if spec.password is not None:
            kwargs["password"] = spec.password
        conn = (connect or _pymysql_connect)(**kwargs)
        super().__init__(spec.database, spec.location, conn)

    def columns(self) -> List[ColumnRow]:
        """List columns from ``information_schema.COLUMNS``.

        ``COLUMN_TYPE`` is used rather than ``DATA_TYPE`` because it keeps
        sizes, e.g. ``decimal(18,6)``.
        """
        _, rows = self.execute(_COLUMNS_SQL, (self.database,))
        return [(str(t), str(c), str(ty)) for t, c, ty in rows]
