from __future__ import annotations

import decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

from pystorm.backends import MARIADB, SQLITE, MariaDBBackend, SQLiteBackend
from pystorm.connection import ConnectionSpec


def test_dialect_quoting() -> None:
    assert MARIADB.quote("Side") == SQLITE.quote("Side") == "Side"
    assert MARIADB.quote("Order") == "`Order`"
    assert SQLITE.quote("range") == '"range"'
    assert MARIADB.quote("2ndWave") == "`2ndWave`"
    assert MARIADB.quote("we`ird") == "`we``ird`"
    assert SQLITE.quote('we"ird') == '"we""ird"'
    assert (MARIADB.placeholder, SQLITE.placeholder) == ("%s", "?")


def test_sqlite_columns_keep_raw_types(sample_db: Path) -> None:
    backend = SQLiteBackend(sample_db)
    try:
        rows = backend.columns()
        assert ("AirRefueling", "AllocationPct", "decimal(18,6)") in rows
        assert len({t for t, _, _ in rows}) == 565
        assert backend.database == "exp1_dp07"
        assert repr(backend) == "SQLiteBackend('exp1_dp07' at {})".format(sample_db)
    finally:
        backend.close()


def test_sqlite_fetch_with_params(sample_db: Path) -> None:
    with_backend = SQLiteBackend(sample_db)
    frame = with_backend.fetch('SELECT "SideName" FROM "Side" WHERE "PKEY" = ?', [2])
    assert list(frame["SideName"]) == ["Red"]
    with_backend.close()


def test_close_is_idempotent_and_blocks_queries(sample_db: Path) -> None:
    backend = SQLiteBackend(sample_db)
    backend.close()
    backend.close()
    assert backend.closed
    with pytest.raises(RuntimeError, match="is closed"):
        backend.fetch("SELECT 1")


def test_sqlite_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        SQLiteBackend(tmp_path / "nope.sqlite")
    assert not (tmp_path / "nope.sqlite").exists()


class FakeCursor:
    def __init__(self, conn: "FakeConnection") -> None:
        self.conn = conn
        self.description: Optional[List[Tuple[str]]] = None
        self._rows: List[Tuple[Any, ...]] = []

    def execute(self, sql: str, params: Optional[Tuple[Any, ...]] = None) -> None:
        self.conn.executed.append((sql, params))
        names, self._rows = self.conn.results.pop(0)
        self.description = [(n,) for n in names]

    def fetchall(self) -> List[Tuple[Any, ...]]:
        return self._rows

    def close(self) -> None:
        pass


class FakeConnection:
    def __init__(self, results: List[Tuple[Sequence[str], List[Tuple[Any, ...]]]]) -> None:
        self.results = list(results)
        self.executed: List[Tuple[str, Optional[Tuple[Any, ...]]]] = []
        self.closed = False

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def close(self) -> None:
        self.closed = True


def make_mariadb(results: List[Tuple[Sequence[str], List[Tuple[Any, ...]]]], **spec: Any) -> Tuple[MariaDBBackend, Dict[str, Any], FakeConnection]:
    conn = FakeConnection(results)
    received: Dict[str, Any] = {}

    def connect(**kwargs: Any) -> FakeConnection:
        received.update(kwargs)
        return conn

    backend = MariaDBBackend(ConnectionSpec("exp1", **spec), connect=connect)
    return backend, received, conn


def test_mariadb_connects_without_login_by_default() -> None:
    backend, received, _ = make_mariadb([], host="simdb01")
    assert received == {"host": "simdb01", "port": 3306, "database": "exp1", "charset": "utf8mb4"}
    assert backend.location == "simdb01:3306"


def test_mariadb_passes_login_when_given() -> None:
    _, received, _ = make_mariadb([], user="analyst", password="pw")
    assert received["user"] == "analyst"
    assert received["password"] == "pw"


def test_mariadb_columns_from_information_schema() -> None:
    backend, _, conn = make_mariadb(
        [(["TABLE_NAME", "COLUMN_NAME", "COLUMN_TYPE"], [("Side", "PKEY", "int(11)")])]
    )
    assert backend.columns() == [("Side", "PKEY", "int(11)")]
    sql, params = conn.executed[0]
    assert "information_schema.COLUMNS" in sql
    assert params == ("exp1",)


def test_fetch_converts_decimals_to_float() -> None:
    backend, _, conn = make_mariadb(
        [(["Pct", "Name", "Empty"], [(decimal.Decimal("0.25"), "a", None), (None, "b", None)])]
    )
    frame = backend.fetch("SELECT ...")
    assert frame["Pct"].dtype == float
    assert frame["Pct"].iloc[0] == 0.25
    assert frame["Name"].dtype == object
    backend.close()
    assert conn.closed


def test_fetch_statement_without_result_columns() -> None:
    backend, _, conn = make_mariadb([([], [])])
    frame = backend.fetch("SET @x = 1")
    assert frame.empty
    assert conn.executed[0][1] is None


def test_real_pymysql_is_used_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    import pymysql

    seen: Dict[str, Any] = {}

    def fake_connect(**kwargs: Any) -> FakeConnection:
        seen.update(kwargs)
        return FakeConnection([])

    monkeypatch.setattr(pymysql, "connect", fake_connect)
    MariaDBBackend(ConnectionSpec("exp1"))
    assert seen["database"] == "exp1"
