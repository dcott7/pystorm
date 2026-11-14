"""Checks against a real MariaDB output database.

Skipped unless PYSTORM_TEST_MARIADB_DATABASE is set. Connection settings come
from PYSTORM_HOST / PYSTORM_PORT / PYSTORM_USER / PYSTORM_PASSWORD, e.g.:

    PYSTORM_HOST=simdb01 PYSTORM_TEST_MARIADB_DATABASE=exp1_dp07 pytest -m mariadb
"""

from __future__ import annotations

import os

import pytest

import pystorm
from pystorm.schema import TableKind

DATABASE = os.environ.get("PYSTORM_TEST_MARIADB_DATABASE")

pytestmark = [
    pytest.mark.mariadb,
    pytest.mark.skipif(not DATABASE, reason="PYSTORM_TEST_MARIADB_DATABASE not set"),
]


def test_connect_and_read_schema() -> None:
    assert DATABASE is not None
    with pystorm.connect(DATABASE) as db:
        counts = db.schema.counts()
        assert counts[TableKind.FACT] > 0
        assert counts[TableKind.DIMENSION] > 0
        assert "Source" in db.schema
        info = db.info()
        assert info.database == DATABASE
