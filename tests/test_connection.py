from __future__ import annotations

import pytest

from pystorm.connection import ConnectionSpec


def test_defaults_without_environment() -> None:
    spec = ConnectionSpec.resolve("exp1", environ={})
    assert spec == ConnectionSpec("exp1", "localhost", 3306, None, None)
    assert spec.location == "localhost:3306"


def test_environment_fills_unset_values() -> None:
    env = {
        "PYSTORM_HOST": "simdb01",
        "PYSTORM_PORT": "3307",
        "PYSTORM_USER": "analyst",
        "PYSTORM_PASSWORD": "pw",
    }
    assert ConnectionSpec.resolve("exp1", environ=env) == ConnectionSpec("exp1", "simdb01", 3307, "analyst", "pw")


def test_arguments_beat_environment() -> None:
    env = {"PYSTORM_HOST": "simdb01", "PYSTORM_PORT": "3307", "PYSTORM_USER": "a", "PYSTORM_PASSWORD": "b"}
    spec = ConnectionSpec.resolve("exp1", "simdb02", 3308, "c", "", environ=env)
    assert spec == ConnectionSpec("exp1", "simdb02", 3308, "c", "")


def test_reads_os_environ_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYSTORM_HOST", "fromenv")
    monkeypatch.delenv("PYSTORM_PORT", raising=False)
    assert ConnectionSpec.resolve("exp1").host == "fromenv"
