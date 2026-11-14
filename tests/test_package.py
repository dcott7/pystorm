"""Packaging sanity checks."""

import re
from pathlib import Path

import pystorm

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_version_matches_pyproject() -> None:
    match = re.search(r'^version = "([^"]+)"', PYPROJECT.read_text(), re.MULTILINE)
    assert match is not None
    assert pystorm.__version__ == match.group(1)


def test_is_typed() -> None:
    assert (Path(pystorm.__file__).parent / "py.typed").is_file()
