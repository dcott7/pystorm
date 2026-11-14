from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterator, List

import pandas as pd
import pytest

import pystorm as ps
from pystorm.backends import SQLiteBackend
from pystorm.runs import select_runs, warn_excluded


@pytest.fixture
def db(sample_db: Path) -> Iterator[ps.Database]:
    with ps.Database(SQLiteBackend(sample_db)) as database:
        yield database


def test_select_runs(db: ps.Database) -> None:
    selection = select_runs(db)
    assert selection.used.values.tolist() == [
        ["exp1_dp07", "Base", 1], ["exp1_dp07", "Base", 3],
        ["exp1_dp07", "Surge", 1], ["exp1_dp07", "Surge", 2],
    ]
    assert selection.excluded[["Scenario", "Rep", "State"]].values.tolist() == [["Base", 2, "Processing Load"], ["Surge", 3, "Processing Load"]]


def test_warn_excluded_lists_reps() -> None:
    excluded = pd.DataFrame({
        "Database": "d", "Scenario": "S", "Rep": range(1, 13), "State": "Failed", "HasOutput": [False] + [True] * 11,
    })
    with pytest.warns(ps.IncompleteRepsWarning) as record:
        warn_excluded(excluded)
    message = str(record[0].message)
    assert message.startswith("Leaving out 12 reps that did not complete: d S rep 1 (no output), d S rep 2 (Failed)")
    assert message.endswith(", and 2 more")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_excluded(excluded.iloc[:0])


@pytest.mark.parametrize(
    "condition, expected",
    [
        (ps.eq(2), [False, True, False, False]),
        (ps.eq(None), [False, False, False, True]),
        (ps.ne(None), [True, True, True, False]),
        (ps.ne(2), [True, False, True, False]),
        (ps.lt(2), [True, False, False, False]),
        (ps.le(2), [True, True, False, False]),
        (ps.gt(2), [False, False, True, False]),
        (ps.ge(2), [False, True, True, False]),
        (ps.between(2, 3), [False, True, True, False]),
        (ps.isin([1, 3]), [True, False, True, False]),
        (ps.notin([1, 3]), [False, True, False, False]),
    ],
)
def test_filter_matches(condition: ps.Filter, expected: List[bool]) -> None:
    series = pd.Series([1, 2, 3, None])
    assert condition.matches(series).tolist() == expected


@pytest.mark.parametrize(
    "condition, expected",
    [
        (ps.like("f-%"), [True, True, False, False, False]),
        (ps.like("F-1_C"), [True, False, False, False, False]),
        (ps.like("%a.b%"), [False, False, False, True, False]),
        (ps.notlike("F-%"), [False, False, True, True, False]),
    ],
)
def test_like_matches(condition: ps.Filter, expected: List[bool]) -> None:
    series = pd.Series(["F-16C", "F-35A", "B-52", "xa.by", None])
    assert condition.matches(series).tolist() == expected
