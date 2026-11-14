"""Filter values for queries.

Pass filters as keyword arguments named after result columns::

    db.table("FlightStatus",
             SideName="Blue",                  # equal to
             MissionName=["CAP", "Strike"],    # any of these
             ScheduledTime=ps.between(0, 48),  # comparisons
             AircraftName=ps.like("F-%"),      # text patterns
             Rep=ps.le(10))

A plain value means "equal to"; a list, tuple, set or ``range`` means "any
of these"; ``None`` means "is missing (NULL)". Use the helper functions for
everything else.
"""

from __future__ import annotations

import decimal
import re
from typing import TYPE_CHECKING, Any, Iterable, List, NamedTuple, Tuple

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd


class Filter(NamedTuple):
    """One condition on one column. Build it with the helper functions."""

    op: str
    """One of ``=``, ``!=``, ``<``, ``<=``, ``>``, ``>=``, ``in``, ``not in``,
    ``between``, ``like``, ``not like``."""
    values: Tuple[Any, ...]

    def matches(self, series: "pd.Series") -> "pd.Series":
        """Which values of a pandas Series meet this condition.

        Follows the SQL rules: a missing value only matches ``eq(None)``.
        """
        op, values = self.op, self.values
        if op in ("=", "!=") and values[0] is None:
            missing = series.isnull()
            return missing if op == "=" else ~missing
        if op == "in":
            result = series.isin(list(values))
        elif op == "not in":
            result = ~series.isin(list(values))
        elif op == "between":
            result = (series >= values[0]) & (series <= values[1])
        elif op in ("like", "not like"):
            pattern = _like_regex(values[0])
            found = series.map(lambda v: isinstance(v, str) and pattern.fullmatch(v) is not None)
            result = found if op == "like" else ~found
        else:
            result = {
                "=": series.__eq__, "!=": series.__ne__, "<": series.__lt__,
                "<=": series.__le__, ">": series.__gt__, ">=": series.__ge__,
            }[op](values[0])
        return result & series.notnull()

    def describe(self) -> str:
        """Human-readable form, e.g. ``between 0 and 48``."""
        if self.op == "between":
            return "between {!r} and {!r}".format(*self.values)
        if self.op in ("in", "not in", "like", "not like"):
            if self.op.endswith("like"):
                return "{} {!r}".format(self.op, self.values[0])
            return "{} {!r}".format(self.op, list(self.values))
        return "{} {!r}".format(self.op, self.values[0])


def eq(value: Any) -> Filter:
    """Equal to ``value`` (``None`` means the value is missing)."""
    return Filter("=", (value,))


def ne(value: Any) -> Filter:
    """Not equal to ``value`` (``None`` means the value is present)."""
    return Filter("!=", (value,))


def lt(value: Any) -> Filter:
    """Less than ``value``."""
    return Filter("<", (value,))


def le(value: Any) -> Filter:
    """Less than or equal to ``value``."""
    return Filter("<=", (value,))


def gt(value: Any) -> Filter:
    """Greater than ``value``."""
    return Filter(">", (value,))


def ge(value: Any) -> Filter:
    """Greater than or equal to ``value``."""
    return Filter(">=", (value,))


def between(low: Any, high: Any) -> Filter:
    """Between ``low`` and ``high``, both included."""
    return Filter("between", (low, high))


def isin(values: Iterable[Any]) -> Filter:
    """Equal to any of ``values``."""
    return Filter("in", tuple(values))


def notin(values: Iterable[Any]) -> Filter:
    """Equal to none of ``values``."""
    return Filter("not in", tuple(values))


def like(pattern: str) -> Filter:
    """Text matching ``pattern``, ignoring case.

    ``%`` stands for any run of characters (including none) and ``_`` for
    exactly one character: ``like("F-%")`` matches ``"F-16C"`` and
    ``"f-35a"``; ``like("%Strike%")`` matches any text containing "strike".
    """
    return Filter("like", (pattern,))


def notlike(pattern: str) -> Filter:
    """Text not matching ``pattern`` (see :func:`like`)."""
    return Filter("not like", (pattern,))


def like_matches(pattern: str, value: str) -> bool:
    """Whether ``value`` matches a :func:`like` pattern."""
    return _like_regex(pattern).fullmatch(value) is not None


def _like_regex(pattern: str) -> "re.Pattern[str]":
    """Translate a LIKE pattern into a regular expression."""
    parts = [".*" if c == "%" else "." if c == "_" else re.escape(c) for c in pattern]
    return re.compile("".join(parts), re.IGNORECASE | re.DOTALL)


def as_filter(value: Any) -> Filter:
    """Turn a keyword-argument value into a :class:`Filter`."""
    if isinstance(value, Filter):
        return value
    if isinstance(value, (list, tuple, set, frozenset, range)):
        items: List[Any] = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else list(value)
        return isin(items)
    return eq(value)


def is_number(value: Any) -> bool:
    """Whether ``value`` can be compared with a numeric column."""
    return isinstance(value, (int, float, decimal.Decimal)) or _is_numpy_number(value)


def _is_numpy_number(value: Any) -> bool:
    import numpy as np

    return isinstance(value, np.number)
