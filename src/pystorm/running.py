"""Turn change columns (``DeltaNumber``...) into the state they add up to.

Status tables record *changes*: every row of ``AirDefenseElementStatus``
says how much ``DeltaNumber`` went up or down at ``SimTime``. The number of
elements at any time is the running total of those changes, so a running
total over filtered rows is only right when the filter keeps or drops each
total *whole*. ``state()`` therefore sorts filters for you:

* filters on ``Scenario``, ``Rep`` and the ``by`` columns keep or drop whole
  totals, so they run in the database as they are;
* an upper time bound (``SimTime=ps.le(10)``) runs in the database as it is:
  later changes never affect earlier states;
* a lower time bound (``SimTime=ps.gt(5)``) becomes a window. One query sums
  every change before the window into the starting state, a second fetches
  the changes inside it, and the running total starts from the starting
  state. Each total gets a row at the window start with its state there;
* any other filter (``EventName``, ``Day``, a column not in ``by``) would
  drop changes from the middle of a total and is refused with an error.

Both queries only sum in the database; the running total is taken in
pandas, one row per total and time.
"""

from __future__ import annotations

from typing import Any, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from pystorm.errors import InvalidQueryError
from pystorm.filters import Filter

Filters = Tuple[Tuple[str, Filter], ...]

TIME_OPS = ("=", "<", "<=", ">", ">=", "between")
_ORDER = "_pystorm_order"
_DB_ORDER = "_pystorm_database"
_MISSING = "\x00missing"


class Running(NamedTuple):
    """Running totals of ``values`` over ``time``, one per run and ``by`` group."""

    values: Tuple[str, ...]
    by: Tuple[str, ...]
    """Group columns, without ``Scenario`` and ``Rep``."""
    time: str


def state_name(value: str) -> str:
    """Name of the state column: ``DeltaNumber`` → ``Number``,
    ``InFlightDelta`` → ``InFlight``, anything else ``Losses`` → ``CumulativeLosses``."""
    if value.startswith("Delta") and len(value) > len("Delta"):
        return value[len("Delta"):]
    if value.endswith("Delta") and len(value) > len("Delta"):
        return value[: -len("Delta")]
    return "Cumulative" + value


def check_filter(name: str, condition: Filter, running: Running, run_columns: Sequence[str]) -> None:
    """Refuse a filter that would make a running total wrong."""
    if name == running.time:
        if condition.op not in TIME_OPS or any(v is None for v in condition.values):
            raise InvalidQueryError(
                "state(): filter {t} with a time range (ps.gt, ps.ge, ps.lt, ps.le, ps.between or "
                "one value), not {}".format(condition.describe(), t=name)
            )
        return
    if name in run_columns or name in running.by:
        return
    raise InvalidQueryError(
        "state(): a filter on {n} would drop changes from the middle of a running total, so the "
        "state would be wrong. Add {n} to by= to keep a separate total per {n} value, or filter "
        "{t} to choose a time window".format(n=name, t=running.time)
    )


class Plan(NamedTuple):
    """The database queries behind a running total."""

    window: Filters
    """Filters for the per-time sums."""
    start: Optional[Filters]
    """Filters for the starting state, if there is a lower time bound."""
    start_time: Any
    """Time of the window start (the lower bound), or ``None``."""


def plan(filters: Filters, running: Running) -> Plan:
    """Split ``filters`` into the window query and the starting-state query."""
    time = running.time
    kept: List[Tuple[str, Filter]] = []
    lowers: List[Tuple[Any, bool]] = []
    uppers: List[Tuple[str, Filter]] = []
    for name, condition in filters:
        if name != time:
            kept.append((name, condition))
            continue
        op, values = condition.op, condition.values
        if op in (">", ">="):
            lowers.append((values[0], op == ">"))
        elif op in ("<", "<="):
            uppers.append((name, condition))
        else:  # "=" and "between": a closed range
            low, high = (values[0], values[0]) if op == "=" else values
            lowers.append((low, False))
            uppers.append((name, Filter("<=", (high,))))
    if not lowers:
        return Plan(tuple(kept + uppers), None, None)
    # The tightest lower bound wins; on a tie, the strict one.
    low, strict = max(lowers, key=lambda bound: (bound[0], bound[1]))
    window = Filter(">" if strict else ">=", (low,))
    before = Filter("<=" if strict else "<", (low,))
    return Plan(tuple(kept + uppers + [(time, window)]), tuple(kept + [(time, before)]), low)


def running_frame(
    running: Running,
    run_columns: Sequence[str],
    database_column: str,
    start_time: Any,
    start: Optional[pd.DataFrame],
    window: pd.DataFrame,
    databases: Sequence[str],
) -> pd.DataFrame:
    """Combine the starting state and the per-time sums into running totals.

    ``window`` has one row per total and time; ``start`` one row per total.
    """
    keys = [database_column] + list(run_columns) + list(running.by)
    time = running.time
    names = [state_name(v) for v in running.values]
    columns = keys + [time] + names
    renames = dict(zip(running.values, names))
    parts = []
    if start is not None:
        start = start.rename(columns=renames)
        start[time] = start_time
        start[_ORDER] = 0
        parts.append(start)
    window = window.rename(columns=renames)
    window[_ORDER] = 1
    parts.append(window)
    frame = pd.concat(parts, ignore_index=True, sort=False)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame[names] = frame[names].fillna(0)
    frame[_DB_ORDER] = frame[database_column].map({name: i for i, name in enumerate(databases)})
    frame = frame.sort_values(
        [_DB_ORDER] + keys[1:] + [time, _ORDER], na_position="first", kind="mergesort"
    )
    totals = frame[names].groupby(_group_codes(frame, keys)).cumsum()
    frame[names] = totals
    # A change at exactly the window start is already in its starting row.
    frame = frame.drop_duplicates(subset=keys + [time], keep="last")
    return frame[columns].reset_index(drop=True)


def _group_codes(frame: pd.DataFrame, keys: List[str]) -> "np.ndarray[Any, np.dtype[np.intp]]":
    """One integer per distinct key combination; missing values form their own group.

    (``groupby`` on columns would silently drop rows with a missing key in
    the pandas versions pystorm supports.)
    """
    filled = frame[keys].astype(object).where(frame[keys].notna(), _MISSING)
    codes, _ = pd.factorize(pd.Series(list(filled.itertuples(index=False, name=None)), index=frame.index))
    return np.asarray(codes, dtype=np.intp)


__all__ = ["Running", "state_name"]
