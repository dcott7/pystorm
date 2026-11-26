"""Positions of moving things.

Many tables store movement as straight-line *segments*: a start time and
position, and an end time and position (``SurfaceAssetLocation``,
``GroundUnitStatus``, ``FlightPath``...). These helpers find where
something was at any given time by interpolating along its segments::

    status = db.table("AirDefenseElementStatus", columns=["SurfaceAssetName", "SimTime"])
    located = ps.add_current_location(db, status, "SurfaceAssetName")

Positions are interpolated linearly in latitude and longitude, which is
accurate for the short segments the simulation writes. Segments that cross
the 180th meridian take the short way round.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from pystorm.errors import PystormError
from pystorm.filters import ge, isin, le
from pystorm.query import DATABASE_COLUMN, RUN_COLUMNS, Names

if TYPE_CHECKING:  # pragma: no cover
    from pystorm.database import Database
    from pystorm.dbset import DatabaseSet

Source = Union["Database", "DatabaseSet"]

START_TIME = "StartTime"
END_TIME = "EndTime"
START_POSITION = ("StartLatitude", "StartLongitude")
END_POSITION = ("EndLatitude", "EndLongitude")
POSITION = ("Latitude", "Longitude")

_POSITION_COLUMNS = {
    "FlightPath": (("OrigLatitude", "OrigLongitude"), ("DestLatitude", "DestLongitude")),
}
"""Segment tables whose position columns are not named Start*/End*."""

# Working column names, chosen so they cannot clash with real columns.
_TIME = "__pystorm_time"
_ROW = "__pystorm_row"
_START = "__pystorm_start"
_END = "__pystorm_end"
_LAT0, _LON0, _LAT1, _LON1 = "__pystorm_lat0", "__pystorm_lon0", "__pystorm_lat1", "__pystorm_lon1"


def interpolate_position(
    points: pd.DataFrame,
    segments: pd.DataFrame,
    on: Names,
    time: str = "SimTime",
    *,
    start_time: str = START_TIME,
    end_time: str = END_TIME,
    start: Tuple[str, str] = START_POSITION,
    end: Tuple[str, str] = END_POSITION,
    out: Tuple[str, str] = POSITION,
) -> pd.DataFrame:
    """Add the position at each row's time, interpolated along ``segments``.

    Each row of ``points`` is matched to the segment with the same ``on``
    values that covers its ``time`` (``start_time <= time <= end_time``).
    Where one segment ends exactly when the next starts, the later segment is
    used, so every row matches at most one segment.

    Args:
        points: Rows to locate; needs the ``on`` columns and ``time``.
        segments: Movement segments; needs the ``on`` columns and the
            start/end time and position columns.
        on: Columns that identify what is moving, e.g.
            ``["Database", "Scenario", "Rep", "SurfaceAssetName"]``.
        time: Time column of ``points``, in the same unit as the segments.
        start_time, end_time: Segment time columns.
        start, end: Segment ``(latitude, longitude)`` columns.
        out: Names of the ``(latitude, longitude)`` columns to add.

    Returns:
        A copy of ``points`` (same rows, order and index) with the ``out``
        columns added. They are NaN where no segment covers the time, or the
        time or an ``on`` value is missing.

    Raises:
        PystormError: a needed column is missing, or an ``out`` column
            already exists in ``points``.
    """
    keys = [on] if isinstance(on, str) else list(on)
    _require(points, keys + [time], "points")
    _require(segments, keys + [start_time, end_time] + list(start) + list(end), "segments")
    taken = [c for c in out if c in points.columns]
    if taken:
        raise PystormError("points already has a {!r} column; choose other names with out=".format(taken[0]))

    left = points[keys].copy()
    left[_TIME] = _floats(points[time])
    left[_ROW] = np.arange(len(points))
    left = left[left[_TIME].notnull() & left[keys].notnull().all(axis=1)]

    right = segments[keys].copy()
    # The merge key (_TIME) only keeps the points' times, so the segment start
    # is also kept in _START.
    for name, column in ((_TIME, start_time), (_START, start_time), (_END, end_time), (_LAT0, start[0]), (_LON0, start[1]),
                         (_LAT1, end[0]), (_LON1, end[1])):
        right[name] = _floats(segments[column])
    right = right[right[_TIME].notnull() & right[keys].notnull().all(axis=1)]

    latitude = np.full(len(points), np.nan)
    longitude = np.full(len(points), np.nan)
    if len(left) and len(right):
        # merge_asof takes, per key, the last segment starting at or before the
        # time. Sorting ties by end time makes a zero-length segment lose to a
        # moving one that starts at the same moment.
        left = left.sort_values(_TIME, kind="mergesort")
        right = right.sort_values([_TIME, _END], kind="mergesort")
        merged = pd.merge_asof(left, right, on=_TIME, by=keys, direction="backward")
        found = merged[merged[_END].notnull() & (merged[_TIME] <= merged[_END])]
        lat, lon = _along(found)
        rows = found[_ROW].to_numpy()
        latitude[rows] = lat
        longitude[rows] = lon

    result = points.copy()
    result[out[0]] = latitude
    result[out[1]] = longitude
    return result


def add_current_location(
    source: Source,
    df: pd.DataFrame,
    asset: str = "SurfaceAssetName",
    *,
    time: str = "SimTime",
    table: str = "SurfaceAssetLocation",
    table_asset: Optional[str] = None,
    start: Optional[Tuple[str, str]] = None,
    end: Optional[Tuple[str, str]] = None,
    out: Tuple[str, str] = POSITION,
) -> pd.DataFrame:
    """Add where each row's asset (or flight) was at the row's time.

    Reads the movement segments of the assets in ``df`` from ``table`` and
    interpolates along them (see :func:`interpolate_position`). Only the
    segments of those assets that overlap the times in ``df`` are read.

    Args:
        source: The database or database set ``df`` came from.
        df: Rows with ``Database``, ``Scenario``, ``Rep``, ``asset`` and
            ``time`` columns, e.g. the result of :meth:`Database.table`.
        asset: Column of ``df`` identifying what moves: a name such as
            ``SurfaceAssetName``, or a number such as ``FlightId``.
        time: Time column of ``df`` (``SimTime``, in days).
        table: Segment table to read, e.g. ``"GroundUnitStatus"`` or
            ``"FlightPath"``.
        table_asset: Name of the asset column in ``table``, when it differs
            from ``asset`` (e.g. ``asset="VictimSurfaceAssetName"``,
            ``table_asset="SurfaceAssetName"``).
        start, end: The segments' ``(latitude, longitude)`` columns. By
            default ``StartLatitude``/``EndLatitude``..., or
            ``OrigLatitude``/``DestLatitude``... for ``FlightPath``.
        out: Names of the ``(latitude, longitude)`` columns to add.

    Returns:
        A copy of ``df`` with the ``out`` columns added (NaN where the asset
        has no segment at that time).

    Example:
        >>> shots = db.table("AirToAirShot", columns=["KillerFlightId", "SimTime"])  # doctest: +SKIP
        >>> ps.add_current_location(db, shots, "KillerFlightId", table="FlightPath",
        ...                         table_asset="FlightId")  # doctest: +SKIP
    """
    table_asset = asset if table_asset is None else table_asset
    keys = [DATABASE_COLUMN] + list(RUN_COLUMNS) + [asset]
    _require(df, keys + [time], "df")
    default_start, default_end = _POSITION_COLUMNS.get(table, (START_POSITION, END_POSITION))
    start = default_start if start is None else start
    end = default_end if end is None else end
    columns = [table_asset, START_TIME, END_TIME] + list(start) + list(end)

    # Plain Python values, so every database driver can send them.
    assets = sorted(a.item() if isinstance(a, np.generic) else a for a in df[asset].dropna().unique())
    times = _floats(df[time]).dropna()
    if assets and len(times):
        filters: Dict[str, Any] = {
            table_asset: isin(assets),
            END_TIME: ge(float(times.min())),
            START_TIME: le(float(times.max())),
        }
        segments = source.table(table, columns=columns, **filters)
    else:
        segments = pd.DataFrame(columns=[DATABASE_COLUMN] + list(RUN_COLUMNS) + columns)
    segments = segments.rename(columns={table_asset: asset})
    return interpolate_position(df, segments, keys, time, start=start, end=end, out=out)


def _require(frame: pd.DataFrame, columns: Sequence[str], what: str) -> None:
    missing = [c for c in dict.fromkeys(columns) if c not in frame.columns]
    if missing:
        raise PystormError("{} is missing column{} {}".format(
            what, "s" if len(missing) > 1 else "", ", ".join(repr(c) for c in missing)))


def _floats(series: pd.Series) -> pd.Series:
    """A numeric column as floats (also converts ``Decimal`` and ``None``)."""
    return pd.to_numeric(series).astype(float)


def _along(found: pd.DataFrame) -> Tuple[Any, Any]:
    """Interpolated latitude and longitude of matched rows (one per row)."""
    t = found[_TIME].to_numpy(dtype=float)
    t0 = found[_START].to_numpy(dtype=float)
    span = found[_END].to_numpy(dtype=float) - t0
    fraction = np.zeros(len(found))
    np.divide(t - t0, span, out=fraction, where=span > 0)
    lat0, lat1 = found[_LAT0].to_numpy(dtype=float), found[_LAT1].to_numpy(dtype=float)
    lon0, lon1 = found[_LON0].to_numpy(dtype=float), found[_LON1].to_numpy(dtype=float)
    latitude = lat0 + fraction * (lat1 - lat0)
    # Take the short way round: a step from 179 to -179 is +2 degrees, not -358.
    step = np.mod(lon1 - lon0 + 180.0, 360.0) - 180.0
    longitude = lon0 + fraction * step
    longitude = np.where(longitude > 180.0, longitude - 360.0, longitude)
    longitude = np.where(longitude < -180.0, longitude + 360.0, longitude)
    return latitude, longitude


__all__: List[str] = ["add_current_location", "interpolate_position"]
