from __future__ import annotations

import decimal
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import pandas as pd
import pytest

import pystorm as ps
from pystorm.backends import SQLiteBackend

from conftest import build_sqlite

KEYS = ["Database", "Scenario", "Rep", "SurfaceAssetName"]


def seg(asset: str, t0: float, t1: float, start: Any, end: Any, rep: int = 1, db: str = "a") -> Dict[str, Any]:
    return {
        "Database": db, "Scenario": "Base", "Rep": rep, "SurfaceAssetName": asset,
        "StartTime": t0, "EndTime": t1,
        "StartLatitude": start[0], "StartLongitude": start[1],
        "EndLatitude": end[0], "EndLongitude": end[1],
    }


def pts(*rows: Any) -> pd.DataFrame:
    """Points as (asset, time) or (asset, time, rep) or (asset, time, rep, db)."""
    records = []
    for row in rows:
        asset, time = row[0], row[1]
        rep = row[2] if len(row) > 2 else 1
        db = row[3] if len(row) > 3 else "a"
        records.append({"Database": db, "Scenario": "Base", "Rep": rep, "SurfaceAssetName": asset, "SimTime": time})
    return pd.DataFrame(records, columns=KEYS + ["SimTime"])


def located(points: pd.DataFrame, segments: List[Dict[str, Any]], **kwargs: Any) -> pd.DataFrame:
    return ps.interpolate_position(points, pd.DataFrame(segments), KEYS, **kwargs)


def positions(frame: pd.DataFrame) -> List[Any]:
    return [
        (None if np.isnan(lat) else round(lat, 9), None if np.isnan(lon) else round(lon, 9))
        for lat, lon in zip(frame["Latitude"], frame["Longitude"])
    ]


# Ship moves (0,0)->(10,20) over days 0-1, waits, then jumps to a new segment
# that starts somewhere else exactly when the first ends, and later a gap.
SHIP = [
    seg("Ship", 0.0, 1.0, (0, 0), (10, 20)),
    seg("Ship", 1.0, 2.0, (50, 50), (60, 50)),
    seg("Ship", 3.0, 4.0, (0, 0), (0, 0)),
]


# -- interpolate_position --------------------------------------------------------


def test_interpolates_within_a_segment() -> None:
    result = located(pts(("Ship", 0.0), ("Ship", 0.25), ("Ship", 0.5)), SHIP)
    assert positions(result) == [(0, 0), (2.5, 5), (5, 10)]


def test_boundary_uses_the_later_segment_and_keeps_row_count() -> None:
    result = located(pts(("Ship", 1.0), ("Ship", 1.5)), SHIP)
    assert len(result) == 2
    assert positions(result) == [(50, 50), (55, 50)]


def test_end_of_last_segment_is_covered() -> None:
    assert positions(located(pts(("Ship", 4.0)), SHIP)) == [(0, 0)]


def test_no_segment_means_missing() -> None:
    # before the first segment, in the gap, after the last, unknown asset
    result = located(pts(("Ship", -1.0), ("Ship", 2.5), ("Ship", 4.5), ("Boat", 0.5)), SHIP)
    assert positions(result) == [(None, None)] * 4


def test_missing_time_or_key_means_missing() -> None:
    points = pts(("Ship", None), (None, 0.5), ("Ship", 0.5))
    assert positions(located(points, SHIP)) == [(None, None), (None, None), (5, 10)]


def test_zero_length_segment_gives_its_position() -> None:
    segments = [seg("Ship", 2.0, 2.0, (7, 8), (7, 8))]
    assert positions(located(pts(("Ship", 2.0)), segments)) == [(7, 8)]


def test_moving_segment_wins_over_zero_length_one_at_same_start() -> None:
    segments = [seg("Ship", 1.0, 2.0, (0, 0), (10, 0)), seg("Ship", 1.0, 1.0, (99, 99), (99, 99))]
    assert positions(located(pts(("Ship", 1.0), ("Ship", 1.5)), segments)) == [(0, 0), (5, 0)]


def test_keys_keep_assets_reps_and_databases_apart() -> None:
    segments = [
        seg("Ship", 0, 1, (0, 0), (10, 0)),
        seg("Boat", 0, 1, (0, 0), (-10, 0)),
        seg("Ship", 0, 1, (0, 0), (0, 10), rep=2),
        seg("Ship", 0, 1, (0, 0), (0, -10), db="b"),
    ]
    points = pts(("Ship", 0.5), ("Boat", 0.5), ("Ship", 0.5, 2), ("Ship", 0.5, 1, "b"))
    assert positions(located(points, segments)) == [(5, 0), (-5, 0), (0, 5), (0, -5)]


def test_keeps_order_index_and_other_columns() -> None:
    points = pts(("Ship", 0.5), ("Ship", 0.0), ("Ship", 1.5))
    points.index = [30, 10, 20]
    points["Extra"] = ["x", "y", "z"]
    segments = list(reversed(SHIP))  # unsorted input
    result = located(points, segments)
    assert list(result.index) == [30, 10, 20]
    assert list(result["Extra"]) == ["x", "y", "z"]
    assert positions(result) == [(5, 10), (0, 0), (55, 50)]
    assert "Latitude" not in points  # input untouched


def test_crossing_the_180th_meridian_goes_the_short_way() -> None:
    east_to_west = [seg("Ship", 0, 1, (0, 179), (0, -179))]
    west_to_east = [seg("Boat", 0, 1, (0, -179), (0, 179))]
    points = pts(("Ship", 0.5), ("Ship", 0.75), ("Boat", 0.25), ("Boat", 0.75))
    assert positions(located(points, east_to_west + west_to_east)) == [
        (0, 180), (0, -179.5), (0, -179.5), (0, 179.5),
    ]


def test_decimal_and_object_times() -> None:
    points = pts(("Ship", decimal.Decimal("0.5")))
    points["SimTime"] = points["SimTime"].astype(object)
    segments = [dict(s, StartTime=decimal.Decimal(str(s["StartTime"]))) for s in SHIP]
    assert positions(located(points, segments)) == [(5, 10)]


def test_empty_inputs() -> None:
    empty_segments = pd.DataFrame(columns=list(pd.DataFrame(SHIP).columns))
    result = ps.interpolate_position(pts(("Ship", 0.5)), empty_segments, KEYS)
    assert positions(result) == [(None, None)]
    assert len(located(pts(), SHIP)) == 0


def test_custom_column_names() -> None:
    segments = pd.DataFrame([{"Arc": 1, "T0": 0.0, "T1": 2.0, "LatitudeStart": 0.0, "LongitudeStart": 0.0,
                              "LatitudeEnd": 2.0, "LongitudeEnd": 4.0}])
    points = pd.DataFrame({"Arc": [1], "When": [1.0]})
    result = ps.interpolate_position(
        points, segments, "Arc", "When", start_time="T0", end_time="T1",
        start=("LatitudeStart", "LongitudeStart"), end=("LatitudeEnd", "LongitudeEnd"), out=("Lat", "Lon"),
    )
    assert (result["Lat"].iloc[0], result["Lon"].iloc[0]) == (1.0, 2.0)


def test_missing_columns_are_reported() -> None:
    with pytest.raises(ps.PystormError, match="points is missing column 'SimTime'"):
        located(pts(("Ship", 0.5)).drop(columns="SimTime"), SHIP)
    with pytest.raises(ps.PystormError, match="segments is missing columns 'EndTime', 'EndLatitude'"):
        located(pts(("Ship", 0.5)), [{k: v for k, v in s.items() if k not in ("EndTime", "EndLatitude")}
                                     for s in SHIP])


def test_existing_output_column_is_refused() -> None:
    points = pts(("Ship", 0.5))
    points["Latitude"] = 1.0
    with pytest.raises(ps.PystormError, match="already has a 'Latitude' column"):
        located(points, SHIP)


# -- add_current_location --------------------------------------------------------


def location_rows(offset: float) -> Dict[str, List[Dict[str, Any]]]:
    def row(source: int, asset: int, t0: float, t1: float, lat0: float, lat1: float) -> Dict[str, Any]:
        return {"Source_PKEY": source, "SurfaceAsset_PKEY": asset, "Side_PKEY": 1, "StartTime": t0, "EndTime": t1,
                "StartLatitude": lat0 + offset, "StartLongitude": 0.0,
                "EndLatitude": lat1 + offset, "EndLongitude": 0.0}
    return {
        "Source": [{"PKEY": 1, "Scenario": "Base", "Rep": 1}, {"PKEY": 2, "Scenario": "Base", "Rep": 2}],
        "Side": [{"PKEY": 1, "SideName": "Blue"}],
        "SurfaceAsset": [{"PKEY": 1, "SurfaceAssetName": "Ship"}, {"PKEY": 2, "SurfaceAssetName": "Boat"}],
        "SurfaceAssetLocation": [
            row(1, 1, 0.0, 1.0, 0.0, 10.0),
            row(1, 1, 1.0, 2.0, 10.0, 10.0),
            row(1, 2, 0.0, 2.0, 0.0, -20.0),
            row(2, 1, 0.0, 2.0, 0.0, 40.0),
            row(1, 1, 5.0, 6.0, 0.0, 0.0),  # outside every requested time
        ],
        "FlightPath": [
            {"Source_PKEY": 1, "FlightId": 7, "StartTime": 0.0, "EndTime": 0.5, "OrigLatitude": 30.0 + offset,
             "OrigLongitude": 179.0, "DestLatitude": 31.0 + offset, "DestLongitude": -179.0},
            {"Source_PKEY": 1, "FlightId": 8, "StartTime": 0.0, "EndTime": 0.5, "OrigLatitude": 0.0,
             "OrigLongitude": 0.0, "DestLatitude": 0.0, "DestLongitude": 0.0},
        ],
    }


@pytest.fixture
def location_dbs(tmp_path: Path) -> Iterator[List[ps.Database]]:
    dbs = [
        ps.Database(SQLiteBackend(build_sqlite(tmp_path / "dp01.sqlite", location_rows(0.0)))),
        ps.Database(SQLiteBackend(build_sqlite(tmp_path / "dp02.sqlite", location_rows(1.0)))),
    ]
    yield dbs
    for db in dbs:
        db.close()


def frame(rows: List[Any], asset: str = "SurfaceAssetName", db: Optional[str] = None) -> pd.DataFrame:
    return pd.DataFrame(
        [{"Database": r[0] if db is None else db, "Scenario": "Base", "Rep": r[1], asset: r[2], "SimTime": r[3]}
         for r in rows],
        columns=["Database", "Scenario", "Rep", asset, "SimTime"],
    )


def test_add_current_location_on_one_database(location_dbs: List[ps.Database]) -> None:
    db = location_dbs[0]
    df = frame([(None, 1, "Ship", 0.5), (None, 1, "Ship", 1.5), (None, 1, "Boat", 1.0),
                (None, 2, "Ship", 1.0), (None, 1, "Ship", 3.0)], db=db.name)
    result = ps.add_current_location(db, df)
    assert list(result["Latitude"].round(9).fillna(-999)) == [5.0, 10.0, -10.0, 20.0, -999]
    assert list(result["Longitude"].fillna(-999)) == [0.0, 0.0, 0.0, 0.0, -999]


def test_add_current_location_keeps_databases_apart(location_dbs: List[ps.Database]) -> None:
    dbs = ps.DatabaseSet(location_dbs)
    a, b = (db.name for db in location_dbs)
    df = frame([(a, 1, "Ship", 0.5), (b, 1, "Ship", 0.5)])
    assert list(ps.add_current_location(dbs, df)["Latitude"]) == [5.0, 6.0]


def test_add_current_location_with_role_column(location_dbs: List[ps.Database]) -> None:
    db = location_dbs[0]
    df = frame([(db.name, 1, "Ship", 0.5)], asset="VictimSurfaceAssetName")
    result = ps.add_current_location(db, df, "VictimSurfaceAssetName", table_asset="SurfaceAssetName",
                                     out=("VictimLat", "VictimLon"))
    assert (result["VictimLat"].iloc[0], result["VictimLon"].iloc[0]) == (5.0, 0.0)
    assert "SurfaceAssetName" not in result


def test_add_current_location_without_assets_or_times_reads_nothing(location_dbs: List[ps.Database]) -> None:
    db = location_dbs[0]
    for df in (frame([(db.name, 1, None, 0.5)]), frame([(db.name, 1, "Ship", None)]), frame([])):
        result = ps.add_current_location(db, df)
        assert result["Latitude"].isnull().all()
        assert len(result) == len(df)


def test_add_current_location_needs_run_columns(location_dbs: List[ps.Database]) -> None:
    df = frame([("x", 1, "Ship", 0.5)]).drop(columns="Database")
    with pytest.raises(ps.PystormError, match="df is missing column 'Database'"):
        ps.add_current_location(location_dbs[0], df)


def test_add_current_location_on_flight_paths(location_dbs: List[ps.Database]) -> None:
    db = location_dbs[0]
    shots = pd.DataFrame({"Database": db.name, "Scenario": "Base", "Rep": [1, 1, 1],
                          "KillerFlightId": [7, 7, 9], "SimTime": [0.25, 0.6, 0.25]})
    result = ps.add_current_location(db, shots, "KillerFlightId", table="FlightPath", table_asset="FlightId")
    assert positions(result) == [(30.5, 180.0), (None, None), (None, None)]
