"""Test databases built from the real schema in ``tests/data/db_schema.json``.

Every table of the real schema is created in SQLite with its real column
types, then a few tables get sample rows.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pytest

SCHEMA_JSON = Path(__file__).parent / "data" / "db_schema.json"

Rows = Mapping[str, Sequence[Mapping[str, Any]]]


def load_schema_mapping() -> Dict[str, Dict[str, str]]:
    with SCHEMA_JSON.open() as handle:
        mapping: Dict[str, Dict[str, str]] = json.load(handle)
    return mapping


def build_sqlite(
    path: Path,
    rows: Optional[Rows] = None,
    mapping: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> Path:
    """Create a SQLite database at ``path`` with the given tables and rows."""
    mapping = load_schema_mapping() if mapping is None else mapping
    conn = sqlite3.connect(str(path))
    try:
        for table, columns in mapping.items():
            cols = ", ".join('"{}" {}'.format(c, t) for c, t in columns.items())
            conn.execute('CREATE TABLE "{}" ({})'.format(table, cols))
        for table, records in (rows or {}).items():
            for record in records:
                names = list(record)
                conn.execute(
                    'INSERT INTO "{}" ({}) VALUES ({})'.format(
                        table,
                        ", ".join('"{}"'.format(n) for n in names),
                        ", ".join("?" for _ in names),
                    ),
                    [record[n] for n in names],
                )
        conn.commit()
    finally:
        conn.close()
    return path


def refuel(source: int, mission: Optional[int], side: int, fuel: int, pct: float) -> Dict[str, Any]:
    return {
        "Source_PKEY": source, "Mission_PKEY": mission, "Side_PKEY": side,
        "AirCommand_PKEY": 1 if side == 1 else 2, "AirRefuelCycle_PKEY": 1, "ARRefuelPool_PKEY": 1,
        "DeliveredFuel": fuel, "AllocationPct": pct,
    }


def shot(source: int, side: int, munt: int, time: float, shots: int, kills: int) -> Dict[str, Any]:
    return {
        "Source_PKEY": source, "KillerSide_PKEY": side, "KillerAirMunt_PKEY": munt,
        "SimTime": time, "KillerShots": shots, "VictimsKilled": kills,
    }


def a2a(source: int, killer: int, victim: int, mission: int, shots: int) -> Dict[str, Any]:
    return {
        "Source_PKEY": source, "KillerAircraft_PKEY": killer, "VictimAircraft_PKEY": victim,
        "KillerMission_PKEY": mission, "KillerShots": shots,
    }


def ade(source: int, element: int, event: int, time: float, delta: int, side: Optional[int] = 2) -> Dict[str, Any]:
    return {
        "Source_PKEY": source, "AirDefenseElement_PKEY": element, "Event_PKEY": event, "Side_PKEY": side,
        "Day_PKEY": 1, "SimTime": time, "DeltaNumber": delta,
    }


def sample_rows() -> Dict[str, List[Dict[str, Any]]]:
    """Two scenarios: Base reps 1-3 (rep 2 failed), Surge reps 1-2 plus a
    rep 3 that is recorded in ExcursionStatus but wrote no output."""
    source = [
        {"PKEY": i + 1, "Scenario": s, "Rep": r}
        for i, (s, r) in enumerate([("Base", 1), ("Base", 2), ("Base", 3), ("Surge", 1), ("Surge", 2)])
    ]
    status = [
        {"Scenario": "Base", "Rep": 1, "ExcursionState_PKEY": 1},
        {"Scenario": "Base", "Rep": 2, "ExcursionState_PKEY": 2},
        {"Scenario": "Base", "Rep": 3, "ExcursionState_PKEY": 1},
        {"Scenario": "Surge", "Rep": 1, "ExcursionState_PKEY": 1},
        {"Scenario": "Surge", "Rep": 2, "ExcursionState_PKEY": 1},
        {"Scenario": "Surge", "Rep": 3, "ExcursionState_PKEY": 2},
    ]
    return {
        "Source": source,
        "ExcursionState": [{"PKEY": 1, "Name": "Keys Complete"}, {"PKEY": 2, "Name": "Processing Load"}],
        "ExcursionStatus": status,
        "Day": [{"PKEY": d, "Day": d} for d in range(1, 31)],
        "DwManagerType": [
            {"PKEY": 1, "ActionName": "Load trans files into data warehouse"},
            {"PKEY": 2, "ActionName": "Failed load cleanup"},
        ],
        "DwManager": [
            {"PKEY": 1, "DwManagerType_PKEY": 1, "StartTime": "11/01/2026 08:00:12"},
            {"PKEY": 2, "DwManagerType_PKEY": 2, "StartTime": "11/01/2026 09:10:00"},
            {"PKEY": 3, "DwManagerType_PKEY": 1, "StartTime": "11/01/2026 09:15:30"},
        ],
        "DwManagerTime": [
            {"DwManager_PKEY": 1, "TotalTime": 1234.5},
            {"DwManager_PKEY": 2, "TotalTime": 131.0},
            {"DwManager_PKEY": 3, "TotalTime": 600.0},
        ],
        # Total CPU per rep (Source_PKEY 1-5); Base rep 1 has two Total rows
        # (summed), and the other types are ignored by the summary.
        "PerfEvalGlobal": [
            {"Source_PKEY": 1, "Type": "Total", "CPUTime": 2000.0},
            {"Source_PKEY": 1, "Type": "Total", "CPUTime": 282.0},
            {"Source_PKEY": 1, "Type": "Simulation", "CPUTime": 2000.0},
            {"Source_PKEY": 2, "Type": "Total", "CPUTime": 2470.0},
            {"Source_PKEY": 3, "Type": "Total", "CPUTime": 2751.0},
            {"Source_PKEY": 4, "Type": "Total", "CPUTime": 3167.0},
        ],
        "Side": [{"PKEY": 1, "SideName": "Blue"}, {"PKEY": 2, "SideName": "Red"}],
        "Mission": [{"PKEY": 1, "MissionName": "CAP"}, {"PKEY": 2, "MissionName": "Strike"}],
        "AirCommand": [{"PKEY": 1, "Name": "ACC"}, {"PKEY": 2, "Name": "PACAF"}],
        "AirRefuelCycle": [{"PKEY": 1, "CycleId": 1, "StartTime": 0.0, "EndTime": 12.0}],
        "ARRefuelPool": [{"PKEY": 1, "Name": "PoolA"}],
        "KillerSide": [{"PKEY": 1, "KillerSideName": "Blue"}, {"PKEY": 2, "KillerSideName": "Red"}],
        "KillerAirMunt": [{"PKEY": 1, "KillerAirMuntName": "AIM-120"}, {"PKEY": 2, "KillerAirMuntName": "AIM-9"}],
        # Base 1, Base 3 and Surge 1 shoot; Base 2 failed (left out); Surge 2 never shoots.
        "AirToAirShot": [
            shot(1, side=1, munt=1, time=1.10, shots=2, kills=1),
            shot(1, side=1, munt=2, time=1.50, shots=1, kills=0),
            shot(1, side=2, munt=1, time=2.20, shots=2, kills=1),
            shot(2, side=1, munt=1, time=1.00, shots=9, kills=9),
            shot(3, side=1, munt=1, time=1.30, shots=4, kills=2),
            shot(4, side=2, munt=2, time=1.05, shots=1, kills=1),
        ],
        # Groupings: F-16C is stored twice in Aircraft (both Fighter), MiG-21
        # has no group. Role tables use their own PKEYs and are matched by name.
        "Aircraft": [
            {"PKEY": i, "AircraftName": n}
            for i, n in enumerate(["F-16C", "F-35A", "B-52H", "Su-27", "F-16C", "MiG-21"], 1)
        ],
        "AircraftUserDefined": [
            {"Aircraft_PKEY": i, "AircraftClass": c}
            for i, c in enumerate(["Fighter", "Fighter", "Bomber", "Fighter", "Fighter"], 1)
        ],
        "KillerAircraft": [
            {"PKEY": i, "KillerAircraftName": n} for i, n in enumerate(["F-16C", "F-35A", "Su-27"], 1)
        ],
        "VictimAircraft": [
            {"PKEY": i, "VictimAircraftName": n} for i, n in enumerate(["Su-27", "B-52H", "MiG-21", "F-16C"], 1)
        ],
        "MissionUserDefined": [
            {"Mission_PKEY": 1, "MetaMission": "Air"}, {"Mission_PKEY": 2, "MetaMission": "Ground"},
        ],
        "KillerMission": [{"PKEY": 1, "KillerMissionName": "Strike"}, {"PKEY": 2, "KillerMissionName": "CAP"}],
        "AirToAirShotSummary": [
            a2a(1, killer=1, victim=1, mission=2, shots=2),
            a2a(1, killer=2, victim=3, mission=1, shots=3),
            a2a(1, killer=3, victim=4, mission=2, shots=4),
            a2a(1, killer=1, victim=2, mission=2, shots=5),
            a2a(3, killer=2, victim=1, mission=2, shots=1),
        ],
        "AirDefenseElement": [
            {"PKEY": 1, "AirDefenseElementName": "SA-10 TEL"}, {"PKEY": 2, "AirDefenseElementName": "SA-10 Radar"},
        ],
        "Event": [
            {"PKEY": 1, "EventName": "ARRIVE_IN_THEATER"}, {"PKEY": 2, "EventName": "RECEIVE_SHOT"},
            {"PKEY": 3, "EventName": "REPAIR"},
        ],
        # Changes, not counts. Base 1: TEL 4 -> 2 (two shots at 1.5) -> 3 -> 2,
        # Radar 2 -> 1. Base 3: TEL 4 -> 2. Surge 1: a TEL with no side, 3 -> 2.
        "AirDefenseElementStatus": [
            ade(1, element=1, event=1, time=0.0, delta=4),
            ade(1, element=2, event=1, time=0.0, delta=2),
            ade(1, element=1, event=2, time=1.5, delta=-1),
            ade(1, element=1, event=2, time=1.5, delta=-1),
            ade(1, element=2, event=2, time=2.0, delta=-1),
            ade(1, element=1, event=3, time=3.0, delta=1),
            ade(1, element=1, event=2, time=4.0, delta=-1),
            ade(3, element=1, event=1, time=0.0, delta=4),
            ade(3, element=1, event=2, time=2.0, delta=-2),
            ade(4, element=1, event=1, time=1.0, delta=3, side=None),
            ade(4, element=1, event=2, time=2.0, delta=-1, side=None),
        ],
        "AirRefueling": [
            refuel(1, mission=1, side=1, fuel=100, pct=0.25),
            refuel(1, mission=2, side=1, fuel=50, pct=0.5),
            refuel(2, mission=1, side=2, fuel=250, pct=0.75),
            refuel(3, mission=1, side=1, fuel=10, pct=0.1),
            refuel(4, mission=2, side=2, fuel=40, pct=0.2),
            refuel(5, mission=None, side=1, fuel=5, pct=0.05),
        ],
    }


@pytest.fixture(scope="session")
def schema_mapping() -> Dict[str, Dict[str, str]]:
    return load_schema_mapping()


@pytest.fixture(scope="session")
def sample_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The full schema with sample rows. Read-only: do not modify."""
    return build_sqlite(tmp_path_factory.mktemp("db") / "exp1_dp07.sqlite", sample_rows())


@pytest.fixture(scope="session")
def empty_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The full schema with no rows."""
    return build_sqlite(tmp_path_factory.mktemp("db") / "empty.sqlite")

