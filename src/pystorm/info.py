"""The summary shown when you connect to a database.

Every piece of information is optional: a table that does not exist in this
schema version, or is empty, shows as unknown instead of raising.

Where each piece comes from:

* state of each rep — ``ExcursionStatus`` (one row per rep) joined to
  ``ExcursionState.Name``. The states are the processing stages of a rep;
  a finished rep ends at ``"Keys Complete"``;
* simulated length — ``MAX(Day.Day)``;
* sim CPU time of each rep — ``PerfEvalGlobal.CPUTime`` where ``Type`` is
  ``"Total"`` (seconds; the other types split it into reading input,
  initializing and simulating);
* data-warehouse loading — ``DwManager`` joined to
  ``DwManagerType.ActionName``, with ``DwManager.StartTime`` (text,
  ``mm/dd/yyyy hh:mm:ss``) and ``DwManagerTime.TotalTime`` (seconds). The
  summary totals each action; :attr:`DatabaseInfo.processing` keeps every one.

``DataWarehouseStatus`` is ignored: it is almost always ``"READY"``.

Example output::

    Connected to exp1_dp07 (simdb01:3306)
      Runs           : 2 scenarios, 6 reps
          Base   reps 1-3  Keys Complete 2, Processing Load 1 (reps 2)
          Surge  reps 1-3  Keys Complete 3
      Simulated days : 30
      Sim CPU time   : Base   avg 41m 10s per rep (38m 02s - 45m 51s), 2h 03m 30s total
                     : Surge  avg 52m 47s per rep (49m 15s - 58m 20s), 2h 38m 21s total
      Loading        : Load trans files into data warehouse: 6 times, 2h 03m 26s
                     : Failed load cleanup: 1 time, 2m 11s  <- a load failed
                     : last action started 11/02/2026 14:31:09
      Tables         : 226 fact, 272 dimension, 5 doe, 13 grouping, 49 metadata
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

import pandas as pd

from pystorm.backends.base import Backend
from pystorm.schema import Schema, TableKind

CPU_TYPE = "Total"
"""``PerfEvalGlobal.Type`` holding a rep's whole CPU time."""

RUN_COLUMNS = ["Scenario", "Rep", "State", "HasOutput", "CPUSeconds"]
"""Columns of :attr:`DatabaseInfo.runs`."""


class ProcessingStep(NamedTuple):
    """One data-warehouse action recorded in ``DwManager``.

    Each field is ``None`` when the database does not record it.
    """

    action: Optional[str]
    """What was done, from ``DwManagerType.ActionName``
    (e.g. ``"Load trans files into data warehouse"``)."""
    started: Optional[str]
    """When it started, as stored (text, ``mm/dd/yyyy hh:mm:ss``)."""
    total_time: Optional[float]
    """How long it took, in seconds (``DwManagerTime.TotalTime``)."""


class DatabaseInfo(NamedTuple):
    """Basic facts about one database. ``str()`` gives a readable summary."""

    database: str
    """Database name (for SQLite, the file name without its extension)."""
    location: str
    """Where it lives: ``host:port`` for MariaDB, the file path for SQLite."""
    runs: pd.DataFrame
    """One row per rep: ``Scenario``, ``Rep``, ``State`` (``None`` if not
    recorded), ``HasOutput`` (whether the rep has a ``Source`` row) and
    ``CPUSeconds`` (total sim CPU time, missing (NaN) if not recorded)."""
    sim_days: Optional[int]
    """Simulated length in days (``MAX(Day.Day)``), or ``None`` if unknown."""
    processing: List[ProcessingStep]
    """Data-warehouse actions, oldest first."""
    table_counts: Dict[TableKind, int]
    """Number of tables of each kind."""

    def __str__(self) -> str:
        # One "label : value" line per piece of information; see the module
        # docstring for an example.
        lines = ["Connected to {} ({})".format(self.database, self.location)]
        lines.extend(_runs_lines(self.runs))
        lines.append(_field("Simulated days", "unknown" if self.sim_days is None else str(self.sim_days)))
        lines.extend(_cpu_lines(self.runs))
        lines.extend(_loading_lines(self.processing))
        counts = ", ".join(
            "{} {}".format(self.table_counts.get(kind, 0), kind.value) for kind in TableKind
        )
        lines.append(_field("Tables", counts))
        return "\n".join(lines)


def read_runs(backend: Backend, schema: Schema) -> pd.DataFrame:
    """One row per rep: ``Scenario``, ``Rep``, ``State``, ``HasOutput``, ``CPUSeconds``.

    Used on its own by :mod:`pystorm.runs` to decide which reps to analyze.
    """
    return _Reader(backend, schema).runs()


def collect_info(backend: Backend, schema: Schema) -> DatabaseInfo:
    """Gather a :class:`DatabaseInfo` for a database."""
    reader = _Reader(backend, schema)
    return DatabaseInfo(
        database=backend.database,
        location=backend.location,
        runs=reader.runs(),
        sim_days=reader.sim_days(),
        processing=reader.processing(),
        table_counts=schema.counts(),
    )


class _Reader:
    """Runs the summary queries on one database.

    Every method first checks that the tables and columns it needs exist
    (:meth:`has`), and returns "unknown" (``None`` or empty) if they do not.
    That way a schema from an older or newer sim version still connects.
    """

    def __init__(self, backend: Backend, schema: Schema) -> None:
        self.backend = backend
        self.schema = schema
        # Short name for quoting identifiers, used in every query below.
        self.q = backend.dialect.quote

    def has(self, table: str, *columns: str) -> bool:
        """Whether ``table`` exists and has all of ``columns``."""
        if table not in self.schema:
            return False
        found = self.schema.table(table)
        return all(c in found for c in columns)

    def runs(self) -> pd.DataFrame:
        """Every rep the database knows about, with its state and CPU time.

        A rep can be known from two places, and either can be missing:

        * ``Source`` — the rep wrote output (``HasOutput`` is True);
        * ``ExcursionStatus`` — the rep's processing stage (``State``).

        The two lists are combined with an outer join, so a rep scheduled but
        not yet loaded shows up with ``HasOutput`` False, and a rep with
        output but no status row shows up with ``State`` None. CPU time is
        then added to the reps that have it.
        """
        q = self.q
        parts = []
        if self.has("Source", "Scenario", "Rep"):
            source = self.backend.fetch(
                "SELECT DISTINCT {s}, {r} FROM {t}".format(s=q("Scenario"), r=q("Rep"), t=q("Source"))
            )
            source["HasOutput"] = True
            parts.append(source)
        if self.has("ExcursionStatus", "Scenario", "Rep", "ExcursionState_PKEY") and self.has(
            "ExcursionState", "PKEY", "Name"
        ):
            states = self.backend.fetch(
                "SELECT es.{s}, es.{r}, st.{n} AS {state} "
                "FROM {es} es LEFT JOIN {st} st ON st.{pk} = es.{fk}".format(
                    s=q("Scenario"), r=q("Rep"), n=q("Name"), state=q("State"),
                    es=q("ExcursionStatus"), st=q("ExcursionState"),
                    pk=q("PKEY"), fk=q("ExcursionState_PKEY"),
                )
            )
            parts.append(states)
        if not parts:
            # Neither table exists: no reps can be listed.
            return pd.DataFrame(columns=RUN_COLUMNS)
        runs = parts[0]
        for extra in parts[1:]:
            runs = runs.merge(extra, on=["Scenario", "Rep"], how="outer")
        # Add whichever column the missing table would have provided.
        for column in ("State", "HasOutput"):
            if column not in runs:
                runs[column] = None
        runs["HasOutput"] = runs["HasOutput"].fillna(False).astype(bool)
        # Use None (not NaN) for an unknown state, and text for known ones.
        runs["State"] = [None if pd.isnull(s) else str(s) for s in runs["State"]]
        cpu = self.cpu_seconds()
        if cpu is None:
            runs["CPUSeconds"] = None
        else:
            # A left join: CPU rows for reps not listed above are dropped.
            runs = runs.merge(cpu, on=["Scenario", "Rep"], how="left")
            runs["CPUSeconds"] = [_number(v) for v in runs["CPUSeconds"]]
        runs = runs.sort_values(["Scenario", "Rep"]).reset_index(drop=True)
        return runs[RUN_COLUMNS]

    def cpu_seconds(self) -> Optional[pd.DataFrame]:
        """Total sim CPU seconds per rep (``Scenario``, ``Rep``, ``CPUSeconds``),
        or ``None`` if the tables are missing.

        ``PerfEvalGlobal`` is keyed by ``Source_PKEY``, so ``Source`` is joined
        in for the scenario and rep. The rows are summed in case a rep has
        more than one ``Total`` row.
        """
        if not (self.has("PerfEvalGlobal", "Source_PKEY", "Type", "CPUTime")
                and self.has("Source", "PKEY", "Scenario", "Rep")):
            return None
        q = self.q
        return self.backend.fetch(
            "SELECT s.{sc}, s.{r}, SUM(p.{cpu}) AS {out} "
            "FROM {pe} p JOIN {src} s ON s.{pk} = p.{fk} "
            "WHERE p.{t} = {ph} GROUP BY s.{sc}, s.{r}".format(
                sc=q("Scenario"), r=q("Rep"), cpu=q("CPUTime"), out=q("CPUSeconds"),
                pe=q("PerfEvalGlobal"), src=q("Source"), pk=q("PKEY"), fk=q("Source_PKEY"),
                t=q("Type"), ph=self.backend.dialect.placeholder,
            ),
            [CPU_TYPE],
        )

    def sim_days(self) -> Optional[int]:
        """Simulated length: the last day number in the ``Day`` dimension."""
        if not self.has("Day", "Day"):
            return None
        frame = self.backend.fetch("SELECT MAX({d}) AS m FROM {d}".format(d=self.q("Day")))
        value = frame["m"].iloc[0]
        # MAX of an empty table is NULL.
        return None if pd.isnull(value) else int(value)

    def processing(self) -> List[ProcessingStep]:
        """Data-warehouse actions from ``DwManager``, oldest first.

        ``DwManager`` holds one row per action with its start time. The action
        name (``DwManagerType``) and duration (``DwManagerTime``) live in
        other tables; each is joined in only if it exists, so a missing one
        leaves that field unknown instead of failing.
        """
        if not self.has("DwManager", "PKEY", "DwManagerType_PKEY", "StartTime"):
            return []
        q = self.q
        # Build the query piece by piece: the select list and joins grow with
        # the optional tables that exist.
        select = ["m.{} AS {}".format(q("StartTime"), q("started"))]
        joins = []
        if self.has("DwManagerType", "PKEY", "ActionName"):
            select.append("t.{} AS {}".format(q("ActionName"), q("action")))
            joins.append("LEFT JOIN {} t ON t.{} = m.{}".format(
                q("DwManagerType"), q("PKEY"), q("DwManagerType_PKEY")))
        if self.has("DwManagerTime", "DwManager_PKEY", "TotalTime"):
            select.append("tt.{} AS {}".format(q("TotalTime"), q("total_time")))
            joins.append("LEFT JOIN {} tt ON tt.{} = m.{}".format(
                q("DwManagerTime"), q("DwManager_PKEY"), q("PKEY")))
        # PKEY grows with each new action, so ordering by it gives oldest first.
        frame = self.backend.fetch("SELECT {} FROM {} m {} ORDER BY m.{}".format(
            ", ".join(select), q("DwManager"), " ".join(joins), q("PKEY")))
        # row.get(...) is None for a column that was not selected above.
        return [
            ProcessingStep(
                action=_text(row.get("action")),
                started=_text(row.get("started")),
                total_time=_number(row.get("total_time")),
            )
            for row in frame.to_dict("records")
        ]


def _text(value: Any) -> Optional[str]:
    """A database value as text, or ``None`` if it is missing (None/NaN)."""
    return None if value is None or pd.isnull(value) else str(value)


def _number(value: Any) -> Optional[float]:
    """A database value as a float, or ``None`` if it is missing (None/NaN)."""
    return None if value is None or pd.isnull(value) else float(value)


def _field(label: str, value: str) -> str:
    """One summary line, with labels padded so the colons line up."""
    return "  {:<15}: {}".format(label, value)


def rep_ranges(reps: Sequence[int]) -> str:
    """Compress rep numbers: ``[1, 2, 3, 5]`` → ``"1-3, 5"``."""
    ordered = sorted(set(int(r) for r in reps))
    parts: List[str] = []
    i = 0
    while i < len(ordered):
        # Walk j forward while the numbers stay consecutive; ordered[i..j]
        # is then one run, written "i" alone or "i-j".
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[j] + 1:
            j += 1
        parts.append(str(ordered[i]) if i == j else "{}-{}".format(ordered[i], ordered[j]))
        i = j + 1
    return ", ".join(parts)


def duration(seconds: float) -> str:
    """Format seconds for reading: ``45s``, ``20m 34s``, ``1h 02m 05s``."""
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    # Leave out leading units that are zero.
    if hours:
        return "{}h {:02d}m {:02d}s".format(hours, minutes, secs)
    if minutes:
        return "{}m {:02d}s".format(minutes, secs)
    return "{}s".format(secs)


def _runs_lines(runs: pd.DataFrame) -> List[str]:
    """The "Runs" part of the summary: a total line, then one line per scenario.

    Each scenario line gives its rep numbers, how many reps are in each
    state, and which reps wrote no output.
    """
    if runs.empty:
        return [_field("Runs", "none")]
    # Scenarios in order of first appearance (dict keeps insertion order).
    scenarios = list(dict.fromkeys(runs["Scenario"]))
    lines = [_field("Runs", "{} scenario{}, {} reps".format(
        len(scenarios), "" if len(scenarios) == 1 else "s", len(runs)))]
    # Pad scenario names to the longest one so the columns line up.
    width = max(len(str(s)) for s in scenarios)
    for scenario in scenarios:
        group = runs[runs["Scenario"] == scenario]
        details = _state_summary(group)
        missing = group[~group["HasOutput"]]
        if not missing.empty:
            details.append("no output: reps {}".format(rep_ranges(missing["Rep"])))
        lines.append("      {:<{w}}  reps {}  {}".format(
            str(scenario), rep_ranges(group["Rep"]), "; ".join(details), w=width))
    return lines


def _state_summary(group: pd.DataFrame) -> List[str]:
    """Count the reps of one scenario in each state.

    The most common state is shown as just a count (usually every rep is
    "Keys Complete"). Less common states also name their reps, since those
    are the ones worth looking at: ``"Keys Complete 2, Processing Load 1 (reps 2)"``.
    """
    labels = ["state unknown" if s is None else str(s) for s in group["State"]]
    counts = Counter(labels).most_common()
    parts = ["{} {}".format(counts[0][0], counts[0][1])]
    for label, count in counts[1:]:
        reps = [r for r, lab in zip(group["Rep"], labels) if lab == label]
        parts.append("{} {} (reps {})".format(label, count, rep_ranges(reps)))
    return [", ".join(parts)]


def _cpu_lines(runs: pd.DataFrame) -> List[str]:
    """The "Sim CPU time" part of the summary: one line per scenario with the
    average, range and total CPU time of its reps."""
    known = runs.dropna(subset=["CPUSeconds"]) if len(runs) else runs
    if known.empty:
        return [_field("Sim CPU time", "unknown")]
    scenarios = list(dict.fromkeys(known["Scenario"]))
    width = max(len(str(s)) for s in scenarios)
    lines = []
    for index, scenario in enumerate(scenarios):
        seconds = known.loc[known["Scenario"] == scenario, "CPUSeconds"].astype(float)
        if len(seconds) == 1:
            text = "{} (1 rep)".format(duration(seconds.iloc[0]))
        else:
            text = "avg {} per rep ({} - {}), {} total".format(
                duration(seconds.mean()), duration(seconds.min()),
                duration(seconds.max()), duration(seconds.sum()),
            )
        # Only the first line carries the label; the rest continue the list.
        lines.append(_field("Sim CPU time" if index == 0 else "", "{:<{w}}  {}".format(
            str(scenario), text, w=width)))
    return lines


def _loading_lines(steps: List[ProcessingStep]) -> List[str]:
    """The "Loading" part of the summary: how often each data-warehouse action
    ran and how long it took in total, then when the last action started.

    Actions whose name mentions a failure (``"Failed load cleanup"``) are
    flagged, since they mean a load went wrong.
    """
    if not steps:
        return [_field("Loading", "unknown")]
    # Group the steps by action, in the order each action first appears.
    by_action: Dict[str, List[ProcessingStep]] = {}
    for step in steps:
        by_action.setdefault(step.action or "unknown action", []).append(step)
    texts = []
    for action, group in by_action.items():
        times = [s.total_time for s in group if s.total_time is not None]
        text = "{}: {} time{}, {}".format(
            action, len(group), "" if len(group) == 1 else "s",
            duration(sum(times)) if times else "time unknown",
        )
        if "fail" in action.lower():
            text += "  <- a load failed"
        texts.append(text)
    # Steps are oldest first, so the last one with a start time is the latest.
    started = [s.started for s in steps if s.started]
    if started:
        texts.append("last action started {}".format(started[-1]))
    return [_field("Loading" if i == 0 else "", t) for i, t in enumerate(texts)]
