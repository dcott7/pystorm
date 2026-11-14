"""Which reps an analysis uses.

A rep is used when it wrote output (it has a ``Source`` row) and its
recorded state is a "complete" state, or no state is recorded for it. Other
reps (failed, still running...) are left out, with an
:class:`~pystorm.errors.IncompleteRepsWarning`.

The states come from ``ExcursionState``. They are the processing stages a rep
goes through (``Scheduled``, ``Processing Load``, ``Load Complete``,
``Processing Consolidate``, ``Consolidate Complete``, ``Processing Keys``,
``Keys Complete``); only the last one means the rep is finished.
"""

from __future__ import annotations

import warnings
from typing import List, NamedTuple, Union

import pandas as pd

from pystorm.database import Database
from pystorm.dbset import DatabaseSet
from pystorm.errors import IncompleteRepsWarning
from pystorm.info import read_runs
from pystorm.query import DATABASE_COLUMN

COMPLETE_STATES = frozenset({"Keys Complete"})
"""``ExcursionState`` names that mean a rep finished normally."""

RUN_KEY = [DATABASE_COLUMN, "Scenario", "Rep"]
MAX_LISTED = 10

Source = Union[Database, DatabaseSet]
"""One database or a set of databases."""


def databases_of(source: Source) -> List[Database]:
    """The databases behind ``source``."""
    return [source] if isinstance(source, Database) else list(source)


class RunSelection(NamedTuple):
    """Reps to use and reps left out."""

    used: pd.DataFrame
    """``Database``, ``Scenario``, ``Rep`` of every usable rep."""
    excluded: pd.DataFrame
    """``Database``, ``Scenario``, ``Rep``, ``State``, ``HasOutput`` of the others."""


def select_runs(source: Source) -> RunSelection:
    """Split the reps of ``source`` into usable and left out."""
    frames = []
    for db in databases_of(source):
        runs = read_runs(db.backend, db.schema)
        runs.insert(0, DATABASE_COLUMN, db.name)
        frames.append(runs)
    runs = pd.concat(frames, ignore_index=True, sort=False)
    ok = runs["HasOutput"].astype(bool) & runs["State"].map(lambda s: s is None or s in COMPLETE_STATES)
    used = runs[ok][RUN_KEY].reset_index(drop=True)
    excluded = runs[~ok].reset_index(drop=True)
    return RunSelection(used, excluded)


def warn_excluded(excluded: pd.DataFrame, stacklevel: int = 3) -> None:
    """Issue an :class:`IncompleteRepsWarning` naming the reps left out."""
    if excluded.empty:
        return
    labels = []
    for row in excluded.itertuples(index=False):
        reason = "no output" if not row.HasOutput else str(row.State)
        labels.append("{} {} rep {} ({})".format(row.Database, row.Scenario, row.Rep, reason))
    more = len(labels) - MAX_LISTED
    message = "Leaving out {} rep{} that did not complete: {}{}".format(
        len(labels), "" if len(labels) == 1 else "s", ", ".join(labels[:MAX_LISTED]),
        ", and {} more".format(more) if more > 0 else "",
    )
    warnings.warn(IncompleteRepsWarning(message), stacklevel=stacklevel)
