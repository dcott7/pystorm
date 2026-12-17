"""Exceptions raised by pystorm."""

from __future__ import annotations

import difflib
from typing import Dict, Iterable, List, Sequence


class PystormError(Exception):
    """Base class for every error pystorm raises on purpose."""


class UnknownNameError(PystormError, KeyError):
    """A table or column name does not exist.

    Attributes:
        name: The name that was asked for.
        kind: What kind of name it is, e.g. ``"table"`` or ``"column"``.
        suggestions: Existing names that look similar, best match first.
    """

    def __init__(
        self, name: str, kind: str, suggestions: Sequence[str] = (), where: str = "", hint: str = ""
    ) -> None:
        self.name = name
        self.kind = kind
        self.suggestions: List[str] = list(suggestions)
        message = "no {} named {!r}{}".format(kind, name, " in " + where if where else "")
        if self.suggestions:
            message += ". Did you mean {}?".format(
                " or ".join(repr(s) for s in self.suggestions)
            )
        if hint:
            message += " ({})".format(hint)
        super().__init__(message)

    def __str__(self) -> str:
        # KeyError.__str__ would wrap the message in quotes.
        return str(self.args[0])


class UnknownTableError(UnknownNameError):
    """A table name does not exist in the database schema."""

    def __init__(self, name: str, suggestions: Sequence[str] = ()) -> None:
        super().__init__(name, "table", suggestions)


class InvalidFilterError(PystormError, ValueError):
    """A filter cannot work: wrong type, or a value that does not exist.

    Attributes:
        column: The result column the filter is on.
        value: The offending value.
        suggestions: Existing values that look similar, best match first.
    """

    def __init__(self, column: str, value: object, reason: str, suggestions: Sequence[str] = ()) -> None:
        self.column = column
        self.value = value
        self.suggestions: List[str] = list(suggestions)
        message = "filter on {}: {}".format(column, reason)
        if self.suggestions:
            message += ". Did you mean {}?".format(" or ".join(repr(s) for s in self.suggestions))
        super().__init__(message)


class InvalidQueryError(PystormError, ValueError):
    """A query is not possible, e.g. summing a text column."""


class GroupingMissingError(PystormError):
    """A query asks for groupings that a database does not have.

    Grouping tables (``<Dim>UserDefined``) are made in the sim GUI, and a sim
    rerun empties them.
    """


class SchemaMismatchError(PystormError):
    """Databases in a set differ in a table or column a query uses.

    Attributes:
        differences: One line per difference.
    """

    def __init__(self, message: str, differences: Sequence[str]) -> None:
        super().__init__(message)
        self.differences: List[str] = list(differences)


class SchemaMismatchWarning(UserWarning):
    """Issued instead of :class:`SchemaMismatchError` when ``on_mismatch="warn"``.

    Silence it with ``warnings.simplefilter("ignore", SchemaMismatchWarning)``
    or use ``on_mismatch="ignore"``.
    """


class NoDataError(PystormError):
    """A query or plot found no rows to work with."""


class IncompleteRepsWarning(UserWarning):
    """Some reps were left out because they did not complete."""


def close_matches(name: str, candidates: Iterable[str], n: int = 3) -> List[str]:
    """Return up to ``n`` candidates that look like ``name``, best first.

    Matching ignores case, so ``"flightstatus"`` finds ``"FlightStatus"``.
    """
    by_lower: Dict[str, str] = {}
    for candidate in candidates:
        by_lower.setdefault(candidate.lower(), candidate)
    found = difflib.get_close_matches(name.lower(), list(by_lower), n=n, cutoff=0.6)
    return [by_lower[f] for f in found]
