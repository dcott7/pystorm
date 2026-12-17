"""Load a simulation's input files, as listed in its ``paths.dat``.

Give the ``paths.dat`` file and a grammar for each input file you want::

    inputs = load_inputs("run/paths.dat", {"Car": CAR_GRAMMAR, "Squadron": SQUADRON})
    inputs["Car"]            # parsed the first time it is used, then kept
    inputs.paths["Car"]      # the full path it was read from

Names are matched to ``paths.dat`` ignoring letter case. Simulation versions
include and exclude different files, so neither side has to cover the other:

* a grammar whose name is not in ``paths.dat`` is listed in
  :attr:`InputFiles.missing` (that version does not have the file);
* a ``paths.dat`` name with no grammar is listed in
  :attr:`InputFiles.unparsed`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Union

from pystorm._parser.cache import CacheOption
from pystorm._parser.grammar import Grammar, Rule
from pystorm._parser.parser import parse_paths
from pystorm.errors import UnknownNameError, close_matches

Parser = Union[Rule, Grammar]
"""A grammar for one input file: a :class:`Grammar` or a single rule."""


class InputFiles(Mapping[str, Any]):
    """The input files of one simulation run, each parsed the first time it is used.

    It is a read-only dict of ``{name: parse result}`` whose keys are the
    names that have both a grammar and an entry in ``paths.dat``. Iterating
    over the values or items parses every file.

    Attributes:
        paths: ``{name: full path}`` of every file that can be loaded.
        missing: Names with a grammar but no entry in ``paths.dat``.
        unparsed: ``paths.dat`` names that have no grammar.
    """

    def __init__(
        self,
        paths: Dict[str, Path],
        grammars: Mapping[str, Parser],
        encoding: str,
        cache: CacheOption,
    ) -> None:
        by_lower = {name.lower(): name for name in paths}
        self.paths: Dict[str, Path] = {}
        self.missing: List[str] = []
        for name in grammars:
            listed = name if name in paths else by_lower.get(name.lower())
            if listed is None:
                self.missing.append(name)
            else:
                self.paths[name] = paths[listed]
        used = {name.lower() for name in self.paths}
        self.unparsed: List[str] = sorted(n for n in paths if n.lower() not in used)
        self._grammars = grammars
        self._encoding = encoding
        self._cache = cache
        self._results: Dict[str, Any] = {}

    def __getitem__(self, name: str) -> Any:
        if name not in self._results:
            if name not in self.paths:
                raise self._unknown(name)
            self._results[name] = self._grammars[name].parse_file(
                self.paths[name], self._encoding, self._cache
            )
        return self._results[name]

    def _unknown(self, name: str) -> UnknownNameError:
        if name in self.missing:
            return UnknownNameError(name, "input file", hint="it is not listed in paths.dat")
        return UnknownNameError(name, "input file", close_matches(name, self.paths))

    def __iter__(self) -> Iterator[str]:
        return iter(self.paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __repr__(self) -> str:
        return "InputFiles({}, parsed: {})".format(sorted(self.paths), sorted(self._results))


def load_inputs(
    paths_file: Union[str, Path],
    grammars: Mapping[str, Parser],
    base: Union[str, Path, None] = None,
    encoding: str = "utf-8",
    cache: CacheOption = False,
) -> InputFiles:
    """Find a run's input files through its ``paths.dat``.

    Nothing is parsed until it is used; see :class:`InputFiles`.

    Args:
        paths_file: The run's ``paths.dat``.
        grammars: ``{name: grammar}`` for the files to load, named as in
            ``paths.dat`` (letter case does not matter).
        base: The folder relative paths start from; defaults to the folder
            holding ``paths.dat`` (see :func:`parse_paths`).
        encoding: The text encoding of the input files.
        cache: Reuse earlier parse results: True for the default cache
            folder, or a folder. See :mod:`pystorm._parser.cache`.

    Raises:
        ParseError: If ``paths.dat`` cannot be read.
    """
    return InputFiles(parse_paths(paths_file, base), grammars, encoding, cache)
