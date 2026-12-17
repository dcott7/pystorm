"""Remember parse results on disk, so reading the same file again is fast.

A 3-million-line input file takes about ten seconds to parse and well under
a second to load back from the cache. Caching is off unless asked for::

    CAR_FILE.parse_file("car.dat", cache=True)          # default cache folder
    CAR_FILE.parse_file("car.dat", cache="/scratch/c")  # a folder of your own

A result is reused only when both the file's contents and the grammar are
exactly the same as when it was saved. The grammar is compared by its
structure: every rule, word, field name and option, and the code of every
``.map`` function. Changing any of them, or the pystorm or Python version,
parses the file again. (A ``.map`` function that reads a variable from outside
itself is compared by that variable's ``repr``; one whose ``repr`` differs
on every run is never served from the cache, which is safe but slow.)

The default folder is ``~/.cache/pystorm/parsed``, or ``$PYSTORM_CACHE_DIR``
when that is set. Old entries are not removed automatically; use
:func:`clear_cache`.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import sys
import tempfile
import warnings
from enum import Enum
from pathlib import Path
from types import CodeType
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from pystorm._parser.grammar import Rule

CacheOption = Union[bool, str, Path]
"""``False`` (no cache), ``True`` (the default folder) or a folder."""

_SUFFIX = ".pystorm-parse"
# Attributes that are worked out while parsing, not part of what a rule means.
_DERIVED = frozenset({"_kind", "_kinds", "_by_pair", "_prefixes", "_checked", "_visiting", "grammar"})


def default_cache_dir() -> Path:
    """``$PYSTORM_CACHE_DIR`` if set, else ``~/.cache/pystorm/parsed``."""
    folder = os.environ.get("PYSTORM_CACHE_DIR")
    return Path(folder) if folder else Path.home() / ".cache" / "pystorm" / "parsed"


def _cache_dir(cache: CacheOption) -> Optional[Path]:
    if cache is False:
        return None
    return default_cache_dir() if cache is True else Path(cache)


def _code(code: CodeType) -> str:
    consts = tuple(_code(c) if isinstance(c, CodeType) else repr(c) for c in code.co_consts)
    return repr((code.co_code, consts, code.co_names))


def _function(fn: Callable[..., Any], index: Dict[int, int]) -> str:
    code = getattr(fn, "__code__", None)
    if code is None:  # a builtin or class such as len, dict or int
        return "{}.{}".format(getattr(fn, "__module__", ""), getattr(fn, "__qualname__", repr(fn)))
    cells = [_value(cell.cell_contents, index) for cell in fn.__closure__ or ()]
    return "fn({},{})".format(_code(code), ",".join(cells))


def _value(value: Any, index: Dict[int, int]) -> str:
    if isinstance(value, Rule):
        return "#{}".format(index[id(value)]) if id(value) in index else repr(value)
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, (list, tuple)):
        return "[{}]".format(",".join(_value(v, index) for v in value))
    if isinstance(value, (set, frozenset)):
        return "{{{}}}".format(",".join(sorted(_value(v, index) for v in value)))
    if isinstance(value, dict):
        return "{{{}}}".format(
            ",".join(sorted("{}:{}".format(repr(k), _value(v, index)) for k, v in value.items()))
        )
    if callable(value):
        return _function(value, index)
    return repr(value)


def fingerprint(roots: Sequence[Tuple[str, Rule]]) -> str:
    """A hash of everything that decides what the rules produce.

    Args:
        roots: The named rules to start from, such as a grammar's rules.
    """
    # Number every rule reachable from the roots, in a fixed order.
    order: List[Rule] = []
    index: Dict[int, int] = {}
    stack = [rule for _, rule in reversed(roots)]
    while stack:
        rule = stack.pop()
        if id(rule) not in index:
            index[id(rule)] = len(order)
            order.append(rule)
            stack.extend(reversed(rule._children()))
    lines = ["{}={}".format(name, _value(rule, index)) for name, rule in roots]
    for rule in order:
        attrs = sorted((k, v) for k, v in vars(rule).items() if k not in _DERIVED)
        lines.append(
            "{}({})".format(
                type(rule).__name__, ",".join("{}={}".format(k, _value(v, index)) for k, v in attrs)
            )
        )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def parse_cached(
    parse: Callable[[str, str], Any],
    roots: Sequence[Tuple[str, Rule]],
    path: Union[str, Path],
    encoding: str,
    cache: CacheOption,
) -> Any:
    """Parse the file at ``path`` with ``parse(text, source)``, using the cache.

    Args:
        parse: Parses a text; ``source`` is the file name for errors.
        roots: The rules ``parse`` uses, for :func:`fingerprint`.
        path: The file.
        encoding: Its text encoding.
        cache: See :data:`CacheOption`.
    """
    path = Path(path)
    data = path.read_bytes()
    folder = _cache_dir(cache)
    if folder is None:
        return parse(data.decode(encoding), str(path))
    from pystorm import __version__

    key = hashlib.sha256()
    for part in (
        __version__,
        "{}.{}".format(*sys.version_info[:2]),
        encoding,
        fingerprint(roots),
        hashlib.sha256(data).hexdigest(),
    ):
        key.update(part.encode() + b"\0")
    entry = folder / (key.hexdigest() + _SUFFIX)
    try:
        with entry.open("rb") as file:
            return pickle.load(file)
    except Exception:  # not saved yet, or damaged: parse again and (re)save
        pass
    result = parse(data.decode(encoding), str(path))
    _save(entry, result)
    return result


def _save(entry: Path, result: Any) -> None:
    try:
        entry.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file and rename, so a reader never sees half a file.
        handle, temporary = tempfile.mkstemp(dir=str(entry.parent), suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as file:
                pickle.dump(result, file, protocol=4)
            os.replace(temporary, str(entry))
        except BaseException:
            os.unlink(temporary)
            raise
    except Exception as error:  # a full disk or an unpicklable result must not break parsing
        warnings.warn("could not save the parse result to the cache: {}".format(error))


def clear_cache(cache: CacheOption = True) -> int:
    """Delete every saved parse result in the cache folder.

    Args:
        cache: The folder, or True for the default one.

    Returns:
        How many results were deleted.
    """
    folder = _cache_dir(cache)
    if folder is None or not folder.is_dir():
        return 0
    removed = 0
    for entry in folder.glob("*" + _SUFFIX):
        entry.unlink()
        removed += 1
    return removed
