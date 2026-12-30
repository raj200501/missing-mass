"""Input layer: JSON Lines loaders, adapters and a writer for runs of records.

Two JSON Lines layouts are understood (UTF-8, one JSON object per line, blank
lines ignored):

``per-run``
    One file per run.  Every line is an entity record, the run identifier is
    the file stem and the run order is the order in which the files are given.
``long``
    One record per run and entity, each carrying a ``run`` field.  Several
    files are read as if concatenated; the run order is the order of first
    appearance of each run identifier.

The loaders only parse and validate.  They do not decide which records refer
to the same entity; that is the task of entity resolution, which consumes the
:class:`~missing_mass.records.Run` objects produced here.  The estimators
downstream assume that every run that was executed is present in the input,
including runs that returned nothing, so empty runs are representable in both
layouts and are never dropped silently.

The full input schema is documented in ``docs/SCHEMA.md``.
"""

from __future__ import annotations

import http.client
import json
import math
import numbers
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from missing_mass.core import MissingMassError
from missing_mass.records import Record, Run

__all__ = [
    "FINDALL_STATUSES",
    "InputError",
    "Issue",
    "LoadResult",
    "fetch_findall_result",
    "load_runs",
    "runs_from_findall",
    "runs_from_keys",
    "write_run_files",
    "write_runs",
]

FINDALL_STATUSES: tuple[str, ...] = ("generated", "matched", "unmatched", "discarded")
"""The values of ``match_status`` documented for FindAll candidates."""

_LAYOUTS = ("auto", "per-run", "long")
_ADAPTERS = ("generic", "findall")
_CANONICAL_FIELDS = ("id", "name", "url", "domain", "location", "count", "run", "run_cost")
_ENTITY_FIELDS = ("id", "name", "url", "domain", "location", "count")
# Largest accepted multiplicity: counts are stored in 64-bit integer arrays
# downstream, so a larger value is refused here instead of overflowing there.
_MAX_COUNT = 2**63 - 1

_API_KEY_ENV = "PARALLEL_API_KEY"
_BASE_URL_ENV = "MISSING_MASS_FINDALL_BASE_URL"
_DEFAULT_BASE_URL = "https://api.parallel.ai"


class InputError(MissingMassError):
    """The input is unusable, or a problem was found while ``strict=True``."""


@dataclass(frozen=True)
class Issue:
    """A problem found while reading input.

    Attributes
    ----------
    path
        The file the problem was found in.  For in-memory input it is a
        description such as ``"results[2]"``.
    line
        1-based line number, or 0 when the problem is not tied to one line
        (a whole JSON document, or in-memory input).
    message
        Human-readable description of the problem.
    """

    path: str
    line: int
    message: str


@dataclass(frozen=True)
class LoadResult:
    """The outcome of :func:`load_runs`.

    Attributes
    ----------
    runs
        The runs in run order.
    issues
        Every problem found, in reading order.  Empty when the input is clean.
    n_records
        Number of entity records accepted, summed over all runs (the sum of
        ``len(run.records)``; multiplicities in ``Record.count`` are not
        expanded).
    n_skipped
        Number of input units dropped because they were malformed: lines for
        the generic adapter; candidates and whole result objects for the
        ``findall`` adapter.  Candidates left out by the status filter are not
        counted.  Every skipped unit has an entry in ``issues``; an issue that
        does not drop anything (a conflicting ``run_cost``, say) is not
        counted here.
    """

    runs: tuple[Run, ...]
    issues: tuple[Issue, ...]
    n_records: int
    n_skipped: int


class _Reject(Exception):
    """Internal: the current record is malformed and has to be skipped."""


class _Sink:
    """Collects issues, or raises on the first one in strict mode."""

    def __init__(self, strict: bool) -> None:
        self.strict = strict
        self.issues: list[Issue] = []
        self.n_skipped = 0

    def warn(self, path: str, line: int, message: str) -> None:
        if self.strict:
            raise InputError(f"{path}:{line}: {message}")
        self.issues.append(Issue(path=path, line=line, message=message))

    def skip(self, path: str, line: int, message: str) -> None:
        self.n_skipped += 1
        self.warn(path, line, message)


@dataclass
class _RunBuilder:
    run_id: str
    records: list[Record] = field(default_factory=list)
    cost: float | None = None

    def build(self) -> Run:
        return Run(run_id=self.run_id, records=tuple(self.records), cost=self.cost)


# --------------------------------------------------------------------------- #
# Value parsing
# --------------------------------------------------------------------------- #


def _type_name(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _clean_text(value: object, name: str) -> str | None:
    """Return a stripped non-empty string, ``None`` for null or blank text."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise _Reject(f"field {name!r} must be a string, got {_type_name(value)}")
    text = value.strip()
    return text or None


def _clean_key(value: object, name: str) -> str | None:
    """Parse an identifier: a non-blank string or an integer."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise _Reject(f"field {name!r} must be a string or an integer, got boolean")
    if isinstance(value, numbers.Integral):
        try:
            return str(int(value))
        except ValueError:
            raise _Reject(f"field {name!r} is an integer with too many digits") from None
    if isinstance(value, str):
        return value.strip() or None
    raise _Reject(f"field {name!r} must be a string or an integer, got {_type_name(value)}")


def _clean_count(value: object, name: str) -> int:
    """Parse a multiplicity: an integer in ``1 .. 2**63 - 1`` (integral floats pass)."""
    if value is None:
        return 1
    if isinstance(value, bool):
        raise _Reject(f"bad {name}: expected a positive integer, got boolean")
    if isinstance(value, float):
        if not math.isfinite(value) or value != math.floor(value):
            raise _Reject(f"bad {name}: expected a positive integer, got {value!r}")
        value = int(value)
    if not isinstance(value, numbers.Integral):
        raise _Reject(f"bad {name}: expected a positive integer, got {_type_name(value)}")
    count = int(value)
    if abs(count) > _MAX_COUNT:
        raise _Reject(f"bad {name}: outside the supported range 1 to 2**63 - 1")
    if count < 1:
        raise _Reject(f"bad {name}: expected a positive integer, got {count}")
    return count


def _clean_cost(value: object, name: str) -> float | None:
    """Parse a run cost: a finite non-negative number, or ``None`` for null."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise _Reject(f"bad {name}: expected a non-negative number, got {_type_name(value)}")
    try:
        cost = float(value)
    except OverflowError:
        raise _Reject(f"bad {name}: the value is too large") from None
    if not math.isfinite(cost) or cost < 0.0:
        raise _Reject(f"bad {name}: expected a finite non-negative number, got {cost!r}")
    return cost + 0.0  # turns a negative zero into a plain zero


def _resolve_field_map(field_map: Mapping[str, str] | None) -> dict[str, str]:
    names = {canonical: canonical for canonical in _CANONICAL_FIELDS}
    if field_map is None:
        return names
    if not isinstance(field_map, Mapping):
        raise InputError("field_map must be a mapping from schema field to input field name")
    for canonical, source in field_map.items():
        if canonical not in names:
            raise InputError(
                f"unknown field_map key {canonical!r}; expected one of {', '.join(names)}"
            )
        if not isinstance(source, str) or not source:
            raise InputError(f"field_map[{canonical!r}] must be a non-empty string")
        names[canonical] = source
    return names


def _check_statuses(include_statuses: Sequence[str]) -> frozenset[str]:
    statuses: tuple[object, ...]
    if isinstance(include_statuses, str):
        statuses = (include_statuses,)
    else:
        try:
            statuses = tuple(include_statuses)
        except TypeError:
            raise InputError("include_statuses must be a sequence of match statuses") from None
    unknown = [status for status in statuses if status not in FINDALL_STATUSES]
    if unknown:
        raise InputError(
            f"unknown match status {unknown[0]!r}; expected a subset of "
            f"{', '.join(FINDALL_STATUSES)}"
        )
    return frozenset(status for status in statuses if isinstance(status, str))


# --------------------------------------------------------------------------- #
# Generic JSON Lines adapter
# --------------------------------------------------------------------------- #


def _open_binary(path: Path) -> Any:
    try:
        return path.open("rb")
    except FileNotFoundError:
        raise InputError(f"{path}: file not found") from None
    except IsADirectoryError:
        raise InputError(f"{path}: is a directory, expected a file") from None
    except OSError as exc:
        raise InputError(f"{path}: cannot be read ({exc.strerror or type(exc).__name__})") from exc
    except ValueError:
        # For example a path with an embedded null character.
        raise InputError(f"{str(path)!r}: not a usable file path") from None


def _json_objects(path: Path, sink: _Sink) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(line number, object)`` for every well-formed line of a file.

    The file is streamed in binary mode and decoded one line at a time, so a
    damaged line costs that line only and memory use is bounded by the longest
    line.
    """
    name = str(path)
    with _open_binary(path) as handle:
        try:
            for number, raw in enumerate(handle, start=1):
                if number == 1 and raw.startswith(b"\xef\xbb\xbf"):
                    raw = raw[3:]
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    value = json.loads(raw.decode("utf-8"))
                except UnicodeDecodeError:
                    sink.skip(name, number, "line is not valid UTF-8")
                    continue
                except json.JSONDecodeError as exc:
                    sink.skip(name, number, f"invalid JSON: {exc.msg} (column {exc.colno})")
                    continue
                except (RecursionError, ValueError):
                    sink.skip(name, number, "invalid JSON: the value cannot be parsed")
                    continue
                if not isinstance(value, dict):
                    sink.skip(name, number, f"expected a JSON object, got {_type_name(value)}")
                    continue
                yield number, value
        except OSError as exc:
            raise InputError(
                f"{name}: cannot be read ({exc.strerror or type(exc).__name__})"
            ) from exc


def _entity_record(obj: Mapping[str, Any], names: Mapping[str, str]) -> Record:
    key = _clean_key(obj.get(names["id"]), names["id"])
    name = _clean_text(obj.get(names["name"]), names["name"])
    url = _clean_text(obj.get(names["url"]), names["url"])
    if url is None:
        url = _clean_text(obj.get(names["domain"]), names["domain"])
    location = _clean_text(obj.get(names["location"]), names["location"])
    if key is None and name is None and url is None:
        raise _Reject(
            "no usable identifier: need a non-empty "
            f"{names['id']!r}, {names['name']!r} or {names['url']!r}"
        )
    count = _clean_count(obj.get(names["count"]), names["count"])
    return Record(id=key, name=name, url=url, location=location, count=count)


def _load_generic(
    paths: Sequence[Path], layout: str, names: Mapping[str, str], sink: _Sink
) -> list[_RunBuilder]:
    builders: dict[str, _RunBuilder] = {}
    stems: dict[str, Path] = {}

    def declare(run_id: str) -> _RunBuilder:
        builder = builders.get(run_id)
        if builder is None:
            builder = builders[run_id] = _RunBuilder(run_id)
        return builder

    def declare_file_run(path: Path) -> str:
        run_id = path.stem or path.name
        if run_id in stems:
            raise InputError(
                f"{path}: duplicate run id {run_id!r}; the per-run layout takes the run id "
                f"from the file stem, which is already used by {stems[run_id]}"
            )
        if run_id in builders:
            raise InputError(
                f"{path}: duplicate run id {run_id!r}; the per-run layout takes the run id "
                "from the file stem, which is already used by a run of a long-layout file"
            )
        stems[run_id] = path
        declare(run_id)
        return run_id

    for path in paths:
        name = str(path)
        file_layout = None if layout == "auto" else layout
        file_run: str | None = None
        for number, obj in _json_objects(path, sink):
            run_value = obj.get(names["run"])
            if file_layout is None:
                file_layout = "per-run" if run_value is None else "long"
            elif layout == "auto" and (file_layout == "long") != (run_value is not None):
                other = "per-run" if file_layout == "long" else "long"
                raise InputError(
                    f"{name}:{number}: the file mixes layouts: it started as {file_layout} "
                    f"but this record is {other} "
                    f"(field {names['run']!r} must be on every record or on none)"
                )
            if file_layout == "per-run" and file_run is None:
                file_run = declare_file_run(path)
            try:
                if file_layout == "long":
                    run_id = _clean_key(run_value, names["run"])
                    if run_id is None:
                        raise _Reject(f"missing or empty {names['run']!r} field")
                    if run_id in stems:
                        raise InputError(
                            f"{name}:{number}: duplicate run id {run_id!r}; it is already "
                            f"used by the per-run file {stems[run_id]}"
                        )
                else:
                    assert file_run is not None
                    run_id = file_run
                has_cost = names["run_cost"] in obj
                cost = _clean_cost(obj.get(names["run_cost"]), names["run_cost"])
                is_entity = any(obj.get(names[key]) is not None for key in _ENTITY_FIELDS)
                if not is_entity and not has_cost:
                    raise _Reject(
                        "no usable identifier: need a non-empty "
                        f"{names['id']!r}, {names['name']!r} or {names['url']!r}"
                    )
                record = _entity_record(obj, names) if is_entity else None
            except _Reject as exc:
                sink.skip(name, number, str(exc))
                continue
            builder = declare(run_id)
            if cost is not None:
                if builder.cost is None:
                    builder.cost = cost
                elif builder.cost != cost:
                    sink.warn(
                        name,
                        number,
                        f"conflicting {names['run_cost']!r} for run {run_id!r}: "
                        f"keeping {builder.cost!r}, ignoring {cost!r}",
                    )
            if record is not None:
                builder.records.append(record)
        if file_run is None and file_layout != "long":
            # No usable line at all: in the per-run layout the file still
            # declares that its run took place and returned nothing.
            declare_file_run(path)
    return list(builders.values())


# --------------------------------------------------------------------------- #
# FindAll adapter
# --------------------------------------------------------------------------- #


def _findall_run(
    result: object,
    ordinal: int,
    include: frozenset[str],
    costs: Mapping[str, float] | None,
    sink: _Sink,
    path: str,
    line: int,
    seen: set[str],
) -> Run | None:
    """Convert one FindAll result object; ``None`` when it is not usable."""
    if not isinstance(result, Mapping):
        sink.skip(path, line, f"expected a FindAll result object, got {_type_name(result)}")
        return None
    candidates = result.get("candidates")
    if not isinstance(candidates, (list, tuple)):
        sink.skip(path, line, "not a FindAll result: required field 'candidates' is not an array")
        return None

    run_info = result.get("run")
    findall_id: str | None = None
    if isinstance(run_info, Mapping):
        raw_id = run_info.get("findall_id")
        if isinstance(raw_id, str) and raw_id.strip():
            findall_id = raw_id.strip()
    else:
        run_info = {}
    run_id = findall_id if findall_id is not None else f"run{ordinal}"
    if findall_id is None:
        sink.warn(path, line, f"missing 'run.findall_id'; using run id {run_id!r}")
    if run_id in seen:
        suffix = 2
        while f"{run_id}#{suffix}" in seen:
            suffix += 1
        unique = f"{run_id}#{suffix}"
        sink.warn(path, line, f"duplicate run id {run_id!r}; renamed to {unique!r}")
        run_id = unique
    seen.add(run_id)

    status = run_info.get("status")
    if isinstance(status, Mapping) and status.get("is_active") is True:
        sink.warn(path, line, f"run {run_id!r} is still active; its candidate list is incomplete")

    cost: float | None = None
    try:
        if costs is not None and findall_id is not None and findall_id in costs:
            cost = _clean_cost(costs[findall_id], f"costs[{findall_id!r}]")
        else:
            metadata = run_info.get("metadata")
            if isinstance(metadata, Mapping):
                cost = _clean_cost(metadata.get("cost"), "run.metadata.cost")
    except _Reject as exc:
        sink.warn(path, line, f"{exc}; the cost of run {run_id!r} is treated as unknown")

    records: list[Record] = []
    for index, candidate in enumerate(candidates):
        where = f"candidates[{index}]"
        if not isinstance(candidate, Mapping):
            sink.skip(path, line, f"{where}: expected an object, got {_type_name(candidate)}")
            continue
        status_value = candidate.get("match_status")
        if not isinstance(status_value, str) or status_value not in FINDALL_STATUSES:
            sink.skip(path, line, f"{where}: unknown match_status {status_value!r}")
            continue
        if status_value not in include:
            continue
        try:
            name = _clean_text(candidate.get("name"), "name")
            url = _clean_text(candidate.get("url"), "url")
        except _Reject as exc:
            sink.skip(path, line, f"{where}: {exc}")
            continue
        if name is None and url is None:
            sink.skip(path, line, f"{where}: no usable identifier: need a non-empty name or url")
            continue
        records.append(Record(name=name, url=url))
    return Run(run_id=run_id, records=tuple(records), cost=cost)


def runs_from_findall(
    results: Sequence[Mapping[str, Any]],
    *,
    include_statuses: Sequence[str] = ("matched",),
    costs: Mapping[str, float] | None = None,
) -> tuple[tuple[Run, ...], tuple[Issue, ...]]:
    """Convert recorded FindAll result objects into runs.

    Each element of ``results`` is the JSON body of the result endpoint of the
    Parallel FindAll API, ``{"run": {...}, "candidates": [...]}``.  One
    :class:`~missing_mass.records.Run` is produced per result:

    * ``run_id`` is ``run.findall_id``; when it is absent the fallback is
      ``"run<n>"`` with ``n`` the 1-based position, and an issue is reported.
    * Every candidate whose ``match_status`` is in ``include_statuses``
      becomes ``Record(name=candidate["name"], url=candidate["url"])``.
    * ``cost`` is ``costs[findall_id]`` when given, else a numeric
      ``run.metadata["cost"]``, else ``None``.

    ``candidate_id`` is generated afresh for every run, so it does not identify
    the same entity in two runs.  Using it as ``Record.id`` would make every
    run disjoint from every other and the overlap, on which all estimates
    rest, would vanish.  Identity across runs therefore comes from the URL and
    the name, and is decided by entity resolution.

    Parameters
    ----------
    results
        Result objects, in run order.  A single result object is accepted in
        place of a one-element sequence.
    include_statuses
        The ``match_status`` values to keep; a subset of
        :data:`FINDALL_STATUSES`.  The default keeps the candidates the API
        confirmed against the match conditions, which is the population whose
        size is usually wanted.
    costs
        Optional cost per ``findall_id``; takes precedence over the metadata.

    Returns
    -------
    tuple
        ``(runs, issues)``.  A result without a ``candidates`` array is left
        out and reported, because it cannot be told apart from a run that was
        never recorded.  Issues have ``line == 0`` and ``path == "results[i]"``
        with ``i`` the 0-based position.

    Raises
    ------
    InputError
        If ``include_statuses`` contains an unknown status.
    """
    include = _check_statuses(include_statuses)
    given: object = results
    if isinstance(given, (str, bytes)) or not isinstance(given, Iterable):
        raise InputError("results must be a sequence of FindAll result objects")
    if costs is not None and not isinstance(costs, Mapping):
        raise InputError("costs must be a mapping from findall_id to cost")
    # A single result object is accepted in place of a one-element sequence.
    items: Iterable[object] = [given] if isinstance(given, Mapping) else given
    sink = _Sink(strict=False)
    seen: set[str] = set()
    runs: list[Run] = []
    for index, result in enumerate(items):
        run = _findall_run(result, index + 1, include, costs, sink, f"results[{index}]", 0, seen)
        if run is not None:
            runs.append(run)
    return tuple(runs), tuple(sink.issues)


def _findall_documents(path: Path, sink: _Sink) -> Iterator[tuple[int, object]]:
    """Yield ``(line, result)`` from one JSON document or from JSON Lines.

    A file that parses as a single JSON value is one result object (or an
    array of them) and is reported with line 0; anything else is read as JSON
    Lines with one result object per line.
    """
    name = str(path)
    with _open_binary(path) as handle:
        try:
            data = handle.read()
        except OSError as exc:
            raise InputError(
                f"{name}: cannot be read ({exc.strerror or type(exc).__name__})"
            ) from exc
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        sink.skip(name, 0, "file is not valid UTF-8")
        return
    del data
    if not text.strip():
        return
    try:
        document = json.loads(text)
    except (ValueError, RecursionError) as exc:
        error: Exception = exc
    else:
        if isinstance(document, list):
            for item in document:
                yield 0, item
        else:
            yield 0, document
        return

    def lines() -> Iterator[tuple[int, str]]:
        # Split on line feeds only (str.splitlines would also break on
        # separators such as U+2028, which may legally occur inside JSON
        # strings) and one line at a time, so the text is not held twice.
        start = 0
        number = 0
        while start < len(text):
            end = text.find("\n", start)
            if end < 0:
                end = len(text)
            number += 1
            raw = text[start:end]
            start = end + 1
            if raw.strip():
                yield number, raw

    def is_object(raw: str) -> bool:
        try:
            return isinstance(json.loads(raw), dict)
        except (ValueError, RecursionError):
            return False

    if not any(is_object(raw) for _, raw in lines()):
        # No line holds a result object, so this is not JSON Lines but one
        # damaged document (truncated, say): report it once, not once per line.
        if isinstance(error, json.JSONDecodeError):
            sink.skip(name, error.lineno, f"invalid JSON: {error.msg} (column {error.colno})")
        else:
            sink.skip(name, 0, "invalid JSON: the document cannot be parsed")
        return
    for number, raw in lines():
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            sink.skip(name, number, f"invalid JSON: {exc.msg} (column {exc.colno})")
            continue
        except (RecursionError, ValueError):
            sink.skip(name, number, "invalid JSON: the value cannot be parsed")
            continue
        yield number, value


def _load_findall(paths: Sequence[Path], include: frozenset[str], sink: _Sink) -> list[Run]:
    seen: set[str] = set()
    runs: list[Run] = []
    ordinal = 0
    for path in paths:
        for number, document in _findall_documents(path, sink):
            ordinal += 1
            run = _findall_run(document, ordinal, include, None, sink, str(path), number, seen)
            if run is not None:
                runs.append(run)
    return runs


# --------------------------------------------------------------------------- #
# Public loaders and writer
# --------------------------------------------------------------------------- #


def load_runs(
    paths: Sequence[str | os.PathLike[str]],
    *,
    layout: str = "auto",
    adapter: str = "generic",
    field_map: Mapping[str, str] | None = None,
    strict: bool = False,
    include_statuses: Sequence[str] = ("matched",),
) -> LoadResult:
    """Load runs from JSON Lines files.

    Parameters
    ----------
    paths
        The files, in run order.  A single path is accepted as well.
    layout
        ``"per-run"``, ``"long"`` or ``"auto"`` (generic adapter only).  With
        ``"auto"`` each file is classified by its first JSON object: a record
        with a non-null ``run`` field makes the file long, otherwise it is
        per-run; a later record of the other kind raises :class:`InputError`.
        A file without any JSON object is taken as an empty per-run file.
        With an explicit ``"per-run"`` a ``run`` field is ignored like any
        unknown field; with an explicit ``"long"`` a record without ``run`` is
        skipped and reported.
    adapter
        ``"generic"`` for the entity-record schema, ``"findall"`` for recorded
        FindAll results (each path is one JSON document holding one result
        object, or JSON Lines with one result object per line).
    field_map
        Generic adapter only.  Maps schema field names (``id``, ``name``,
        ``url``, ``domain``, ``location``, ``count``, ``run``, ``run_cost``)
        to the names used in the files, for example
        ``{"name": "company_name", "url": "website", "run": "pass"}``.
    strict
        Raise :class:`InputError` ``"path:line: message"`` on the first
        problem instead of collecting issues.
    include_statuses
        ``findall`` adapter only; see :func:`runs_from_findall`.

    Returns
    -------
    LoadResult
        Runs in run order, the issues found, and the record and skip counts.

    Raises
    ------
    InputError
        For a missing or unreadable file, a file that mixes layouts, two
        per-run files with the same stem, a per-run file whose stem repeats a
        long-layout run id, an unknown option value, or, with ``strict=True``,
        the first malformed record.

    Notes
    -----
    Entity records need at least one of ``id``, ``name`` and ``url`` (or
    ``domain``); ``count`` is a positive integer of at most ``2**63 - 1``
    (counts are stored as 64-bit integers downstream) with default 1.  A record
    with ``run_cost`` and no entity field is a run metadata record: it sets
    the cost of its run and declares that the run took place, which is how a
    run that returned nothing is represented.  In the per-run layout an empty
    file is an empty run.  A run is created by its first accepted record, so
    a run whose every line is malformed is absent from the long layout and
    empty in the per-run layout; either way the issues say so.

    Files are streamed line by line; memory use is proportional to the
    accepted records, not to the file size.
    """
    if layout not in _LAYOUTS:
        raise InputError(f"unknown layout {layout!r}; expected one of {', '.join(_LAYOUTS)}")
    if adapter not in _ADAPTERS:
        raise InputError(f"unknown adapter {adapter!r}; expected one of {', '.join(_ADAPTERS)}")
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    try:
        files = [Path(os.fspath(path)) for path in paths]
    except TypeError:
        raise InputError("paths must be a sequence of file paths") from None
    sink = _Sink(strict=bool(strict))

    runs: tuple[Run, ...]
    if adapter == "findall":
        if field_map is not None:
            raise InputError("field_map is only supported by the generic adapter")
        runs = tuple(_load_findall(files, _check_statuses(include_statuses), sink))
    else:
        names = _resolve_field_map(field_map)
        runs = tuple(builder.build() for builder in _load_generic(files, layout, names, sink))
    return LoadResult(
        runs=runs,
        issues=tuple(sink.issues),
        n_records=sum(len(run.records) for run in runs),
        n_skipped=sink.n_skipped,
    )


def _record_object(run_id: str, record: Record) -> dict[str, Any]:
    obj: dict[str, Any] = {"run": run_id}
    for key in ("id", "name", "url", "location"):
        value = getattr(record, key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise InputError(f"run {run_id!r}: record field {key!r} must be a string or None")
        obj[key] = value
    if len(obj) == 1 or not any((obj.get(key) or "").strip() for key in ("id", "name", "url")):
        raise InputError(f"run {run_id!r}: a record has none of id, name and url")
    raw_count: object = record.count
    if raw_count is None or isinstance(raw_count, float):
        raise InputError(f"run {run_id!r}: record count must be a positive integer")
    try:
        count = _clean_count(raw_count, "count")
    except _Reject as exc:
        raise InputError(
            f"run {run_id!r}: record count must be a positive integer ({exc})"
        ) from None
    if count != 1:
        obj["count"] = count
    return obj


def write_runs(runs: Sequence[Run], path: str | os.PathLike[str]) -> None:
    """Write runs to one JSON Lines file in the long layout.

    For every run, in order, the file holds a run metadata record
    ``{"run": ..., "run_cost": ...}`` when the cost is known or the run is
    empty (``run_cost`` is ``null`` for an empty run of unknown cost),
    followed by one record per entity.  Fields that are ``None`` and a
    ``count`` of 1 are omitted.

    ``load_runs([path])`` returns the same runs, provided the text fields
    carry no leading or trailing whitespace and are not empty strings (the
    loader strips text and reads blank text as absent).

    Raises
    ------
    InputError
        If the runs cannot be represented: an empty or repeated run id, a
        record without ``id``, ``name`` and ``url``, a count that is not an
        integer between 1 and ``2**63 - 1``, a negative or non-finite cost, or
        an element that is not a ``Run`` of ``Record`` objects.  Everything is
        validated before the file
        is opened, so a failed call leaves no partial file behind.
    """
    lines = [line for _, run_lines in _encode_runs(runs, with_run_field=True) for line in run_lines]
    _write_lines(path, lines)


def write_run_files(runs: Sequence[Run], directory: str | os.PathLike[str]) -> tuple[Path, ...]:
    """Write one JSON Lines file per run, in the per-run layout.

    Run ``r`` goes to ``<directory>/<r>.jsonl``: a run metadata record
    ``{"run_cost": ...}`` when the cost is known or the run is empty, followed
    by one record per entity without a ``run`` field (the run id is the file
    stem).  The directory is created if needed.  ``load_runs`` on the returned
    paths gives the same runs, under the conditions stated for
    :func:`write_runs`.

    Returns
    -------
    tuple of Path
        The files written, in run order.

    Raises
    ------
    InputError
        As for :func:`write_runs`, and when a run id cannot serve as a file
        stem (it contains a path separator or starts with a dot).  Everything
        is validated before the first file is written.
    """
    encoded = _encode_runs(runs, with_run_field=False)
    for run_id, _ in encoded:
        if "/" in run_id or "\\" in run_id or "\x00" in run_id or run_id.startswith("."):
            raise InputError(f"run id {run_id!r} cannot be used as a file name")
    try:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, TypeError) as exc:
        raise InputError(f"{directory!r}: cannot be used as an output directory") from exc
    paths: list[Path] = []
    for run_id, lines in encoded:
        path = target / f"{run_id}.jsonl"
        _write_lines(path, lines)
        paths.append(path)
    return tuple(paths)


def _write_lines(path: str | os.PathLike[str], lines: Sequence[bytes]) -> None:
    try:
        with open(path, "wb") as handle:
            for line in lines:
                handle.write(line)
                handle.write(b"\n")
    except OSError as exc:
        raise InputError(
            f"{os.fspath(path)}: cannot be written ({exc.strerror or type(exc).__name__})"
        ) from exc


def _encode_runs(runs: Sequence[Run], *, with_run_field: bool) -> list[tuple[str, list[bytes]]]:
    """Validate ``runs`` and encode every run as JSON lines (metadata record first)."""
    out: list[tuple[str, list[bytes]]] = []
    seen: set[str] = set()

    def encode(run_id: str, obj: dict[str, Any]) -> bytes:
        if not with_run_field:
            obj = {key: value for key, value in obj.items() if key != "run"}
        try:
            return json.dumps(obj, ensure_ascii=False).encode("utf-8")
        except ValueError:
            # Unpaired surrogates, or an integer too long to be printed.
            raise InputError(f"run {run_id!r}: a value cannot be encoded as UTF-8 JSON") from None

    given: object = runs
    if isinstance(given, (str, bytes, Run)) or not isinstance(given, Iterable):
        raise InputError("runs must be a sequence of Run objects")
    for item in given:
        if not isinstance(item, Run):
            raise InputError(f"runs must hold Run objects, got {type(item).__name__}")
        run = item
        run_id = run.run_id
        entries: object = run.records
        if not isinstance(entries, (tuple, list)):
            raise InputError(f"run {run_id!r}: records must be a tuple of Record objects")
        if not all(isinstance(entry, Record) for entry in entries):
            raise InputError(f"run {run_id!r}: records must be a tuple of Record objects")
        if not isinstance(run_id, str) or not run_id.strip() or run_id != run_id.strip():
            raise InputError(
                f"run id {run_id!r} must be a non-empty string without surrounding whitespace"
            )
        if run_id in seen:
            raise InputError(f"duplicate run id {run_id!r}")
        seen.add(run_id)
        try:
            cost = _clean_cost(run.cost, "cost")
        except _Reject as exc:
            raise InputError(f"run {run_id!r}: {exc}") from None
        lines: list[bytes] = []
        if cost is not None or not run.records:
            lines.append(encode(run_id, {"run": run_id, "run_cost": cost}))
        for record in run.records:
            lines.append(encode(run_id, _record_object(run_id, record)))
        out.append((run_id, lines))
    return out


def runs_from_keys(
    runs: Sequence[Iterable[str]],
    run_ids: Sequence[str] | None = None,
    costs: Sequence[float | None] | None = None,
) -> tuple[Run, ...]:
    """Build runs from collections of canonical entity identifiers.

    For callers that have already resolved entities: every distinct key of a
    run becomes ``Record(id=key)``, in order of first appearance, and a key
    that occurs ``m`` times in the run gets ``count=m``.

    Parameters
    ----------
    runs
        One iterable of keys per run.  Keys are strings (integers are
        converted); an empty iterable is an empty run.
    run_ids
        Run identifiers, one per run; the default is ``"run1"``, ``"run2"``...
    costs
        Cost per run, ``None`` where unknown; the default is all unknown.

    Raises
    ------
    InputError
        For a bare string in place of a collection of keys, a blank or
        non-string key, a length mismatch, a repeated run id or a bad cost.
    """
    if isinstance(runs, (str, bytes)):
        raise InputError("runs must be a sequence of collections of keys, not a string")
    try:
        batches = list(runs)
    except TypeError:
        raise InputError("runs must be a sequence of collections of keys") from None
    n_runs = len(batches)
    if run_ids is None:
        ids = [f"run{index}" for index in range(1, n_runs + 1)]
    else:
        try:
            ids = [run_ids] if isinstance(run_ids, str) else list(run_ids)
        except TypeError:
            raise InputError("run_ids must be a sequence of strings") from None
        if len(ids) != n_runs:
            raise InputError(f"got {len(ids)} run ids for {n_runs} runs")
        for run_id in ids:
            if not isinstance(run_id, str) or not run_id.strip():
                raise InputError(f"run id {run_id!r} must be a non-empty string")
        if len(set(ids)) != n_runs:
            raise InputError("run ids must be unique")
    run_costs: list[float | None]
    if costs is None:
        run_costs = [None] * n_runs
    else:
        if isinstance(costs, (str, bytes, int, float)):
            raise InputError("costs must be a sequence with one entry per run")
        try:
            raw_costs = list(costs)
        except TypeError:
            raise InputError("costs must be a sequence with one entry per run") from None
        if len(raw_costs) != n_runs:
            raise InputError(f"got {len(raw_costs)} costs for {n_runs} runs")
        try:
            run_costs = [_clean_cost(cost, "cost") for cost in raw_costs]
        except _Reject as exc:
            raise InputError(str(exc)) from None

    out: list[Run] = []
    for run_id, keys, cost in zip(ids, batches, run_costs, strict=True):
        if isinstance(keys, (str, bytes)):
            raise InputError(f"run {run_id!r}: expected a collection of keys, got a single string")
        counts: dict[str, int] = {}
        try:
            iterator = iter(keys)
        except TypeError:
            raise InputError(f"run {run_id!r}: expected a collection of keys") from None
        for key in iterator:
            try:
                clean = _clean_key(key, "key")
            except _Reject as exc:
                raise InputError(f"run {run_id!r}: {exc}") from None
            if clean is None:
                raise InputError(f"run {run_id!r}: keys must be non-empty")
            counts[clean] = counts.get(clean, 0) + 1
        records = tuple(Record(id=key, count=count) for key, count in counts.items())
        out.append(Run(run_id=run_id, records=records, cost=cost))
    return tuple(out)


# --------------------------------------------------------------------------- #
# Optional live adapter
# --------------------------------------------------------------------------- #


def fetch_findall_result(
    findall_id: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Fetch the result of one FindAll run over HTTPS.

    Performs ``GET {base_url}/v1beta/findall/runs/{findall_id}/result`` with
    the standard library only and returns the decoded JSON object, which can
    be passed to :func:`runs_from_findall` or saved for :func:`load_runs`.
    Nothing else in the package calls this function; estimation never needs
    network access.

    Parameters
    ----------
    findall_id
        The identifier of the run.
    api_key
        The API key, sent in the ``x-api-key`` header.  When ``None`` it is
        read from the environment variable ``PARALLEL_API_KEY``.  The key is
        never written to logs, error messages or the returned object.
    base_url
        Scheme and host of the API.  When ``None`` it is read from
        ``MISSING_MASS_FINDALL_BASE_URL``, with default
        ``https://api.parallel.ai``.
    timeout
        Socket timeout in seconds.

    Raises
    ------
    InputError
        If no key is available, an argument is malformed, the request fails,
        or the response is not a JSON object.
    """
    if not isinstance(findall_id, str) or not findall_id.strip():
        raise InputError("findall_id must be a non-empty string")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise InputError("timeout must be a positive number of seconds")
    if not math.isfinite(timeout) or timeout <= 0:
        raise InputError("timeout must be a positive number of seconds")
    key = api_key if api_key is not None else os.environ.get(_API_KEY_ENV)
    if not isinstance(key, str) or not key.strip():
        raise InputError(f"no API key: pass api_key or set the environment variable {_API_KEY_ENV}")
    key = key.strip()
    if not key.isprintable() or not key.isascii():
        raise InputError("the API key contains characters that cannot be sent in an HTTP header")

    base: object = base_url or os.environ.get(_BASE_URL_ENV) or _DEFAULT_BASE_URL
    if not isinstance(base, str):
        raise InputError("base_url must be a string such as https://host")
    try:
        parts = urllib.parse.urlsplit(base)
    except ValueError:
        raise InputError(f"invalid base URL {base!r}") from None
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise InputError(f"invalid base URL {base!r}: expected http(s)://host")
    if parts.query or parts.fragment:
        raise InputError(f"invalid base URL {base!r}: it must not carry a query or a fragment")
    identifier = urllib.parse.quote(findall_id.strip(), safe="")
    url = f"{base.rstrip('/')}/v1beta/findall/runs/{identifier}/result"

    request = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    # The key is an unredirected header: it is sent with this request only and
    # is not copied to the target if the server answers with a redirect.
    request.add_unredirected_header("x-api-key", key)
    # Error messages are built from the status code or the transport reason
    # only, and exceptions are not chained, so that request headers can never
    # end up in a traceback.
    try:
        with urllib.request.urlopen(request, timeout=float(timeout)) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        raise InputError(
            f"FindAll request for {findall_id!r} failed with HTTP status {exc.code}"
        ) from None
    except urllib.error.URLError as exc:
        reason = exc.reason if isinstance(exc.reason, str) else type(exc.reason).__name__
        raise InputError(f"FindAll request for {findall_id!r} failed: {reason}") from None
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise InputError(
            f"FindAll request for {findall_id!r} failed: {type(exc).__name__}"
        ) from None
    try:
        text = body.decode("utf-8") if isinstance(body, bytes | bytearray) else str(body)
        document = json.loads(text)
    except (ValueError, RecursionError):
        raise InputError(f"FindAll response for {findall_id!r} is not valid JSON") from None
    if not isinstance(document, dict):
        raise InputError(
            f"FindAll response for {findall_id!r} is not a JSON object (got {_type_name(document)})"
        )
    return document
