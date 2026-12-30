"""Plain data containers shared by the input layer and entity resolution."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Record", "Run"]


@dataclass(frozen=True)
class Record:
    """One entity as returned by one run, before entity resolution.

    At least one of ``id``, ``name`` or ``url`` must be present for the record
    to be resolvable.  ``count`` is the number of times the run returned this
    entity (for example the number of retrieved documents that mention it).
    """

    id: str | None = None
    name: str | None = None
    url: str | None = None
    location: str | None = None
    count: int = 1


@dataclass(frozen=True)
class Run:
    """One pass of a retrieval system: an ordered list of records and its cost."""

    run_id: str
    records: tuple[Record, ...] = ()
    cost: float | None = None
