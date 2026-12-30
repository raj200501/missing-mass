"""Capture histories: the entity-by-run matrix and its sufficient statistics.

A :class:`CaptureHistory` is the only input the estimators need.  Rows are
resolved entities, columns are runs in the order they were executed, and cell
``(i, t)`` holds how many times run ``t`` returned entity ``i``.  Everything
else (incidence matrix, frequency-of-frequencies counts, sequential mark and
recapture counts, capture-pattern counts) is derived from that matrix.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from missing_mass.core import IntArray

__all__ = ["ABUNDANCE_CAP", "MAX_PATTERN_RUNS", "CaptureHistory"]

#: Capture-pattern tables have ``2**k`` cells; refuse to build them beyond this.
MAX_PATTERN_RUNS = 20

#: Entities returned more often than this share the last cell of
#: :attr:`CaptureHistory.abundance_freq`.
ABUNDANCE_CAP = 1000

# Counts are 64-bit integers; a grand total below this bound cannot overflow in
# any of the sums taken over the matrix.
_MAX_TOTAL = 2**62


def _cost(value: object) -> float:
    """The cost of a run as a finite non-negative float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError("costs must be numbers")
    cost = float(value)
    if not math.isfinite(cost) or cost < 0.0:
        raise ValueError("costs must be finite non-negative numbers")
    return cost + 0.0  # turns a negative zero into a plain zero


def _run_position(value: int, n_runs: int) -> int:
    """Position of a run as an integer in ``0..n_runs - 1``.

    A negative position counts from the end, as in indexing.  Positions are
    normalised here so that the same run named in two ways (``0`` and
    ``-n_runs``) is recognised as one run.
    """
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("a run position must be an integer, not a boolean")
    position = operator.index(value)
    if not -n_runs <= position < n_runs:
        plural = "" if n_runs == 1 else "s"
        raise IndexError(
            f"run position {position} is out of range for a history of {n_runs} run{plural}"
        )
    return position % n_runs


@dataclass(frozen=True, eq=False)
class CaptureHistory:
    """Entity-by-run detection counts.

    Parameters
    ----------
    counts:
        Integer array of shape ``(n_entities, n_runs)``.  Every row must have
        at least one positive entry: an entity that no run returned is, by
        definition, not observed.
    entity_ids:
        One label per row.
    run_ids:
        One label per column, in execution order.
    costs:
        Optional cost of each run (any consistent unit).
    """

    counts: IntArray
    entity_ids: tuple[str, ...]
    run_ids: tuple[str, ...]
    costs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        counts = np.asarray(self.counts)
        if counts.ndim != 2:
            raise ValueError("counts must be a 2-D array (entities x runs)")
        if not np.issubdtype(counts.dtype, np.integer):
            raise ValueError("counts must be an integer array")
        counts = np.ascontiguousarray(counts, dtype=np.int64)
        if counts.size and int(np.min(counts)) < 0:
            raise ValueError("counts must be non-negative")
        if counts.size and float(counts.sum(dtype=np.float64)) >= _MAX_TOTAL:
            raise ValueError(
                "counts are too large: the total number of detections must stay below 2**62"
            )
        if counts.shape[0] and counts.shape[1] and not bool(np.all(counts.sum(axis=1) > 0)):
            raise ValueError("every entity must be detected by at least one run")
        if counts.shape[1] == 0 and counts.shape[0] > 0:
            raise ValueError("entities cannot exist without runs")
        if len(self.entity_ids) != counts.shape[0]:
            raise ValueError("entity_ids must have one label per row")
        if len(self.run_ids) != counts.shape[1]:
            raise ValueError("run_ids must have one label per column")
        if len(set(self.run_ids)) != len(self.run_ids):
            raise ValueError("run_ids must be unique")
        costs: tuple[float, ...] | None = None
        if self.costs is not None:
            if len(self.costs) != counts.shape[1]:
                raise ValueError("costs must have one value per run")
            costs = tuple(_cost(c) for c in self.costs)
        counts.setflags(write=False)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "entity_ids", tuple(self.entity_ids))
        object.__setattr__(self, "run_ids", tuple(self.run_ids))
        if costs is not None:
            object.__setattr__(self, "costs", costs)

    # ------------------------------------------------------------------ builders

    @classmethod
    def from_runs(
        cls,
        runs: Sequence[Iterable[Hashable]],
        run_ids: Sequence[str] | None = None,
        costs: Sequence[float] | None = None,
    ) -> CaptureHistory:
        """Build a history from one collection of entity keys per run.

        Keys must already be canonical (see :mod:`missing_mass.resolution`).  A
        key that occurs several times inside one run is one detection for the
        incidence statistics and adds to the abundance count.  Entities are
        ordered by first appearance, which makes the result deterministic.
        """
        index: dict[Hashable, int] = {}
        triples: list[tuple[int, int]] = []
        for t, run in enumerate(runs):
            for key in run:
                row = index.setdefault(key, len(index))
                triples.append((row, t))
        k = len(runs)
        counts = np.zeros((len(index), k), dtype=np.int64)
        if triples:
            rows, cols = np.array(triples, dtype=np.int64).T
            np.add.at(counts, (rows, cols), 1)
        ids = tuple(str(key) for key in index)
        names = tuple(run_ids) if run_ids is not None else tuple(f"run{t + 1}" for t in range(k))
        return cls(counts, ids, names, tuple(costs) if costs is not None else None)

    @classmethod
    def from_matrix(
        cls,
        matrix: NDArray[np.generic] | Sequence[Sequence[int]],
        run_ids: Sequence[str] | None = None,
        costs: Sequence[float] | None = None,
    ) -> CaptureHistory:
        """Build a history from an entity-by-run count (or 0/1) matrix.

        All-zero rows are dropped, since an undetected entity is unobserved.
        Counts must be whole numbers; a matrix of floats is accepted only if
        every value is a finite integer.
        """
        arr = np.asarray(matrix)
        if arr.ndim != 2:
            raise ValueError("matrix must be 2-D (entities x runs)")
        if np.issubdtype(arr.dtype, np.floating):
            if not bool(np.all(np.isfinite(arr))) or not bool(np.all(arr == np.floor(arr))):
                raise ValueError("matrix entries must be finite whole numbers")
            if arr.size and float(np.abs(arr).max()) >= _MAX_TOTAL:
                raise ValueError(
                    "counts are too large: the total number of detections must stay below 2**62"
                )
        elif np.issubdtype(arr.dtype, np.integer):
            # An unsigned 64-bit matrix can hold values that a signed one cannot.
            if arr.size and int(arr.max()) >= _MAX_TOTAL:
                raise ValueError(
                    "counts are too large: the total number of detections must stay below 2**62"
                )
        elif arr.dtype != np.bool_:
            raise ValueError("matrix entries must be integers")
        arr = arr.astype(np.int64)
        # Any non-zero entry keeps the row; summing the row could overflow.
        arr = arr[(arr != 0).any(axis=1)] if arr.shape[1] else arr[:0]
        k = arr.shape[1]
        ids = tuple(f"e{i + 1}" for i in range(arr.shape[0]))
        names = tuple(run_ids) if run_ids is not None else tuple(f"run{t + 1}" for t in range(k))
        return cls(arr, ids, names, tuple(costs) if costs is not None else None)

    @classmethod
    def from_patterns(
        cls,
        patterns: Mapping[tuple[int, ...], int],
        run_ids: Sequence[str] | None = None,
    ) -> CaptureHistory:
        """Build a history from capture-pattern counts.

        ``patterns`` maps a 0/1 tuple of length ``k`` (one flag per run) to the
        number of entities with that capture pattern, for example
        ``{(1, 0): 30, (0, 1): 20, (1, 1): 10}``.
        """
        rows: list[tuple[int, ...]] = []
        k: int | None = None
        for pattern in sorted(patterns, reverse=True):
            n = patterns[pattern]
            if k is None:
                k = len(pattern)
            elif len(pattern) != k:
                raise ValueError("all patterns must have the same length")
            if n < 0:
                raise ValueError("pattern counts must be non-negative")
            if any(v not in (0, 1) for v in pattern):
                raise ValueError("patterns must be tuples of 0/1 flags")
            if n and not any(pattern):
                raise ValueError("the all-zero pattern is unobservable")
            rows.extend([pattern] * n)
        if k is None:
            raise ValueError("patterns must not be empty")
        return cls.from_matrix(np.array(rows, dtype=np.int64).reshape(len(rows), k), run_ids)

    # ---------------------------------------------------------------- basic shape

    @property
    def n_runs(self) -> int:
        """Number of runs ``k``."""
        return int(self.counts.shape[1])

    @property
    def n_observed(self) -> int:
        """Number of distinct entities found by at least one run (``D``)."""
        return int(self.counts.shape[0])

    @cached_property
    def incidence(self) -> NDArray[np.bool_]:
        """Boolean entity-by-run matrix: was entity ``i`` returned by run ``t``."""
        inc = self.counts > 0
        inc.setflags(write=False)
        return inc

    @cached_property
    def run_sizes(self) -> IntArray:
        """Number of distinct entities in each run (``n_t``)."""
        return np.asarray(self.incidence.sum(axis=0), dtype=np.int64)

    @cached_property
    def detections(self) -> IntArray:
        """Number of runs that returned each entity (between 1 and ``k``)."""
        return np.asarray(self.incidence.sum(axis=1), dtype=np.int64)

    @cached_property
    def abundances(self) -> IntArray:
        """Total number of times each entity was returned, over all runs."""
        return np.asarray(self.counts.sum(axis=1), dtype=np.int64)

    @property
    def total_incidences(self) -> int:
        """Sum of run sizes: the number of (entity, run) detections."""
        return int(self.run_sizes.sum())

    @property
    def total_detections(self) -> int:
        """Sum of all counts, including repeats inside a run."""
        return int(self.counts.sum())

    @property
    def has_multiplicity(self) -> bool:
        """True when some run returned some entity more than once."""
        return bool(self.counts.size) and int(np.max(self.counts)) > 1

    # ---------------------------------------------------- frequency of frequencies

    @cached_property
    def incidence_freq(self) -> IntArray:
        """``Q_j``: number of entities found by exactly ``j`` runs.

        The array has length ``k + 1``; index 0 is always 0 (unseen entities are
        not observable) so that ``incidence_freq[j]`` reads naturally.
        """
        return np.bincount(self.detections, minlength=self.n_runs + 1).astype(np.int64)

    @cached_property
    def abundance_freq(self) -> IntArray:
        """``f_j``: number of entities returned exactly ``j`` times in total.

        Index 0 is always 0.  The array is at least two entries long past the
        origin so that ``f_1`` and ``f_2`` can always be read.

        Entities returned more than :data:`ABUNDANCE_CAP` times are counted
        together in the last cell, index ``ABUNDANCE_CAP + 1``, so the length
        of the array does not grow with the largest count.  No estimator
        distinguishes between totals above its rare-count cut-off, and pooling
        cells that enter an estimate in the same way leaves its multinomial
        variance unchanged, so nothing is lost.
        """
        pooled = np.minimum(self.abundances, ABUNDANCE_CAP + 1)
        return np.bincount(pooled, minlength=3).astype(np.int64)

    # ------------------------------------------------------- sequential statistics

    @cached_property
    def _first_run(self) -> IntArray:
        if self.n_observed == 0:
            return np.zeros(0, dtype=np.int64)
        return np.asarray(np.argmax(self.incidence, axis=1), dtype=np.int64)

    @cached_property
    def new_per_run(self) -> IntArray:
        """``u_t``: entities returned by run ``t`` that no earlier run returned."""
        return np.bincount(self._first_run, minlength=self.n_runs).astype(np.int64)

    @cached_property
    def marked_before(self) -> IntArray:
        """``M_t``: distinct entities found by the runs before run ``t``."""
        cum = np.concatenate([[0], np.cumsum(self.new_per_run)])
        return cum[:-1].astype(np.int64)

    @cached_property
    def recaptures(self) -> IntArray:
        """``m_t``: entities in run ``t`` that an earlier run already returned."""
        return (self.run_sizes - self.new_per_run).astype(np.int64)

    @cached_property
    def cumulative_observed(self) -> IntArray:
        """Distinct entities found after each run (the accumulation curve)."""
        return np.cumsum(self.new_per_run).astype(np.int64)

    # ------------------------------------------------------------ pattern counts

    @cached_property
    def pattern_counts(self) -> IntArray:
        """Number of entities with each capture pattern.

        The array has ``2**k`` cells.  Cell ``b`` counts entities whose set of
        runs is the set of bits of ``b`` (bit ``t`` is run ``t``).  Cell 0, the
        pattern "found by no run", is unobservable and always 0.
        """
        k = self.n_runs
        if k > MAX_PATTERN_RUNS:
            raise ValueError(
                f"capture-pattern table needs 2**{k} cells; pool runs to at most "
                f"{MAX_PATTERN_RUNS} before using pattern-based models"
            )
        weights = (1 << np.arange(k, dtype=np.int64)).astype(np.int64)
        codes = self.incidence.astype(np.int64) @ weights if k else np.zeros(0, dtype=np.int64)
        return np.bincount(codes, minlength=1 << k).astype(np.int64)

    def overlap(self, a: int, b: int) -> int:
        """Number of entities returned by both run ``a`` and run ``b``."""
        inc = self.incidence
        return int(np.count_nonzero(inc[:, a] & inc[:, b]))

    @cached_property
    def overlap_matrix(self) -> IntArray:
        """``k x k`` matrix of pairwise overlaps (run sizes on the diagonal)."""
        inc = self.incidence.astype(np.int64)
        return np.asarray(inc.T @ inc, dtype=np.int64)

    # ------------------------------------------------------------ transformations

    def select_runs(self, runs: Sequence[int]) -> CaptureHistory:
        """Keep only the given runs (in the given order), dropping unseen entities.

        ``runs`` holds positions of runs; a negative position counts from the
        end.  A position outside the history raises ``IndexError``, a value
        that is not an integer ``TypeError`` and a run named twice
        ``ValueError``.
        """
        idx = [_run_position(t, self.n_runs) for t in runs]
        if len(set(idx)) != len(idx):
            raise ValueError("runs must not repeat")
        sub = self.counts[:, idx] if idx else self.counts[:, :0]
        keep = sub.sum(axis=1) > 0 if idx else np.zeros(self.n_observed, dtype=bool)
        ids = tuple(e for e, flag in zip(self.entity_ids, keep.tolist(), strict=True) if flag)
        costs = tuple(self.costs[t] for t in idx) if self.costs is not None else None
        return CaptureHistory(sub[keep], ids, tuple(self.run_ids[t] for t in idx), costs)

    def prefix(self, n_runs: int) -> CaptureHistory:
        """The history as it stood after the first ``n_runs`` runs."""
        if isinstance(n_runs, (bool, np.bool_)):
            raise TypeError("n_runs must be an integer, not a boolean")
        if not 0 <= n_runs <= self.n_runs:
            raise ValueError("n_runs out of range")
        return self.select_runs(range(n_runs))

    def pool(self, groups: Sequence[Sequence[int]]) -> CaptureHistory:
        """Merge runs into pooled samples; ``groups`` lists the runs of each pool.

        The positions follow the rules of :meth:`select_runs`.  A run may
        appear in at most one pool, and every pool needs at least one run.
        """
        groups = [[_run_position(t, self.n_runs) for t in g] for g in groups]
        if any(not g for g in groups):
            raise ValueError("every pool needs at least one run")
        flat = [t for g in groups for t in g]
        if len(set(flat)) != len(flat):
            raise ValueError("a run may appear in at most one pool")
        cols = [self.counts[:, g].sum(axis=1) for g in groups]
        merged = np.stack(cols, axis=1) if cols else np.zeros((self.n_observed, 0), dtype=np.int64)
        keep = merged.sum(axis=1) > 0 if cols else np.zeros(self.n_observed, dtype=bool)
        ids = tuple(e for e, flag in zip(self.entity_ids, keep.tolist(), strict=True) if flag)
        names = tuple("+".join(str(self.run_ids[t]) for t in g) for g in groups)
        costs = None
        if self.costs is not None:
            costs = tuple(float(sum(self.costs[t] for t in g)) for g in groups)
        return CaptureHistory(merged[keep], ids, names, costs)

    def resample(self, rng: np.random.Generator, population: int | None = None) -> CaptureHistory:
        """Draw a bootstrap replicate over entities.

        With ``population=None`` the ``D`` observed entities are resampled with
        replacement.  With ``population=N`` (an estimate of the total number of
        entities, at least ``D``) the replicate draws ``N`` entities with
        replacement from a population made of the ``D`` observed entities and
        ``N - D`` unseen ones; draws that land on an unseen entity are discarded.
        The number of distinct entities then varies from replicate to replicate
        the way it does under repeated sampling, which the plain bootstrap of
        observed rows cannot reproduce.
        """
        d = self.n_observed
        if d == 0:
            return self
        if population is None:
            size = d
        else:
            if population < d:
                raise ValueError("population must be at least the number of observed entities")
            size = int(rng.binomial(population, d / population))
        rows = rng.integers(0, d, size=size)
        ids = tuple(f"b{i}" for i in range(size))
        return CaptureHistory(self.counts[rows], ids, self.run_ids, self.costs)

    def summary(self) -> dict[str, object]:
        """Compact description used by the CLI and reports."""
        return {
            "n_runs": self.n_runs,
            "n_observed": self.n_observed,
            "run_ids": list(self.run_ids),
            "run_sizes": self.run_sizes.tolist(),
            "new_per_run": self.new_per_run.tolist(),
            "recaptures": self.recaptures.tolist(),
            "incidence_freq": self.incidence_freq[1:].tolist(),
            "total_incidences": self.total_incidences,
            "total_detections": self.total_detections,
            "costs": list(self.costs) if self.costs is not None else None,
        }
