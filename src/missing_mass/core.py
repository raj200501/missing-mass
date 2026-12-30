"""Shared result types, interval construction and the delta-method helper.

Every population-size estimator in this package returns an :class:`Estimate`.
The estimate of the total number of entities ``N`` is always accompanied by a
standard error, a confidence interval and the derived recall figures, so the
callers (CLI, stopping rules, benchmarks) never have to know which estimator
produced it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

__all__ = [
    "Estimate",
    "FloatArray",
    "InsufficientDataError",
    "IntArray",
    "MissingMassError",
    "containment_upper_limit",
    "json_float",
    "log_interval",
    "multinomial_delta_variance",
    "normal_quantile",
    "wald_interval",
]


class MissingMassError(Exception):
    """Base class for all errors raised by this package."""


class InsufficientDataError(MissingMassError, ValueError):
    """The input cannot support the requested estimate (for example a single run)."""


def normal_quantile(level: float) -> float:
    """Two-sided standard normal quantile for a confidence ``level`` in (0, 1)."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"confidence level must be in (0, 1), got {level!r}")
    return float(stats.norm.ppf(0.5 + level / 2.0))


def wald_interval(n_hat: float, se: float, n_observed: int, level: float) -> tuple[float, float]:
    """Symmetric normal interval, truncated below at the number of entities seen."""
    if not math.isfinite(n_hat):
        return float(n_observed), math.inf
    if not math.isfinite(se):
        return float(n_observed), math.inf
    z = normal_quantile(level)
    return max(float(n_observed), n_hat - z * se), max(float(n_observed), n_hat + z * se)


def log_interval(n_hat: float, se: float, n_observed: int, level: float) -> tuple[float, float]:
    """Log-normal interval on the number of unseen entities.

    The unseen count ``f0 = n_hat - n_observed`` is treated as log-normal with
    the delta-method variance of ``n_hat``.  The interval is
    ``[D + f0 / C, D + f0 * C]`` with
    ``C = exp(z * sqrt(log(1 + var / f0**2)))``.  Unlike the Wald interval its
    lower limit can never fall below the number of entities already observed,
    and it is right-skewed, which matches the sampling distribution of every
    estimator in this package.

    Degenerate inputs are handled explicitly: a non-finite point estimate or
    standard error gives an unbounded upper limit, and ``f0 <= 0`` falls back to
    the one-sided Wald limit.
    """
    d = float(n_observed)
    if not math.isfinite(n_hat) or not math.isfinite(se):
        return d, math.inf
    f0 = n_hat - d
    if se <= 0.0:
        return max(d, n_hat), max(d, n_hat)
    z = normal_quantile(level)
    if f0 <= 0.0:
        return d, max(d, n_hat + z * se)
    c = math.exp(z * math.sqrt(math.log1p((se / f0) ** 2)))
    return d + f0 / c, d + f0 * c


#: A probability within this relative distance of ``alpha`` counts as reaching it.
_TIE = 1e-9

#: Terms summed per block when a containment probability is evaluated.
_BLOCK = 1 << 20


def _log_containment_probability(n_total: int, n_observed: int, n_marked: int) -> float:
    """``log P(a random draw of n_observed out of n_total contains n_marked given entities)``.

    The probability is ``prod_{i < m} (D - i) / (N - i)``, which is also
    ``prod_{j < N - D} (1 - m / (N - j))``; the shorter product is summed.
    """
    unseen = n_total - n_observed
    if unseen <= 0 or n_marked == 0:
        return 0.0
    total = 0.0
    if n_marked <= unseen:
        for start in range(0, n_marked, _BLOCK):
            i = np.arange(start, min(start + _BLOCK, n_marked), dtype=np.float64)
            total -= float(np.sum(np.log1p(unseen / (n_observed - i))))
        return total
    for start in range(0, unseen, _BLOCK):
        j = np.arange(start, min(start + _BLOCK, unseen), dtype=np.float64)
        total += float(np.sum(np.log1p(-n_marked / (n_total - j))))
    return total


def containment_upper_limit(n_observed: int, n_marked: int, alpha: float) -> float:
    """Exact upper confidence limit for ``N`` when one sample contains the others.

    One sample holds all ``n_observed`` entities that were found, among them
    the ``n_marked`` entities that the other samples found.  If that sample is
    a simple random draw from a universe of ``N`` entities, made independently
    of the others, it contains all marked entities with probability

    ``P(N) = C(N - n_marked, n_observed - n_marked) / C(N, n_observed)``,

    the hypergeometric probability of the largest possible number of
    recaptures.  ``P`` decreases in ``N``, and the function returns the largest
    ``N`` with ``P(N) >= alpha``: the exact one-sided upper confidence limit at
    level ``1 - alpha``, obtained by inverting the test of ``N`` against
    smaller values.  A probability within one part in ``10**9`` of ``alpha``
    counts as reaching it, so that a tie such as ``1/40`` against ``0.025``
    does not depend on rounding.

    With ``n_marked == 0`` the other samples found nothing, nothing bounds
    ``N`` and the limit is infinite.
    """
    if n_observed < 1 or not 0 <= n_marked <= n_observed or not 0.0 < alpha < 1.0:
        raise ValueError(
            "the containment limit needs n_observed >= 1, 0 <= n_marked <= n_observed and "
            f"0 < alpha < 1; got {n_observed!r}, {n_marked!r} and {alpha!r}"
        )
    d, m = int(n_observed), int(n_marked)
    if m == 0:
        return math.inf
    target = math.log(alpha) + math.log1p(-_TIE)
    # (D / N)**m >= P(N) >= ((D - m + 1) / (N - m + 1))**m brackets the limit
    # between D + (D - m + 1) g and D + D g with g = exp(-target / m) - 1.
    exponent = -target / m
    if exponent + math.log(d) > 700.0:
        return math.inf
    growth = math.expm1(exponent)
    low = max(d, d + math.floor((d - m + 1) * growth) - 1)
    high = d + math.floor(d * growth) + 2
    if _log_containment_probability(low, d, m) < target:
        low = d
    while _log_containment_probability(high, d, m) >= target:
        low, high = high, 2 * high - d + 1
    while high - low > 1:
        middle = (low + high) // 2
        if _log_containment_probability(middle, d, m) >= target:
            low = middle
        else:
            high = middle
    return float(low)


def multinomial_delta_variance(gradient: FloatArray, freq: FloatArray, n_hat: float) -> float:
    """Delta-method variance of a smooth function of frequency counts.

    The frequency-of-frequencies vector ``(f_1, ..., f_K)`` of a closed
    population of ``N`` entities is multinomial together with the unseen count
    ``f_0``, so ``Var(f_i) = f_i (1 - f_i / N)`` and
    ``Cov(f_i, f_j) = -f_i f_j / N``.  For an estimator ``g(f)`` with gradient
    ``g_i = dg/df_i`` this gives

    ``Var(g) = sum_i g_i**2 f_i - (sum_i g_i f_i)**2 / N``

    with ``N`` replaced by its estimate.  ``gradient`` and ``freq`` are aligned
    arrays (index 0 corresponds to ``f_1``).
    """
    if gradient.shape != freq.shape:
        raise ValueError("gradient and freq must have the same shape")
    if not math.isfinite(n_hat) or n_hat <= 0.0:
        return math.nan
    first = float(np.sum(gradient * gradient * freq))
    second = float(np.sum(gradient * freq)) ** 2 / n_hat
    return max(first - second, 0.0)


def json_float(value: float) -> float | None:
    """Map non-finite floats to ``None`` so that results serialise as strict JSON."""
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class Estimate:
    """An estimate of the total number of discoverable entities ``N``.

    Attributes
    ----------
    method:
        Name of the estimator that produced the figure.
    n_hat:
        Point estimate of ``N``.  May be ``inf`` when the data carry no
        information (for example no overlap in a model that needs one).
    se:
        Standard error of ``n_hat`` (``nan`` when unavailable).
    ci_low, ci_high:
        Confidence limits for ``N`` at ``level``; ``ci_low`` is never below
        ``n_observed``.
    level:
        Nominal two-sided confidence level.
    interval_method:
        How the interval was built (``"log"``, ``"wald"``, ``"poisson"``,
        ``"t"``, ``"profile"``, ``"bootstrap"``), or ``"exact"`` when the
        upper limit is the exact limit for a run that returned every entity
        found (:func:`containment_upper_limit`).
    n_observed:
        Number of distinct entities found across all runs.
    n_runs:
        Number of runs the estimate is based on.
    warnings:
        Human-readable notes about violated assumptions or degenerate input.
    details:
        Estimator-specific numbers (sufficient statistics, selected model, ...).
    """

    method: str
    n_hat: float
    se: float
    ci_low: float
    ci_high: float
    level: float
    interval_method: str
    n_observed: int
    n_runs: int
    warnings: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def unseen(self) -> float:
        """Estimated number of entities that no run has returned yet."""
        return self.n_hat - self.n_observed

    @property
    def recall(self) -> float:
        """Estimated recall ``n_observed / n_hat`` over the discoverable universe."""
        if self.n_observed == 0:
            return math.nan
        if not math.isfinite(self.n_hat):
            return 0.0 if math.isinf(self.n_hat) else math.nan
        return min(1.0, self.n_observed / self.n_hat)

    @property
    def recall_ci(self) -> tuple[float, float]:
        """Confidence limits for recall.

        ``n_observed`` is known exactly, so the event ``ci_low <= N <= ci_high``
        is the same event as ``D / ci_high <= D / N <= D / ci_low``.  The recall
        interval therefore has exactly the coverage of the interval for ``N``;
        no further approximation is involved.
        """
        if self.n_observed == 0:
            return (math.nan, math.nan)
        d = float(self.n_observed)
        low = 0.0 if math.isinf(self.ci_high) else d / self.ci_high
        high = 1.0 if self.ci_low <= d else d / self.ci_low
        return (min(1.0, low), min(1.0, high))

    def with_warnings(self, *extra: str) -> Estimate:
        """Return a copy with additional warnings appended (duplicates removed)."""
        merged = list(self.warnings)
        for item in extra:
            if item and item not in merged:
                merged.append(item)
        return Estimate(
            method=self.method,
            n_hat=self.n_hat,
            se=self.se,
            ci_low=self.ci_low,
            ci_high=self.ci_high,
            level=self.level,
            interval_method=self.interval_method,
            n_observed=self.n_observed,
            n_runs=self.n_runs,
            warnings=tuple(merged),
            details=self.details,
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary; non-finite numbers become ``None``."""
        low, high = self.recall_ci
        return {
            "method": self.method,
            "n_observed": self.n_observed,
            "n_runs": self.n_runs,
            "n_hat": json_float(self.n_hat),
            "se": json_float(self.se),
            "ci": [json_float(self.ci_low), json_float(self.ci_high)],
            "level": self.level,
            "interval_method": self.interval_method,
            "unseen": json_float(self.unseen),
            "recall": json_float(self.recall),
            "recall_ci": [json_float(low), json_float(high)],
            "warnings": list(self.warnings),
            "details": _jsonable(self.details),
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float):
        return json_float(value)
    return value
