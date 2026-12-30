"""Yield forecast: how many new entities will further runs return.

Model
-----
The ``k`` runs made so far are treated as exchangeable passes: entity ``i`` is
returned by each run independently with its own unknown probability ``p_i``.
``Q_j`` is the number of entities returned by exactly ``j`` of the ``k`` runs
(``history.incidence_freq[j]``) and

``T_j = E[Q_j] / C(k, j) = sum_i p_i**j (1 - p_i)**(k - j)``.

With ``x_i = p_i / (1 - p_i)`` the ``T_j`` are the moments of the positive
measure ``mu = sum_i p_i (1 - p_i)**(k - 1) delta(x_i)``:
``T_{j+1} = integral x**j dmu``.  The expected number of entities that the
``s``-th future run returns for the first time is

``u_s = sum_i p_i (1 - p_i)**(k + s - 1) = integral (1 + x)**(-s) dmu``.

Good-Toulmin series
    ``u_1 = sum_{j=1..k} (-1)**(j+1) T_j + (-1)**k sum_i p_i**(k+1)``.  The
    remainder after ``m`` terms has the sign ``(-1)**m``, so odd partial sums
    are upper bounds of ``u_1`` and even partial sums are lower bounds, in
    expectation.  The first partial sum ``T_1 = Q_1 / k`` is the Good-Turing
    estimate.  The raw series is not used for the forecast: the coefficients
    ``1 / C(k, j)`` grow again for ``j > k / 2`` and the high-order terms are
    driven by the few entities that almost every run returns.
    :func:`good_toulmin_partial_sums` exposes it for diagnostics.

One-node Gauss quadrature (method ``"gauss1"``, the default)
    ``mu`` is replaced by a single point mass ``T_1`` at ``x* = T_2 / T_1``,
    which reproduces ``T_1`` and ``T_2``.  ``(1 + x)**(-s)`` is convex, so by
    Jensen's inequality ``u_s >= T_1 rho**s`` with
    ``rho = T_1 / (T_1 + T_2)``: a lower bound in expectation for every
    horizon, with equality when all ``p_i`` are equal.  The marginal yields
    decay geometrically and add up, over an infinite horizon, to
    ``T_1**2 / T_2 = ((k - 1) / k) Q_1**2 / (2 Q_2)``, the Chao2 estimate of
    the number of unseen entities.

    Small-sample form.  The plug-in uses the bias-corrected Chao2 count

    ``f0 = ((k - 1) / k) Q_1 (Q_1 - 1) / (2 (Q_2 + 1))``

    and ``rho = (k - 1)(Q_1 - 1) / ((k - 1)(Q_1 - 1) + 2 (Q_2 + 1))``, so that
    ``u_s = f0 (1 - rho) rho**(s - 1) = (Q_1 / k) rho**s``.  It is defined for
    ``Q_2 = 0``, the marginal yields sum exactly to ``f0`` and the forecast is
    zero when ``Q_1 <= 1``.

Plug-in of another population estimate (method ``"plugin"``)
    Given an estimate ``f0`` of the unseen count from any estimator, the
    forecast is ``u_s = f0 q (1 - q)**(s - 1)`` with
    ``q = Q_1 / (k f0 + Q_1)``, so that ``u_1 = T_1 f0 / (f0 + T_1)`` lies
    between the Gauss lower bound (``f0`` = Chao2) and the Good-Turing upper
    bound (``f0 -> inf``), and the cumulative yield ``f0 (1 - (1 - q)**h)``
    never exceeds ``f0``.  The Gauss form is the special case ``f0`` = Chao2.

Runs of unequal size
    The forecast is for a future run exchangeable with the average past run.
    When the caller states how many entities a future run is expected to
    return, the run is treated as ``c = next_size / (mean past run size)``
    average runs of effort, that is an unseen entity escapes it with
    probability ``(1 - q)**c``: ``u_s = f0 (1 - q)**(c (s - 1)) (1 - (1 - q)**c)``.
    To first order this is ``c`` times the unit forecast (the expected number
    of new entities is the missing mass times the number of detections); the
    exact form keeps the cumulative yield below ``f0`` for any ``c``.  The same
    convexity argument gives the bracket ``f0 (1 - rho**c) <= E[new] <= c T_1``.

Uncertainty
    ``se_next`` is the delta-method standard error of the next-run expectation
    over ``(Q_1, Q_2)`` with multinomial covariance (analytic gradient).  The
    number of new entities actually returned is approximately Poisson around
    its expectation, so the prediction interval uses the predictive variance
    ``u + Var(u_hat)`` through a negative binomial distribution with that mean
    and variance (Poisson when ``Var(u_hat)`` is negligible).

Valid range
    The bracket holds in expectation for any horizon under exchangeable
    passes.  The point forecast is reliable for horizons ``h <= k``
    (extrapolation to at most twice the number of runs made), is flagged as an
    extrapolation for ``k < h <= 2k`` and is refused beyond ``2k`` unless the
    caller insists.  Everything rests on future passes being as different from
    the past ones as the past ones were from each other: a repeat of an
    identical pass returns nothing new, whatever the forecast says.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import special, stats

from missing_mass.core import (
    FloatArray,
    InsufficientDataError,
    json_float,
    multinomial_delta_variance,
)
from missing_mass.history import CaptureHistory

__all__ = [
    "MAX_HORIZON",
    "YieldForecast",
    "forecast_yield",
    "good_toulmin_partial_sums",
    "missing_mass_next",
]

#: Hard limit on the number of future runs in one forecast (memory guard).
MAX_HORIZON = 1_000_000

#: Relative size of ``Var(u_hat)`` below which the prediction interval is Poisson.
_NEGLIGIBLE_VARIANCE = 1e-9

#: ``exp`` of anything below this is zero in double precision.
_LOG_TINY = -745.0

#: Cap on the size ratio and on gradient components, far beyond any real input,
#: that keeps intermediate products inside the double-precision range.
_MAX_RATIO = 1e300
_MAX_GRADIENT = 1e150

#: Largest count reported as a prediction limit.
_MAX_COUNT = float(2**62)

#: Past run sizes that differ by more than this factor trigger a warning.
_RUN_SIZE_SPREAD = 2.0


@dataclass(frozen=True)
class YieldForecast:
    """Forecast of the number of new entities returned by the next runs.

    Attributes
    ----------
    horizon:
        Number of future runs covered.
    expected_new:
        Expected number of entities returned for the first time by each future
        run ``1..horizon`` (marginal yields).
    cumulative_new:
        Running sums of ``expected_new``.
    se_next:
        Delta-method standard error of ``expected_new[0]``.
    lower_next, upper_next:
        Point values of the Gauss lower bound and of the Good-Turing upper
        bound ``Q_1 / k`` for the expected yield of the next run.  The true
        expectation lies between the expectations of the two under
        exchangeable passes, whatever the heterogeneity of the entities.
    prediction_interval_next:
        Limits for the number of new entities the next run actually returns,
        at ``level``, centred on ``expected_new[0]``.
    level:
        Nominal two-sided level of the prediction and cost intervals.
    cost_next:
        Cost assumed for the next run (``None`` when unknown).
    cost_per_new:
        ``cost_next / expected_new[0]``; ``inf`` when the expectation is zero.
    cost_per_new_ci:
        Interval for the cost per expected new entity obtained from a
        log-normal interval for the expectation.  It reflects sampling error of
        the point forecast only; ``cost_next / upper_next`` and
        ``cost_next / lower_next`` bracket the effect of heterogeneity.
    method:
        ``"gauss1"`` (one-node Gauss quadrature, consistent with Chao2) or
        ``"plugin"`` (consistent with the unseen count supplied by the caller).
    valid_horizon:
        Largest horizon for which the point forecast is considered reliable
        (the number of runs made).
    warnings:
        Notes on extrapolation and degenerate input.
    """

    horizon: int
    expected_new: tuple[float, ...]
    cumulative_new: tuple[float, ...]
    se_next: float
    lower_next: float
    upper_next: float
    prediction_interval_next: tuple[int, int]
    level: float
    cost_next: float | None
    cost_per_new: float | None
    cost_per_new_ci: tuple[float, float] | None
    method: str
    valid_horizon: int
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary; non-finite numbers become ``None``."""
        ci = self.cost_per_new_ci
        return {
            "horizon": self.horizon,
            "expected_new": [json_float(v) for v in self.expected_new],
            "cumulative_new": [json_float(v) for v in self.cumulative_new],
            "se_next": json_float(self.se_next),
            "lower_next": json_float(self.lower_next),
            "upper_next": json_float(self.upper_next),
            "prediction_interval_next": list(self.prediction_interval_next),
            "level": self.level,
            "cost_next": None if self.cost_next is None else json_float(self.cost_next),
            "cost_per_new": None if self.cost_per_new is None else json_float(self.cost_per_new),
            "cost_per_new_ci": None if ci is None else [json_float(ci[0]), json_float(ci[1])],
            "method": self.method,
            "valid_horizon": self.valid_horizon,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class _NextRun:
    """Geometric depletion model fitted to the counts.

    ``unseen`` is ``f0``, ``rate`` is ``q`` (probability that an average run
    returns a given unseen entity), ``expected`` is the expected yield of the
    next run at the requested size ratio and ``gradient`` its derivative with
    respect to ``(Q_1, Q_2)``.
    """

    unseen: float
    rate: float
    expected: float
    gradient: tuple[float, float]


def _decay(rate: float, exponent: float) -> float:
    """``(1 - rate)**exponent`` for ``rate`` in [0, 1] and ``exponent >= 0``."""
    if exponent <= 0.0:
        return 1.0
    if rate >= 1.0:
        return 0.0
    return math.exp(exponent * math.log1p(-rate))


def _depleted(rate: float, exponent: float) -> float:
    """``1 - (1 - rate)**exponent`` without cancellation for small ``rate``."""
    if exponent <= 0.0:
        return 0.0
    if rate >= 1.0:
        return 1.0
    return -math.expm1(exponent * math.log1p(-rate))


def _gauss1(q1: float, q2: float, k: int, ratio: float) -> _NextRun:
    """One-node Gauss forecast with the bias-corrected Chao2 plug-in.

    With ``a = (k - 1)(Q_1 - 1)`` and ``b = 2 (Q_2 + 1)``:
    ``f0 = Q_1 a / (k b)``, ``rho = a / (a + b)`` and
    ``u = f0 (1 - rho**c)``, which is ``(Q_1 / k) rho`` for ``c = 1``.
    """
    if q1 < 1.0:
        return _NextRun(0.0, 1.0, 0.0, (0.0, 0.0))
    a = (k - 1) * (q1 - 1.0)
    b = 2.0 * (q2 + 1.0)
    total = a + b
    rate = b / total
    unseen = q1 * a / (k * b)
    found = _depleted(rate, ratio)
    d_unseen = ((k - 1) * (2.0 * q1 - 1.0) / (k * b), -unseen / (q2 + 1.0))
    d_rho = ((k - 1) * rate / total, -2.0 * (a / total) / total)
    # f0 * c * rho**(c - 1), written so that it stays finite when rho = 0.
    kept = _decay(rate, ratio)
    slope = ratio * q1 * total * kept / (k * b) if kept > 0.0 else 0.0
    gradient = (
        d_unseen[0] * found - slope * d_rho[0],
        d_unseen[1] * found - slope * d_rho[1],
    )
    return _NextRun(unseen, rate, unseen * found, gradient)


def _plugin(q1: float, k: int, unseen: float, ratio: float) -> _NextRun:
    """Forecast consistent with a supplied unseen count ``f0``.

    ``q = Q_1 / (k f0 + Q_1)`` and ``u = f0 (1 - (1 - q)**c)``; ``f0`` is
    treated as a constant, so the gradient has a ``Q_1`` component only.
    """
    if unseen <= 0.0:
        return _NextRun(0.0, 1.0, 0.0, (0.0, 0.0))
    t1 = q1 / k
    denom = unseen + t1
    rate = t1 / denom
    keep = unseen / denom
    # du/dQ_1 = f0 c (1 - q)**(c - 1) dq/dQ_1 with dq/dQ_1 = (1 - q) / (k (f0 + T_1)),
    # that is c f0 (1 - q)**c / (k (f0 + T_1)): no negative power, no overflow.
    slope = ratio * unseen * math.pow(keep, ratio) / (k * denom) if ratio > 0.0 else 0.0
    return _NextRun(unseen, rate, unseen * _depleted(rate, ratio), (slope, 0.0))


def _marginal_yields(model: _NextRun, ratio: float, horizon: int) -> tuple[FloatArray, FloatArray]:
    """Marginal and cumulative expected yields for future runs ``1..horizon``."""
    steps = np.arange(1, horizon + 1, dtype=np.float64)
    if model.unseen <= 0.0 or ratio <= 0.0 or model.rate <= 0.0:
        zeros = np.zeros(horizon, dtype=np.float64)
        return zeros, zeros.copy()
    log_keep = ratio * math.log1p(-model.rate) if model.rate < 1.0 else -math.inf
    if log_keep < _LOG_TINY:
        # The next run is expected to return every unseen entity.
        marginal = np.zeros(horizon, dtype=np.float64)
        marginal[0] = model.expected
        return marginal, np.full(horizon, model.expected, dtype=np.float64)
    marginal = model.expected * np.exp((steps - 1.0) * log_keep)
    cumulative = -model.unseen * np.expm1(steps * log_keep)
    return marginal.astype(np.float64), cumulative.astype(np.float64)


def _normal_quantile(level: float) -> float:
    """Two-sided standard normal quantile ``z_{(1 + level) / 2}`` for ``level`` in (0, 1)."""
    return float(special.ndtri(0.5 + level / 2.0))


def _prediction_interval(mean: float, se: float, level: float) -> tuple[int, int]:
    """Limits for a count with mean ``mean`` and variance ``mean + se**2``.

    Equal-tailed quantiles of the negative binomial distribution with that mean
    and variance (size ``mean**2 / se**2``), or of the Poisson distribution
    when ``se**2`` is negligible next to ``mean``.
    """
    alpha = 1.0 - level
    extra = se * se if math.isfinite(se) else 0.0
    if mean <= 0.0:
        if extra <= 0.0:
            return (0, 0)
        # A zero point forecast with a positive standard error: bound the count
        # by a Poisson variable whose mean is the upper normal limit.
        top = float(stats.poisson.ppf(1.0 - alpha / 2.0, _normal_quantile(level) * se))
        return (0, _as_count(top))
    tails = np.array([alpha / 2.0, 1.0 - alpha / 2.0])
    if extra <= _NEGLIGIBLE_VARIANCE * mean:
        limits = stats.poisson.ppf(tails, mean)
    else:
        limits = stats.nbinom.ppf(tails, mean * mean / extra, mean / (mean + extra))
    low, high = float(limits[0]), float(limits[1])
    if not (math.isfinite(low) and math.isfinite(high)):
        # Parameters outside the range of the exact quantile functions: normal limits.
        z = _normal_quantile(level)
        sd = math.sqrt(mean + extra)
        low = mean - z * sd
        high = mean + z * sd + 1.0
    return (_as_count(low), _as_count(high))


def _as_count(value: float) -> int:
    """Truncate to a non-negative integer, saturating at the largest 64-bit count."""
    if math.isnan(value):
        return 0
    return int(min(max(value, 0.0), _MAX_COUNT))


def _expectation_interval(mean: float, se: float, level: float) -> tuple[float, float]:
    """Log-normal interval for a non-negative expectation."""
    if not math.isfinite(se) or se <= 0.0:
        return (mean, mean)
    z = _normal_quantile(level)
    if mean <= 0.0:
        return (0.0, z * se)
    cv = se / mean
    factor = math.exp(min(z * math.sqrt(math.log1p(cv * cv)), 700.0))
    return (mean / factor, mean * factor)


def _checked_number(value: float, name: str) -> float:
    """Validate an optional non-negative finite scalar argument."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return number


def forecast_yield(
    history: CaptureHistory,
    horizon: int = 1,
    *,
    unseen: float | None = None,
    next_size: float | None = None,
    next_cost: float | None = None,
    level: float = 0.95,
    allow_long_horizon: bool = False,
) -> YieldForecast:
    """Forecast the number of new entities returned by the next ``horizon`` runs.

    Parameters
    ----------
    history:
        Capture history of the ``k >= 2`` runs made so far.
    horizon:
        Number of future runs ``h >= 1``.
    unseen:
        Estimate ``f0`` of the number of entities no run has returned yet, from
        any estimator.  When given, the forecast is
        ``u_s = f0 q (1 - q)**(s - 1)`` with ``q = Q_1 / (k f0 + Q_1)``
        (method ``"plugin"``).  When omitted, the one-node Gauss forecast
        ``u_s = (Q_1 / k) rho**s`` is used (method ``"gauss1"``), which is the
        same formula with ``f0`` equal to the bias-corrected Chao2 count.
    next_size:
        Expected number of distinct entities each future run returns.  The run
        is then worth ``c = next_size / mean(past run sizes)`` average runs:
        ``u_s = f0 (1 - q)**(c (s - 1)) (1 - (1 - q)**c)``, about ``c`` times
        the unit forecast when ``q`` is small.  Default: the mean past size.
    next_cost:
        Cost of the next run.  Default: the mean of ``history.costs`` when the
        history carries costs, otherwise no cost figures are produced.
    level:
        Two-sided level of the prediction interval and of the cost interval.
    allow_long_horizon:
        Permit horizons beyond twice the number of runs made.

    Returns
    -------
    YieldForecast
        Marginal and cumulative expected yields, the standard error, bracket
        and prediction interval for the next run, and cost per expected new
        entity when a cost is known.

    Raises
    ------
    InsufficientDataError
        Fewer than two runs, or no entity observed.
    ValueError
        Invalid arguments, or a horizon beyond ``2k`` (in units of average
        runs, ``h * max(c, 1)``) without ``allow_long_horizon``.

    Notes
    -----
    Assumptions: a closed set of entities, runs that are exchangeable
    independent passes, future runs drawn from the same process.  Under these
    assumptions ``lower_next`` and ``upper_next`` bracket the expected yield of
    the next run in expectation for any distribution of the detection
    probabilities; the point forecast equals the lower bound for method
    ``"gauss1"`` and is exact when all entities are equally easy to find.

    The standard error is the delta-method value over ``(Q_1, Q_2)`` with
    multinomial covariance, ``Var = sum_j g_j**2 Q_j - (sum_j g_j Q_j)**2 / N``
    with ``N = D + f0``.  For method ``"plugin"`` the supplied ``f0`` is taken
    as a constant: its own sampling error is not known here and is not
    propagated, so the intervals are too narrow by that amount.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}")
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}")
    if horizon > MAX_HORIZON:
        raise ValueError(f"horizon is limited to {MAX_HORIZON} runs, got {horizon}")
    if not isinstance(level, (int, float, np.floating)) or not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    k = history.n_runs
    if k < 2:
        raise InsufficientDataError(
            f"a yield forecast needs at least two runs to measure overlap, got {k}"
        )
    d = history.n_observed
    if d == 0:
        raise InsufficientDataError("no entity has been observed; nothing to extrapolate from")

    freq = history.incidence_freq
    q1 = float(freq[1])
    q2 = float(freq[2])
    notes: list[str] = []

    mean_size = history.total_incidences / k
    ratio = 1.0
    if next_size is not None:
        ratio = min(_checked_number(next_size, "next_size") / mean_size, _MAX_RATIO)
    sizes = history.run_sizes
    smallest = int(np.min(sizes))
    if smallest == 0 or int(np.max(sizes)) > _RUN_SIZE_SPREAD * smallest:
        notes.append(
            "past run sizes differ by more than a factor of "
            f"{_RUN_SIZE_SPREAD:g}; the forecast treats the runs as exchangeable and refers "
            "to a run of average size"
        )

    effort = horizon * max(ratio, 1.0)
    if effort > 2 * k:
        if not allow_long_horizon:
            raise ValueError(
                f"horizon of {effort:g} average runs exceeds twice the {k} runs made; the "
                "forecast is not supported that far (pass allow_long_horizon=True to override)"
            )
        notes.append(
            f"extrapolation: horizon of {effort:g} average runs is beyond twice the {k} runs "
            "made; treat the figures as indicative only"
        )
    elif effort > k:
        notes.append(
            f"extrapolation: horizon of {effort:g} average runs exceeds the {k} runs made; "
            "the point forecast is reliable up to that many"
        )

    bound = _gauss1(q1, q2, k, ratio)
    if unseen is None:
        method = "gauss1"
        model = bound
    else:
        method = "plugin"
        model = _plugin(q1, k, _checked_number(unseen, "unseen"), ratio)
        notes.append(
            "the supplied unseen count is treated as known; its sampling error is not "
            "included in the standard error and intervals"
        )
    if q1 == 0.0:
        notes.append(
            "no entity was returned by exactly one run; the forecast is zero, which the "
            "data cannot distinguish from a small positive yield"
        )
    elif q2 == 0.0:
        notes.append(
            "no entity was returned by exactly two runs; the decay rate rests on the "
            "bias correction alone and the forecast is a loose lower bound"
        )

    marginal, cumulative = _marginal_yields(model, ratio, horizon)
    expected_next = float(marginal[0])
    variance = math.nan
    if all(abs(g) < _MAX_GRADIENT for g in model.gradient):
        variance = multinomial_delta_variance(
            np.array(model.gradient, dtype=np.float64),
            np.array([q1, q2], dtype=np.float64),
            d + model.unseen,
        )
    se_next = math.sqrt(variance) if math.isfinite(variance) else math.nan

    cost: float | None = None
    if next_cost is not None:
        cost = _checked_number(next_cost, "next_cost")
    elif history.costs is not None:
        cost = float(np.mean(history.costs))
    cost_per_new: float | None = None
    cost_ci: tuple[float, float] | None = None
    if cost is not None:
        cost_per_new = cost / expected_next if expected_next > 0.0 else math.inf
        low, high = _expectation_interval(expected_next, se_next, level)
        cost_ci = (
            cost / high if high > 0.0 else math.inf,
            cost / low if low > 0.0 else math.inf,
        )

    return YieldForecast(
        horizon=horizon,
        expected_new=tuple(float(v) for v in marginal.tolist()),
        cumulative_new=tuple(float(v) for v in cumulative.tolist()),
        se_next=se_next,
        lower_next=bound.expected,
        # c * Q_1 / k, ordered so that it cannot overflow: Q_1 never exceeds the incidences.
        upper_next=ratio * mean_size * (q1 / history.total_incidences),
        prediction_interval_next=_prediction_interval(expected_next, se_next, level),
        level=float(level),
        cost_next=cost,
        cost_per_new=cost_per_new,
        cost_per_new_ci=cost_ci,
        method=method,
        valid_horizon=k,
        warnings=tuple(notes),
    )


def good_toulmin_partial_sums(history: CaptureHistory) -> FloatArray:
    """Partial sums of the raw Good-Toulmin series for the next run.

    Entry ``m - 1`` holds ``S_m = sum_{j=1..m} (-1)**(j+1) Q_j / C(k, j)`` for
    ``m = 1..k``.  ``S_1 = Q_1 / k`` is the Good-Turing estimate.  In
    expectation the odd partial sums are upper bounds and the even ones lower
    bounds of the expected number of new entities in the next run ``u_1``,
    because the remainder after ``m`` terms is
    ``u_1 - E[S_m] = (-1)**m sum_i p_i**(m + 1) (1 - p_i)**(k - m)``, of sign
    ``(-1)**m``.  The high-order sums are unstable (their terms are single
    counts divided by small binomial coefficients) and serve as a diagnostic
    only.

    Returns an empty array for a history without runs.
    """
    k = history.n_runs
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.arange(1, k + 1, dtype=np.float64)
    log_binom = special.gammaln(k + 1.0) - special.gammaln(order + 1.0)
    log_binom = log_binom - special.gammaln(k - order + 1.0)
    counts = history.incidence_freq[1:].astype(np.float64)
    signs = np.where(order % 2.0 == 1.0, 1.0, -1.0)
    terms = signs * counts * np.exp(-log_binom)
    return np.cumsum(terms).astype(np.float64)


def missing_mass_next(history: CaptureHistory) -> float:
    """Expected share of the next run's entities that no run has returned yet.

    ``expected_new[0] / (mean run size)`` with the default forecast of
    :func:`forecast_yield`: the estimated probability that an entity returned
    by a run of average size is new.  One minus this value is the estimated
    sample coverage of the runs made so far.  Being built on the Gauss lower
    bound, the figure errs towards a low missing mass when the entities are
    unequally easy to find; ``Q_1 / (sum of run sizes)`` is the matching
    Good-Turing upper value.

    Raises
    ------
    InsufficientDataError
        Fewer than two runs, or no entity observed.
    """
    forecast = forecast_yield(history)
    mean_size = history.total_incidences / history.n_runs
    return min(1.0, forecast.expected_new[0] / mean_size)
