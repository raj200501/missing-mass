"""Closed-form and frequency-count estimators of the number of entities ``N``.

Every function takes a :class:`~missing_mass.history.CaptureHistory` and a
two-sided confidence level and returns an :class:`~missing_mass.core.Estimate`.

Notation used throughout: ``k`` runs, ``D`` distinct entities observed,
``n_t`` entities in run ``t``, ``Q_j`` entities found by exactly ``j`` runs
(incidence form), ``f_j`` entities returned exactly ``j`` times in total
(abundance form, which also counts repeats inside a run).

Variances of the frequency-count estimators come from one device, the delta
method under the multinomial covariance of the frequency counts
(:func:`missing_mass.core.multinomial_delta_variance`).  For the classic Chao
estimator and for the jackknife this reproduces the published closed forms
exactly; the tests check that.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats

from missing_mass.boundary import widen_for_containment
from missing_mass.core import (
    Estimate,
    FloatArray,
    InsufficientDataError,
    json_float,
    log_interval,
    multinomial_delta_variance,
    normal_quantile,
)
from missing_mass.history import ABUNDANCE_CAP, CaptureHistory

__all__ = [
    "Coverage",
    "ace",
    "chao1",
    "chao2",
    "chapman",
    "ice",
    "jackknife",
    "naive",
    "sample_coverage",
    "schnabel",
    "schnabel_from_counts",
    "schumacher_eschmeyer",
    "schumacher_eschmeyer_from_counts",
]

#: Entities found at most this many times are "rare" for ACE and ICE.
DEFAULT_CUTOFF = 10

_NO_OVERLAP = (
    "no entity was found by more than one run: the runs carry no information about "
    "what is missing, the point estimate is driven by run sizes only and the upper "
    "limit is unbounded"
)
_FULL_OVERLAP = (
    "every entity was found by every run: either the universe is exhausted or the runs "
    "are copies of each other, and the data cannot tell these apart"
)


def _require_runs(history: CaptureHistory, minimum: int, method: str) -> None:
    if history.n_runs < minimum:
        raise InsufficientDataError(f"{method} needs at least {minimum} runs, got {history.n_runs}")
    if history.n_observed == 0:
        raise InsufficientDataError(f"{method} needs at least one observed entity")


def _overlap_warnings(history: CaptureHistory) -> list[str]:
    q = history.incidence_freq
    notes: list[str] = []
    if history.n_runs >= 2 and int(q[2:].sum()) == 0:
        notes.append(_NO_OVERLAP)
    if history.n_runs >= 2 and int(q[history.n_runs]) == history.n_observed:
        notes.append(_FULL_OVERLAP)
    return notes


# --------------------------------------------------------------------- baseline


def naive(history: CaptureHistory, level: float = 0.95) -> Estimate:
    """The union count: assume that nothing is missing.

    This is the baseline every other estimator is compared with.  It is a
    lower bound on ``N`` and reports recall as 1 by construction.
    """
    d = history.n_observed
    return Estimate(
        method="naive",
        n_hat=float(d),
        se=0.0,
        ci_low=float(d),
        ci_high=float(d),
        level=level,
        interval_method="none",
        n_observed=d,
        n_runs=history.n_runs,
        warnings=("the union count assumes nothing is missing; it is a lower bound on N",),
        details={},
    )


# ------------------------------------------------------------------ two samples


def chapman(history: CaptureHistory, level: float = 0.95) -> Estimate:
    """Chapman's bias-corrected Lincoln-Petersen estimator for two samples.

    With ``n1`` and ``n2`` entities in the two samples and ``m`` in both,

    ``N_hat = (n1 + 1)(n2 + 1) / (m + 1) - 1``

    ``Var(N_hat) = (n1 + 1)(n2 + 1)(n1 - m)(n2 - m) / ((m + 1)**2 (m + 2))``

    Assumptions: the two samples are independent, and inside at least one of
    them every entity is equally likely to be found.  Heterogeneous
    discoverability or positively dependent runs make it under-estimate.

    When one sample contains the other the variance formula gives zero; the
    upper limit is then the exact hypergeometric limit of
    :func:`missing_mass.core.containment_upper_limit`.

    With more than two runs the estimator is applied to two pooled samples:
    the first ``ceil(k / 2)`` runs against the rest.  That uses all the data
    but inherits the same assumptions, which is why it is kept as a baseline
    rather than recommended.
    """
    _require_runs(history, 2, "chapman")
    k = history.n_runs
    pooled = history if k == 2 else history.pool([range((k + 1) // 2), range((k + 1) // 2, k)])
    n1, n2 = (int(v) for v in pooled.run_sizes)
    m = pooled.overlap(0, 1)
    n_hat = (n1 + 1) * (n2 + 1) / (m + 1) - 1.0
    var = (n1 + 1) * (n2 + 1) * (n1 - m) * (n2 - m) / ((m + 1) ** 2 * (m + 2))
    se = math.sqrt(max(var, 0.0))
    d = history.n_observed
    n_hat = max(n_hat, float(d))
    low, high = log_interval(n_hat, se, d, level)
    warnings = _overlap_warnings(pooled)
    if m == 0:
        high = math.inf
    elif m < 7:
        warnings.append(
            f"only {m} entities are shared by the two samples; with fewer than 7 the "
            "estimator is noticeably biased and the interval is unreliable"
        )
    if k > 2:
        warnings.append(
            f"{k} runs were pooled into two samples (first {(k + 1) // 2} against the rest)"
        )
    estimate = Estimate(
        method="chapman",
        n_hat=n_hat,
        se=se,
        ci_low=low,
        ci_high=high,
        level=level,
        interval_method="log",
        n_observed=d,
        n_runs=k,
        warnings=tuple(warnings),
        details={"n1": n1, "n2": n2, "m": m},
    )
    # One sample inside the other (m = min(n1, n2)) makes the variance vanish.
    return widen_for_containment(
        pooled, estimate, None if k == 2 else "one of the two pooled samples"
    )


# ------------------------------------------------------------- sequential census


def schnabel_from_counts(
    sizes: FloatArray, recaptures: FloatArray, marked: FloatArray, level: float = 0.95
) -> tuple[float, float, float, float]:
    """Schnabel estimator from the sequential summary statistics.

    ``sizes[t] = n_t``, ``recaptures[t] = m_t`` and ``marked[t] = M_t`` (the
    number of distinct entities found before run ``t``).  Returns
    ``(n_hat, se, ci_low, ci_high)`` with

    ``N_hat = sum_t n_t M_t / (sum_t m_t + 1)``.

    The total number of recaptures ``R = sum_t m_t`` is treated as Poisson, so
    the interval is the exact Poisson interval for ``R`` mapped through
    ``N = sum_t n_t M_t / R`` and ``se = N_hat / sqrt(R + 1)``.
    """
    num = float(np.sum(sizes * marked))
    r = float(np.sum(recaptures))
    n_hat = num / (r + 1.0)
    se = n_hat / math.sqrt(r + 1.0)
    alpha = 1.0 - level
    lam_low = 0.0 if r == 0 else float(stats.chi2.ppf(alpha / 2.0, 2.0 * r)) / 2.0
    lam_high = float(stats.chi2.ppf(1.0 - alpha / 2.0, 2.0 * r + 2.0)) / 2.0
    low = num / lam_high if lam_high > 0 else math.inf
    high = math.inf if lam_low <= 0.0 else num / lam_low
    return n_hat, se, low, high


def schnabel(history: CaptureHistory, level: float = 0.95) -> Estimate:
    """Schnabel's multiple-census estimator for ``k`` runs.

    Each run after the first is a recapture sample of the entities found so
    far.  Assumes equal discoverability and independent runs, like Chapman.
    It depends on the order of the runs through ``M_t`` (the total number of
    recaptures does not).
    """
    _require_runs(history, 2, "schnabel")
    d = history.n_observed
    n_hat, se, low, high = schnabel_from_counts(
        history.run_sizes.astype(np.float64),
        history.recaptures.astype(np.float64),
        history.marked_before.astype(np.float64),
        level,
    )
    n_hat = max(n_hat, float(d))
    estimate = Estimate(
        method="schnabel",
        n_hat=n_hat,
        se=se,
        ci_low=max(float(d), min(low, n_hat)),
        ci_high=max(high, n_hat),
        level=level,
        interval_method="poisson",
        n_observed=d,
        n_runs=history.n_runs,
        warnings=tuple(_overlap_warnings(history)),
        details={
            "sum_n_M": float(np.sum(history.run_sizes * history.marked_before)),
            "recaptures": int(history.recaptures.sum()),
        },
    )
    return widen_for_containment(history, estimate)


def schumacher_eschmeyer_from_counts(
    sizes: FloatArray, recaptures: FloatArray, marked: FloatArray, level: float = 0.95
) -> tuple[float, float, float, float]:
    """Schumacher-Eschmeyer estimator from the sequential summary statistics.

    The recapture fraction ``m_t / n_t`` is regressed on ``M_t`` through the
    origin with weights ``n_t``; the slope estimates ``1 / N``:

    ``N_hat = sum_t n_t M_t**2 / sum_t m_t M_t``.

    With ``s`` non-empty runs the residual variance has ``s - 2`` degrees of
    freedom,

    ``s2 = (sum_t m_t**2 / n_t - (sum_t m_t M_t)**2 / sum_t n_t M_t**2) / (s - 2)``,

    ``se(1 / N_hat) = sqrt(s2 / sum_t n_t M_t**2)``, and the interval for
    ``1 / N`` uses Student's t with ``s - 2`` degrees of freedom before being
    inverted.  Returns ``(n_hat, se, ci_low, ci_high)``.
    """
    used = sizes > 0
    n, m, big = sizes[used], recaptures[used], marked[used]
    s = int(n.size)
    a = float(np.sum(n * big * big))
    b = float(np.sum(m * big))
    if s < 3:
        raise InsufficientDataError("schumacher-eschmeyer needs at least 3 non-empty runs")
    if b <= 0.0:
        return math.inf, math.nan, 0.0, math.inf
    n_hat = a / b
    resid = float(np.sum(m * m / n)) - b * b / a
    s2 = max(resid, 0.0) / (s - 2)
    se_inv = math.sqrt(s2 / a)
    tq = float(stats.t.ppf(0.5 + level / 2.0, s - 2))
    inv = b / a
    inv_low, inv_high = inv - tq * se_inv, inv + tq * se_inv
    low = 1.0 / inv_high
    high = math.inf if inv_low <= 0.0 else 1.0 / inv_low
    return n_hat, n_hat * n_hat * se_inv, low, high


def schumacher_eschmeyer(history: CaptureHistory, level: float = 0.95) -> Estimate:
    """Schumacher-Eschmeyer regression estimator for ``k >= 3`` runs.

    Same assumptions as Schnabel (equal discoverability, independent runs) but
    the variance is estimated from the scatter of the per-run recapture
    fractions, so it reacts to lack of fit.  Order-dependent, like Schnabel.
    """
    _require_runs(history, 3, "schumacher-eschmeyer")
    d = history.n_observed
    n_hat, se, low, high = schumacher_eschmeyer_from_counts(
        history.run_sizes.astype(np.float64),
        history.recaptures.astype(np.float64),
        history.marked_before.astype(np.float64),
        level,
    )
    warnings = _overlap_warnings(history)
    if math.isfinite(n_hat):
        n_hat = max(n_hat, float(d))
        low = max(float(d), min(low, n_hat))
        high = max(high, n_hat)
    else:
        low = float(d)
    estimate = Estimate(
        method="schumacher-eschmeyer",
        n_hat=n_hat,
        se=se,
        ci_low=low,
        ci_high=high,
        level=level,
        interval_method="t",
        n_observed=d,
        n_runs=history.n_runs,
        warnings=tuple(warnings),
        details={"df": int(np.count_nonzero(history.run_sizes)) - 2},
    )
    return widen_for_containment(history, estimate)


# --------------------------------------------------------------- Chao estimators


def _chao(
    freq: FloatArray,
    scale: float,
    bias_corrected: bool,
) -> tuple[float, FloatArray]:
    """Unseen-count estimate and its gradient with respect to the frequency counts.

    ``freq[0]`` is ``f_1``.  ``scale`` is ``(n - 1) / n`` for abundance data and
    ``(k - 1) / k`` for incidence data.  The gradient is that of the *total*
    ``D + f0_hat`` (so every entry starts at 1).
    """
    f1 = float(freq[0])
    f2 = float(freq[1]) if freq.size > 1 else 0.0
    grad = np.ones_like(freq, dtype=np.float64)
    if bias_corrected:
        f0 = scale * f1 * (f1 - 1.0) / (2.0 * (f2 + 1.0))
        grad[0] += scale * (2.0 * f1 - 1.0) / (2.0 * (f2 + 1.0))
        if freq.size > 1:
            grad[1] -= scale * f1 * (f1 - 1.0) / (2.0 * (f2 + 1.0) ** 2)
    elif f2 > 0:
        f0 = scale * f1 * f1 / (2.0 * f2)
        grad[0] += scale * f1 / f2
        grad[1] -= scale * f1 * f1 / (2.0 * f2 * f2)
    else:
        f0 = scale * f1 * (f1 - 1.0) / 2.0
        grad[0] += scale * (2.0 * f1 - 1.0) / 2.0
    return max(f0, 0.0), grad


def _chao_estimate(
    history: CaptureHistory,
    freq: FloatArray,
    scale: float,
    bias_corrected: bool,
    level: float,
    method: str,
    labels: tuple[str, str],
) -> Estimate:
    d = history.n_observed
    f0, grad = _chao(freq, scale, bias_corrected)
    n_hat = d + f0
    se = math.sqrt(multinomial_delta_variance(grad, freq, n_hat))
    low, high = log_interval(n_hat, se, d, level)
    f1 = int(freq[0])
    f2 = int(freq[1]) if freq.size > 1 else 0
    warnings = _overlap_warnings(history) if method == "chao2" else []
    if f2 == 0 and f1 > 0:
        high = math.inf
        warnings.append(
            f"no entity was found exactly twice ({labels[1]} = 0): the estimate is a "
            "lower bound with no finite upper limit"
        )
    estimate = Estimate(
        method=method,
        n_hat=n_hat,
        se=se,
        ci_low=low,
        ci_high=high,
        level=level,
        interval_method="log",
        n_observed=d,
        n_runs=history.n_runs,
        warnings=tuple(warnings),
        details={labels[0]: f1, labels[1]: f2, "bias_corrected": bias_corrected},
    )
    return widen_for_containment(history, estimate)


def chao1(history: CaptureHistory, level: float = 0.95, bias_corrected: bool = True) -> Estimate:
    """Chao's lower bound in abundance form.

    Uses how many times each entity was returned in total (repeats inside a
    run included): ``f_1`` entities seen once, ``f_2`` seen twice, ``n``
    detections in all.

    * classic: ``N_hat = D + ((n - 1) / n) f_1**2 / (2 f_2)`` (``f_2 > 0``)
    * bias-corrected (default): ``N_hat = D + ((n - 1) / n) f_1 (f_1 - 1) / (2 (f_2 + 1))``

    It is a lower bound on ``N`` in expectation whatever the heterogeneity in
    discoverability, and unbiased when the rarely found entities are equally
    discoverable.  It works with a single run as long as that run returns
    some entities more than once.
    """
    if history.n_runs < 1 or history.n_observed == 0:
        raise InsufficientDataError("chao1 needs at least one run with one entity")
    freq = history.abundance_freq[1:].astype(np.float64)
    n = history.total_detections
    if n == history.n_observed:
        raise InsufficientDataError(
            "chao1 needs repeated detections: every entity was returned exactly once"
        )
    return _chao_estimate(history, freq, (n - 1) / n, bias_corrected, level, "chao1", ("f1", "f2"))


def chao2(history: CaptureHistory, level: float = 0.95, bias_corrected: bool = True) -> Estimate:
    """Chao's lower bound in incidence form.

    Uses in how many of the ``k`` runs each entity was found: ``Q_1`` in
    exactly one run, ``Q_2`` in exactly two.

    * classic: ``N_hat = D + ((k - 1) / k) Q_1**2 / (2 Q_2)`` (``Q_2 > 0``)
    * bias-corrected (default): ``N_hat = D + ((k - 1) / k) Q_1 (Q_1 - 1) / (2 (Q_2 + 1))``

    A lower bound on ``N`` in expectation under any heterogeneity when the
    runs are independent; positively dependent runs push it further down.
    """
    _require_runs(history, 2, "chao2")
    k = history.n_runs
    freq = history.incidence_freq[1:].astype(np.float64)
    return _chao_estimate(history, freq, (k - 1) / k, bias_corrected, level, "chao2", ("Q1", "Q2"))


# -------------------------------------------------------------------- jackknife


def jackknife(history: CaptureHistory, level: float = 0.95, order: int = 1) -> Estimate:
    """First- and second-order jackknife estimators for ``k`` runs.

    * order 1: ``N_hat = D + ((k - 1) / k) Q_1``
    * order 2: ``N_hat = D + ((2k - 3) / k) Q_1 - ((k - 2)**2 / (k (k - 1))) Q_2``

    Both are linear in the frequency counts, ``N_hat = sum_j a_j Q_j``, with
    ``Var(N_hat) = sum_j a_j**2 Q_j - N_hat``.  They reduce the bias of the
    union count under heterogeneity but are not bounds: they over-estimate
    when coverage is high and under-estimate when it is low.
    """
    if order not in (1, 2):
        raise ValueError("jackknife order must be 1 or 2")
    _require_runs(history, 2, f"jackknife{order}")
    k = history.n_runs
    d = history.n_observed
    freq = history.incidence_freq[1:].astype(np.float64)
    grad = np.ones_like(freq)
    if order == 1:
        grad[0] += (k - 1) / k
    else:
        grad[0] += (2 * k - 3) / k
        grad[1] -= (k - 2) ** 2 / (k * (k - 1))
    n_hat = float(np.sum(grad * freq))
    warnings = _overlap_warnings(history)
    if n_hat < d:
        warnings.append("the second-order correction fell below the observed count; clamped")
        n_hat = float(d)
    se = math.sqrt(multinomial_delta_variance(grad, freq, n_hat))
    low, high = log_interval(n_hat, se, d, level)
    estimate = Estimate(
        method=f"jackknife{order}",
        n_hat=n_hat,
        se=se,
        ci_low=low,
        ci_high=high,
        level=level,
        interval_method="log",
        n_observed=d,
        n_runs=k,
        warnings=tuple(warnings),
        details={"Q1": int(freq[0]), "Q2": int(freq[1]) if freq.size > 1 else 0, "order": order},
    )
    return widen_for_containment(history, estimate)


# ---------------------------------------------------------- coverage estimators


@dataclass(frozen=True)
class Coverage:
    """Good-Turing sample coverage and its complement, the missing mass.

    Coverage is the share of *detection probability* that belongs to entities
    already found: the chance that the next detection is of a known entity.
    It is not recall.  Recall counts entities; coverage weights each entity by
    how easy it is to find, so coverage is always the larger of the two when
    discoverability is heterogeneous.
    """

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    level: float
    form: str

    @property
    def missing_mass(self) -> float:
        """Estimated probability that the next detection is a new entity."""
        return 1.0 - self.estimate

    def to_dict(self) -> dict[str, object]:
        return {
            "coverage": json_float(self.estimate),
            "missing_mass": json_float(self.missing_mass),
            "se": json_float(self.se),
            "ci": [json_float(self.ci_low), json_float(self.ci_high)],
            "level": self.level,
            "form": self.form,
        }


def _turing_ratio(f1: float, f2: float, units: float, f2_positive: bool) -> float:
    """The Chao-Jost factor that sharpens Turing's ``f_1 / n``.

    ``units`` is ``n - 1`` for abundance data and ``k - 1`` for incidence data.
    """
    if f1 <= 0.0:
        return 0.0
    if f2_positive:
        return units * f1 / (units * f1 + 2.0 * f2)
    return units * (f1 - 1.0) / (units * (f1 - 1.0) + 2.0)


def _coverage_point(freq: FloatArray, units: float, f2_positive: bool) -> float:
    j = np.arange(1, freq.size + 1, dtype=np.float64)
    total = float(np.sum(j * freq))
    if total <= 0.0:
        return 1.0
    f1 = float(freq[0])
    f2 = float(freq[1]) if freq.size > 1 else 0.0
    return 1.0 - (f1 / total) * _turing_ratio(f1, f2, units, f2_positive)


def _numeric_gradient(fn: Callable[[FloatArray], float], freq: FloatArray) -> FloatArray:
    """Central-difference gradient at the cells that hold at least one entity.

    Cells with a zero count do not enter the multinomial delta variance, so
    their gradient is left at zero.
    """
    grad = np.zeros_like(freq, dtype=np.float64)
    for i in np.flatnonzero(freq > 0):
        step = 1e-4 * max(1.0, float(freq[i]))
        up = freq.copy()
        down = freq.copy()
        up[i] += step
        down[i] -= step
        grad[i] = (fn(up) - fn(down)) / (2.0 * step)
    return grad


def sample_coverage(
    history: CaptureHistory, level: float = 0.95, form: str = "incidence"
) -> Coverage:
    """Good-Turing sample coverage with the Chao-Jost second-order correction.

    * incidence form (``k`` runs, ``U = sum_j j Q_j`` detections):
      ``C_hat = 1 - (Q_1 / U) * (k - 1) Q_1 / ((k - 1) Q_1 + 2 Q_2)``
    * abundance form (``n`` detections, repeats included):
      ``C_hat = 1 - (f_1 / n) * (n - 1) f_1 / ((n - 1) f_1 + 2 f_2)``

    The standard error is the multinomial delta-method value; the interval is
    a normal interval clipped to ``[0, 1]``.
    """
    if form not in ("incidence", "abundance"):
        raise ValueError("form must be 'incidence' or 'abundance'")
    if history.n_observed == 0:
        raise InsufficientDataError("coverage needs at least one observed entity")
    if form == "incidence":
        _require_runs(history, 2, "incidence coverage")
        freq = history.incidence_freq[1:].astype(np.float64)
        units = float(history.n_runs - 1)
        scale = (history.n_runs - 1) / history.n_runs
    else:
        freq = history.abundance_freq[1:].astype(np.float64)
        n = history.total_detections
        units = float(n - 1)
        scale = (n - 1) / n
    f2_positive = freq.size > 1 and freq[1] > 0
    point = _coverage_point(freq, units, f2_positive)
    f0, _ = _chao(freq, scale, True)
    n_hat = history.n_observed + f0
    grad = _numeric_gradient(lambda f: _coverage_point(f, units, f2_positive), freq)
    se = math.sqrt(multinomial_delta_variance(grad, freq, n_hat))
    z = normal_quantile(level)
    return Coverage(
        estimate=point,
        se=se,
        ci_low=max(0.0, point - z * se),
        ci_high=min(1.0, point + z * se),
        level=level,
        form=form,
    )


def _coverage_estimator_point(
    freq: FloatArray,
    cutoff: int,
    units: float,
    correction: float,
    improved: bool,
    f2_positive: bool,
    cv_positive: bool,
) -> tuple[float, float, float]:
    """Shared arithmetic of ACE and ICE.  Returns ``(n_hat, coverage, cv**2)``."""
    rare = freq[:cutoff]
    j = np.arange(1, rare.size + 1, dtype=np.float64)
    d_rare = float(rare.sum())
    d_abun = float(freq[cutoff:].sum())
    n_rare = float(np.sum(j * rare))
    f1 = float(rare[0]) if rare.size else 0.0
    f2 = float(rare[1]) if rare.size > 1 else 0.0
    if n_rare <= 0.0:
        return d_abun, 1.0, 0.0
    ratio = _turing_ratio(f1, f2, units, f2_positive) if improved else 1.0
    cov = 1.0 - (f1 / n_rare) * ratio
    if cov <= 0.0:
        return math.nan, 0.0, 0.0
    gamma2 = 0.0
    if cv_positive and n_rare > 1.0:
        raw = (d_rare / cov) * correction * float(np.sum(j * (j - 1.0) * rare)) / (
            n_rare * (n_rare - 1.0)
        ) - 1.0
        gamma2 = raw
    return d_abun + d_rare / cov + (f1 / cov) * gamma2, cov, gamma2


def _coverage_estimate(
    history: CaptureHistory,
    freq: FloatArray,
    cutoff: int,
    units: float,
    correction: float,
    improved: bool,
    level: float,
    method: str,
    fallback: Callable[[CaptureHistory, float], Estimate],
) -> Estimate:
    d = history.n_observed
    cutoff = max(1, min(cutoff, freq.size))
    f2_positive = freq.size > 1 and freq[1] > 0
    _, cov, gamma2_raw = _coverage_estimator_point(
        freq, cutoff, units, correction, improved, f2_positive, True
    )
    if cov <= 0.0:
        base = fallback(history, level)
        return Estimate(
            method=method,
            n_hat=base.n_hat,
            se=base.se,
            ci_low=base.ci_low,
            ci_high=base.ci_high,
            level=level,
            interval_method=base.interval_method,
            n_observed=d,
            n_runs=history.n_runs,
            warnings=(
                *base.warnings,
                "estimated coverage of the rarely found entities is zero (they were all "
                f"found exactly once); {method} is undefined and the bias-corrected Chao "
                "lower bound is reported instead",
            ),
            details={
                "coverage": 0.0,
                "cv": math.nan,
                "fallback": base.method,
                **{k: v for k, v in base.details.items() if k == "containment_limit"},
            },
        )
    cv_positive = gamma2_raw > 0.0

    def point(f: FloatArray) -> float:
        return _coverage_estimator_point(
            f, cutoff, units, correction, improved, f2_positive, cv_positive
        )[0]

    n_hat = max(point(freq), float(d))
    grad = _numeric_gradient(point, freq)
    se = math.sqrt(multinomial_delta_variance(grad, freq, n_hat))
    low, high = log_interval(n_hat, se, d, level)
    cv = math.sqrt(max(gamma2_raw, 0.0))
    warnings = _overlap_warnings(history) if method == "ice" else []
    if float(freq[1:].sum()) == 0.0:
        # Every entity was found exactly once: nothing bounds N from above.
        high = math.inf
    if cov < 0.5:
        warnings.append(
            f"estimated coverage of the rarely found entities is {cov:.2f}; below 0.5 "
            f"{method} is unstable and usually too low"
        )
    estimate = Estimate(
        method=method,
        n_hat=n_hat,
        se=se,
        ci_low=low,
        ci_high=high,
        level=level,
        interval_method="log",
        n_observed=d,
        n_runs=history.n_runs,
        warnings=tuple(warnings),
        details={"coverage": cov, "cv": cv, "cutoff": cutoff},
    )
    return widen_for_containment(history, estimate)


def ace(history: CaptureHistory, level: float = 0.95, cutoff: int = DEFAULT_CUTOFF) -> Estimate:
    """Abundance-based coverage estimator (ACE).

    Entities returned at most ``cutoff`` times in total are "rare"; the others
    are counted as they are.  With ``D_rare`` rare entities holding ``n_rare``
    detections,

    ``C = 1 - f_1 / n_rare``

    ``cv**2 = max(D_rare / C * sum_j j (j - 1) f_j / (n_rare (n_rare - 1)) - 1, 0)``

    ``N_hat = D_abundant + D_rare / C + (f_1 / C) * cv**2``

    The ``cv`` term corrects for heterogeneous discoverability among the rare
    entities.  Needs repeated detections, like :func:`chao1`.
    """
    if history.n_runs < 1 or history.n_observed == 0:
        raise InsufficientDataError("ace needs at least one run with one entity")
    if history.total_detections == history.n_observed:
        raise InsufficientDataError(
            "ace needs repeated detections: every entity was returned exactly once"
        )
    freq = history.abundance_freq[1:].astype(np.float64)
    # Totals above ABUNDANCE_CAP share one cell of the frequency table, so the
    # rare group cannot reach beyond it.
    cutoff = min(cutoff, ABUNDANCE_CAP)
    return _coverage_estimate(
        history, freq, cutoff, float(history.total_detections - 1), 1.0, False, level, "ace", chao1
    )


def ice(history: CaptureHistory, level: float = 0.95, cutoff: int = DEFAULT_CUTOFF) -> Estimate:
    """Incidence-based coverage estimator (ICE).

    Entities found by at most ``cutoff`` runs are "infrequent" (with ten runs
    or fewer that is every entity).  With ``D_inf`` infrequent entities holding
    ``U_inf`` detections,

    ``C = 1 - (Q_1 / U_inf) * (k - 1) Q_1 / ((k - 1) Q_1 + 2 Q_2)``

    ``cv**2 = max(D_inf / C * k / (k - 1) * sum_j j (j - 1) Q_j / (U_inf (U_inf - 1)) - 1, 0)``

    ``N_hat = D_frequent + D_inf / C + (Q_1 / C) * cv**2``

    This is the sample-coverage estimator for heterogeneous capture
    probabilities with independent runs.
    """
    _require_runs(history, 2, "ice")
    k = history.n_runs
    freq = history.incidence_freq[1:].astype(np.float64)
    return _coverage_estimate(
        history, freq, cutoff, float(k - 1), k / (k - 1), True, level, "ice", chao2
    )
