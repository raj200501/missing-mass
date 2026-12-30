"""Log-linear capture-recapture models with heterogeneity and source-dependence terms.

The ``k`` runs of a :class:`~missing_mass.history.CaptureHistory` cross-classify
the entities into ``2**k`` capture patterns.  Pattern ``h`` is a bitmask (bit
``t`` set when run ``t`` returned the entity); the pattern with no bit set is
the cell of entities that no run has found, and its count is what has to be
estimated.

Model
-----
The ``2**k - 1`` observable cell counts ``y_h`` (zeros included) are modelled as
independent Poisson variables with

``log mu_h = b0 + sum_t b_t x_ht + (optional interaction terms)``,

where ``x_ht = 1`` if pattern ``h`` contains run ``t``.  Every indicator of the
unobserved cell is zero, so its expected count is ``mu_0 = exp(b0)`` and

``N_hat = D + exp(b0)``,

with ``D`` the number of observed entities.  Fitting the Poisson model to the
observable cells is the conditional maximum-likelihood method for an incomplete
multinomial table.  With ``cov`` the inverse Fisher information of the fit,

``Var(N_hat) = mu_0 + mu_0**2 * cov[0, 0]``.

For two runs with cell counts ``a`` (first run only), ``b`` (second run only)
and ``c`` (both) the main-effects model is saturated and these formulas reduce
to the two-sample estimate ``N_hat = (a + c)(b + c) / c`` with
``Var = a b (a + c)(b + c) / c**3``.

Terms
-----
* Main effects for every run are always present.  On their own they give the
  independence model: runs detect entities independently and every entity is
  equally detectable within a run.
* The heterogeneity term is one column equal to ``C(j, 2)``, ``j`` being the
  number of runs in the pattern: a single pairwise interaction shared by all
  pairs of runs.  It is the log-linear form of a Rasch-type model in which the
  entities have normally distributed detectability effects.
* A source-dependence term for the pair ``(a, b)`` is the column
  ``x_ha * x_hb``.  It describes two runs that are more alike than the rest,
  for example two runs of the same retrieval mode or of near-identical queries.

Interaction terms need at least three runs.  The sum of all ``C(k, 2)`` pair
columns equals the heterogeneity column, so some combinations of terms are not
identified; rank-deficient designs are rejected.

Every model assumes that the highest-order interaction left out is zero.  That
assumption cannot be checked from the data, because it concerns exactly the
cell that is not observed.

Choosing the terms
------------------
:func:`select_model` searches forward from the independence model, one term at
a time, by AIC (default) or BIC.  A single selected model hides the fact that
several models usually fit about equally well and disagree about the unseen
cell, so the default estimate of :func:`loglinear` averages over the models
met on the search path (:func:`average_models`) with Akaike weights

``w_m = exp(-Delta_m / 2) / sum_j exp(-Delta_j / 2)``,  ``Delta_m = AIC_m - min AIC``,

``N_hat = sum_m w_m N_m``,
``se = sum_m w_m sqrt(se_m**2 + (N_m - N_hat)**2)``

(Buckland, Burnham and Augustin 1997).  The second term inside the root is the
disagreement between models; it is what a single-model interval leaves out.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln, xlogy

from missing_mass.boundary import containment
from missing_mass.core import Estimate, FloatArray, InsufficientDataError, log_interval
from missing_mass.glm import PoissonFit, RankDeficientError, fit_poisson
from missing_mass.history import CaptureHistory

__all__ = [
    "MAX_LOGLINEAR_RUNS",
    "LogLinearFit",
    "LogLinearModel",
    "ModelAverage",
    "average_models",
    "design_matrix",
    "fit_loglinear",
    "loglinear",
    "profile_interval",
    "select_model",
]

#: Largest number of runs for which the ``2**k`` pattern table is modelled.
MAX_LOGLINEAR_RUNS = 12
#: Identifiability guard: candidates with ``mu0`` above this multiple of ``D`` are rejected.
_IDENTIFIABILITY_FACTOR = 1e4
#: Identifiability guard: largest acceptable standard error of a candidate model as a
#: fraction of its own estimate of ``N``.
_MAX_RELATIVE_ERROR = 0.5
#: The profile-likelihood search for the upper limit stops at this multiple of ``D``.
_PROFILE_CAP_FACTOR = 1e7
#: Maximum number of rows of the criterion table stored in ``Estimate.details``.
_TABLE_ROWS = 30
#: Interaction terms the automatic selection of :func:`loglinear` may add.  Each
#: step fits up to ``C(k, 2) + 1`` models, so the cap bounds the running time.
_AUTO_MAX_TERMS = 8
#: Criterion values closer than this (relative to ``1 + |value|``) count as tied.
_TIE_TOLERANCE = 1e-9
_CRITERIA = ("aic", "bic")
_INTERVALS = ("log", "profile")


@dataclass(frozen=True)
class LogLinearModel:
    """Specification of a log-linear capture-recapture model.

    Parameters
    ----------
    pairs:
        Pairs of run indices ``(a, b)`` that receive their own interaction
        term.  Pairs are stored with ``a < b``, sorted and without duplicates.
    heterogeneity:
        Whether to include the common pairwise interaction ``C(j, 2)``.
    """

    pairs: tuple[tuple[int, int], ...] = ()
    heterogeneity: bool = False

    def __post_init__(self) -> None:
        cleaned: set[tuple[int, int]] = set()
        try:
            raw = [tuple(pair) for pair in self.pairs]
        except TypeError as exc:
            raise ValueError("pairs must be a sequence of (run, run) index pairs") from exc
        for pair in raw:
            if len(pair) != 2:
                raise ValueError("every pair must hold exactly two run indices")
            if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in pair):
                raise ValueError("run indices must be integers")
            a, b = int(pair[0]), int(pair[1])
            if a < 0 or b < 0:
                raise ValueError("run indices must be non-negative")
            if a == b:
                raise ValueError("a pair must name two different runs")
            cleaned.add((min(a, b), max(a, b)))
        object.__setattr__(self, "pairs", tuple(sorted(cleaned)))
        object.__setattr__(self, "heterogeneity", bool(self.heterogeneity))

    @property
    def name(self) -> str:
        """Readable model name such as ``"heterogeneity+pair(0,2)"``."""
        base = "heterogeneity" if self.heterogeneity else "independence"
        return base + "".join(f"+pair({a},{b})" for a, b in self.pairs)

    @property
    def n_terms(self) -> int:
        """Number of interaction terms on top of the main effects."""
        return len(self.pairs) + int(self.heterogeneity)


@dataclass(frozen=True, eq=False)
class LogLinearFit:
    """A fitted log-linear model and the population-size estimate it implies.

    Attributes
    ----------
    model:
        The fitted specification.
    n_hat:
        ``D + mu0``; ``inf`` when no entity was found by more than one run.
    se:
        ``sqrt(mu0 + mu0**2 * cov[0, 0])``; ``nan`` when unavailable.
    mu0:
        Expected count of the unobserved cell, ``exp(coef[0])``.
    loglik:
        Poisson log-likelihood of the observable cells, including ``-log(y!)``.
    aic, bic:
        ``-2 loglik + 2 p`` and ``-2 loglik + p log(D)``.  The sample size in
        BIC is the number of observed entities ``D``, not the number of cells.
    deviance, df_resid:
        Residual deviance against the saturated table and its degrees of
        freedom ``(2**k - 1) - p``.
    n_params:
        Number of coefficients ``p``, intercept included.
    converged:
        Whether the maximum-likelihood estimate was reached; see
        :class:`missing_mass.glm.PoissonFit`.
    coef, cov, column_names:
        Coefficients, their asymptotic covariance and the column labels.
    """

    model: LogLinearModel
    n_hat: float
    se: float
    mu0: float
    loglik: float
    aic: float
    bic: float
    deviance: float
    df_resid: int
    n_params: int
    converged: bool
    coef: FloatArray
    cov: FloatArray
    column_names: tuple[str, ...]

    def criterion(self, name: str) -> float:
        """Value of the information criterion ``"aic"`` or ``"bic"``."""
        return self.aic if _check_criterion(name) == "aic" else self.bic


# --------------------------------------------------------------------- validation


def _check_criterion(criterion: str) -> str:
    if criterion not in _CRITERIA:
        raise ValueError(f"criterion must be one of {_CRITERIA}, got {criterion!r}")
    return criterion


def _check_run_count(k: int) -> None:
    if k > MAX_LOGLINEAR_RUNS:
        raise InsufficientDataError(
            f"{k} runs give a table of 2**{k} capture patterns, too many to model; pool the "
            f"runs into at most {MAX_LOGLINEAR_RUNS} samples (CaptureHistory.pool) first"
        )


def _check_history(history: CaptureHistory) -> tuple[int, int]:
    if not isinstance(history, CaptureHistory):
        raise TypeError("history must be a CaptureHistory")
    k, d = history.n_runs, history.n_observed
    if k < 2:
        raise InsufficientDataError("log-linear models need at least two runs")
    _check_run_count(k)
    if d == 0:
        raise InsufficientDataError("no entities were observed, so there is nothing to model")
    return k, d


def _check_model(model: LogLinearModel) -> LogLinearModel:
    if not isinstance(model, LogLinearModel):
        raise TypeError("model must be a LogLinearModel")
    return model


def _no_overlap(history: CaptureHistory) -> bool:
    return int(np.max(history.detections)) <= 1


def _total_overlap(history: CaptureHistory) -> bool:
    return int(np.min(history.detections)) == history.n_runs


# ------------------------------------------------------------------------- design


def design_matrix(k: int, model: LogLinearModel) -> tuple[FloatArray, tuple[str, ...]]:
    """Design matrix of a log-linear model on the observable capture patterns.

    Parameters
    ----------
    k:
        Number of runs.
    model:
        Terms to include.

    Returns
    -------
    X, names:
        ``X`` has one row per bitmask ``1, ..., 2**k - 1`` in increasing order.
        Column 0 is the intercept, columns ``1..k`` are the run indicators
        ``x_ht``, followed by the heterogeneity column ``C(j, 2)`` (if
        requested) and one column ``x_ha * x_hb`` per pair.  ``names`` labels
        the columns: ``"intercept"``, ``"run0"``, ..., ``"heterogeneity"``,
        ``"pair(a,b)"``.

    Raises
    ------
    InsufficientDataError
        If ``k < 1``, ``k`` exceeds :data:`MAX_LOGLINEAR_RUNS`, or interaction
        terms are requested with fewer than three runs.
    ValueError
        If a pair refers to a run index outside ``0..k-1``.
    """
    _check_model(model)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError("k must be an integer")
    k = int(k)
    if k < 1:
        raise InsufficientDataError("a capture-pattern table needs at least one run")
    _check_run_count(k)
    if model.n_terms and k < 3:
        raise InsufficientDataError(
            "heterogeneity and source-dependence terms need at least three runs"
        )
    for a, b in model.pairs:
        if b >= k:
            raise ValueError(f"pair({a},{b}) refers to a run outside 0..{k - 1}")
    masks = np.arange(1, 1 << k, dtype=np.int64)
    bits = ((masks[:, None] >> np.arange(k, dtype=np.int64)) & 1).astype(np.float64)
    columns: list[FloatArray] = [np.ones(masks.shape[0], dtype=np.float64)]
    names = ["intercept"]
    for t in range(k):
        columns.append(bits[:, t])
        names.append(f"run{t}")
    if model.heterogeneity:
        j = bits.sum(axis=1)
        columns.append(j * (j - 1.0) / 2.0)
        names.append("heterogeneity")
    for a, b in model.pairs:
        columns.append(bits[:, a] * bits[:, b])
        names.append(f"pair({a},{b})")
    return np.column_stack(columns), tuple(names)


# ------------------------------------------------------------------------ fitting


def _summarise(
    model: LogLinearModel,
    fit: PoissonFit,
    names: tuple[str, ...],
    d: int,
    no_overlap: bool,
) -> LogLinearFit:
    p = int(fit.coef.shape[0])
    b0 = float(fit.coef[0])
    converged = fit.converged
    if no_overlap:
        mu0, se, converged = math.inf, math.nan, False
    else:
        mu0 = math.exp(b0) if b0 < 700.0 else math.inf
        var = mu0 + mu0 * mu0 * float(fit.cov[0, 0]) if math.isfinite(mu0) else math.nan
        se = math.sqrt(var) if math.isfinite(var) and var >= 0.0 else math.nan
    return LogLinearFit(
        model=model,
        n_hat=d + mu0,
        se=se,
        mu0=mu0,
        loglik=fit.loglik,
        aic=-2.0 * fit.loglik + 2.0 * p,
        bic=-2.0 * fit.loglik + p * math.log(d),
        deviance=fit.deviance,
        df_resid=fit.df_resid,
        n_params=p,
        converged=converged,
        coef=fit.coef,
        cov=fit.cov,
        column_names=names,
    )


def fit_loglinear(history: CaptureHistory, model: LogLinearModel) -> LogLinearFit:
    """Fit one log-linear model to the capture-pattern table of ``history``.

    The Poisson regression is fitted to the ``2**k - 1`` observable cells and
    the estimate is ``N_hat = D + exp(b0)`` with
    ``Var(N_hat) = mu0 + mu0**2 * cov[0, 0]`` (see the module docstring).

    When no entity was found by more than one run the likelihood increases
    without bound as ``mu0`` grows; the result then has ``n_hat = inf``,
    ``se = nan`` and ``converged = False``.

    Raises
    ------
    InsufficientDataError
        Fewer than two runs, more than :data:`MAX_LOGLINEAR_RUNS` runs, no
        observed entity, or interaction terms with fewer than three runs.
    missing_mass.glm.RankDeficientError
        If the terms of ``model`` are linearly dependent on this table (for
        example heterogeneity together with every pair, or more coefficients
        than cells).
    """
    k, d = _check_history(history)
    design, names = design_matrix(k, _check_model(model))
    y = history.pattern_counts[1:].astype(np.float64)
    fit = fit_poisson(design, y)
    return _summarise(model, fit, names, d, _no_overlap(history))


def _extensions(model: LogLinearModel, k: int) -> Iterator[LogLinearModel]:
    if not model.heterogeneity:
        yield LogLinearModel(pairs=model.pairs, heterogeneity=True)
    present = set(model.pairs)
    for a in range(k):
        for b in range(a + 1, k):
            if (a, b) not in present:
                yield LogLinearModel(
                    pairs=(*model.pairs, (a, b)), heterogeneity=model.heterogeneity
                )


def _relative_error(fit: LogLinearFit) -> float:
    """Standard error of the estimate of ``N`` as a fraction of the estimate."""
    if not (math.isfinite(fit.se) and math.isfinite(fit.n_hat) and fit.n_hat > 0.0):
        return math.inf
    return fit.se / fit.n_hat


def _acceptable(fit: LogLinearFit, limit: float) -> bool:
    return (
        fit.converged
        and fit.df_resid >= 1
        and math.isfinite(fit.se)
        and math.isfinite(fit.mu0)
        and fit.mu0 <= limit
        and _relative_error(fit) <= _MAX_RELATIVE_ERROR
    )


def select_model(
    history: CaptureHistory,
    criterion: str = "aic",
    max_terms: int | None = None,
) -> tuple[LogLinearFit, tuple[LogLinearFit, ...]]:
    """Forward stepwise selection of interaction terms.

    The search starts at the independence model.  At each step every model
    that adds one term (the heterogeneity term or one pair) to the current
    model is fitted, and the candidate with the lowest criterion replaces the
    current model if it improves on it.  The search stops when no candidate
    improves the criterion, when ``max_terms`` terms have been added or when
    no residual degree of freedom would remain.

    Candidates whose criteria are equal (within ``1e-9`` relative) are told
    apart by their estimates, not by their position: the one with the larger
    ``n_hat`` is taken, so the result does not depend on the order of the runs
    and a tie is resolved towards the lower recall.

    A candidate is eligible only if

    1. its design has full column rank,
    2. it keeps at least one residual degree of freedom,
    3. the fit converged with a finite standard error,
    4. ``mu0 <= 1e4 * max(D, 1)``, and
    5. its standard error is at most half of its estimate of ``N``.

    Rules 4 and 5 are identifiability guards.  A model can describe the
    observed cells well and still leave the unseen cell undetermined: every
    interaction term moves information away from the intercept, and with
    enough of them the fit explains the overlaps by dependence alone and puts
    an arbitrary number of entities in the unseen cell.  The signature is an
    estimate whose own standard error is of the size of the estimate.  Such a
    model is not accepted while a simpler one is available.  The independence
    model is the starting point and is exempt.

    ``AIC = -2 loglik + 2 p`` and ``BIC = -2 loglik + p log(D)``, with ``p`` the
    number of coefficients and ``D`` the number of observed entities: the
    sample size for BIC is the number of entities, not the number of cells.

    Parameters
    ----------
    history:
        Capture history with between 2 and :data:`MAX_LOGLINEAR_RUNS` runs.
    criterion:
        ``"aic"`` or ``"bic"``.
    max_terms:
        Maximum number of interaction terms to add; ``None`` for no limit
        other than the degrees of freedom.

    Returns
    -------
    chosen, evaluated:
        The selected fit and every fit that was computed, in evaluation order
        (the independence model first).  With two runs only the independence
        model is evaluated.
    """
    crit = _check_criterion(criterion)
    if max_terms is not None and (
        isinstance(max_terms, bool) or not isinstance(max_terms, (int, np.integer)) or max_terms < 0
    ):
        raise ValueError("max_terms must be a non-negative integer or None")
    k, d = _check_history(history)
    current = fit_loglinear(history, LogLinearModel())
    evaluated = [current]
    if k < 3:
        return current, tuple(evaluated)
    n_cells = (1 << k) - 1
    limit = _IDENTIFIABILITY_FACTOR * max(d, 1)
    while True:
        if max_terms is not None and current.model.n_terms >= max_terms:
            break
        if n_cells - (current.n_params + 1) < 1:
            break
        eligible: list[LogLinearFit] = []
        for candidate in _extensions(current.model, k):
            try:
                fit = fit_loglinear(history, candidate)
            except RankDeficientError:
                continue
            evaluated.append(fit)
            if _acceptable(fit, limit):
                eligible.append(fit)
        best = _best_candidate(eligible, crit)
        if best is None or not best.criterion(crit) < current.criterion(crit) - 1e-9:
            break
        current = best
    return current, tuple(evaluated)


def _best_candidate(eligible: list[LogLinearFit], crit: str) -> LogLinearFit | None:
    """Candidate with the lowest criterion; ties go to the larger estimate.

    Two different models can reach exactly the same criterion on a small table
    with repeated counts.  Taking the first of them would make the result
    depend on the order of the runs, so a tie is broken by the estimates
    themselves: the larger ``n_hat`` (the lower recall) wins, then the larger
    standard error.
    """
    if not eligible:
        return None
    lowest = min(fit.criterion(crit) for fit in eligible)
    tolerance = _TIE_TOLERANCE * (1.0 + abs(lowest))
    tied = [fit for fit in eligible if fit.criterion(crit) <= lowest + tolerance]
    return max(tied, key=lambda fit: (fit.n_hat, fit.se))


@dataclass(frozen=True, eq=False)
class ModelAverage:
    """Akaike-weighted average over the models met by the forward search.

    Attributes
    ----------
    n_hat:
        ``sum_m w_m N_m``.
    se:
        Unconditional standard error ``sum_m w_m sqrt(se_m**2 + (N_m - n_hat)**2)``,
        which includes the disagreement between models.
    fits, weights:
        The models averaged, ordered by increasing criterion, and their
        weights (which add up to 1).
    best:
        The model the forward search selected.
    evaluated:
        Every fit that was computed, as returned by :func:`select_model`.
    """

    n_hat: float
    se: float
    fits: tuple[LogLinearFit, ...]
    weights: tuple[float, ...]
    best: LogLinearFit
    evaluated: tuple[LogLinearFit, ...]


def average_models(
    history: CaptureHistory,
    criterion: str = "aic",
    max_terms: int | None = None,
) -> ModelAverage:
    """Average the population estimate over the models of the forward search.

    :func:`select_model` is run first.  The models averaged are the eligible
    ones among those it evaluated (the neighbours of every model on the search
    path), together with the selected model itself.  Model ``m`` gets the
    weight ``w_m`` proportional to ``exp(-(c_m - c_min) / 2)``, where ``c`` is
    the criterion, and

    ``n_hat = sum_m w_m N_m``,
    ``se = sum_m w_m sqrt(se_m**2 + (N_m - n_hat)**2)``.

    With AIC these are Akaike weights and the standard error is the
    unconditional one of Buckland, Burnham and Augustin (1997); with BIC the
    weights approximate posterior model probabilities under equal priors.

    The result does not depend on the order of the runs: the set of models
    visited is determined by the criterion values and, for exact ties, by the
    estimates (see :func:`select_model`).

    Raises
    ------
    InsufficientDataError, ValueError
        As for :func:`select_model`.
    """
    crit = _check_criterion(criterion)
    chosen, evaluated = select_model(history, crit, max_terms)
    limit = _IDENTIFIABILITY_FACTOR * max(history.n_observed, 1)
    pool: dict[LogLinearModel, LogLinearFit] = {chosen.model: chosen}
    for fit in evaluated:
        if _acceptable(fit, limit):
            pool.setdefault(fit.model, fit)
    usable = [fit for fit in pool.values() if math.isfinite(fit.n_hat) and math.isfinite(fit.se)]
    if not usable:
        return ModelAverage(chosen.n_hat, chosen.se, (chosen,), (1.0,), chosen, evaluated)
    usable.sort(key=lambda fit: (fit.criterion(crit), fit.model.name))
    values = np.array([fit.criterion(crit) for fit in usable], dtype=np.float64)
    raw = np.exp(-0.5 * (values - np.min(values)))
    weights = raw / raw.sum()
    estimates = np.array([fit.n_hat for fit in usable], dtype=np.float64)
    errors = np.array([fit.se for fit in usable], dtype=np.float64)
    n_hat = float(weights @ estimates)
    se = float(weights @ np.sqrt(errors**2 + (estimates - n_hat) ** 2))
    return ModelAverage(
        n_hat=n_hat,
        se=se,
        fits=tuple(usable),
        weights=tuple(float(w) for w in weights),
        best=chosen,
        evaluated=evaluated,
    )


# --------------------------------------------------------------- profile likelihood


def _profile_loglik(n_total: float, d: int, design: FloatArray, observed: FloatArray) -> float:
    """Multinomial log-likelihood at ``N = n_total``, maximised over the model."""
    n0 = max(n_total - d, 0.0)
    counts = np.concatenate((np.array([n0]), observed))
    fit = fit_poisson(design, counts)
    total = float(fit.fitted.sum())
    if not (math.isfinite(total) and total > 0.0):
        return -math.inf
    prob = fit.fitted / total
    value = gammaln(d + n0 + 1.0) - gammaln(n0 + 1.0) + np.sum(xlogy(counts, prob))
    return float(value)


def profile_interval(
    history: CaptureHistory, model: LogLinearModel, level: float
) -> tuple[float, float]:
    """Profile-likelihood confidence interval for ``N``.

    For a trial value ``N >= D`` the count ``n0 = N - D`` (real-valued) is put
    in the unobserved cell, whose design row is the intercept alone, and the
    Poisson model is fitted to the completed table of ``2**k`` cells.  With
    cell probabilities ``p_h = mu_h / N`` (the fitted means add up to ``N``
    because the model has an intercept) the multinomial log-likelihood is

    ``l(N) = lgamma(N + 1) - lgamma(N - D + 1) + n0 log p_0 + sum_h y_h log p_h``.

    The interval is ``{N : 2 (l_max - l(N)) <= chi2.ppf(level, 1)}``.  ``l_max``
    is located by bounded scalar optimisation over ``N`` in
    ``[D, 1e7 * max(D, 1)]`` and the two limits by root finding.  The lower
    limit is never below ``D``; the upper limit is ``inf`` when the profile
    does not drop by the required amount inside the search range.

    The interval is not symmetric around the estimate: it reflects the
    right-skewed sampling distribution of ``N_hat`` and needs no standard error.

    Raises
    ------
    ValueError
        If ``level`` is not strictly between 0 and 1.
    InsufficientDataError, missing_mass.glm.RankDeficientError
        As for :func:`fit_loglinear`.
    """
    if not (isinstance(level, (int, float, np.floating)) and 0.0 < level < 1.0):
        raise ValueError(f"confidence level must be in (0, 1), got {level!r}")
    k, d = _check_history(history)
    partial, _ = design_matrix(k, _check_model(model))
    if _no_overlap(history):
        return float(d), math.inf
    first_row = np.zeros((1, partial.shape[1]), dtype=np.float64)
    first_row[0, 0] = 1.0
    design = np.vstack((first_row, partial))
    observed = history.pattern_counts[1:].astype(np.float64)
    cap = _PROFILE_CAP_FACTOR * max(d, 1)
    s_cap = math.log1p(cap - d)

    cache: dict[float, float] = {}

    def loglik(s: float) -> float:
        if s not in cache:
            cache[s] = _profile_loglik(d + math.expm1(s), d, design, observed)
        return cache[s]

    result = optimize.minimize_scalar(
        lambda s: -loglik(float(s)), bounds=(0.0, s_cap), method="bounded", options={"xatol": 1e-9}
    )
    s_best = min(max(float(result.x), 0.0), s_cap)
    conditional = fit_loglinear(history, model)
    starts = [0.0]
    if math.isfinite(conditional.mu0) and 0.0 <= conditional.mu0 <= cap - d:
        starts.append(math.log1p(conditional.mu0))
    for s in starts:
        if loglik(s) > loglik(s_best):
            s_best = s
    l_max = loglik(s_best)
    if not math.isfinite(l_max):
        return float(d), math.inf
    drop = float(stats.chi2.ppf(level, 1))

    def excess(s: float) -> float:
        return 2.0 * (l_max - loglik(s)) - drop

    if s_best <= 0.0 or excess(0.0) <= 0.0:
        lower = float(d)
    else:
        root = float(optimize.brentq(excess, 0.0, s_best, xtol=1e-12, rtol=1e-12))
        lower = max(float(d), d + math.expm1(root))

    inside, step = s_best, 0.25
    upper = math.inf
    while inside < s_cap:
        outside = min(inside + step, s_cap)
        if excess(outside) > 0.0:
            root = float(optimize.brentq(excess, inside, outside, xtol=1e-12, rtol=1e-12))
            upper = d + math.expm1(root)
            break
        inside, step = outside, step * 2.0
    return lower, upper


# ---------------------------------------------------------------------- estimator


def _resolve_model(model: str | LogLinearModel) -> LogLinearModel | None:
    if isinstance(model, LogLinearModel):
        return model
    if model == "auto":
        return None
    if model == "independence":
        return LogLinearModel()
    if model == "heterogeneity":
        return LogLinearModel(heterogeneity=True)
    raise ValueError(
        f"model must be 'auto', 'independence', 'heterogeneity' or a LogLinearModel, got {model!r}"
    )


def _criterion_table(
    evaluated: tuple[LogLinearFit, ...],
    crit: str,
    weights: dict[LogLinearModel, float] | None = None,
) -> list[dict[str, Any]]:
    """Best evaluated models; ``weight`` is the share in the average (0 if left out)."""
    unique: dict[LogLinearModel, LogLinearFit] = {}
    for fit in evaluated:
        unique.setdefault(fit.model, fit)
    ranked = sorted(unique.values(), key=lambda fit: (fit.criterion(crit), fit.model.name))
    rows: list[dict[str, Any]] = []
    for fit in ranked[:_TABLE_ROWS]:
        row: dict[str, Any] = {
            "model": fit.model.name,
            "aic": fit.aic,
            "bic": fit.bic,
            "n_hat": fit.n_hat,
        }
        if weights is not None:
            row["weight"] = weights.get(fit.model, 0.0)
        rows.append(row)
    return rows


def loglinear(
    history: CaptureHistory,
    level: float = 0.95,
    model: str | LogLinearModel = "auto",
    criterion: str = "aic",
    interval: str = "log",
    average: bool | None = None,
) -> Estimate:
    """Estimate the number of discoverable entities with a log-linear model.

    Parameters
    ----------
    history:
        Capture history with between 2 and :data:`MAX_LOGLINEAR_RUNS` runs.
    level:
        Two-sided confidence level in (0, 1).
    model:
        ``"auto"`` searches the terms with :func:`select_model`, adding at
        most eight interaction terms (call :func:`select_model` or
        :func:`average_models` directly for a different limit);
        ``"independence"`` and ``"heterogeneity"`` fit that model; a
        :class:`LogLinearModel` is fitted as given.
    criterion:
        ``"aic"`` or ``"bic"``, used by the automatic search and reported in
        the details.
    interval:
        ``"log"`` for the log-normal interval on the unseen count
        (:func:`missing_mass.core.log_interval`) or ``"profile"`` for the
        profile-likelihood interval (:func:`profile_interval`), which is
        defined for a single model.
    average:
        Only for ``model="auto"``.  ``True`` reports the weighted average over
        the models of the search with its unconditional standard error
        (:func:`average_models`); ``False`` reports the single selected model,
        whose interval ignores the uncertainty of the selection.  The default
        ``None`` averages, except with ``interval="profile"``, which needs a
        single model.

    Returns
    -------
    Estimate
        ``method`` is ``"loglinear"``.  ``details`` holds ``model`` (the
        selected model), ``averaged``, the criterion, ``aic``, ``bic``,
        ``deviance``, ``df_resid`` and ``coefficients`` of the selected model,
        ``mu0`` (the reported unseen count), ``n_models_considered``,
        ``n_models_averaged`` and ``criterion_table``: the best (at most 30)
        evaluated models as ``{model, aic, bic, n_hat, weight}`` rows, where
        ``weight`` is 0 for a model that was not averaged.

    Notes
    -----
    Warnings are attached when only two runs are available (the independence
    assumption cannot be tested), when the fit did not converge, when the
    search fell back to the independence model because every better-scoring
    candidate failed the eligibility rules, and for the degenerate tables:
    no overlap at all (``n_hat = inf``, interval ``(D, inf)``) and a run that
    returned every entity found, of which total overlap is a special case.

    A run that contains every observed entity is fitted with a detection
    probability of 1 by every model of the family, whatever its other terms,
    so ``n_hat = D`` with a standard error of 0 and no model is fitted or
    selected.  The interval is then ``(D, L)`` with ``L`` the exact limit of
    :func:`missing_mass.core.containment_upper_limit` for that run against
    the entities found by the other runs, ``interval_method`` is ``"exact"``
    and ``details["containment_limit"]`` holds ``L``.

    Raises
    ------
    InsufficientDataError
        Fewer than two runs, more than :data:`MAX_LOGLINEAR_RUNS` runs (pool
        the runs first), no observed entity, or interaction terms requested
        with only two runs.
    ValueError
        Unknown ``model``, ``criterion`` or ``interval``, ``level`` outside
        (0, 1), or the profile interval requested for a model average.
    """
    if not (isinstance(level, (int, float, np.floating)) and 0.0 < level < 1.0):
        raise ValueError(f"confidence level must be in (0, 1), got {level!r}")
    crit = _check_criterion(criterion)
    if interval not in _INTERVALS:
        raise ValueError(f"interval must be one of {_INTERVALS}, got {interval!r}")
    requested = _resolve_model(model)
    k, d = _check_history(history)
    if requested is not None:
        design_matrix(k, requested)
    if average is None:
        average = interval != "profile"
    elif average and interval == "profile" and requested is None:
        raise ValueError(
            "the profile-likelihood interval belongs to a single model; pass average=False "
            "or name a model"
        )
    averaged = requested is None and bool(average) and k >= 3
    notes: list[str] = []
    if k == 2:
        notes.append(
            "only two runs: the independence model is the only estimable model and "
            "dependence between the runs cannot be tested"
        )

    def build(
        n_hat: float,
        se: float,
        low: float,
        high: float,
        details: dict[str, Any],
        built: str = interval,
    ) -> Estimate:
        return Estimate(
            method="loglinear",
            n_hat=n_hat,
            se=se,
            ci_low=low,
            ci_high=high,
            level=float(level),
            interval_method=built,
            n_observed=d,
            n_runs=k,
            warnings=tuple(notes),
            details=details,
        )

    label = "auto" if requested is None else requested.name
    if _no_overlap(history):
        notes.append(
            "no entity was found by more than one run: the likelihood has no finite "
            "maximum and the number of unseen entities cannot be bounded from above"
        )
        details = _degenerate_details(label, crit, math.inf)
        return build(math.inf, math.nan, float(d), math.inf, details)
    found = containment(history, float(level))
    if found is not None:
        # Raising the coefficient of a containing run and lowering the
        # intercept by the same amount leaves every cell that the run is part
        # of unchanged and shrinks all others, none of which holds a count:
        # the likelihood of every model in the family increases all the way
        # to an unseen cell of zero.  Fitting would only chase that limit.
        if _total_overlap(history):
            notes.append(
                "every entity was found by every run: the estimate equals the number of "
                "observed entities and its standard error of 0 understates the uncertainty"
            )
        else:
            notes.append(
                "a run that returned every entity found is fitted with a detection "
                "probability of 1 by every model: the estimate equals the number of observed "
                "entities, its standard error of 0 understates the uncertainty and no model "
                "is selected"
            )
        notes.append(found.message())
        details = _degenerate_details(label, crit, 0.0)
        details["containment_limit"] = found.limit
        return build(float(d), 0.0, float(d), max(float(d), found.limit), details, "exact")

    weights: dict[LogLinearModel, float] = {}
    if requested is None:
        combined = average_models(history, crit, max_terms=_AUTO_MAX_TERMS)
        chosen, evaluated = combined.best, combined.evaluated
        base = evaluated[0]
        if chosen.model.n_terms == 0 and any(
            fit.criterion(crit) < base.criterion(crit) - 1e-9 for fit in evaluated[1:]
        ):
            notes.append(
                "the model search fell back to the independence model: every candidate with "
                f"a better {crit.upper()} failed to converge or was not identifiable"
            )
        if averaged:
            weights = {
                fit.model: weight
                for fit, weight in zip(combined.fits, combined.weights, strict=True)
            }
    else:
        chosen = fit_loglinear(history, requested)
        evaluated = (chosen,)
    if not chosen.converged:
        notes.append(
            f"the {chosen.model.name} model did not converge (zero counts push a coefficient "
            "to infinity); the estimate and its standard error are unreliable"
        )
    elif chosen.mu0 > _IDENTIFIABILITY_FACTOR * max(d, 1):
        notes.append(
            f"the {chosen.model.name} model puts more than 1e4 times the observed count in "
            "the unseen cell; the model is not identified by these data"
        )

    n_hat, se = chosen.n_hat, chosen.se
    if averaged and math.isfinite(combined.n_hat) and math.isfinite(combined.se):
        n_hat, se = combined.n_hat, combined.se
    else:
        averaged = False
    if interval == "profile" and math.isfinite(chosen.n_hat):
        low, high = profile_interval(history, chosen.model, float(level))
    else:
        low, high = log_interval(n_hat, se, d, float(level))
    details = {
        "model": chosen.model.name,
        "averaged": averaged,
        "criterion": crit,
        "aic": chosen.aic,
        "bic": chosen.bic,
        "deviance": chosen.deviance,
        "df_resid": chosen.df_resid,
        "mu0": n_hat - d,
        "n_params": chosen.n_params,
        "converged": chosen.converged,
        "n_models_considered": len(evaluated),
        "n_models_averaged": len(weights) if averaged else 1,
        "criterion_table": _criterion_table(evaluated, crit, weights if averaged else None),
        "coefficients": {
            name: float(value) for name, value in zip(chosen.column_names, chosen.coef, strict=True)
        },
    }
    return build(n_hat, se, low, high, details)


def _degenerate_details(label: str, crit: str, mu0: float) -> dict[str, Any]:
    return {
        "model": label,
        "criterion": crit,
        "aic": math.nan,
        "bic": math.nan,
        "deviance": math.nan,
        "df_resid": 0,
        "mu0": mu0,
        "n_models_considered": 0,
        "criterion_table": [],
    }
