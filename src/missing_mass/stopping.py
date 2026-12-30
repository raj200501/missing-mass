"""Sequential stopping rules: when is it safe, or sensible, to stop running.

A stopping rule is evaluated after every run ("look").  Looking repeatedly at
accumulating data and stopping the first time a criterion is met inflates the
chance of stopping on a fluke, so each look is given its own share
``delta_t`` of a total error probability ``delta`` (:func:`spending`).

Rule ``"recall"``
    Stop after run ``t`` when the one-sided lower confidence bound for recall
    at level ``1 - delta_t`` reaches the target ``r``:

    ``D_t / N_upper(t) >= r``,

    where ``D_t`` is the number of distinct entities found so far and
    ``N_upper(t)`` is the upper limit of the two-sided interval at level
    ``1 - 2 delta_t`` returned by the estimator for the first ``t`` runs.

    Guarantee.  Let ``N`` be the true number of discoverable entities and
    ``A_t = {N_upper(t) < N}`` the event that the upper limit of look ``t``
    misses.  If the rule stops at look ``t`` while the true recall ``D_t / N``
    is below ``r``, then ``D_t / N_upper(t) >= r > D_t / N``, hence
    ``N_upper(t) < N``: the event ``A_t`` occurred.  Therefore

    ``P(stop at some look whose true recall is below r) <= P(union_t A_t)
    <= sum_t P(A_t) <= sum_t delta_t <= delta``

    provided each fixed-look upper limit has at least its nominal one-sided
    coverage, ``P(A_t) <= delta_t``.  The union bound needs no assumption on
    the dependence between looks, which share data; for the same reason it is
    conservative, and the realised false-stop rate is usually well below
    ``delta``.  Because the true recall never decreases as runs are added, a
    stop that was justified at one look stays justified afterwards.

    The guarantee is only as good as the interval of the chosen estimator.
    It requires that the interval puts at most half of its error above the
    upper limit and that it covers at its nominal level.  Under heterogeneous
    detection probabilities the intervals of lower-bound estimators (Chao,
    Chapman, Schnabel) are centred below ``N`` and under-cover, and no
    spending schedule repairs that.

Rule ``"cost"``
    Stop when the marginal cost per expected new entity exceeds a budget.
    The point version (``delta=None``) stops when ``cost_next / u_hat > budget``
    with ``u_hat`` the forecast of :func:`missing_mass.forecasting.forecast_yield`.
    The confident version stops when ``cost_next / u_upper(delta_t) > budget``,
    where ``u_upper`` is a one-sided upper confidence limit for the expected
    number of new entities in the next run built on the Good-Turing bound
    ``T_1 = Q_1 / k``:

    ``u_upper = G(Q_1, delta_t) / k``,
    ``G(q, d) = chi2.ppf(1 - d, 2 (q + 1)) / 2``,

    the exact Poisson upper limit for the mean of ``Q_1``.  For large ``Q_1``
    it equals the normal form ``T_1 + z_{1 - delta_t} sqrt(Q_1) / k``; unlike
    that form it stays positive when ``Q_1 = 0`` (``-log(delta_t) / k``), so a
    run of bad luck cannot stop the rule on its own.  ``E[Q_1] / k`` is an
    upper bound of the expected yield under any heterogeneity and ``Q_1`` is a
    sum of independent indicators, no more dispersed than a Poisson variable
    with the same mean, so both heterogeneity and sampling noise err on the
    side of continuing: by the same union bound the probability of stopping at
    some look whose true cost per expected new entity is still within budget
    is at most ``delta``.  The price is running longer than necessary.

Decisions are replayed over the prefixes of the history, so the result shows
at which run the rule first fired, not only whether it fires now.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import stats

from missing_mass.core import Estimate, MissingMassError, json_float
from missing_mass.forecasting import forecast_yield
from missing_mass.history import CaptureHistory

__all__ = [
    "DEFAULT_MIN_RUNS",
    "RULES",
    "SCHEDULES",
    "Estimator",
    "Look",
    "StopDecision",
    "evaluate_stopping",
    "spending",
]

#: An estimator maps (history, two-sided confidence level) to an :class:`Estimate`.
Estimator = Callable[[CaptureHistory, float], Estimate]

#: Names of the error-spending schedules accepted by :func:`spending`.
SCHEDULES = ("basel", "bonferroni", "none")

#: Names of the stopping rules accepted by :func:`evaluate_stopping`.
RULES = ("recall", "cost")

#: Runs made before the first look, by default.  Two runs support only a model that
#: assumes equal discoverability and independent runs, which cannot be checked.
DEFAULT_MIN_RUNS = 3

#: Level passed to the estimator when no error probability is attached to a look.
_REPORTING_LEVEL = 0.95

_BASEL = 6.0 / math.pi**2


def spending(
    look: int,
    delta: float,
    *,
    schedule: str = "basel",
    max_looks: int | None = None,
) -> float:
    """Error probability spent at the ``look``-th evaluation of a rule.

    Parameters
    ----------
    look:
        Index of the look, 1 for the first time the rule is evaluated.
    delta:
        Total error probability, in (0, 1).
    schedule:
        ``"basel"``: ``delta * 6 / (pi**2 * look**2)``.  Since
        ``sum_{t>=1} 1 / t**2 = pi**2 / 6`` the amounts add up to ``delta``
        over an unbounded number of looks, so the number of looks need not be
        fixed in advance.
        ``"bonferroni"``: ``delta / max_looks`` for the first ``max_looks``
        looks and 0 afterwards (a look that spends nothing can never stop).
        ``"none"``: ``delta`` at every look.  No correction; the total error
        grows with the number of looks.  For comparison and tests.
    max_looks:
        Planned number of looks, required by ``"bonferroni"``.

    Returns
    -------
    float
        The amount ``delta_t`` available at this look.
    """
    if isinstance(look, bool) or not isinstance(look, (int, np.integer)) or look < 1:
        raise ValueError(f"look must be a positive integer, got {look!r}")
    if (
        not isinstance(delta, (int, float, np.floating))
        or isinstance(delta, bool)
        or not 0.0 < delta < 1.0
    ):
        raise ValueError(f"delta must be in (0, 1), got {delta!r}")
    if schedule == "basel":
        return float(delta) * _BASEL / (float(look) * float(look))
    if schedule == "bonferroni":
        if (
            max_looks is None
            or isinstance(max_looks, bool)
            or not isinstance(max_looks, (int, np.integer))
            or max_looks < 1
        ):
            raise ValueError("schedule 'bonferroni' needs max_looks, a positive integer")
        return float(delta) / int(max_looks) if look <= max_looks else 0.0
    if schedule == "none":
        return float(delta)
    raise ValueError(f"unknown schedule {schedule!r}; expected one of {', '.join(SCHEDULES)}")


@dataclass(frozen=True)
class Look:
    """One evaluation of a stopping rule.

    Attributes
    ----------
    run_index:
        Number of runs made when the rule was evaluated (1-based).
    n_observed:
        Distinct entities found by those runs.
    n_hat:
        Point estimate of the number of discoverable entities (``nan`` when
        the estimator failed).
    recall_hat:
        Point estimate of recall.
    recall_lower:
        One-sided lower confidence bound for recall at level
        ``1 - delta_spent`` (``nan`` when no error probability is attached).
    expected_new:
        Forecast of the number of new entities in the next run.
    cost_per_new:
        Cost of the next run divided by ``expected_new``.
    cumulative_cost:
        Total cost of the runs made so far.
    delta_spent:
        Error probability spent at this look (``nan`` for the point versions).
    stop:
        Whether the rule fires at this look.
    reason:
        One sentence explaining the outcome.
    """

    run_index: int
    n_observed: int
    n_hat: float
    recall_hat: float
    recall_lower: float
    expected_new: float
    cost_per_new: float
    cumulative_cost: float
    delta_spent: float
    stop: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary; non-finite numbers become ``None``."""
        raw = asdict(self)
        return {k: json_float(v) if isinstance(v, float) else v for k, v in raw.items()}


@dataclass(frozen=True)
class StopDecision:
    """Outcome of replaying a stopping rule over the runs made so far.

    Attributes
    ----------
    rule:
        ``"recall"`` or ``"cost"``.
    stop:
        ``True`` when the rule has fired at some look up to now.  The rule is
        a stopping time: once it has fired the decision stands, even if a
        later look, which spends less error probability, would not fire on its
        own.  ``looks[-1].stop`` tells whether the latest look fires.
    stopped_at:
        Number of runs at the first look at which the rule fired, or ``None``.
    looks:
        Every look, in order.
    delta:
        Total error probability, or ``None`` for the point versions.
    schedule:
        Error-spending schedule.
    message:
        Summary for reports.
    """

    rule: str
    stop: bool
    stopped_at: int | None
    looks: tuple[Look, ...]
    delta: float | None
    schedule: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dictionary; non-finite numbers become ``None``."""
        return {
            "rule": self.rule,
            "stop": self.stop,
            "stopped_at": self.stopped_at,
            "looks": [look.to_dict() for look in self.looks],
            "delta": self.delta,
            "schedule": self.schedule,
            "message": self.message,
        }


def _poisson_upper(count: float, delta: float) -> float:
    """Exact one-sided upper confidence limit for a Poisson mean (level ``1 - delta``)."""
    return float(stats.chi2.ppf(1.0 - delta, 2.0 * (count + 1.0))) / 2.0


def _as_float(value: object) -> float:
    """``float(value)`` for a real number and ``nan`` for anything else (``None``, text)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return math.nan
    return float(value)


@dataclass(frozen=True)
class _Population:
    """What the estimator said at one look."""

    n_hat: float
    recall_hat: float
    recall_lower: float
    problem: str


def _population(prefix: CaptureHistory, estimator: Estimator, delta_t: float | None) -> _Population:
    """Run the estimator on a prefix and derive the one-sided recall bound.

    The bound uses the upper limit of the two-sided interval at level
    ``1 - 2 delta_t``.  Any failure is reported in ``problem`` instead of being
    raised, and leaves the bound undefined.
    """
    confident = delta_t is not None and 0.0 < delta_t < 0.5
    level = 1.0 - 2.0 * delta_t if delta_t is not None and confident else _REPORTING_LEVEL
    try:
        estimate = estimator(prefix, level)
    except (MissingMassError, ValueError, ArithmeticError) as exc:
        return _Population(math.nan, math.nan, math.nan, f"estimator failed ({exc})")
    d = prefix.n_observed
    n_hat = float(estimate.n_hat)
    if not math.isfinite(n_hat) or n_hat <= 0.0:
        return _Population(n_hat, math.nan, math.nan, "the population estimate is not finite")
    recall_hat = min(1.0, d / n_hat)
    if not confident:
        return _Population(n_hat, recall_hat, math.nan, "")
    if abs(float(estimate.level) - level) > 1e-9:
        problem = (
            f"the estimator returned an interval at level {estimate.level:g} instead of the "
            f"requested {level:g}"
        )
        return _Population(n_hat, recall_hat, math.nan, problem)
    upper = float(estimate.ci_high)
    if math.isnan(upper):
        return _Population(n_hat, recall_hat, math.nan, "the upper confidence limit is undefined")
    recall_lower = 0.0 if math.isinf(upper) else min(1.0, d / max(upper, float(d)))
    return _Population(n_hat, recall_hat, recall_lower, "")


def _recall_outcome(
    population: _Population, target: float, delta_t: float | None
) -> tuple[bool, str]:
    """Decision of the recall rule at one look."""
    if delta_t is None:
        if math.isnan(population.recall_hat):
            return False, f"continue: {population.problem}"
        if population.recall_hat >= target:
            return True, (
                f"stop: estimated recall {population.recall_hat:.4f} reaches the target "
                f"{target:g} (point estimate, no error control)"
            )
        return False, (
            f"continue: estimated recall {population.recall_hat:.4f} is below the target {target:g}"
        )
    if delta_t <= 0.0:
        return False, "continue: no error probability is left for this look"
    if math.isnan(population.recall_lower):
        problem = population.problem or "the error probability of this look is 0.5 or more"
        return False, f"continue: {problem}"
    confidence = 1.0 - delta_t
    if population.recall_lower >= target:
        caveat = ""
        if population.recall_lower >= 1.0:
            caveat = (
                "; the estimator reports no uncertainty above the entities found, so the "
                "bound rests entirely on its point estimate"
            )
        return True, (
            f"stop: recall is at least {population.recall_lower:.4f} with confidence "
            f"{confidence:.6g}, which reaches the target {target:g}{caveat}"
        )
    return False, (
        f"continue: the lower bound for recall at confidence {confidence:.6g} is "
        f"{population.recall_lower:.4f}, below the target {target:g}"
    )


def _cost_outcome(
    q1: float,
    k: int,
    cost_next: float,
    cost_per_new: float,
    budget: float,
    delta_t: float | None,
) -> tuple[bool, str]:
    """Decision of the cost rule at one look."""
    if delta_t is None:
        if cost_per_new > budget:
            return True, (
                f"stop: the next run is expected to cost {cost_per_new:.4g} per new entity, "
                f"above the budget {budget:g} (point forecast, no error control)"
            )
        return False, (
            f"continue: the next run is expected to cost {cost_per_new:.4g} per new entity, "
            f"within the budget {budget:g}"
        )
    if delta_t <= 0.0:
        return False, "continue: no error probability is left for this look"
    upper = _poisson_upper(q1, delta_t) / k
    floor = cost_next / upper
    confidence = 1.0 - delta_t
    if floor > budget:
        return True, (
            f"stop: with confidence {confidence:.6g} the next run yields at most {upper:.4g} "
            f"new entities, at least {floor:.4g} per new entity, above the budget {budget:g}"
        )
    return False, (
        f"continue: with confidence {confidence:.6g} the next run may still yield up to "
        f"{upper:.4g} new entities, {floor:.4g} per new entity, within the budget {budget:g}"
    )


def _summary(rule: str, looks: tuple[Look, ...], stopped_at: int | None, minimum: int) -> str:
    """One-paragraph description of a replayed decision."""
    if not looks:
        return (
            f"continue: the {rule} rule needs at least {minimum} runs before its first look; "
            "no look has been made"
        )
    last = looks[-1]
    if stopped_at is None:
        return f"continue after run {last.run_index}: {last.reason.removeprefix('continue: ')}"
    first = next(look for look in looks if look.stop)
    text = f"stop: the {rule} rule first fired after run {stopped_at}"
    text += f" ({first.reason.removeprefix('stop: ')})"
    if last.run_index == stopped_at:
        return text
    if last.stop:
        return f"{text}; it still fires at the latest look, after run {last.run_index}"
    return (
        f"{text}; the latest look, after run {last.run_index}, does not fire on its own "
        "but the earlier decision stands"
    )


def evaluate_stopping(
    history: CaptureHistory,
    estimator: Estimator,
    *,
    rule: str,
    target_recall: float | None = None,
    budget: float | None = None,
    delta: float | None = 0.05,
    schedule: str = "basel",
    max_looks: int | None = None,
    min_runs: int = DEFAULT_MIN_RUNS,
) -> StopDecision:
    """Replay a stopping rule after each run and report where it first fired.

    The rule is evaluated on ``history.prefix(t)`` for ``t = min_runs..k``;
    look number ``t - min_runs + 1`` spends
    ``spending(look, delta, schedule=schedule, max_looks=max_looks)``.

    Parameters
    ----------
    history:
        Capture history with the runs in execution order.
    estimator:
        Callable ``(history, level) -> Estimate`` returning a two-sided
        interval at ``level``.  It supplies the population estimate of every
        look and, for the recall rule, the confidence limit the decision rests
        on.
    rule:
        ``"recall"``: stop when the lower confidence bound for recall
        ``D_t / N_upper(t)`` reaches ``target_recall``.
        ``"cost"``: stop when the cost of the next run per expected new entity
        exceeds ``budget``.
    target_recall:
        Target ``r`` in (0, 1], required by the recall rule.
    budget:
        Largest acceptable cost per new entity (positive), required by the
        cost rule.
    delta:
        Total probability of a wrong stop over all looks: in (0, 0.5) for the
        recall rule, in (0, 1) for the cost rule.  ``None`` selects the point
        version of the rule, which compares point estimates and controls
        nothing.
    schedule, max_looks:
        Error-spending schedule, see :func:`spending`.
    min_runs:
        Number of runs at the first look (at least 1; estimators need 2).
        The default is 3: with two runs the only estimable model assumes
        equally discoverable entities and independent runs, neither of which
        can be checked, and its interval is far too narrow when they fail.

    Returns
    -------
    StopDecision
        All looks, the first run at which the rule fired and a summary.  A
        history with fewer than ``min_runs`` runs gives a decision without
        looks that does not stop.

    Notes
    -----
    Recall rule: ``P(stop at a look whose true recall is below target_recall)
    <= delta`` by the union bound over looks, provided the upper limit of the
    estimator has its nominal one-sided coverage at each look.  The bound is
    conservative and does not depend on how the looks are correlated.  It does
    not hold for an estimator whose interval under-covers, which is the case
    of lower-bound estimators when entities are unequally easy to find.

    Cost rule with ``delta``: the decision uses the exact Poisson upper limit
    of the Good-Turing bound ``Q_1 / t``, so it stops later than the point
    version; the probability of stopping while the expected yield of the next
    run still meets the budget is at most ``delta``.  The reported
    ``expected_new`` and ``cost_per_new`` are the point forecast in both
    versions.  Costs are ``history.costs``, or 1 per run; the next run is
    assumed to cost the mean of the runs made so far.

    A look at which the estimator or the forecast cannot be computed (too few
    runs, no entities, a non-finite estimate) means "continue" and says why.
    """
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; expected one of {', '.join(RULES)}")
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}; expected one of {', '.join(SCHEDULES)}")
    if isinstance(min_runs, bool) or not isinstance(min_runs, (int, np.integer)) or min_runs < 1:
        raise ValueError(f"min_runs must be a positive integer, got {min_runs!r}")
    if delta is not None and not 0.0 < _as_float(delta) < 1.0:
        raise ValueError(f"delta must be in (0, 1) or None, got {delta!r}")
    target = _as_float(target_recall)
    limit = _as_float(budget)
    if rule == "recall":
        if not 0.0 < target <= 1.0:
            raise ValueError(f"rule 'recall' needs target_recall in (0, 1], got {target_recall!r}")
        if delta is not None and delta >= 0.5:
            raise ValueError(f"rule 'recall' needs delta in (0, 0.5) or None, got {delta!r}")
    elif not (math.isfinite(limit) and limit > 0.0):
        raise ValueError(f"rule 'cost' needs a positive finite budget, got {budget!r}")
    if delta is not None:
        spending(1, delta, schedule=schedule, max_looks=max_looks)

    k = history.n_runs
    costs = history.costs if history.costs is not None else (1.0,) * k
    looks: list[Look] = []
    for t in range(int(min_runs), k + 1):
        prefix = history.prefix(t)
        delta_t: float | None = None
        if delta is not None:
            delta_t = spending(t - min_runs + 1, delta, schedule=schedule, max_looks=max_looks)
        cumulative_cost = float(sum(costs[:t]))
        cost_next = cumulative_cost / t
        population = _population(prefix, estimator, delta_t)
        expected_new = math.nan
        cost_per_new = math.nan
        forecast_problem = ""
        try:
            forecast = forecast_yield(prefix, 1, next_cost=cost_next)
        except MissingMassError as exc:
            forecast_problem = f"no yield forecast ({exc})"
        else:
            expected_new = forecast.expected_new[0]
            cost_per_new = math.inf if forecast.cost_per_new is None else forecast.cost_per_new
        if rule == "recall":
            fired, reason = _recall_outcome(population, target, delta_t)
        elif forecast_problem:
            fired, reason = False, f"continue: {forecast_problem}"
        else:
            fired, reason = _cost_outcome(
                float(prefix.incidence_freq[1]), t, cost_next, cost_per_new, limit, delta_t
            )
        looks.append(
            Look(
                run_index=t,
                n_observed=prefix.n_observed,
                n_hat=population.n_hat,
                recall_hat=population.recall_hat,
                recall_lower=population.recall_lower,
                expected_new=expected_new,
                cost_per_new=cost_per_new,
                cumulative_cost=cumulative_cost,
                delta_spent=math.nan if delta_t is None else delta_t,
                stop=fired,
                reason=reason,
            )
        )
    stopped_at = next((look.run_index for look in looks if look.stop), None)
    frozen = tuple(looks)
    return StopDecision(
        rule=rule,
        stop=stopped_at is not None,
        stopped_at=stopped_at,
        looks=frozen,
        delta=None if delta is None else float(delta),
        schedule=schedule,
        message=_summary(rule, frozen, stopped_at, int(min_runs)),
    )
