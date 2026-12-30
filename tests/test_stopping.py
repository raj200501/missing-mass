"""Tests for the error-spending schedules and the sequential stopping rules."""

from __future__ import annotations

import importlib
import importlib.util
import itertools
import json
import math
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from missing_mass import stopping
from missing_mass.core import Estimate, InsufficientDataError, log_interval
from missing_mass.forecasting import forecast_yield
from missing_mass.history import CaptureHistory
from missing_mass.stopping import (
    DEFAULT_MIN_RUNS,
    RULES,
    SCHEDULES,
    Estimator,
    Look,
    StopDecision,
    _poisson_upper,
    spending,
)


def evaluate_stopping(*args: Any, **kwargs: Any) -> StopDecision:
    """The rule under test, looking after every run from the second one on.

    The tests of the mechanism (replay, spending, guarantees) want the
    earliest possible first look; the package default of three runs is tested
    separately below.
    """
    kwargs.setdefault("min_runs", 2)
    return stopping.evaluate_stopping(*args, **kwargs)


def inline_chao2(history: CaptureHistory, level: float = 0.95) -> Estimate:
    """Bias-corrected Chao2 with a log-normal interval (reference implementation).

    ``f0 = ((k - 1) / k) Q_1 (Q_1 - 1) / (2 (Q_2 + 1))`` with the delta-method
    variance of Chao (1987) for the bias-corrected form.
    """
    k = history.n_runs
    if k < 2:
        raise InsufficientDataError("chao2 needs at least two runs")
    d = history.n_observed
    q1 = float(history.incidence_freq[1])
    q2 = float(history.incidence_freq[2])
    c = (k - 1) / k
    f0 = c * q1 * (q1 - 1.0) / (2.0 * (q2 + 1.0))
    variance = (
        c * q1 * (q1 - 1.0) / (2.0 * (q2 + 1.0))
        + c * c * q1 * (2.0 * q1 - 1.0) ** 2 / (4.0 * (q2 + 1.0) ** 2)
        + c * c * q1 * q1 * q2 * (q1 - 1.0) ** 2 / (4.0 * (q2 + 1.0) ** 4)
    )
    se = math.sqrt(max(variance, 0.0))
    low, high = log_interval(d + f0, se, d, level)
    return Estimate("chao2-inline", d + f0, se, low, high, level, "log", d, k)


def load_chao2() -> Estimator:
    """The package estimator when its module is available, else the inline reference."""
    if importlib.util.find_spec("missing_mass.estimators") is None:
        return inline_chao2
    module = importlib.import_module("missing_mass.estimators")
    estimator: Estimator = module.chao2
    return estimator


chao2 = load_chao2()


def simulate(rng: np.random.Generator, n: int, p: float, k: int) -> CaptureHistory:
    """``k`` independent passes over ``n`` entities, each found with probability ``p``."""
    return CaptureHistory.from_matrix((rng.random((n, k)) < p).astype(np.int64))


def saturating_history() -> CaptureHistory:
    """Six runs over 40 entities: wide discovery first, then nothing but repeats."""
    runs = [
        list(range(16)),
        list(range(8, 28)),
        list(range(20, 40)),
        list(range(40)),
        list(range(40)),
        list(range(40)),
    ]
    return CaptureHistory.from_runs(runs, costs=[1.0] * 6)


# ------------------------------------------------------------------------ spending


@pytest.mark.parametrize("delta", [0.01, 0.05, 0.3])
def test_basel_schedule_sums_to_at_most_delta(delta: float) -> None:
    spent = [spending(t, delta) for t in range(1, 200_001)]
    assert spent[0] == pytest.approx(delta * 6 / math.pi**2)
    assert all(b < a for a, b in itertools.pairwise(spent[:50]))
    total = math.fsum(spent)
    assert total <= delta
    assert total == pytest.approx(delta, rel=1e-4)


def test_bonferroni_and_none_schedules() -> None:
    delta = 0.05
    spent = [spending(t, delta, schedule="bonferroni", max_looks=8) for t in range(1, 30)]
    assert spent[:8] == [pytest.approx(delta / 8)] * 8
    assert spent[8:] == [0.0] * 21
    assert math.fsum(spent) <= delta * (1 + 1e-12)
    assert [spending(t, delta, schedule="none") for t in (1, 2, 50)] == [delta] * 3
    assert set(SCHEDULES) == {"basel", "bonferroni", "none"}
    assert set(RULES) == {"recall", "cost"}


@pytest.mark.parametrize(
    ("look", "delta", "kwargs"),
    [
        (0, 0.05, {}),
        (-2, 0.05, {}),
        (1.5, 0.05, {}),
        (True, 0.05, {}),
        (1, 0.0, {}),
        (1, 1.0, {}),
        (1, math.nan, {}),
        (1, 0.05, {"schedule": "pocock"}),
        (1, 0.05, {"schedule": "bonferroni"}),
        (1, 0.05, {"schedule": "bonferroni", "max_looks": 0}),
    ],
)
def test_spending_validation(look: int, delta: float, kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"look must|delta must|unknown schedule|max_looks"):
        spending(look, delta, **kwargs)  # type: ignore[arg-type]


# -------------------------------------------------------------- sequential guarantee


def test_sequential_guarantee_monte_carlo() -> None:
    """False stops stay below ``delta`` with spending and are more frequent without.

    Homogeneous independent passes, for which the Chao2 interval is valid.
    The target lies above the true recall of every look in every replicate,
    so every stop is a false stop.
    """
    estimator = chao2
    n, p, k, target, delta, replicates = 3000, 0.01, 10, 0.118, 0.2, 400
    rng = np.random.default_rng(20240917)
    false_stops = {"basel": 0, "bonferroni": 0, "none": 0}
    highest_recall = 0.0
    for _ in range(replicates):
        history = simulate(rng, n, p, k)
        highest_recall = max(highest_recall, history.n_observed / n)
        for schedule in false_stops:
            decision = evaluate_stopping(
                history,
                estimator,
                rule="recall",
                target_recall=target,
                delta=delta,
                schedule=schedule,
                max_looks=k - 1,
            )
            assert len(decision.looks) == k - 1
            below = [look.n_observed / n < target for look in decision.looks]
            if any(look.stop and low for look, low in zip(decision.looks, below, strict=True)):
                false_stops[schedule] += 1
                assert decision.stop
    assert highest_recall < target
    tolerance = 3 * math.sqrt(delta * (1 - delta) / replicates)
    rates = {name: count / replicates for name, count in false_stops.items()}
    assert rates["basel"] <= delta + tolerance
    assert rates["bonferroni"] <= delta + tolerance
    assert rates["none"] > rates["basel"]
    assert rates["none"] > rates["bonferroni"]
    # The uncorrected rule errs often enough for the comparison to be meaningful.
    assert false_stops["none"] >= 10


# --------------------------------------------------------------------- recall rule


def test_recall_rule_replays_every_prefix() -> None:
    rng = np.random.default_rng(4)
    history = simulate(rng, 400, 0.45, 8)
    decision = evaluate_stopping(history, chao2, rule="recall", target_recall=0.9, delta=0.05)
    assert isinstance(decision, StopDecision)
    assert decision.rule == "recall"
    assert decision.schedule == "basel"
    assert decision.delta == 0.05
    assert [look.run_index for look in decision.looks] == list(range(2, 9))
    for number, look in enumerate(decision.looks, start=1):
        assert isinstance(look, Look)
        prefix = history.prefix(look.run_index)
        delta_t = spending(number, 0.05)
        assert look.delta_spent == pytest.approx(delta_t)
        estimate = chao2(prefix, 1 - 2 * delta_t)
        assert look.n_observed == prefix.n_observed
        assert look.n_hat == pytest.approx(estimate.n_hat)
        assert look.recall_lower == pytest.approx(prefix.n_observed / estimate.ci_high)
        assert look.recall_lower <= look.recall_hat <= 1.0
        assert look.stop == (look.recall_lower >= 0.9)
        assert look.expected_new == pytest.approx(forecast_yield(prefix).expected_new[0])
        assert look.cumulative_cost == look.run_index
        assert look.reason.startswith("stop" if look.stop else "continue")
    assert not decision.looks[0].stop
    assert decision.looks[-1].stop
    assert decision.stop
    first = next(look.run_index for look in decision.looks if look.stop)
    assert decision.stopped_at == first
    assert f"after run {first}" in decision.message
    # True recall at the stopping look exceeds the target: a correct stop.
    assert history.prefix(first).n_observed / 400 >= 0.9
    payload = json.loads(json.dumps(decision.to_dict(), allow_nan=False))
    assert payload["stopped_at"] == first
    assert len(payload["looks"]) == 7


def test_recall_rule_spending_delays_the_stop() -> None:
    rng = np.random.default_rng(12)
    history = simulate(rng, 300, 0.3, 12)
    kwargs = {"rule": "recall", "target_recall": 0.9, "delta": 0.05}
    corrected = evaluate_stopping(history, chao2, **kwargs)  # type: ignore[arg-type]
    uncorrected = evaluate_stopping(history, chao2, schedule="none", **kwargs)  # type: ignore[arg-type]
    point = evaluate_stopping(history, chao2, rule="recall", target_recall=0.9, delta=None)
    assert point.stopped_at is not None
    assert uncorrected.stopped_at is not None
    assert corrected.stopped_at is not None
    assert point.stopped_at <= uncorrected.stopped_at <= corrected.stopped_at
    assert point.delta is None
    assert all(math.isnan(look.delta_spent) for look in point.looks)
    assert "no error control" in point.looks[-1].reason


def test_bonferroni_looks_beyond_the_plan_never_stop() -> None:
    history = saturating_history()
    decision = evaluate_stopping(
        history,
        chao2,
        rule="recall",
        target_recall=0.5,
        delta=0.1,
        schedule="bonferroni",
        max_looks=1,
    )
    assert [look.delta_spent for look in decision.looks] == [0.1, 0.0, 0.0, 0.0, 0.0]
    assert all(not look.stop for look in decision.looks[1:])
    assert "no error probability is left" in decision.looks[-1].reason


def test_decision_stands_after_the_rule_has_fired() -> None:
    def shrinking_then_wide(history: CaptureHistory, level: float) -> Estimate:
        d = history.n_observed
        high = float(d) if history.n_runs == 3 else 10.0 * d
        return Estimate(
            "test-double", d + 1.0, 1.0, float(d), high, level, "log", d, history.n_runs
        )

    history = saturating_history()
    decision = evaluate_stopping(history, shrinking_then_wide, rule="recall", target_recall=0.8)
    assert decision.stop
    assert decision.stopped_at == 3
    assert not decision.looks[-1].stop
    assert "earlier decision stands" in decision.message


# ----------------------------------------------------------------------- cost rule


def test_cost_rule_fires_when_yields_dry_up_and_not_before() -> None:
    history = saturating_history()
    point = evaluate_stopping(history, chao2, rule="cost", budget=2.0, delta=None)
    assert [look.run_index for look in point.looks] == [2, 3, 4, 5, 6]
    # Runs 2 and 3 still bring new entities at an acceptable cost.
    assert not point.looks[0].stop
    assert not point.looks[1].stop
    assert point.looks[0].cost_per_new <= 2.0
    assert point.stop
    assert point.stopped_at is not None
    assert point.stopped_at >= 4
    assert history.new_per_run[point.stopped_at :].sum() == 0
    fired = point.looks[point.stopped_at - 2]
    assert fired.cost_per_new > 2.0
    assert fired.reason.startswith("stop")

    confident = evaluate_stopping(history, chao2, rule="cost", budget=2.0, delta=0.05)
    assert all(not look.stop for look in confident.looks[:2])
    # The confident version needs more evidence, so it cannot stop earlier.
    assert confident.stopped_at is None or confident.stopped_at >= point.stopped_at
    for number, look in enumerate(confident.looks, start=1):
        prefix = history.prefix(look.run_index)
        delta_t = spending(number, 0.05)
        upper = _poisson_upper(float(prefix.incidence_freq[1]), delta_t) / look.run_index
        assert look.stop == (1.0 / upper > 2.0)
        assert upper >= look.expected_new


def test_cost_rule_confident_version_eventually_stops() -> None:
    runs = [list(range(12)), list(range(6, 18))] + [list(range(18))] * 40
    history = CaptureHistory.from_runs(runs, costs=[3.0] * 42)
    point = evaluate_stopping(history, chao2, rule="cost", budget=10.0, delta=None)
    confident = evaluate_stopping(history, chao2, rule="cost", budget=10.0, delta=0.05)
    assert point.stopped_at is not None
    assert confident.stopped_at is not None
    assert point.stopped_at < confident.stopped_at <= 42
    assert confident.looks[-1].cumulative_cost == pytest.approx(126.0)
    assert "at most" in confident.looks[-1].reason


def test_poisson_upper_limit() -> None:
    assert _poisson_upper(0.0, 0.05) == pytest.approx(-math.log(0.05))
    for count in (1.0, 10.0, 400.0):
        exact = _poisson_upper(count, 0.05)
        wald = count + 1.6448536269514722 * math.sqrt(count)
        assert exact > wald
        assert exact == pytest.approx(wald, rel=3.0 / math.sqrt(count) + 0.01)


# ---------------------------------------------------------------------- degenerate


@pytest.mark.parametrize("rule", ["recall", "cost"])
@pytest.mark.parametrize(
    "runs",
    [[], [["acme", "globex"]], [[], []], [[], [], []]],
    ids=["no-runs", "one-run", "two-empty-runs", "three-empty-runs"],
)
def test_empty_and_single_run_histories_do_not_stop(rule: str, runs: list[list[str]]) -> None:
    history = CaptureHistory.from_runs(runs)
    decision = evaluate_stopping(history, chao2, rule=rule, target_recall=0.9, budget=5.0)
    assert not decision.stop
    assert decision.stopped_at is None
    assert decision.message.startswith("continue")
    assert len(decision.looks) == max(0, len(runs) - 1)
    for look in decision.looks:
        assert not look.stop
        assert look.reason.startswith("continue")
    json.dumps(decision.to_dict(), allow_nan=False)


@pytest.mark.parametrize("rule", ["recall", "cost"])
def test_estimator_failures_mean_continue(rule: str) -> None:
    def failing(history: CaptureHistory, level: float) -> Estimate:
        raise InsufficientDataError("not enough overlap")

    def infinite(history: CaptureHistory, level: float) -> Estimate:
        d = history.n_observed
        return Estimate("test-double", math.inf, math.nan, float(d), math.inf, level, "log", d, 2)

    def deaf(history: CaptureHistory, level: float) -> Estimate:
        d = history.n_observed
        return Estimate("test-double", d + 1.0, 0.5, float(d), d + 2.0, 0.5, "log", d, 2)

    history = saturating_history()
    for estimator in (failing, infinite, deaf):
        decision = evaluate_stopping(
            history, estimator, rule=rule, target_recall=0.5, budget=1e9, delta=0.05
        )
        assert len(decision.looks) == 5
        if rule == "recall":
            assert not decision.stop
            assert all(look.reason.startswith("continue") for look in decision.looks)
        assert all(math.isnan(look.recall_lower) for look in decision.looks)
    failed = evaluate_stopping(history, failing, rule="recall", target_recall=0.5)
    assert "not enough overlap" in failed.looks[0].reason
    ignored = evaluate_stopping(history, deaf, rule="recall", target_recall=0.5)
    assert "instead of the requested" in ignored.looks[0].reason
    # The cost rule does not depend on the population estimator.
    cost = evaluate_stopping(history, failing, rule="cost", budget=2.0, delta=None)
    assert cost.stop
    assert all(math.isnan(look.n_hat) for look in cost.looks)


def test_first_look_comes_after_three_runs_by_default() -> None:
    assert DEFAULT_MIN_RUNS == 3
    history = saturating_history()
    default = stopping.evaluate_stopping(history, chao2, rule="recall", target_recall=0.9)
    assert [look.run_index for look in default.looks] == list(range(3, history.n_runs + 1))
    assert default.looks[0].delta_spent == pytest.approx(spending(1, 0.05))
    # Two runs are not enough for a look: the decision is to continue.
    two = stopping.evaluate_stopping(
        history.prefix(2), chao2, rule="recall", target_recall=0.1, delta=None
    )
    assert two.looks == ()
    assert not two.stop
    assert "at least 3 runs" in two.message
    # The same two runs do stop when the caller asks for a look after two runs.
    forced = evaluate_stopping(
        history.prefix(2), chao2, rule="recall", target_recall=0.1, delta=None, min_runs=2
    )
    assert forced.stop


def test_min_runs_and_total_overlap() -> None:
    history = CaptureHistory.from_runs([["a", "b", "c"]] * 5)
    late = evaluate_stopping(history, chao2, rule="recall", target_recall=0.9, min_runs=4)
    assert [look.run_index for look in late.looks] == [4, 5]
    assert late.looks[0].delta_spent == pytest.approx(spending(1, 0.05))
    early = evaluate_stopping(history, chao2, rule="cost", budget=1.0, delta=None, min_runs=1)
    assert [look.run_index for look in early.looks] == [1, 2, 3, 4, 5]
    assert not early.looks[0].stop
    assert "no yield forecast" in early.looks[0].reason
    assert early.stopped_at == 2
    assert early.looks[1].cost_per_new == math.inf


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rule": "budget"},
        {"rule": "recall"},
        {"rule": "recall", "target_recall": 0.0},
        {"rule": "recall", "target_recall": 1.2},
        {"rule": "recall", "target_recall": 0.9, "delta": 0.5},
        {"rule": "recall", "target_recall": 0.9, "delta": -0.1},
        {"rule": "recall", "target_recall": 0.9, "schedule": "pocock"},
        {"rule": "recall", "target_recall": 0.9, "schedule": "bonferroni"},
        {"rule": "recall", "target_recall": 0.9, "min_runs": 0},
        {"rule": "cost"},
        {"rule": "cost", "budget": 0.0},
        {"rule": "cost", "budget": math.inf},
        {"rule": "cost", "budget": 1.0, "delta": 1.0},
    ],
)
def test_argument_validation(kwargs: dict[str, object]) -> None:
    pattern = r"unknown rule|target_recall|delta|unknown schedule|max_looks|min_runs|budget"
    with pytest.raises(ValueError, match=pattern):
        evaluate_stopping(saturating_history(), chao2, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["0.9", [0.9], True, math.nan])
def test_malformed_numbers_are_rejected(bad: object) -> None:
    history = saturating_history()
    with pytest.raises(ValueError, match="target_recall"):
        evaluate_stopping(history, chao2, rule="recall", target_recall=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="budget"):
        evaluate_stopping(history, chao2, rule="cost", budget=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="delta"):
        evaluate_stopping(history, chao2, rule="cost", budget=1.0, delta=bad)  # type: ignore[arg-type]


# ----------------------------------------------------------------------- properties


def test_cost_rule_guarantee_under_heterogeneous_detection() -> None:
    """The confident cost rule does not stop while the next run is still worth its cost.

    Entities are unequally easy to find, and the budget equals the true cost
    per expected new entity after the last run, so every look is within budget
    and every stop is a false stop.  The point version, built on a lower bound
    of the yield, stops too early in a large share of the replicates.
    """
    p = np.random.default_rng(31).beta(0.5, 4.0, size=400)
    k, delta, replicates = 9, 0.1, 200
    budget = 1.0 / float(np.sum(p * (1.0 - p) ** k))
    rng = np.random.default_rng(5)
    false_stops = {"confident": 0, "point": 0}
    for _ in range(replicates):
        matrix = (rng.random((p.size, k)) < p[:, None]).astype(np.int64)
        history = CaptureHistory.from_matrix(matrix)
        confident = evaluate_stopping(history, chao2, rule="cost", budget=budget, delta=delta)
        point = evaluate_stopping(history, chao2, rule="cost", budget=budget, delta=None)
        false_stops["confident"] += confident.stop
        false_stops["point"] += point.stop
    tolerance = 3 * math.sqrt(delta * (1 - delta) / replicates)
    assert false_stops["confident"] / replicates <= delta + tolerance
    assert false_stops["point"] > false_stops["confident"]


@settings(max_examples=80, deadline=None)
@given(
    cells=st.lists(
        st.lists(st.integers(min_value=0, max_value=2), min_size=6, max_size=6), max_size=20
    ),
    k=st.integers(min_value=0, max_value=6),
    rule=st.sampled_from(["recall", "cost"]),
    schedule=st.sampled_from(["basel", "bonferroni", "none"]),
    delta=st.one_of(st.none(), st.floats(min_value=1e-9, max_value=0.49)),
)
def test_decisions_are_well_formed_on_arbitrary_histories(
    cells: list[list[int]], k: int, rule: str, schedule: str, delta: float | None
) -> None:
    matrix = np.array(cells, dtype=np.int64).reshape(len(cells), 6)[:, :k]
    history = CaptureHistory.from_matrix(matrix)
    decision = evaluate_stopping(
        history,
        chao2,
        rule=rule,
        target_recall=0.8,
        budget=3.0,
        delta=delta,
        schedule=schedule,
        max_looks=3,
    )
    assert len(decision.looks) == max(0, k - 1)
    fired = [look.run_index for look in decision.looks if look.stop]
    assert decision.stop == bool(fired)
    assert decision.stopped_at == (fired[0] if fired else None)
    assert decision.message.startswith("stop" if decision.stop else "continue")
    for look in decision.looks:
        assert look.reason.startswith("stop" if look.stop else "continue")
        assert math.isnan(look.recall_lower) or 0.0 <= look.recall_lower <= 1.0
        assert look.cumulative_cost == look.run_index
    json.dumps(decision.to_dict(), allow_nan=False)
