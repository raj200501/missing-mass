"""Tests for the yield forecast: series identity, bracket, plug-in forms, intervals."""

from __future__ import annotations

import itertools
import json
import math
from math import comb

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from missing_mass.core import InsufficientDataError
from missing_mass.forecasting import (
    YieldForecast,
    _gauss1,
    forecast_yield,
    good_toulmin_partial_sums,
    missing_mass_next,
)
from missing_mass.history import CaptureHistory


def history_from_freq(freq: dict[int, int], k: int) -> CaptureHistory:
    """History with ``freq[j]`` entities found by exactly ``j`` of ``k`` runs.

    Detections are rotated over the runs so that run sizes stay balanced.
    """
    rows = []
    index = 0
    for j, count in sorted(freq.items()):
        for _ in range(count):
            row = [0] * k
            for offset in range(j):
                row[(index + offset) % k] = 1
            rows.append(row)
            index += 1
    matrix = np.array(rows, dtype=np.int64).reshape(len(rows), k)
    return CaptureHistory.from_matrix(matrix)


def moments(p: np.ndarray, k: int) -> np.ndarray:
    """``T_j = sum_i p_i**j (1 - p_i)**(k - j)`` for ``j = 1..k`` (exact, no sampling)."""
    return np.array([np.sum(p**j * (1.0 - p) ** (k - j)) for j in range(1, k + 1)])


def future_yield(p: np.ndarray, k: int, s: int) -> float:
    """``u_s = sum_i p_i (1 - p_i)**(k + s - 1)``."""
    return float(np.sum(p * (1.0 - p) ** (k + s - 1)))


def simulate(rng: np.random.Generator, p: np.ndarray, k: int) -> tuple[CaptureHistory, int]:
    """Draw ``k`` past runs and one future run; return the history and the realised yield."""
    draws = rng.random((p.size, k + 1)) < p[:, None]
    past = draws[:, :k]
    seen = past.any(axis=1)
    new = int(np.count_nonzero(draws[:, k] & ~seen))
    return CaptureHistory.from_matrix(past.astype(np.int64)), new


# ------------------------------------------------------------ population identities

POPULATION = np.array([0.02, 0.05, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8, 0.95])


@pytest.mark.parametrize("k", [2, 3, 4, 5, 8, 11])
def test_series_identity_on_explicit_population(k: int) -> None:
    t = moments(POPULATION, k)
    signs = np.array([(-1.0) ** (j + 1) for j in range(1, k + 1)])
    remainder = (-1.0) ** k * np.sum(POPULATION ** (k + 1))
    assert float(np.sum(signs * t) + remainder) == pytest.approx(
        future_yield(POPULATION, k, 1), rel=1e-12
    )


@pytest.mark.parametrize("k", [2, 3, 6, 9])
def test_partial_sums_alternate_around_the_truth(k: int) -> None:
    t = moments(POPULATION, k)
    signs = np.array([(-1.0) ** (j + 1) for j in range(1, k + 1)])
    partial = np.cumsum(signs * t)
    truth = future_yield(POPULATION, k, 1)
    for m in range(1, k + 1):
        if m % 2 == 1:
            assert partial[m - 1] >= truth
        else:
            assert partial[m - 1] <= truth
        expected_gap = (-1.0) ** m * np.sum(POPULATION ** (m + 1) * (1 - POPULATION) ** (k - m))
        assert truth - partial[m - 1] == pytest.approx(expected_gap, rel=1e-9, abs=1e-12)


@settings(max_examples=150, deadline=None)
@given(
    p=st.lists(st.floats(min_value=1e-3, max_value=0.999), min_size=1, max_size=30),
    k=st.integers(min_value=2, max_value=12),
    s=st.integers(min_value=1, max_value=40),
)
def test_gauss_bracket_holds_for_any_population(p: list[float], k: int, s: int) -> None:
    probs = np.array(p)
    t = moments(probs, k)
    t1, t2 = float(t[0]), float(t[1])
    truth = future_yield(probs, k, s)
    lower = t1 * (t1 / (t1 + t2)) ** s
    assert lower <= truth * (1 + 1e-9) + 1e-15
    assert future_yield(probs, k, 1) <= t1 * (1 + 1e-12)


@pytest.mark.parametrize(("n", "p", "k"), [(100, 0.1, 3), (40, 0.5, 2), (1000, 0.01, 12)])
def test_gauss_form_is_exact_for_homogeneous_detection(n: int, p: float, k: int) -> None:
    probs = np.full(n, p)
    t = moments(probs, k)
    rho = t[0] / (t[0] + t[1])
    assert rho == pytest.approx(1.0 - p)
    for s in (1, 2, 5, 20):
        assert t[0] * rho**s == pytest.approx(future_yield(probs, k, s), rel=1e-10)
    # Infinite horizon: all unseen entities are found eventually.
    assert t[0] ** 2 / t[1] == pytest.approx(n * (1 - p) ** k, rel=1e-10)


@settings(max_examples=100, deadline=None)
@given(
    p=st.lists(st.floats(min_value=1e-3, max_value=0.999), min_size=1, max_size=20),
    k=st.integers(min_value=2, max_value=10),
    c=st.floats(min_value=0.05, max_value=6.0),
)
def test_effort_bracket_for_runs_of_other_sizes(p: list[float], k: int, c: float) -> None:
    probs = np.array(p)
    t = moments(probs, k)
    t1, t2 = float(t[0]), float(t[1])
    truth = float(np.sum((1 - probs) ** k * (1 - (1 - probs) ** c)))
    rho = t1 / (t1 + t2)
    assert (t1 * t1 / t2) * (1 - rho**c) <= truth * (1 + 1e-9) + 1e-15
    assert truth <= c * t1 * (1 + 1e-9) + 1e-15


# --------------------------------------------------------------------- plug-in form


def test_point_forecast_matches_documented_small_sample_form() -> None:
    k, q1, q2 = 5, 30, 12
    history = history_from_freq({1: q1, 2: q2, 3: 7, 5: 4}, k)
    forecast = forecast_yield(history, horizon=5)
    rho = (k - 1) * (q1 - 1) / ((k - 1) * (q1 - 1) + 2 * (q2 + 1))
    expected = [q1 / k * rho**s for s in range(1, 6)]
    assert forecast.method == "gauss1"
    assert forecast.expected_new == pytest.approx(expected, rel=1e-12)
    assert forecast.cumulative_new == pytest.approx(np.cumsum(expected), rel=1e-12)
    assert forecast.lower_next == pytest.approx(expected[0])
    assert forecast.upper_next == pytest.approx(q1 / k)
    assert forecast.lower_next <= forecast.expected_new[0] <= forecast.upper_next
    assert forecast.valid_horizon == k
    assert forecast.horizon == 5
    assert forecast.warnings == ()


@pytest.mark.parametrize(
    ("freq", "k"),
    [({1: 30, 2: 12, 3: 7}, 5), ({1: 9}, 3), ({1: 50, 2: 1}, 2), ({1: 200, 2: 150, 4: 30}, 9)],
)
def test_infinite_horizon_sum_is_the_chao2_unseen_count(freq: dict[int, int], k: int) -> None:
    history = history_from_freq(freq, k)
    q1, q2 = freq.get(1, 0), freq.get(2, 0)
    chao2_unseen = (k - 1) / k * q1 * (q1 - 1) / (2 * (q2 + 1))
    rho = (k - 1) * (q1 - 1) / ((k - 1) * (q1 - 1) + 2 * (q2 + 1))
    closed_form = (q1 / k) * rho / (1 - rho)
    assert closed_form == pytest.approx(chao2_unseen, rel=1e-12)
    long = forecast_yield(history, horizon=200_000, allow_long_horizon=True)
    assert long.cumulative_new[-1] == pytest.approx(chao2_unseen, rel=1e-6)
    assert all(b >= a for a, b in zip(long.cumulative_new, long.cumulative_new[1:], strict=False))
    assert max(long.cumulative_new) <= chao2_unseen * (1 + 1e-12)


def test_infinite_horizon_sum_agrees_with_the_package_estimator() -> None:
    estimators = pytest.importorskip("missing_mass.estimators")
    history = history_from_freq({1: 40, 2: 18, 3: 9, 4: 3}, 6)
    estimate = estimators.chao2(history)
    long = forecast_yield(history, horizon=100_000, allow_long_horizon=True)
    assert long.cumulative_new[-1] == pytest.approx(estimate.unseen, rel=1e-6)
    same = forecast_yield(history, horizon=4, unseen=estimate.unseen)
    assert same.method == "plugin"
    assert same.expected_new == pytest.approx(forecast_yield(history, horizon=4).expected_new)


def test_plugin_is_consistent_with_supplied_unseen_count() -> None:
    k, q1 = 4, 24
    history = history_from_freq({1: q1, 2: 10, 3: 5}, k)
    f0 = 90.0
    forecast = forecast_yield(history, horizon=4, unseen=f0)
    t1 = q1 / k
    q = q1 / (k * f0 + q1)
    assert forecast.method == "plugin"
    assert forecast.expected_new[0] == pytest.approx(t1 * f0 / (f0 + t1))
    assert forecast.expected_new == pytest.approx([f0 * q * (1 - q) ** s for s in range(4)])
    assert forecast.cumulative_new[-1] == pytest.approx(f0 * (1 - (1 - q) ** 4))
    assert forecast.lower_next <= forecast.expected_new[0] <= forecast.upper_next
    assert any("unseen count is treated as known" in w for w in forecast.warnings)
    huge = forecast_yield(history, unseen=1e12)
    assert huge.expected_new[0] == pytest.approx(huge.upper_next, rel=1e-6)
    assert forecast_yield(history, horizon=3, unseen=0.0).expected_new == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf, "many", True])
def test_plugin_rejects_malformed_unseen(bad: object) -> None:
    history = history_from_freq({1: 10, 2: 5}, 3)
    with pytest.raises(ValueError, match="unseen"):
        forecast_yield(history, unseen=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("q1", "q2", "k", "c"),
    [(30.0, 12.0, 5, 1.0), (30.0, 12.0, 5, 0.4), (30.0, 0.0, 3, 2.5), (2.0, 4.0, 4, 0.5)],
)
def test_analytic_gradient_matches_central_differences(
    q1: float, q2: float, k: int, c: float
) -> None:
    model = _gauss1(q1, q2, k, c)
    h = 1e-5
    d1 = (_gauss1(q1 + h, q2, k, c).expected - _gauss1(q1 - h, q2, k, c).expected) / (2 * h)
    d2 = (_gauss1(q1, q2 + h, k, c).expected - _gauss1(q1, q2 - h, k, c).expected) / (2 * h)
    assert model.gradient[0] == pytest.approx(d1, rel=1e-5)
    assert model.gradient[1] == pytest.approx(d2, rel=1e-5, abs=1e-12)


# ----------------------------------------------------------------------- simulation


def _replicate(p: np.ndarray, k: int, replicates: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {"lower": [], "upper": [], "new": [], "covered": [], "se": []}
    for _ in range(replicates):
        history, new = simulate(rng, p, k)
        forecast = forecast_yield(history)
        low, high = forecast.prediction_interval_next
        out["lower"].append(forecast.lower_next)
        out["upper"].append(forecast.upper_next)
        out["new"].append(new)
        out["covered"].append(float(low <= new <= high))
        out["se"].append(forecast.se_next)
    return {name: np.array(values) for name, values in out.items()}


def _mc_error(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1) / math.sqrt(values.size))


def test_simulation_homogeneous_forecast_bracket_and_prediction_interval() -> None:
    n, p, k, replicates = 200, 0.1, 5, 1500
    result = _replicate(np.full(n, p), k, replicates, seed=20240611)
    truth = n * p * (1 - p) ** k
    assert np.mean(result["new"]) == pytest.approx(truth, abs=4 * _mc_error(result["new"]))
    # Realised yield lies between the two bounds, within Monte Carlo error.
    assert np.mean(result["new"] - result["lower"]) >= -4 * _mc_error(
        result["new"] - result["lower"]
    )
    assert np.mean(result["upper"] - result["new"]) >= -4 * _mc_error(
        result["upper"] - result["new"]
    )
    # Homogeneous detection: the lower bound is the truth, up to plug-in bias.
    assert np.mean(result["lower"]) == pytest.approx(truth, rel=0.05)
    # The delta-method standard error tracks the spread of the point forecast.
    assert np.mean(result["se"]) == pytest.approx(np.std(result["lower"], ddof=1), rel=0.2)
    coverage = float(np.mean(result["covered"]))
    assert coverage >= 0.95 - 3 * math.sqrt(0.95 * 0.05 / replicates)


def test_simulation_heterogeneous_truth_is_inside_the_bracket() -> None:
    rng = np.random.default_rng(99)
    p = rng.beta(0.6, 3.0, size=300)
    k, replicates = 5, 1200
    result = _replicate(p, k, replicates, seed=7)
    truth = future_yield(p, k, 1)
    gap_low = result["new"] - result["lower"]
    gap_high = result["upper"] - result["new"]
    assert np.mean(gap_low) >= -4 * _mc_error(gap_low)
    assert np.mean(gap_high) >= -4 * _mc_error(gap_high)
    # Under heterogeneity the bounds are strict and the exact expectation sits between them.
    assert np.mean(result["lower"]) < truth < np.mean(result["upper"])
    assert np.mean(gap_high) > 4 * _mc_error(gap_high)


# ---------------------------------------------------------------- unequal run sizes


def test_next_size_scaling() -> None:
    k = 5
    history = history_from_freq({1: 30, 2: 12, 3: 7, 5: 4}, k)
    mean_size = history.total_incidences / k
    unit = forecast_yield(history, horizon=4)
    same = forecast_yield(history, horizon=4, next_size=mean_size)
    assert same.expected_new == pytest.approx(unit.expected_new)
    assert same.se_next == pytest.approx(unit.se_next)
    # A run twice the average size is worth the next two average runs.
    double = forecast_yield(history, horizon=2, next_size=2 * mean_size)
    assert double.expected_new[0] == pytest.approx(unit.expected_new[0] + unit.expected_new[1])
    assert double.expected_new[1] == pytest.approx(unit.expected_new[2] + unit.expected_new[3])
    assert double.upper_next == pytest.approx(2 * unit.upper_next)
    assert double.lower_next <= double.upper_next
    # First order: a small run yields in proportion to its size.
    small = forecast_yield(history, next_size=0.01 * mean_size)
    tenth = forecast_yield(history, next_size=0.001 * mean_size)
    assert small.expected_new[0] == pytest.approx(10 * tenth.expected_new[0], rel=1e-2)
    assert small.upper_next == pytest.approx(0.01 * unit.upper_next)
    assert small.expected_new[0] <= small.upper_next
    # No run, however large, can yield more than the unseen count.
    chao2_unseen = (k - 1) / k * 30 * 29 / (2 * 13)
    big = forecast_yield(history, next_size=10 * mean_size, allow_long_horizon=True)
    assert big.expected_new[0] <= chao2_unseen
    assert forecast_yield(history, next_size=0.0).expected_new == (0.0,)


@pytest.mark.parametrize("bad", [-3.0, math.nan, math.inf])
def test_next_size_and_cost_validation(bad: float) -> None:
    history = history_from_freq({1: 10, 2: 5}, 3)
    with pytest.raises(ValueError, match="next_size"):
        forecast_yield(history, next_size=bad)
    with pytest.raises(ValueError, match="next_cost"):
        forecast_yield(history, next_cost=bad)


def test_unbalanced_past_runs_are_flagged() -> None:
    history = CaptureHistory.from_runs([range(40), range(35, 45), range(38, 50)])
    forecast = forecast_yield(history)
    assert any("run sizes differ" in w for w in forecast.warnings)


# ------------------------------------------------------------------------ horizons


def test_horizon_validation() -> None:
    k = 4
    history = history_from_freq({1: 20, 2: 8, 3: 3}, k)
    assert forecast_yield(history, horizon=k).warnings == ()
    flagged = forecast_yield(history, horizon=2 * k)
    assert any(w.startswith("extrapolation") for w in flagged.warnings)
    assert len(flagged.expected_new) == 2 * k
    with pytest.raises(ValueError, match="allow_long_horizon"):
        forecast_yield(history, horizon=2 * k + 1)
    forced = forecast_yield(history, horizon=2 * k + 1, allow_long_horizon=True)
    assert any(w.startswith("extrapolation") for w in forced.warnings)
    # The limit applies to effort: large future runs shorten the admissible horizon.
    mean_size = history.total_incidences / k
    with pytest.raises(ValueError, match="allow_long_horizon"):
        forecast_yield(history, horizon=k, next_size=3 * mean_size)


@pytest.mark.parametrize("bad", [0, -1, 1.5, "3", True, None, 10**9])
def test_horizon_must_be_a_positive_integer(bad: object) -> None:
    history = history_from_freq({1: 20, 2: 8}, 4)
    with pytest.raises(ValueError, match="horizon"):
        forecast_yield(history, horizon=bad, allow_long_horizon=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.2, 1.5, math.nan])
def test_level_must_be_a_probability(bad: float) -> None:
    history = history_from_freq({1: 20, 2: 8}, 4)
    with pytest.raises(ValueError, match="level"):
        forecast_yield(history, level=bad)


# ---------------------------------------------------------------------- degenerate


def test_too_few_runs_or_no_entities() -> None:
    with pytest.raises(InsufficientDataError):
        forecast_yield(CaptureHistory.from_runs([]))
    with pytest.raises(InsufficientDataError):
        forecast_yield(CaptureHistory.from_runs([["a", "b"]]))
    with pytest.raises(InsufficientDataError):
        forecast_yield(CaptureHistory.from_runs([[], [], []]))
    with pytest.raises(InsufficientDataError):
        missing_mass_next(CaptureHistory.from_runs([["a"]]))


def test_no_singletons_gives_a_zero_forecast() -> None:
    history = CaptureHistory.from_runs([["a", "b", "c"]] * 3, costs=[2.0, 2.0, 2.0])
    forecast = forecast_yield(history, horizon=3)
    assert forecast.expected_new == (0.0, 0.0, 0.0)
    assert forecast.cumulative_new == (0.0, 0.0, 0.0)
    assert forecast.se_next == 0.0
    assert forecast.lower_next == 0.0
    assert forecast.upper_next == 0.0
    assert forecast.prediction_interval_next == (0, 0)
    assert forecast.cost_per_new == math.inf
    assert forecast.cost_per_new_ci == (math.inf, math.inf)
    assert any("exactly one run" in w for w in forecast.warnings)
    assert missing_mass_next(history) == 0.0
    json.dumps(forecast.to_dict(), allow_nan=False)


def test_no_doubletons_and_zero_overlap() -> None:
    history = CaptureHistory.from_runs([range(20), range(20, 40), range(40, 60)])
    forecast = forecast_yield(history)
    k, q1 = 3, 60
    rho = (k - 1) * (q1 - 1) / ((k - 1) * (q1 - 1) + 2)
    assert forecast.expected_new[0] == pytest.approx(q1 / k * rho)
    assert math.isfinite(forecast.se_next)
    assert forecast.se_next > 0
    assert any("exactly two runs" in w for w in forecast.warnings)
    low, high = forecast.prediction_interval_next
    assert 0 <= low <= forecast.expected_new[0] <= high


def test_two_runs_and_single_singleton() -> None:
    two = CaptureHistory.from_runs([["a", "b", "c", "d"], ["c", "d", "e"]])
    forecast = forecast_yield(two, horizon=2)
    q1, q2 = 3, 2
    rho = (q1 - 1) / ((q1 - 1) + 2 * (q2 + 1))
    assert forecast.expected_new == pytest.approx([q1 / 2 * rho, q1 / 2 * rho**2])
    one = CaptureHistory.from_runs([["a", "b", "c"], ["a", "b"], ["a", "b"]])
    single = forecast_yield(one)
    assert single.expected_new == (0.0,)
    assert single.upper_next == pytest.approx(1 / 3)
    assert single.se_next > 0
    assert single.prediction_interval_next[0] == 0


def test_duplicates_inside_a_run_do_not_change_the_forecast() -> None:
    plain = CaptureHistory.from_runs([["a", "b", "c"], ["b", "c", "d"], ["c", "e"]])
    repeated = CaptureHistory.from_runs(
        [["a", "a", "b", "c"], ["b", "c", "c", "d"], ["c", "e", "e", "e"]]
    )
    assert forecast_yield(plain) == forecast_yield(repeated)


def test_large_counts_stay_finite() -> None:
    rng = np.random.default_rng(3)
    matrix = (rng.random((200_000, 4)) < 0.02).astype(np.int64)
    history = CaptureHistory.from_matrix(matrix)
    forecast = forecast_yield(history, horizon=4)
    assert all(math.isfinite(v) and v > 0 for v in forecast.expected_new)
    assert math.isfinite(forecast.se_next)
    low, high = forecast.prediction_interval_next
    assert low < forecast.expected_new[0] < high
    assert forecast.expected_new[0] == pytest.approx(200_000 * 0.02 * 0.98**4, rel=0.05)
    extreme = _gauss1(1e15, 0.0, 2, 1.0)
    assert math.isfinite(extreme.expected)
    assert all(math.isfinite(g) for g in extreme.gradient)


# --------------------------------------------------------------------- costs, output


def test_costs_and_serialisation() -> None:
    history = CaptureHistory.from_runs(
        [range(30), range(20, 50), range(40, 70), range(10, 40)], costs=[1.0, 2.0, 3.0, 2.0]
    )
    forecast = forecast_yield(history)
    assert forecast.cost_next == pytest.approx(2.0)
    assert forecast.cost_per_new is not None
    assert forecast.cost_per_new == pytest.approx(2.0 / forecast.expected_new[0])
    assert forecast.cost_per_new_ci is not None
    low, high = forecast.cost_per_new_ci
    assert low < forecast.cost_per_new < high
    explicit = forecast_yield(history, next_cost=10.0, level=0.8)
    assert explicit.cost_next == 10.0
    assert explicit.level == 0.8
    assert explicit.cost_per_new == pytest.approx(5 * forecast.cost_per_new)
    assert explicit.cost_per_new_ci is not None
    assert explicit.cost_per_new_ci[1] / explicit.cost_per_new_ci[0] < high / low
    narrow = explicit.prediction_interval_next
    wide = forecast.prediction_interval_next
    assert wide[0] <= narrow[0] <= narrow[1] <= wide[1]
    without = forecast_yield(CaptureHistory.from_runs([range(30), range(20, 50)]))
    assert without.cost_next is None
    assert without.cost_per_new is None
    assert without.cost_per_new_ci is None
    payload = json.loads(json.dumps(forecast.to_dict(), allow_nan=False))
    assert payload["method"] == "gauss1"
    assert payload["expected_new"] == pytest.approx(list(forecast.expected_new))
    assert isinstance(forecast, YieldForecast)


# -------------------------------------------------------------------- diagnostics


def test_good_toulmin_partial_sums_match_the_definition() -> None:
    k = 6
    freq = {1: 30, 2: 14, 3: 9, 4: 5, 5: 2, 6: 1}
    history = history_from_freq(freq, k)
    sums = good_toulmin_partial_sums(history)
    expected = np.cumsum([(-1.0) ** (j + 1) * freq[j] / comb(k, j) for j in range(1, k + 1)])
    assert sums.shape == (k,)
    assert sums == pytest.approx(expected, rel=1e-10)
    assert sums[0] == pytest.approx(forecast_yield(history).upper_next)


def test_good_toulmin_partial_sums_degenerate_and_wide() -> None:
    assert good_toulmin_partial_sums(CaptureHistory.from_runs([])).shape == (0,)
    assert good_toulmin_partial_sums(CaptureHistory.from_runs([[], []])).tolist() == [0.0, 0.0]
    assert good_toulmin_partial_sums(CaptureHistory.from_runs([["a", "b"]])).tolist() == [2.0]
    rng = np.random.default_rng(5)
    wide = CaptureHistory.from_matrix((rng.random((50, 1500)) < 0.01).astype(np.int64))
    sums = good_toulmin_partial_sums(wide)
    assert sums.shape == (1500,)
    assert bool(np.all(np.isfinite(sums)))


def test_missing_mass_next_is_a_probability() -> None:
    rng = np.random.default_rng(11)
    history, _ = simulate(rng, np.full(300, 0.15), 4)
    value = missing_mass_next(history)
    assert 0.0 < value < 1.0
    truth = 300 * 0.15 * 0.85**4 / (300 * 0.15)
    assert value == pytest.approx(truth, abs=0.15)


# ----------------------------------------------------------------------- properties


@settings(max_examples=200, deadline=None)
@given(
    cells=st.lists(
        st.lists(st.integers(min_value=0, max_value=3), min_size=5, max_size=5), max_size=25
    ),
    k=st.integers(min_value=0, max_value=5),
    horizon=st.integers(min_value=1, max_value=12),
    ratio=st.one_of(st.none(), st.floats(min_value=0.0, max_value=4.0)),
    unseen=st.one_of(st.none(), st.floats(min_value=0.0, max_value=1e6)),
)
def test_forecast_invariants_on_arbitrary_histories(
    cells: list[list[int]], k: int, horizon: int, ratio: float | None, unseen: float | None
) -> None:
    matrix = np.array(cells, dtype=np.int64).reshape(len(cells), 5)[:, :k]
    history = CaptureHistory.from_matrix(matrix)
    next_size = None
    if ratio is not None and history.n_observed > 0:
        next_size = ratio * history.total_incidences / k
    try:
        forecast = forecast_yield(
            history, horizon, unseen=unseen, next_size=next_size, allow_long_horizon=True
        )
    except InsufficientDataError:
        assert k < 2 or history.n_observed == 0
        return
    assert k >= 2
    assert history.n_observed > 0
    assert len(forecast.expected_new) == horizon
    assert len(forecast.cumulative_new) == horizon
    assert all(math.isfinite(v) and v >= 0.0 for v in forecast.expected_new)
    assert all(b <= a * (1 + 1e-12) for a, b in itertools.pairwise(forecast.expected_new))
    assert all(b >= a * (1 - 1e-12) for a, b in itertools.pairwise(forecast.cumulative_new))
    assert forecast.cumulative_new[-1] == pytest.approx(
        math.fsum(forecast.expected_new), rel=1e-6, abs=1e-9
    )
    if unseen is not None:
        assert forecast.cumulative_new[-1] <= unseen * (1 + 1e-9)
    assert 0.0 <= forecast.lower_next <= forecast.upper_next * (1 + 1e-9) + 1e-12
    assert forecast.expected_new[0] <= forecast.upper_next * (1 + 1e-9) + 1e-12
    assert math.isfinite(forecast.se_next)
    assert forecast.se_next >= 0.0
    low, high = forecast.prediction_interval_next
    assert 0 <= low <= high
    assert low <= forecast.expected_new[0] + 1.0
    json.dumps(forecast.to_dict(), allow_nan=False)
