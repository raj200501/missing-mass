"""Tests for the log-linear capture-recapture models in :mod:`missing_mass.loglinear`."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import optimize

from missing_mass.core import InsufficientDataError
from missing_mass.glm import RankDeficientError
from missing_mass.history import CaptureHistory
from missing_mass.loglinear import (
    MAX_LOGLINEAR_RUNS,
    LogLinearModel,
    average_models,
    design_matrix,
    fit_loglinear,
    loglinear,
    profile_interval,
    select_model,
)

THREE_RUN_TABLE = {
    (1, 0, 0): 30,
    (0, 1, 0): 20,
    (0, 0, 1): 25,
    (1, 1, 0): 10,
    (1, 0, 1): 8,
    (0, 1, 1): 7,
    (1, 1, 1): 4,
}


def _two_runs(a: int, b: int, c: int) -> CaptureHistory:
    return CaptureHistory.from_patterns({(1, 0): a, (0, 1): b, (1, 1): c})


def _from_cells(k: int, cells: list[int]) -> CaptureHistory:
    """History whose pattern with bitmask ``h`` has ``cells[h - 1]`` entities."""
    patterns = {
        tuple((mask >> t) & 1 for t in range(k)): count
        for mask, count in zip(range(1, 1 << k), cells, strict=True)
    }
    return CaptureHistory.from_patterns(patterns)


def _planted_dependence(seed: int, n: int = 20000) -> CaptureHistory:
    """Four runs; runs 0 and 1 are positively dependent, the rest independent."""
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    # Joint law of (run 0, run 1): P(1,1)=0.25, P(1,0)=0.10, P(0,1)=0.10, P(0,0)=0.55.
    run0 = u < 0.35
    run1 = (u < 0.25) | ((u >= 0.35) & (u < 0.45))
    run2 = rng.random(n) < 0.30
    run3 = rng.random(n) < 0.25
    return CaptureHistory.from_matrix(np.column_stack([run0, run1, run2, run3]).astype(np.int64))


def _planted_heterogeneity(seed: int, n: int = 20000) -> CaptureHistory:
    """Five runs; detection odds carry a log-normal entity effect."""
    rng = np.random.default_rng(seed)
    effect = rng.normal(size=n)
    alpha = np.array([-1.5, -1.2, -1.0, -1.4, -1.1])
    prob = 1.0 / (1.0 + np.exp(-(alpha[None, :] + effect[:, None])))
    return CaptureHistory.from_matrix((rng.random((n, 5)) < prob).astype(np.int64))


# ------------------------------------------------------------------ model and design


def test_model_names() -> None:
    assert LogLinearModel().name == "independence"
    assert LogLinearModel(heterogeneity=True).name == "heterogeneity"
    assert LogLinearModel(pairs=((0, 2),)).name == "independence+pair(0,2)"
    model = LogLinearModel(pairs=((1, 3), (0, 2)), heterogeneity=True)
    assert model.name == "heterogeneity+pair(0,2)+pair(1,3)"
    assert model.n_terms == 3


def test_model_normalises_and_validates_pairs() -> None:
    assert LogLinearModel(pairs=((2, 0), (0, 2), (1, 0))).pairs == ((0, 1), (0, 2))
    assert LogLinearModel(pairs=((2, 0),)) == LogLinearModel(pairs=((0, 2),))
    with pytest.raises(ValueError, match="two different runs"):
        LogLinearModel(pairs=((1, 1),))
    with pytest.raises(ValueError, match="non-negative"):
        LogLinearModel(pairs=((-1, 2),))
    with pytest.raises(ValueError, match="exactly two"):
        LogLinearModel(pairs=((0, 1, 2),))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integers"):
        LogLinearModel(pairs=((0.5, 1),))  # type: ignore[arg-type]


def test_design_matrix_layout() -> None:
    design, names = design_matrix(3, LogLinearModel())
    assert names == ("intercept", "run0", "run1", "run2")
    expected = np.array(
        [
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [1, 1, 1, 0],
            [1, 0, 0, 1],
            [1, 1, 0, 1],
            [1, 0, 1, 1],
            [1, 1, 1, 1],
        ],
        dtype=float,
    )
    np.testing.assert_array_equal(design, expected)

    model = LogLinearModel(pairs=((0, 2),), heterogeneity=True)
    design, names = design_matrix(3, model)
    assert names == ("intercept", "run0", "run1", "run2", "heterogeneity", "pair(0,2)")
    np.testing.assert_array_equal(design[:, 4], [0, 0, 1, 0, 1, 1, 3])
    np.testing.assert_array_equal(design[:, 5], [0, 0, 0, 0, 1, 0, 1])


@pytest.mark.parametrize("k", [3, 4, 6])
def test_heterogeneity_column_is_the_sum_of_all_pair_columns(k: int) -> None:
    pairs = tuple((a, b) for a in range(k) for b in range(a + 1, k))
    with_pairs, _ = design_matrix(k, LogLinearModel(pairs=pairs))
    with_het, _ = design_matrix(k, LogLinearModel(heterogeneity=True))
    assert with_pairs.shape == ((1 << k) - 1, 1 + k + len(pairs))
    np.testing.assert_array_equal(with_pairs[:, 1 + k :].sum(axis=1), with_het[:, -1])


def test_design_matrix_rejects_bad_requests() -> None:
    with pytest.raises(InsufficientDataError, match="at least three runs"):
        design_matrix(2, LogLinearModel(heterogeneity=True))
    with pytest.raises(InsufficientDataError, match="at least three runs"):
        design_matrix(2, LogLinearModel(pairs=((0, 1),)))
    with pytest.raises(ValueError, match="outside"):
        design_matrix(3, LogLinearModel(pairs=((0, 3),)))
    with pytest.raises(InsufficientDataError, match="pool"):
        design_matrix(MAX_LOGLINEAR_RUNS + 1, LogLinearModel())
    with pytest.raises(InsufficientDataError):
        design_matrix(0, LogLinearModel())


# ------------------------------------------------------------------ closed forms


@pytest.mark.parametrize(("a", "b", "c"), [(30, 20, 10), (500, 300, 40), (3, 7, 1), (1, 1, 5)])
def test_two_runs_reduce_to_the_two_sample_formulas(a: int, b: int, c: int) -> None:
    history = _two_runs(a, b, c)
    fit = fit_loglinear(history, LogLinearModel())
    n_hat = (a + c) * (b + c) / c
    variance = a * b * (a + c) * (b + c) / c**3
    assert fit.converged
    assert fit.n_hat == pytest.approx(n_hat, rel=1e-8)
    assert fit.se**2 == pytest.approx(variance, rel=1e-8)
    assert fit.mu0 == pytest.approx(a * b / c, rel=1e-8)
    assert fit.df_resid == 0
    assert fit.n_params == 3
    assert fit.deviance == pytest.approx(0.0, abs=1e-8)

    estimate = loglinear(history)
    assert estimate.method == "loglinear"
    assert estimate.n_hat == pytest.approx(n_hat, rel=1e-8)
    assert estimate.se == pytest.approx(math.sqrt(variance), rel=1e-8)
    assert estimate.n_observed == a + b + c
    assert estimate.n_runs == 2
    assert estimate.details["model"] == "independence"
    assert any("only two runs" in note for note in estimate.warnings)
    assert estimate.ci_low >= estimate.n_observed
    assert estimate.ci_low <= estimate.n_hat <= estimate.ci_high


def test_independence_matches_the_conditional_multinomial_likelihood() -> None:
    history = CaptureHistory.from_patterns(THREE_RUN_TABLE)
    counts = history.pattern_counts[1:].astype(float)
    bits = np.array([[(mask >> t) & 1 for t in range(3)] for mask in range(1, 8)], dtype=float)

    def negative_loglik(theta: np.ndarray) -> float:
        p = 1.0 / (1.0 + np.exp(-theta))
        log_cell = bits @ np.log(p) + (1.0 - bits) @ np.log1p(-p)
        log_seen = math.log1p(-float(np.prod(1.0 - p)))
        return -float(counts @ (log_cell - log_seen))

    result = optimize.minimize(
        negative_loglik, np.zeros(3), method="BFGS", options={"gtol": 1e-10, "maxiter": 2000}
    )
    p_hat = 1.0 / (1.0 + np.exp(-result.x))
    direct = history.n_observed / (1.0 - float(np.prod(1.0 - p_hat)))

    fit = fit_loglinear(history, LogLinearModel())
    assert fit.converged
    assert fit.n_hat == pytest.approx(direct, rel=1e-6)
    # The run coefficients are the logits of the detection probabilities.
    np.testing.assert_allclose(fit.coef[1:], result.x, atol=1e-5)
    assert fit.aic == pytest.approx(-2.0 * fit.loglik + 2.0 * 4)
    assert fit.bic == pytest.approx(-2.0 * fit.loglik + 4 * math.log(history.n_observed))
    assert fit.df_resid == 3


# ------------------------------------------------------------- permutation invariance


@st.composite
def _tables(draw: st.DrawFn) -> tuple[int, list[int], list[int]]:
    k = draw(st.integers(min_value=3, max_value=4))
    cells = draw(st.lists(st.integers(1, 40), min_size=(1 << k) - 1, max_size=(1 << k) - 1))
    order = draw(st.permutations(list(range(k))))
    return k, cells, list(order)


@settings(max_examples=30, deadline=None)
@given(table=_tables())
def test_estimate_is_invariant_under_reordering_of_runs(
    table: tuple[int, list[int], list[int]],
) -> None:
    k, cells, order = table
    history = _from_cells(k, cells)
    shuffled = history.select_runs(order)
    assert shuffled.n_observed == history.n_observed
    for model in ("independence", "heterogeneity", "auto"):
        original = loglinear(history, model=model)
        permuted = loglinear(shuffled, model=model)
        assert permuted.n_hat == pytest.approx(original.n_hat, rel=1e-6)
        assert permuted.se == pytest.approx(original.se, rel=1e-5)


def test_tied_criteria_are_broken_by_the_estimate_not_by_run_order() -> None:
    # Cells for masks 1..7.  The counts repeat in such a way that two different
    # models reach exactly the same likelihood with the same number of terms:
    #
    #   heterogeneity+pair(0,2): residual contrast y1 - y3 - y4 + y6 over (4, 15, 1, 1)
    #   pair(0,2)+pair(1,2):     residual contrast y4 - y5 - y6 + y7 over (1, 15, 1, 4)
    #
    # Both lead to the same fitted shift t = -11/21, hence the same deviance.
    # The second model says runs 0 and 1 are independent given run 2, so its
    # unseen count is y1 * y2 / y3 = 4 * 31 / 15.
    cells = [4, 31, 15, 1, 15, 1, 4]
    history = _from_cells(3, cells)
    first = fit_loglinear(history, LogLinearModel(pairs=((0, 2),), heterogeneity=True))
    second = fit_loglinear(history, LogLinearModel(pairs=((0, 2), (1, 2))))
    assert first.aic == pytest.approx(second.aic, abs=1e-8)
    assert second.n_hat == pytest.approx(71 + 4 * 31 / 15)
    assert first.n_hat < second.n_hat - 5

    estimates = []
    averages = []
    for order in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
        estimate = loglinear(history.select_runs(order), average=False)
        estimates.append(estimate.n_hat)
        assert len(estimate.details["model"].split("+")) == 3
        assert not estimate.details["model"].startswith("heterogeneity")
        averages.append(loglinear(history.select_runs(order)).n_hat)
    assert estimates == pytest.approx([second.n_hat] * 6)
    assert averages == pytest.approx([averages[0]] * 6)


# ------------------------------------------------------------------- model averaging


def test_model_average_follows_the_stated_formulas() -> None:
    history = _planted_dependence(seed=5, n=3000)
    combined = average_models(history)
    assert combined.best.model in [fit.model for fit in combined.fits]
    assert sum(combined.weights) == pytest.approx(1.0)
    # Akaike weights from the criterion values, written out.
    aic = [fit.aic for fit in combined.fits]
    assert aic == sorted(aic)
    raw = [math.exp(-0.5 * (value - aic[0])) for value in aic]
    expected_weights = [value / sum(raw) for value in raw]
    assert list(combined.weights) == pytest.approx(expected_weights)
    n_hat = sum(w * fit.n_hat for w, fit in zip(combined.weights, combined.fits, strict=True))
    se = sum(
        w * math.sqrt(fit.se**2 + (fit.n_hat - n_hat) ** 2)
        for w, fit in zip(combined.weights, combined.fits, strict=True)
    )
    assert combined.n_hat == pytest.approx(n_hat)
    assert combined.se == pytest.approx(se)
    # The unconditional error is never below the weighted within-model error.
    within = sum(w * fit.se for w, fit in zip(combined.weights, combined.fits, strict=True))
    assert combined.se >= within - 1e-9

    estimate = loglinear(history)
    assert estimate.n_hat == pytest.approx(combined.n_hat)
    assert estimate.se == pytest.approx(combined.se)
    assert estimate.details["n_models_averaged"] == len(combined.fits)


def test_two_equally_good_models_are_averaged_half_and_half() -> None:
    # The table of the tie test: two models share the lowest AIC exactly, with
    # estimates 71.807 and 79.267.  Their weights must be equal, so the two
    # contribute symmetrically and the disagreement enters the standard error.
    history = _from_cells(3, [4, 31, 15, 1, 15, 1, 4])
    combined = average_models(history)
    top = sorted(zip(combined.weights, combined.fits, strict=True), key=lambda pair: -pair[0])[:2]
    assert top[0][0] == pytest.approx(top[1][0], rel=1e-6)
    low, high = sorted(fit.n_hat for _, fit in top)
    assert low == pytest.approx(71.80729166666667)
    assert high == pytest.approx(71 + 4 * 31 / 15)
    assert low < combined.n_hat < high
    assert combined.se > min(fit.se for _, fit in top)


def test_average_with_a_single_usable_model_is_that_model() -> None:
    history = _two_runs(30, 20, 10)
    combined = average_models(history)
    assert len(combined.fits) == 1
    assert combined.weights == (1.0,)
    assert combined.n_hat == pytest.approx(combined.best.n_hat)
    assert combined.se == pytest.approx(combined.best.se)


def test_unidentified_models_are_neither_selected_nor_averaged() -> None:
    # Capture patterns of four query formulations from the retrieval replay
    # (need "large-united-states").  Three of the passes are near-duplicates.
    # The model with pair terms (0,1), (0,2), (0,3), (1,3) has the lowest AIC of
    # all, but it explains the overlaps with interactions so large that the
    # unseen cell is left undetermined: N = 804 with a standard error of 789.
    patterns = {
        (1, 0, 0, 0): 12, (0, 1, 0, 0): 6, (1, 1, 0, 0): 17, (0, 0, 1, 0): 13,
        (1, 0, 1, 0): 4, (0, 1, 1, 0): 0, (1, 1, 1, 0): 3, (0, 0, 0, 1): 11,
        (1, 0, 0, 1): 4, (0, 1, 0, 1): 1, (1, 1, 0, 1): 31, (0, 0, 1, 1): 0,
        (1, 0, 1, 1): 1, (0, 1, 1, 1): 0, (1, 1, 1, 1): 6,
    }  # fmt: skip
    history = CaptureHistory.from_patterns(patterns)
    assert history.n_observed == 109
    runaway = fit_loglinear(history, LogLinearModel(pairs=((0, 1), (0, 2), (0, 3), (1, 3))))
    assert runaway.converged
    assert runaway.n_hat > 700
    assert runaway.se > 700
    assert runaway.se / runaway.n_hat > 0.5

    chosen, evaluated = select_model(history)
    assert runaway.aic < chosen.aic  # the guard, not the criterion, keeps it out
    assert any(fit.model == runaway.model for fit in evaluated)
    assert chosen.se / chosen.n_hat <= 0.5
    assert chosen.n_hat < 300

    combined = average_models(history)
    assert runaway.model not in [fit.model for fit in combined.fits]
    assert all(fit.se / fit.n_hat <= 0.5 for fit in combined.fits)
    assert combined.n_hat < 300


def test_a_small_unseen_count_is_not_mistaken_for_an_unidentified_model() -> None:
    # On the table of the tie test the model heterogeneity+pair(0,2) leaves less
    # than one entity unseen.  The relative error of that unseen count is large
    # (its logarithm has a standard error above 1), but the total is known to
    # within two entities: a well-determined estimate.  The guard looks at the
    # error of N, not of the unseen count, and must let the model through.
    history = _from_cells(3, [4, 31, 15, 1, 15, 1, 4])
    fit = fit_loglinear(history, LogLinearModel(pairs=((0, 2),), heterogeneity=True))
    assert fit.mu0 < 1.0
    assert math.sqrt(fit.cov[0, 0]) > 1.0
    assert fit.se / fit.n_hat < 0.05
    combined = average_models(history)
    assert fit.model in [candidate.model for candidate in combined.fits]


def test_profile_interval_uses_the_selected_model_unless_averaging_is_forced() -> None:
    history = _planted_dependence(seed=3, n=3000)
    profiled = loglinear(history, interval="profile")
    assert profiled.details["averaged"] is False
    assert profiled.n_hat == pytest.approx(loglinear(history, average=False).n_hat)
    with pytest.raises(ValueError, match="single model"):
        loglinear(history, interval="profile", average=True)


# ------------------------------------------------------------------ planted structure


def test_planted_dependence_is_recovered() -> None:
    n = 20000
    history = _planted_dependence(seed=2, n=n)
    chosen, evaluated = select_model(history)
    assert (0, 1) in chosen.model.pairs
    assert chosen in evaluated
    assert evaluated[0].model == LogLinearModel()

    auto = loglinear(history)
    assert "pair(0,1)" in auto.details["model"]
    assert abs(auto.n_hat - n) / n < 0.05
    assert auto.ci_low <= n <= auto.ci_high

    independent = loglinear(history, model="independence")
    assert independent.n_hat < 0.9 * n
    assert auto.details["aic"] < independent.details["aic"]


def test_planted_heterogeneity_is_recovered() -> None:
    n = 20000
    history = _planted_heterogeneity(seed=0, n=n)
    independent = loglinear(history, model="independence")
    heterogeneous = loglinear(history, model="heterogeneity")
    assert abs(heterogeneous.n_hat - n) < abs(independent.n_hat - n)
    assert abs(heterogeneous.n_hat - n) / n < 0.05
    assert independent.n_hat < 0.9 * n
    assert heterogeneous.details["model"] == "heterogeneity"
    assert heterogeneous.details["aic"] < independent.details["aic"]

    auto = loglinear(history)
    assert auto.details["model"].startswith("heterogeneity")
    assert abs(auto.n_hat - n) / n < 0.05


# ------------------------------------------------------------------------ selection


def test_selection_respects_rank_and_degrees_of_freedom() -> None:
    history = _planted_heterogeneity(seed=1, n=4000)
    chosen, evaluated = select_model(history)
    assert chosen.df_resid >= 1
    assert chosen.converged
    assert len({fit.model for fit in evaluated}) == len(evaluated)
    for fit in evaluated:
        assert fit.n_params == 1 + 5 + fit.model.n_terms
    best = min(fit.aic for fit in evaluated if fit.model.n_terms <= 1)
    assert chosen.aic <= best + 1e-9

    all_pairs = tuple((a, b) for a in range(5) for b in range(a + 1, 5))
    with pytest.raises(RankDeficientError, match="not identified"):
        fit_loglinear(history, LogLinearModel(pairs=all_pairs, heterogeneity=True))


def test_selection_limits_and_criteria() -> None:
    history = _planted_dependence(seed=3, n=5000)
    none_added, evaluated = select_model(history, max_terms=0)
    assert none_added.model == LogLinearModel()
    assert len(evaluated) == 1
    one_added, _ = select_model(history, max_terms=1)
    assert one_added.model == LogLinearModel(pairs=((0, 1),))
    by_bic, _ = select_model(history, criterion="bic")
    by_aic, _ = select_model(history, criterion="aic")
    assert (0, 1) in by_bic.model.pairs
    assert by_bic.model.n_terms <= by_aic.model.n_terms
    with pytest.raises(ValueError, match="criterion"):
        select_model(history, criterion="cv")
    with pytest.raises(ValueError, match="max_terms"):
        select_model(history, max_terms=-1)


def test_three_runs_never_use_up_all_degrees_of_freedom() -> None:
    history = CaptureHistory.from_patterns(THREE_RUN_TABLE)
    chosen, evaluated = select_model(history)
    assert chosen.df_resid >= 1
    assert all(fit.n_params <= 6 for fit in evaluated)


def test_details_and_serialisation() -> None:
    history = _planted_heterogeneity(seed=2, n=20000)
    estimate = loglinear(history)
    details = estimate.details
    for key in (
        "model",
        "criterion",
        "aic",
        "bic",
        "deviance",
        "df_resid",
        "mu0",
        "n_models_considered",
        "criterion_table",
    ):
        assert key in details
    assert details["criterion"] == "aic"
    assert details["mu0"] == pytest.approx(estimate.n_hat - estimate.n_observed)
    table = details["criterion_table"]
    assert details["n_models_considered"] > 30
    assert len(table) == 30
    assert set(table[0]) == {"model", "aic", "bic", "n_hat", "weight"}
    assert [row["aic"] for row in table] == sorted(row["aic"] for row in table)
    assert details["model"] in [row["model"] for row in table]
    assert details["averaged"] is True
    assert details["n_models_averaged"] >= 1
    assert 0.0 < sum(row["weight"] for row in table) <= 1.0 + 1e-9

    single = loglinear(history, average=False).details
    assert single["averaged"] is False
    assert single["n_models_averaged"] == 1
    assert set(single["criterion_table"][0]) == {"model", "aic", "bic", "n_hat"}
    encoded = json.dumps(estimate.to_dict(), allow_nan=False)
    assert "criterion_table" in encoded

    by_bic = loglinear(history, criterion="bic").details
    assert by_bic["criterion"] == "bic"
    rows = by_bic["criterion_table"]
    assert len(rows) == min(by_bic["n_models_considered"], 30)
    assert [row["bic"] for row in rows] == sorted(row["bic"] for row in rows)


# ------------------------------------------------------------------ profile interval


@pytest.mark.parametrize("model", [LogLinearModel(), LogLinearModel(heterogeneity=True)])
def test_profile_interval_shape(model: LogLinearModel) -> None:
    history = CaptureHistory.from_patterns(THREE_RUN_TABLE)
    fit = fit_loglinear(history, model)
    low, high = profile_interval(history, model, 0.95)
    assert low >= history.n_observed
    assert low < fit.n_hat < high
    assert high - fit.n_hat > fit.n_hat - low
    narrow_low, narrow_high = profile_interval(history, model, 0.80)
    assert low <= narrow_low < narrow_high <= high


def test_profile_interval_through_the_estimator() -> None:
    history = _two_runs(30, 20, 10)
    estimate = loglinear(history, interval="profile")
    low, high = profile_interval(history, LogLinearModel(), 0.95)
    assert estimate.interval_method == "profile"
    assert (estimate.ci_low, estimate.ci_high) == pytest.approx((low, high))
    assert 60 <= low < 120 < high < math.inf
    assert high - 120 > 120 - low
    with pytest.raises(ValueError, match="confidence level"):
        profile_interval(history, LogLinearModel(), 1.0)


def test_profile_interval_is_unbounded_when_overlap_is_tiny() -> None:
    low, high = profile_interval(_two_runs(40, 50, 1), LogLinearModel(), 0.999)
    assert low >= 91
    assert high > 1e4


# ------------------------------------------------------------------ degenerate input


def test_fewer_than_two_runs() -> None:
    single = CaptureHistory.from_runs([["acme", "globex", "initech"]])
    empty = CaptureHistory.from_runs([])
    for history in (single, empty):
        with pytest.raises(InsufficientDataError, match="at least two runs"):
            loglinear(history)
        with pytest.raises(InsufficientDataError):
            fit_loglinear(history, LogLinearModel())
        with pytest.raises(InsufficientDataError):
            select_model(history)
        with pytest.raises(InsufficientDataError):
            profile_interval(history, LogLinearModel(), 0.95)


def test_no_observed_entities() -> None:
    history = CaptureHistory.from_runs([[], [], []])
    with pytest.raises(InsufficientDataError, match="no entities"):
        loglinear(history)
    with pytest.raises(InsufficientDataError):
        fit_loglinear(history, LogLinearModel())


def test_too_many_runs_asks_for_pooling() -> None:
    runs = [["acme", f"company{t}"] for t in range(MAX_LOGLINEAR_RUNS + 1)]
    history = CaptureHistory.from_runs(runs)
    with pytest.raises(InsufficientDataError, match="pool"):
        loglinear(history)
    pooled = history.pool([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11, 12]])
    assert math.isfinite(loglinear(pooled).n_hat)


@pytest.mark.parametrize("model", ["auto", "independence"])
@pytest.mark.parametrize("interval", ["log", "profile"])
def test_no_overlap_gives_an_unbounded_estimate(model: str, interval: str) -> None:
    history = CaptureHistory.from_runs([["acme", "globex"], ["initech"], ["vandelay", "hooli"]])
    estimate = loglinear(history, model=model, interval=interval)
    assert math.isinf(estimate.n_hat)
    assert math.isnan(estimate.se)
    assert (estimate.ci_low, estimate.ci_high) == (5.0, math.inf)
    assert estimate.recall == 0.0
    assert any("no entity was found by more than one run" in note for note in estimate.warnings)
    json.dumps(estimate.to_dict(), allow_nan=False)

    fit = fit_loglinear(history, LogLinearModel())
    assert math.isinf(fit.n_hat)
    assert not fit.converged
    assert profile_interval(history, LogLinearModel(), 0.95) == (5.0, math.inf)


@pytest.mark.parametrize("k", [2, 3, 5])
def test_total_overlap_gives_the_observed_count(k: int) -> None:
    names = ["acme", "globex", "initech", "hooli"]
    history = CaptureHistory.from_runs([names] * k)
    estimate = loglinear(history)
    assert estimate.n_hat == 4.0
    assert estimate.se == 0.0
    # Four entities in every run: 1 / C(7, 4) = 1/35 = 0.0286 is still compatible at
    # the 2.5% level and 1 / C(8, 4) = 1/70 = 0.0143 is not, so the limit is 7.
    assert (estimate.ci_low, estimate.ci_high) == (4.0, 7.0)
    assert any("every entity was found by every run" in note for note in estimate.warnings)
    low, high = profile_interval(history, LogLinearModel(), 0.95)
    assert low == 4.0
    assert 4.0 <= high < 6.0


def test_interaction_terms_need_three_runs() -> None:
    history = _two_runs(30, 20, 10)
    with pytest.raises(InsufficientDataError, match="at least three runs"):
        loglinear(history, model="heterogeneity")
    with pytest.raises(InsufficientDataError, match="at least three runs"):
        loglinear(history, model=LogLinearModel(pairs=((0, 1),)))
    chosen, evaluated = select_model(history)
    assert chosen.model == LogLinearModel()
    assert len(evaluated) == 1


def test_invalid_options() -> None:
    history = CaptureHistory.from_patterns(THREE_RUN_TABLE)
    with pytest.raises(ValueError, match="model must be"):
        loglinear(history, model="saturated")
    with pytest.raises(ValueError, match="criterion"):
        loglinear(history, criterion="hqic")
    with pytest.raises(ValueError, match="interval"):
        loglinear(history, interval="bootstrap")
    with pytest.raises(ValueError, match="confidence level"):
        loglinear(history, level=1.5)
    with pytest.raises(ValueError, match="outside"):
        loglinear(history, model=LogLinearModel(pairs=((0, 7),)))
    with pytest.raises(TypeError, match="CaptureHistory"):
        loglinear([[1, 0], [1, 1]])  # type: ignore[arg-type]


def test_zero_cells_under_a_pair_term_are_flagged() -> None:
    # Runs 0 and 1 never return the same entity, so the coefficient of
    # pair(0,1) has no finite estimate.
    history = CaptureHistory.from_patterns(
        {(1, 0, 0): 20, (0, 1, 0): 15, (0, 0, 1): 30, (1, 0, 1): 6, (0, 1, 1): 5}
    )
    model = LogLinearModel(pairs=((0, 1),))
    fit = fit_loglinear(history, model)
    assert not fit.converged
    estimate = loglinear(history, model=model)
    assert any("did not converge" in note for note in estimate.warnings)

    chosen, evaluated = select_model(history)
    assert chosen.converged
    assert chosen.model != model
    assert any(fit.model == model for fit in evaluated)


def test_a_run_that_found_everything() -> None:
    # Run 0 returned every observed entity, so the estimate sits on the boundary N = D.
    history = CaptureHistory.from_patterns(
        {(1, 0, 0): 12, (1, 1, 0): 7, (1, 0, 1): 5, (1, 1, 1): 3}
    )
    estimate = loglinear(history, model="independence")
    assert estimate.n_hat == 27.0
    assert estimate.ci_low == 27.0
    # The other runs found 15 of the 27.  C(17, 12) / C(32, 27) = 6188 / 201376 = 0.0307
    # is compatible at the 2.5% level, C(18, 12) / C(33, 27) = 18564 / 1107568 = 0.0168 is not.
    assert estimate.ci_high == 32.0
    assert any("returned every entity found" in note for note in estimate.warnings)
    # The fit itself still runs into the boundary: the coefficient of run 0 diverges.
    fit = fit_loglinear(history, LogLinearModel())
    assert not fit.converged
    assert fit.n_hat == pytest.approx(27.0, abs=1e-3)
