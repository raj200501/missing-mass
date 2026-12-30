"""Closed-form estimators: hand-worked cases, invariants and simulation checks."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy import stats

from missing_mass import CaptureHistory, InsufficientDataError
from missing_mass import estimators as est

# Two runs: 30 companies only in run 1, 20 only in run 2, 10 in both.
TWO = CaptureHistory.from_patterns({(1, 0): 30, (0, 1): 20, (1, 1): 10})

# Three runs with every capture pattern present.
THREE = CaptureHistory.from_patterns(
    {
        (1, 0, 0): 20,
        (0, 1, 0): 15,
        (0, 0, 1): 10,
        (1, 1, 0): 8,
        (1, 0, 1): 6,
        (0, 1, 1): 4,
        (1, 1, 1): 2,
    }
)

# One run that returned some books several times: 10 once, 5 twice, 3 three
# times and 2 four times.
ABUNDANCE = CaptureHistory.from_matrix([[1]] * 10 + [[2]] * 5 + [[3]] * 3 + [[4]] * 2)


def test_three_run_sufficient_statistics() -> None:
    assert THREE.n_observed == 65
    assert THREE.run_sizes.tolist() == [36, 29, 22]
    assert THREE.incidence_freq.tolist() == [0, 45, 18, 2]
    assert THREE.marked_before.tolist() == [0, 36, 55]
    assert THREE.recaptures.tolist() == [0, 10, 12]


# ---------------------------------------------------------------- hand-worked


def test_chapman_hand_worked() -> None:
    # n1 = 40, n2 = 30, m = 10
    # N = 41 * 31 / 11 - 1 = 1271 / 11 - 1
    # Var = 41 * 31 * 30 * 20 / (11**2 * 12) = 762600 / 1452
    e = est.chapman(TWO)
    assert e.n_hat == pytest.approx(1271 / 11 - 1, rel=1e-12)
    assert e.se == pytest.approx(math.sqrt(762600 / 1452), rel=1e-12)
    assert e.details == {"n1": 40, "n2": 30, "m": 10}
    # log interval on the unseen count f0 = N - 60
    f0 = 1271 / 11 - 1 - 60
    c = math.exp(1.959963984540054 * math.sqrt(math.log(1 + (762600 / 1452) / f0**2)))
    assert e.ci_low == pytest.approx(60 + f0 / c, rel=1e-9)
    assert e.ci_high == pytest.approx(60 + f0 * c, rel=1e-9)
    assert e.recall == pytest.approx(60 / (1271 / 11 - 1))
    assert e.recall_ci == pytest.approx((60 / e.ci_high, 60 / e.ci_low))


def test_chapman_pools_more_than_two_runs() -> None:
    # first two runs pooled (55 entities) against the third (22), overlap 12
    e = est.chapman(THREE)
    assert e.details == {"n1": 55, "n2": 22, "m": 12}
    assert e.n_hat == pytest.approx(56 * 23 / 13 - 1)
    assert any("pooled" in w for w in e.warnings)


def test_schnabel_hand_worked() -> None:
    # sum n_t M_t = 29 * 36 + 22 * 55 = 2254, recaptures R = 10 + 12 = 22
    # N = 2254 / 23 = 98, se = 98 / sqrt(23)
    e = est.schnabel(THREE)
    assert e.n_hat == pytest.approx(98.0, rel=1e-12)
    assert e.se == pytest.approx(98.0 / math.sqrt(23), rel=1e-12)
    # exact Poisson limits for R = 22 mapped through N = 2254 / R
    lam_low = stats.chi2.ppf(0.025, 44) / 2
    lam_high = stats.chi2.ppf(0.975, 46) / 2
    assert e.ci_low == pytest.approx(max(65.0, 2254 / lam_high), rel=1e-9)
    assert e.ci_high == pytest.approx(2254 / lam_low, rel=1e-9)
    assert e.interval_method == "poisson"


def test_schnabel_two_runs_reduces_to_petersen_with_one_added() -> None:
    # k = 2: N = n2 * n1 / (m + 1) = 30 * 40 / 11
    assert est.schnabel(TWO).n_hat == pytest.approx(1200 / 11)


def test_schumacher_eschmeyer_hand_worked() -> None:
    # A = sum n_t M_t^2 = 29 * 36^2 + 22 * 55^2 = 37584 + 66550 = 104134
    # B = sum m_t M_t   = 10 * 36 + 12 * 55 = 1020
    a, b = 104134.0, 1020.0
    e = est.schumacher_eschmeyer(THREE)
    assert e.n_hat == pytest.approx(a / b, rel=1e-12)
    # residual sum of squares: 10^2 / 29 + 12^2 / 22 - B^2 / A, on 3 - 2 = 1 df
    s2 = (100 / 29 + 144 / 22 - b * b / a) / 1
    se_inv = math.sqrt(s2 / a)
    t = stats.t.ppf(0.975, 1)
    assert e.se == pytest.approx((a / b) ** 2 * se_inv, rel=1e-9)
    assert e.ci_low == pytest.approx(1 / (b / a + t * se_inv), rel=1e-9)
    assert e.ci_high == pytest.approx(1 / (b / a - t * se_inv), rel=1e-9)
    assert e.details["df"] == 1


def test_from_counts_helpers_accept_external_summaries() -> None:
    n = np.array([10.0, 20.0, 15.0, 12.0])
    m = np.array([0.0, 4.0, 6.0, 7.0])
    big = np.array([0.0, 10.0, 26.0, 35.0])
    n_hat, se, low, high = est.schnabel_from_counts(n, m, big)
    # (20*10 + 15*26 + 12*35) / (17 + 1) = 1010 / 18
    assert n_hat == pytest.approx(1010 / 18)
    assert se == pytest.approx(1010 / 18 / math.sqrt(18))
    assert low < n_hat < high
    n_hat2, _, low2, high2 = est.schumacher_eschmeyer_from_counts(n, m, big)
    # (20*100 + 15*676 + 12*1225) / (4*10 + 6*26 + 7*35) = 26840 / 441
    assert n_hat2 == pytest.approx(26840 / 441)
    assert low2 < n_hat2 < high2


def test_chao2_hand_worked() -> None:
    # k = 3, Q1 = 45, Q2 = 18
    # bias-corrected: 65 + (2/3) * 45 * 44 / (2 * 19)
    e = est.chao2(THREE)
    assert e.n_hat == pytest.approx(65 + (2 / 3) * 45 * 44 / 38, rel=1e-12)
    # classic: 65 + (2/3) * 45^2 / (2 * 18), with the published closed-form variance
    # Q2 * [ (A/2) r^2 + A^2 r^3 + (A^2/4) r^4 ],  A = 2/3, r = Q1/Q2 = 2.5
    c = est.chao2(THREE, bias_corrected=False)
    assert c.n_hat == pytest.approx(65 + (2 / 3) * 2025 / 36, rel=1e-12)
    a, r = 2 / 3, 2.5
    var = 18 * ((a / 2) * r**2 + a**2 * r**3 + (a**2 / 4) * r**4)
    assert c.se**2 == pytest.approx(var, rel=1e-10)


def test_chao2_two_runs_hand_worked() -> None:
    # k = 2, Q1 = 50, Q2 = 10: 60 + (1/2) * 50 * 49 / (2 * 11)
    assert est.chao2(TWO).n_hat == pytest.approx(60 + 0.5 * 2450 / 22)


def test_chao1_hand_worked() -> None:
    # f1 = 10, f2 = 5, D = 20, n = 10 + 10 + 9 + 8 = 37
    assert ABUNDANCE.abundance_freq.tolist() == [0, 10, 5, 3, 2]
    e = est.chao1(ABUNDANCE)
    assert e.n_hat == pytest.approx(20 + (36 / 37) * 10 * 9 / (2 * 6), rel=1e-12)
    c = est.chao1(ABUNDANCE, bias_corrected=False)
    assert c.n_hat == pytest.approx(20 + (36 / 37) * 100 / 10, rel=1e-12)
    a, r = 36 / 37, 2.0
    assert c.se**2 == pytest.approx(
        5 * ((a / 2) * r**2 + a**2 * r**3 + (a**2 / 4) * r**4), rel=1e-10
    )


def test_jackknife_hand_worked() -> None:
    # order 1: 65 + (2/3) * 45 = 95;  Var = (5/3)^2 * 45 + 18 + 2 - 95
    j1 = est.jackknife(THREE, order=1)
    assert j1.n_hat == pytest.approx(95.0)
    assert j1.se**2 == pytest.approx((5 / 3) ** 2 * 45 + 18 + 2 - 95, rel=1e-10)
    # order 2: 65 + (3/3) * 45 - (1 / 6) * 18 = 107
    # coefficients: a1 = 2, a2 = 1 - 1/6, a3 = 1
    j2 = est.jackknife(THREE, order=2)
    assert j2.n_hat == pytest.approx(107.0)
    assert j2.se**2 == pytest.approx(4 * 45 + (5 / 6) ** 2 * 18 + 2 - 107, rel=1e-10)
    with pytest.raises(ValueError, match="order"):
        est.jackknife(THREE, order=3)


def test_coverage_and_ice_hand_worked() -> None:
    # U = 45 + 2 * 18 + 3 * 2 = 87
    # C = 1 - (45 / 87) * (2 * 45) / (2 * 45 + 2 * 18)
    cov = 1 - (45 / 87) * 90 / 126
    c = est.sample_coverage(THREE)
    assert c.estimate == pytest.approx(cov, rel=1e-12)
    assert c.missing_mass == pytest.approx(1 - cov, rel=1e-12)
    assert 0.0 <= c.ci_low <= c.estimate <= c.ci_high <= 1.0
    # cv^2 = max( (65 / C) * (3/2) * (2 * 18 + 6 * 2) / (87 * 86) - 1, 0 ) = 0 here
    raw = (65 / cov) * 1.5 * 48 / (87 * 86) - 1
    assert raw < 0
    e = est.ice(THREE)
    assert e.n_hat == pytest.approx(65 / cov, rel=1e-12)
    assert e.details["cv"] == 0.0


def test_ice_with_positive_cv_hand_worked() -> None:
    # Four runs: 40 entities in one run, 6 in two, 4 in three, 10 in all four.
    h = CaptureHistory.from_matrix(
        [[1, 0, 0, 0]] * 40 + [[1, 1, 0, 0]] * 6 + [[1, 1, 1, 0]] * 4 + [[1, 1, 1, 1]] * 10
    )
    u = 40 + 12 + 12 + 40  # 104 detections
    cov = 1 - (40 / u) * (3 * 40) / (3 * 40 + 2 * 6)
    gamma2 = (60 / cov) * (4 / 3) * (2 * 6 + 6 * 4 + 12 * 10) / (u * (u - 1)) - 1
    assert gamma2 > 0
    e = est.ice(h)
    assert e.n_hat == pytest.approx(60 / cov + (40 / cov) * gamma2, rel=1e-12)
    assert e.details["cv"] == pytest.approx(math.sqrt(gamma2))


def test_ace_hand_worked() -> None:
    # C = 1 - 10/37;  sum j(j-1) f_j = 2*5 + 6*3 + 12*2 = 52
    cov = 1 - 10 / 37
    gamma2 = (20 / cov) * 52 / (37 * 36) - 1
    assert gamma2 > 0
    e = est.ace(ABUNDANCE)
    assert e.n_hat == pytest.approx(20 / cov + (10 / cov) * gamma2, rel=1e-12)
    assert e.se > 0
    assert e.ci_low >= 20


def test_naive_baseline() -> None:
    e = est.naive(THREE)
    assert e.n_hat == 65
    assert e.recall == 1.0
    assert e.recall_ci == (1.0, 1.0)


# ------------------------------------------------------------- degenerate input


def test_single_run_and_empty_input_raise_clear_errors() -> None:
    one = CaptureHistory.from_runs([["a", "b"]])
    for fn in (est.chapman, est.schnabel, est.chao2, est.jackknife, est.ice):
        with pytest.raises(InsufficientDataError):
            fn(one)
    with pytest.raises(InsufficientDataError):
        est.schumacher_eschmeyer(TWO)
    with pytest.raises(InsufficientDataError, match="repeated"):
        est.chao1(one)
    with pytest.raises(InsufficientDataError):
        est.ace(one)
    empty = CaptureHistory.from_runs([[], []])
    for fn in (est.chapman, est.schnabel, est.chao2, est.jackknife, est.ice):
        with pytest.raises(InsufficientDataError):
            fn(empty)


def test_zero_overlap_gives_unbounded_upper_limit() -> None:
    h = CaptureHistory.from_runs([["a", "b", "c"], ["d", "e"], ["f"]])
    for fn in (est.chapman, est.schnabel, est.chao2, est.schumacher_eschmeyer):
        e = fn(h)
        assert e.ci_high == math.inf, fn.__name__
        assert e.ci_low >= 6
        assert e.recall_ci[0] == 0.0
        assert any("no entity was found by more than one run" in w for w in e.warnings)
    assert est.schumacher_eschmeyer(h).n_hat == math.inf
    assert est.schumacher_eschmeyer(h).recall == 0.0
    assert est.ice(h).ci_high == math.inf


def test_total_overlap_returns_the_observed_count() -> None:
    h = CaptureHistory.from_runs([["a", "b", "c"]] * 3)
    for fn in (est.chapman, est.schnabel, est.chao2, est.jackknife, est.ice):
        e = fn(h)
        assert e.n_hat == pytest.approx(3.0), fn.__name__
        assert e.ci_low == pytest.approx(3.0)
        assert any("every entity was found by every run" in w for w in e.warnings)
    assert est.schumacher_eschmeyer(h).n_hat == pytest.approx(3.0)


def test_duplicates_inside_a_run_do_not_change_incidence_estimators() -> None:
    a = CaptureHistory.from_runs([["x", "y", "z"], ["y", "z", "w"]])
    b = CaptureHistory.from_runs([["x", "y", "z", "y", "y"], ["y", "z", "w", "w"]])
    for fn in (est.chapman, est.schnabel, est.chao2, est.jackknife, est.ice):
        assert fn(a).n_hat == fn(b).n_hat
    assert est.chao1(b).n_hat > 0


def test_numerically_extreme_counts() -> None:
    # A billion entities per pattern would not fit in memory as rows, so the
    # low-level formulas are exercised directly on huge sufficient statistics.
    n = np.array([2e9, 2e9, 2e9])
    m = np.array([0.0, 1e9, 1.5e9])
    big = np.array([0.0, 2e9, 3e9])
    n_hat, se, low, high = est.schnabel_from_counts(n, m, big)
    assert math.isfinite(n_hat)
    assert math.isfinite(se)
    assert low < n_hat < high
    n_hat2, se2, low2, high2 = est.schumacher_eschmeyer_from_counts(n, m, big)
    assert math.isfinite(n_hat2)
    assert math.isfinite(se2)
    assert low2 <= n_hat2 <= high2
    # a large table through the public path
    h = CaptureHistory.from_patterns({(1, 0): 150_000, (0, 1): 100_000, (1, 1): 50_000})
    e = est.chapman(h)
    assert e.n_hat == pytest.approx(200_001 * 150_001 / 50_001 - 1)
    assert e.ci_low < e.n_hat < e.ci_high


# ------------------------------------------------------------------ invariants

patterns3 = st.fixed_dictionaries(
    {
        (1, 0, 0): st.integers(0, 60),
        (0, 1, 0): st.integers(0, 60),
        (0, 0, 1): st.integers(0, 60),
        (1, 1, 0): st.integers(0, 30),
        (1, 0, 1): st.integers(0, 30),
        (0, 1, 1): st.integers(0, 30),
        (1, 1, 1): st.integers(0, 30),
    }
)

SYMMETRIC = (
    est.chao2,
    lambda h: est.chao2(h, bias_corrected=False),
    lambda h: est.jackknife(h, order=1),
    lambda h: est.jackknife(h, order=2),
    est.ice,
)


@settings(max_examples=80, deadline=None)
@given(patterns3, st.permutations([0, 1, 2]))
def test_permutation_invariance_over_runs(
    patterns: dict[tuple[int, ...], int], order: list[int]
) -> None:
    assume(sum(patterns.values()) > 0)
    h = CaptureHistory.from_patterns(patterns)
    p = h.select_runs(order)
    for fn in SYMMETRIC:
        a, b = fn(h), fn(p)
        assert a.n_hat == pytest.approx(b.n_hat, rel=1e-12, abs=1e-12)
        assert a.se == pytest.approx(b.se, rel=1e-9, abs=1e-9, nan_ok=True)
    assert est.sample_coverage(h).estimate == pytest.approx(est.sample_coverage(p).estimate)
    # Schnabel is order-dependent through M_t, but its recapture total is not.
    assert int(h.recaptures.sum()) == int(p.recaptures.sum())


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 200), st.integers(0, 200), st.integers(0, 200))
def test_chapman_is_symmetric_in_the_two_runs(a: int, b: int, c: int) -> None:
    assume(a + b + c > 0)
    h = CaptureHistory.from_patterns({(1, 0): a, (0, 1): b, (1, 1): c})
    s = h.select_runs([1, 0])
    assert est.chapman(h).n_hat == pytest.approx(est.chapman(s).n_hat)
    assert est.chapman(h).se == pytest.approx(est.chapman(s).se)


@settings(max_examples=80, deadline=None)
@given(patterns3, st.sampled_from([0.5, 0.8, 0.9, 0.95, 0.99]))
def test_estimates_respect_basic_bounds(patterns: dict[tuple[int, ...], int], level: float) -> None:
    assume(sum(patterns.values()) > 0)
    h = CaptureHistory.from_patterns(patterns)
    assume(h.n_runs == 3 and int(np.count_nonzero(h.run_sizes)) == 3)
    for fn in (
        est.chapman,
        est.schnabel,
        est.schumacher_eschmeyer,
        est.chao2,
        est.jackknife,
        est.ice,
    ):
        e = fn(h, level)
        assert e.n_hat >= h.n_observed
        assert e.ci_low >= h.n_observed - 1e-9
        assert e.ci_low <= e.n_hat + 1e-9 or math.isinf(e.n_hat)
        assert e.ci_high >= e.n_hat - 1e-9 or math.isinf(e.n_hat)
        low, high = e.recall_ci
        assert 0.0 <= low <= high <= 1.0
        assert low - 1e-12 <= e.recall <= high + 1e-12


@settings(max_examples=60, deadline=None)
@given(patterns3)
def test_wider_level_gives_wider_interval(patterns: dict[tuple[int, ...], int]) -> None:
    assume(sum(patterns.values()) > 0)
    h = CaptureHistory.from_patterns(patterns)
    assume(int(np.count_nonzero(h.run_sizes)) == 3)
    for fn in (
        est.chapman,
        est.schnabel,
        est.schumacher_eschmeyer,
        est.chao2,
        est.jackknife,
        est.ice,
    ):
        narrow, wide = fn(h, 0.8), fn(h, 0.99)
        assert wide.ci_low <= narrow.ci_low + 1e-9
        assert wide.ci_high >= narrow.ci_high - 1e-9


@settings(max_examples=60, deadline=None)
@given(st.integers(1, 300), st.integers(1, 300), st.integers(0, 100))
def test_chapman_decreases_with_overlap(a: int, b: int, c: int) -> None:
    # Moving one entity from "run 1 only" and one from "run 2 only" into "both"
    # keeps the run sizes and raises the overlap, so the estimate must drop.
    less = CaptureHistory.from_patterns({(1, 0): a, (0, 1): b, (1, 1): c})
    more = CaptureHistory.from_patterns({(1, 0): a - 1, (0, 1): b - 1, (1, 1): c + 1})
    lhs = (less.run_sizes[0] + 1) * (less.run_sizes[1] + 1) / (c + 1) - 1
    rhs = (more.run_sizes[0] + 1) * (more.run_sizes[1] + 1) / (c + 2) - 1
    assert rhs < lhs
    assert est.chapman(more).details["m"] == c + 1


@settings(max_examples=60, deadline=None)
@given(st.integers(2, 200), st.integers(0, 100), st.integers(0, 50), st.integers(1, 20))
def test_chao2_monotone_in_singletons_and_doubletons(q1: int, q2: int, q3: int, extra: int) -> None:
    def build(a: int, b: int, c: int) -> CaptureHistory:
        return CaptureHistory.from_matrix([[1, 0, 0]] * a + [[1, 1, 0]] * b + [[1, 1, 1]] * c)

    base = est.chao2(build(q1, q2, q3))
    more_single = est.chao2(build(q1 + extra, q2, q3))
    more_double = est.chao2(build(q1, q2 + extra, q3))
    assert more_single.unseen > base.unseen
    assert more_double.unseen < base.unseen
    assert est.jackknife(build(q1 + extra, q2, q3)).n_hat > est.jackknife(build(q1, q2, q3)).n_hat


@settings(max_examples=40, deadline=None)
@given(patterns3, st.integers(2, 4))
def test_linear_and_classic_estimators_scale_with_the_population(
    patterns: dict[tuple[int, ...], int], factor: int
) -> None:
    assume(patterns[(1, 1, 0)] + patterns[(1, 0, 1)] + patterns[(0, 1, 1)] > 0)
    h = CaptureHistory.from_patterns(patterns)
    scaled = CaptureHistory.from_patterns({p: n * factor for p, n in patterns.items()})
    assert est.jackknife(scaled).n_hat == pytest.approx(factor * est.jackknife(h).n_hat)
    classic = est.chao2(h, bias_corrected=False).n_hat
    assert est.chao2(scaled, bias_corrected=False).n_hat == pytest.approx(factor * classic)


def test_jackknife_variance_matches_closed_form_on_random_tables() -> None:
    rng = np.random.default_rng(3)
    for _ in range(20):
        k = int(rng.integers(2, 7))
        x = rng.random((200, k)) < rng.uniform(0.1, 0.6)
        h = CaptureHistory.from_matrix(x)
        q = h.incidence_freq[1:].astype(float)
        a = np.ones(k)
        a[0] += (k - 1) / k
        e = est.jackknife(h)
        assert e.se**2 == pytest.approx(float(np.sum(a * a * q)) - e.n_hat, rel=1e-9, abs=1e-9)


# ------------------------------------------------------- simulation consistency


def test_estimators_recover_n_under_their_own_assumptions() -> None:
    # Homogeneous, independent runs: every estimator except the second-order
    # jackknife is close to unbiased, and nominal 95% intervals cover.
    rng = np.random.default_rng(20261230)
    n_true, k, reps = 800, 5, 200
    methods = {
        "chapman": est.chapman,
        "schumacher": est.schumacher_eschmeyer,
        "chao2": est.chao2,
        "jackknife1": est.jackknife,
        "ice": est.ice,
    }
    estimates: dict[str, list[float]] = {name: [] for name in methods}
    covered: dict[str, int] = dict.fromkeys(methods, 0)
    for _ in range(reps):
        h = CaptureHistory.from_matrix(rng.random((n_true, k)) < 0.2)
        for name, fn in methods.items():
            e = fn(h)
            estimates[name].append(e.n_hat)
            covered[name] += e.ci_low <= n_true <= e.ci_high
    for name in methods:
        assert abs(np.mean(estimates[name]) - n_true) < 0.03 * n_true, name
        assert covered[name] / reps > 0.88, name
    schnabel = [
        est.schnabel(CaptureHistory.from_matrix(rng.random((n_true, k)) < 0.2)) for _ in range(50)
    ]
    assert abs(np.mean([e.n_hat for e in schnabel]) - n_true) < 0.03 * n_true


def test_chao2_is_a_lower_bound_under_heterogeneity() -> None:
    rng = np.random.default_rng(11)
    n_true, k = 2000, 6
    p = np.clip(rng.lognormal(mean=-2.3, sigma=1.2, size=n_true), 0.0, 0.95)
    values = []
    for _ in range(60):
        h = CaptureHistory.from_matrix(rng.random((n_true, k)) < p[:, None])
        values.append(est.chao2(h).n_hat)
        assert est.chao2(h).n_hat > est.naive(h).n_hat
    assert np.mean(values) < n_true
