"""A run that returned every entity found: the estimate is at a boundary.

When one run contains everything the runs found together, every estimator
with a term for that run puts its detection probability at 1, reports
``N_hat = D`` and computes a variance of zero.  The data do not support that
certainty.  These tests pin the exact upper limit that replaces the
zero-width interval; every expected number is worked out in the comments.
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from missing_mass import estimate, should_stop
from missing_mass import estimators as est
from missing_mass.api import bootstrap_estimate
from missing_mass.cli import main
from missing_mass.core import containment_upper_limit
from missing_mass.diagnostics import diagnose
from missing_mass.history import CaptureHistory
from missing_mass.loglinear import LogLinearModel, loglinear, profile_interval


def _probability(n_total: int, d: int, m: int) -> float:
    """P(a random sample of d out of n_total contains m given entities)."""
    return math.comb(n_total - m, d - m) / math.comb(n_total, d)


# ------------------------------------------------------------------ the limit


def test_limit_for_one_marked_entity_is_d_over_alpha() -> None:
    # m = 1: P(N) = D / N >= alpha  <=>  N <= D / alpha.
    assert containment_upper_limit(30, 1, 0.025) == 1200.0
    assert containment_upper_limit(1, 1, 0.025) == 40.0
    assert containment_upper_limit(7, 1, 0.05) == 140.0


def test_limit_for_identical_samples() -> None:
    # m = D: P(N) = 1 / C(N, D).
    # D = 5: C(7, 5) = 21, 1/21 = 0.0476 >= 0.025; C(8, 5) = 56, 1/56 = 0.0179 < 0.025.
    assert containment_upper_limit(5, 5, 0.025) == 7.0
    # At alpha = 0.05 already N = 7 fails (0.0476 < 0.05); C(6, 5) = 6, 1/6 = 0.167.
    assert containment_upper_limit(5, 5, 0.05) == 6.0
    # D = 50: C(51, 50) = 51, 1/51 = 0.0196 < 0.025, so nothing beyond D is compatible.
    assert containment_upper_limit(50, 50, 0.025) == 50.0
    # D = 39: 1/40 = 0.025 is exactly on the limit; a tie counts as compatible.
    assert containment_upper_limit(39, 39, 0.025) == 40.0


def test_limit_for_worked_cases() -> None:
    # D = 15, m = 13: P(17) = C(4, 2) / C(17, 15) = 6 / 136 = 0.0441,
    #                 P(18) = C(5, 2) / C(18, 15) = 10 / 816 = 0.0123.
    assert containment_upper_limit(15, 13, 0.025) == 17.0
    # D = 30, m = 3: P(N) = 30 * 29 * 28 / (N (N - 1)(N - 2));
    #                P(100) = 24360 / 970200 = 0.02511, P(101) = 24360 / 999900 = 0.02436.
    assert containment_upper_limit(30, 3, 0.025) == 100.0
    # D = 17, m = 14: P(19) = C(5, 3) / C(19, 17) = 10 / 171 = 0.0585,
    #                 P(20) = C(6, 3) / C(20, 17) = 20 / 1140 = 0.0175.
    assert containment_upper_limit(17, 14, 0.025) == 19.0


def test_limit_without_marked_entities_is_unbounded() -> None:
    # The other runs found nothing, so containing them says nothing about N.
    assert containment_upper_limit(12, 0, 0.025) == math.inf


@pytest.mark.parametrize(
    ("d", "m", "alpha"),
    [(0, 0, 0.05), (5, 6, 0.05), (5, -1, 0.05), (5, 2, 0.0), (5, 2, 1.0), (5, 2, math.nan)],
)
def test_limit_rejects_impossible_arguments(d: int, m: int, alpha: float) -> None:
    with pytest.raises(ValueError, match="containment"):
        containment_upper_limit(d, m, alpha)


@settings(max_examples=300, deadline=None)
@given(
    d=st.integers(min_value=1, max_value=60),
    data=st.data(),
    alpha=st.sampled_from([0.001, 0.01, 0.025, 0.05, 0.1, 0.3]),
)
def test_limit_is_the_largest_compatible_universe(
    d: int, data: st.DataObject, alpha: float
) -> None:
    m = data.draw(st.integers(min_value=1, max_value=d))
    limit = containment_upper_limit(d, m, alpha)
    assert limit == int(limit) >= d
    n = int(limit)
    # Defining property, checked with exact integer arithmetic: N = limit is
    # compatible with the data at level alpha and N = limit + 1 is not.
    # (A probability within 1e-9 of alpha, relatively, counts as compatible.)
    assert _probability(n, d, m) >= alpha * (1 - 1e-8)
    assert _probability(n + 1, d, m) < alpha * (1 + 1e-8)


@settings(max_examples=100, deadline=None)
@given(d=st.integers(min_value=2, max_value=40), data=st.data())
def test_limit_shrinks_with_more_marked_entities_and_larger_alpha(
    d: int, data: st.DataObject
) -> None:
    marked = sorted(data.draw(st.sets(st.integers(min_value=1, max_value=d), min_size=2)))
    limits = [containment_upper_limit(d, m, 0.025) for m in marked]
    assert all(a >= b for a, b in pairwise(limits))
    by_alpha = [containment_upper_limit(d, marked[0], a) for a in (0.01, 0.025, 0.05, 0.2)]
    assert all(a >= b for a, b in pairwise(by_alpha))


def test_limit_handles_large_counts() -> None:
    # m = 1 has the closed form D / alpha at any size.
    assert containment_upper_limit(10**9, 1, 0.025) == pytest.approx(4e10, rel=1e-8)
    # A million entities all found twice leave no room at all.
    assert containment_upper_limit(10**6, 10**6, 0.025) == 10**6


# ---------------------------------------------------------- closed-form family


def _nested(inner: int, outer: int) -> CaptureHistory:
    return CaptureHistory.from_runs([list(range(inner)), list(range(outer))])


def test_chapman_with_a_sample_inside_the_other() -> None:
    # 13 entities, then 15 that include them: N_hat = 14 * 16 / 14 - 1 = 15 and the
    # variance formula has the factor (n1 - m) = 0.  Exact limit: 17 (see above).
    e = est.chapman(_nested(13, 15))
    assert e.n_hat == 15.0
    assert (e.ci_low, e.ci_high) == (15.0, 17.0)
    assert e.recall_ci == pytest.approx((15 / 17, 1.0))
    assert any("returned every entity" in w for w in e.warnings)
    # Three marked entities, all recaptured among 30: compatible with up to 100.
    assert est.chapman(_nested(3, 30)).ci_high == 100.0
    # The order of the runs does not matter.
    reversed_runs = CaptureHistory.from_runs([list(range(15)), list(range(13))])
    assert est.chapman(reversed_runs).ci_high == 17.0


def test_chapman_away_from_the_boundary_is_unchanged() -> None:
    # n1 = 10, n2 = 12, m = 6: N_hat = 11 * 13 / 7 - 1 = 19.43; one sample does not
    # contain the other, so the log-normal interval applies as before.
    h = CaptureHistory.from_runs([list(range(10)), list(range(4, 16))])
    e = est.chapman(h)
    assert e.n_hat == pytest.approx(11 * 13 / 7 - 1)
    var = 11 * 13 * 4 * 6 / (7**2 * 8)
    assert e.se == pytest.approx(math.sqrt(var))
    assert e.ci_high > e.n_hat > e.ci_low > 16.0
    assert not any("returned every entity" in w for w in e.warnings)


def test_pooled_chapman_uses_the_pooled_samples() -> None:
    # Four runs pooled two against two: {0..5} and {0..9}.  The second half
    # contains the first although no single run contains everything.
    h = CaptureHistory.from_runs(
        [list(range(4)), list(range(2, 6)), list(range(7)), list(range(5, 10))]
    )
    assert int(max(h.run_sizes)) < h.n_observed
    e = est.chapman(h)
    assert e.n_hat == 10.0
    # D = 10, m = 6: P(11) = C(5, 4) / C(11, 10) = 5 / 11 = 0.4545,
    # P(12) = C(6, 4) / C(12, 10) = 15 / 66 = 0.2273, P(13) = 35 / 286 = 0.1224,
    # P(14) = 70 / 1001 = 0.0699, P(15) = 126 / 3003 = 0.0420, P(16) = 210 / 8008 = 0.0262,
    # P(17) = 330 / 19448 = 0.0170.
    assert e.ci_high == 16.0


@pytest.mark.parametrize(
    "name", ["chapman", "chao2", "jackknife1", "jackknife2", "ice", "loglinear", "auto"]
)
def test_identical_runs_no_longer_give_a_zero_width_interval(name: str) -> None:
    # Three runs that return the same five entities.  P(N) = 1 / C(N, 5): the
    # limit is 7 at 95% (see above) and 6 at 90%.
    h = CaptureHistory.from_runs([["a", "b", "c", "d", "e"]] * 3)
    e = estimate(h, name)
    assert e.n_hat == pytest.approx(5.0)
    assert e.ci_low == pytest.approx(5.0)
    assert e.ci_high == 7.0
    assert e.recall_ci == pytest.approx((5 / 7, 1.0))
    assert e.details["containment_limit"] == 7.0
    assert estimate(h, name, level=0.9).ci_high == 6.0
    assert any("every entity was found by every run" in w for w in e.warnings)
    assert any("returned every entity" in w for w in e.warnings)


def test_an_interval_that_is_already_wider_is_kept() -> None:
    # Schnabel treats the ten recaptures as Poisson; its own upper limit for
    # three identical runs of five entities is above the exact limit of 7.
    h = CaptureHistory.from_runs([["a", "b", "c", "d", "e"]] * 3)
    e = est.schnabel(h)
    assert e.ci_high > 7.0
    assert e.interval_method == "poisson"
    assert e.details["containment_limit"] == 7.0


def test_many_identical_entities_still_exhaust_the_universe() -> None:
    # With 50 entities returned by both runs, one more entity would have had to be
    # missed twice against odds of 1/51 each time: the interval stays at 50.
    h = CaptureHistory.from_runs([list(range(50))] * 2)
    for name in ("chapman", "chao2", "auto"):
        e = estimate(h, name)
        assert (e.n_hat, e.ci_low, e.ci_high) == (50.0, 50.0, 50.0), name


def test_limit_only_widens_an_interval() -> None:
    # Chao2 on a containing run with singletons already has a wider interval.
    h = _pattern_history(
        {(0, 0, 0, 1): 2, (1, 0, 0, 1): 1, (1, 1, 0, 1): 3, (1, 0, 1, 1): 3, (1, 1, 1, 1): 6}
    )
    e = est.chao2(h)
    assert e.n_hat > 15.0
    assert e.ci_high > 17.0


# ------------------------------------------------------------ log-linear models


def _pattern_history(patterns: dict[tuple[int, ...], int]) -> CaptureHistory:
    return CaptureHistory.from_patterns(patterns)


def test_loglinear_with_a_run_that_contains_everything() -> None:
    # Four runs of sizes 13, 9, 9 and 15; the fourth returned all 15 entities and
    # two of them were found by no other run, so m = 13 and the limit is 17.
    h = _pattern_history(
        {(0, 0, 0, 1): 2, (1, 0, 0, 1): 1, (1, 1, 0, 1): 3, (1, 0, 1, 1): 3, (1, 1, 1, 1): 6}
    )
    assert h.run_sizes.tolist() == [13, 9, 9, 15]
    for kwargs in (
        {},
        {"model": "independence"},
        {"model": "heterogeneity"},
        {"average": False},
        {"model": "independence", "interval": "profile"},
    ):
        e = loglinear(h, **kwargs)
        assert e.n_hat == 15.0, kwargs
        assert (e.ci_low, e.ci_high) == (15.0, 17.0), kwargs
        assert e.details["containment_limit"] == 17.0
        assert e.interval_method == "exact"
        assert e.se == 0.0
        assert any("returned every entity" in w for w in e.warnings)
    e = estimate(h)
    assert e.method == "loglinear"
    assert e.recall_ci == pytest.approx((15 / 17, 1.0))


def test_loglinear_limit_follows_the_level() -> None:
    # D = 17, m = 14: 19 at 95%; at 99.9% the bound is alpha / 2 = 0.0005 and
    # P(25) = C(11, 3) / C(25, 17) = 165 / 1081575 = 0.000153 < 0.0005,
    # P(23) = C(9, 3) / C(23, 17) = 84 / 100947 = 0.000832 >= 0.0005,
    # P(24) = C(10, 3) / C(24, 17) = 120 / 346104 = 0.000347 < 0.0005.
    h = _pattern_history(
        {(0, 0, 0, 1): 3, (0, 1, 0, 1): 1, (0, 0, 1, 1): 4, (1, 0, 1, 1): 7, (1, 1, 1, 1): 2}
    )
    assert h.n_observed == 17
    assert int(h.incidence_freq[1]) == 3
    assert loglinear(h).ci_high == 19.0
    assert loglinear(h, level=0.999).ci_high == 23.0


def test_profile_interval_is_narrower_than_the_exact_limit() -> None:
    # Why the profile-likelihood interval is not the replacement at the boundary:
    # three marked entities, all recaptured among 30, are compatible with N = 100
    # (see above), and the profile interval of the independence model ends near 34.
    h = _nested(3, 30)
    low, high = profile_interval(h, LogLinearModel(), 0.95)
    assert low == 30.0
    assert 33.0 < high < 35.0
    assert loglinear(h, model="independence", interval="profile").ci_high == 100.0


def test_runs_without_a_containing_run_are_unaffected() -> None:
    h = _pattern_history(
        {
            (1, 0, 0): 20,
            (0, 1, 0): 18,
            (0, 0, 1): 22,
            (1, 1, 0): 9,
            (1, 0, 1): 11,
            (0, 1, 1): 8,
            (1, 1, 1): 6,
        }
    )
    e = loglinear(h)
    assert "containment_limit" not in e.details
    assert e.se > 0.0
    assert not any("returned every entity" in w for w in e.warnings)


def test_bootstrap_keeps_the_exact_limit() -> None:
    # Every bootstrap replicate of a boundary estimate is the estimate itself.
    h = _nested(13, 15)
    e = bootstrap_estimate(h, est.chapman, n_boot=50, seed=1)
    assert e.interval_method == "exact"
    assert e.ci_high == 17.0
    assert e.details["analytic_interval_method"] == "exact"


# ------------------------------------------------------------------- stopping


def test_identical_small_runs_do_not_stop_the_recall_rule() -> None:
    # Five entities returned by each of three runs.  The first look spends
    # delta_1 = 0.05 * 6 / pi**2 = 0.0304 one-sided: 1/C(7, 5) = 0.0476 is
    # compatible and 1/C(8, 5) = 0.0179 is not, so N <= 7 and recall >= 5/7 = 0.714,
    # which is below the target of 0.8.
    runs = [["a", "b", "c", "d", "e"]] * 3
    decision = should_stop(runs, rule="recall", target_recall=0.8, delta=0.05)
    assert not decision.stop
    assert decision.looks[-1].recall_lower == pytest.approx(5 / 7)


def test_identical_large_runs_still_stop_the_recall_rule() -> None:
    runs = [[f"e{i}" for i in range(60)]] * 3
    decision = should_stop(runs, rule="recall", target_recall=0.8, delta=0.05)
    assert decision.stop
    assert decision.stopped_at == 3


# ---------------------------------------------------------------- consistency


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_every_estimator_respects_the_limit_on_random_containing_runs(data: st.DataObject) -> None:
    # A random history in which the last run holds every entity.
    k = data.draw(st.integers(min_value=2, max_value=5))
    d = data.draw(st.integers(min_value=1, max_value=25))
    rows = [
        (*data.draw(st.tuples(*[st.integers(min_value=0, max_value=1)] * (k - 1))), 1)
        for _ in range(d)
    ]
    patterns: dict[tuple[int, ...], int] = {}
    for row in rows:
        patterns[row] = patterns.get(row, 0) + 1
    h = _pattern_history(patterns)
    marked = d - int(h.incidence_freq[1])
    limit = containment_upper_limit(d, marked, 0.025)
    outcome = loglinear(h)
    if marked == 0:
        assert outcome.ci_high == math.inf
        return
    assert outcome.n_hat == d
    assert outcome.ci_high == limit
    for fn in (est.chao2, est.ice, est.schnabel, lambda x: est.jackknife(x, order=1)):
        e = fn(h)
        assert e.ci_high >= limit
        assert e.details["containment_limit"] == limit
        assert e.recall_ci[0] <= d / limit + 1e-12


def test_design_report_names_the_containing_run() -> None:
    h = CaptureHistory.from_runs([list(range(13)), list(range(4, 13)), list(range(15))])
    messages = [f.message for f in diagnose(h).design]
    assert any("returned every entity found" in m for m in messages)
    # Identical runs are reported as a design error instead.
    same = CaptureHistory.from_runs([list(range(6))] * 3)
    assert not any("returned every entity found" in f.message for f in diagnose(same).design)


# ------------------------------------------------------------------ interface


def _files(tmp_path: Path, runs: list[list[int]]) -> list[str]:
    paths = []
    for t, run in enumerate(runs):
        path = tmp_path / f"pass{t + 1}.jsonl"
        path.write_text("".join(json.dumps({"id": f"e{i}"}) + "\n" for i in run), encoding="utf-8")
        paths.append(str(path))
    return paths


def test_command_line_reports_the_exact_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 13 entities, 9 of them again, then 15 that include all of them: D = 15, m = 13.
    files = _files(tmp_path, [list(range(13)), list(range(9)), list(range(15))])
    assert main(["estimate", *files]) == 0
    out = capsys.readouterr().out
    assert "[15.0, 17.0]   (exact)" in out
    assert "95% interval [88.2%, 100.0%]" in out
    assert "run 3 returned every entity found" in out
    assert main(["estimate", *files, "--json", "--level", "0.9"]) == 0
    payload = json.loads(capsys.readouterr().out)["estimate"]
    # At 90% the one-sided error is 5%: P(16) = C(3, 2) / C(16, 15) = 3/16 = 0.19,
    # P(17) = 6/136 = 0.044 < 0.05, so the limit is 16.
    assert payload["ci"] == [15.0, 16.0]
    assert payload["interval_method"] == "exact"
    assert payload["details"]["containment_limit"] == 16.0
    assert payload["se"] == 0.0


def test_command_line_stop_uses_the_exact_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = _files(tmp_path, [list(range(5))] * 3)
    assert main(["stop", *files, "--rule", "recall", "--target-recall", "0.8", "--json"]) == 0
    decision = json.loads(capsys.readouterr().out)["decision"]
    assert decision["stop"] is False
    assert decision["looks"][-1]["recall_lower"] == pytest.approx(5 / 7)
    assert main(["stop", *files, "--rule", "recall", "--target-recall", "0.7", "--exit-code"]) == 0
    assert main(["stop", *files, "--rule", "recall", "--target-recall", "0.8", "--exit-code"]) == 1
