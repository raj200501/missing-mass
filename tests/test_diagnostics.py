"""Diagnostics: heterogeneity and dependence evidence, assumption checks, run design."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from missing_mass.core import InsufficientDataError
from missing_mass.diagnostics import GUIDANCE, AssumptionCheck, Diagnostics, _holm, diagnose
from missing_mass.history import CaptureHistory
from missing_mass.simulate import WorldConfig, simulate_world


def _world(seed: int, **options: object) -> CaptureHistory:
    config = WorldConfig(**options)  # type: ignore[arg-type]
    return simulate_world(config, np.random.default_rng(seed)).history()


def _check(report: Diagnostics, method: str) -> AssumptionCheck:
    return next(c for c in report.assumptions if c.method == method)


# ------------------------------------------------------------------ Holm adjustment


def test_holm_adjustment_by_hand() -> None:
    # Sorted p-values 0.01, 0.03, 0.04 are multiplied by 3, 2, 1 and made monotone:
    # 0.03, 0.06, max(0.06, 0.04) = 0.06.
    assert _holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert _holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert _holm([]) == []


def test_holm_passes_untestable_entries_through() -> None:
    adjusted = _holm([0.02, math.nan, 0.01])
    assert adjusted[0] == pytest.approx(0.02)
    assert math.isnan(adjusted[1])
    assert adjusted[2] == pytest.approx(0.02)


# ----------------------------------------------------------------- pair statistics


def test_pair_statistics_by_hand() -> None:
    history = CaptureHistory.from_runs([range(30), range(20, 50)], ["a", "b"])
    report = diagnose(history)
    (pair,) = report.pairs
    assert (pair.run_a, pair.run_b, pair.overlap) == ("a", "b", 10)
    assert pair.jaccard == pytest.approx(10 / 50)
    assert pair.containment == pytest.approx(10 / 30)
    # Chapman on the pair: 31 * 31 / 11 - 1.
    assert pair.pairwise_n == pytest.approx(31 * 31 / 11 - 1)
    # Two runs: no test is possible.
    assert math.isnan(pair.p_value)
    assert math.isnan(pair.p_adjusted)
    assert not pair.flagged
    assert report.recaptures == 10


# --------------------------------------------------------------- planted structure


def test_homogeneous_independent_runs_raise_no_flags() -> None:
    history = _world(
        11, n_entities=3000, n_runs=4, heterogeneity="none", mean_detection=0.3, rho=0.0
    )
    report = diagnose(history)
    assert report.heterogeneity.testable
    assert report.heterogeneity.verdict == "none detected"
    assert report.heterogeneity.p_value >= 0.05
    assert report.dependence_baseline == "independence"
    assert report.dependent_pairs == ()
    assert len(report.pairs) == 6
    for method in ("chapman", "schnabel", "chao2", "ice", "loglinear", "loglinear-independence"):
        assert _check(report, method).ok, method
    assert report.violated() == ("chao1", "ace")  # no repeats inside a run
    assert all(f.severity == "info" for f in report.design)


def test_heterogeneity_is_detected_and_attributed() -> None:
    history = _world(
        12, n_entities=3000, n_runs=4, heterogeneity="lognormal", sigma=1.0, mean_detection=0.3
    )
    report = diagnose(history)
    assert report.heterogeneity.verdict == "strong"
    assert report.heterogeneity.p_value < 1e-4
    assert report.heterogeneity.cv > 0.3
    assert report.dependence_baseline == "heterogeneity"
    for method in ("chapman", "schnabel", "schumacher-eschmeyer", "loglinear-independence"):
        check = _check(report, method)
        assert check.applicable
        assert not check.ok
        assert any("heterogeneous" in note for note in check.violations)
        assert method in report.violated()
    # Heterogeneity alone does not make specific pairs dependent once the
    # baseline model has the heterogeneity term.
    assert report.dependent_pairs == ()
    assert _check(report, "loglinear").ok
    assert _check(report, "chao2").ok


def test_dependent_pairs_are_located() -> None:
    # Runs 1-2 and 3-4 are paired with a strong latent correlation.
    history = _world(
        13, n_entities=3000, n_runs=4, heterogeneity="none", mean_detection=0.3, rho=0.8
    )
    report = diagnose(history)
    flagged = {(p.a, p.b) for p in report.dependent_pairs}
    assert {(0, 1), (2, 3)} <= flagged
    for pair in report.pairs:
        if (pair.a, pair.b) in {(0, 1), (2, 3)}:
            assert pair.log_odds > 0.5
            assert pair.p_adjusted < 0.05
            assert pair.se > 0
    chao2 = _check(report, "chao2")
    assert not chao2.ok
    assert any("dependence between runs" in note for note in chao2.violations)
    assert any("run1/run2" in note for note in chao2.violations)
    assert _check(report, "loglinear").ok


# ----------------------------------------------------------------------- run design


def test_two_runs_cannot_be_tested() -> None:
    history = CaptureHistory.from_runs([range(60), range(30, 100)])
    report = diagnose(history)
    assert not report.heterogeneity.testable
    assert report.heterogeneity.verdict == "untestable"
    assert any("two runs" in f.message and f.severity == "info" for f in report.design)
    chapman = _check(report, "chapman")
    assert any("two runs" in note for note in chapman.violations)
    assert not _check(report, "schumacher-eschmeyer").applicable
    assert not _check(report, "loglinear-heterogeneity").applicable
    assert report.guidance == GUIDANCE


def test_identical_runs_are_reported_as_a_design_error() -> None:
    history = CaptureHistory.from_runs([range(50), range(50), range(25, 75)])
    report = diagnose(history)
    errors = [f.message for f in report.design if f.severity == "error"]
    assert any("returned the same entities" in message for message in errors)


def test_disjoint_runs_are_reported() -> None:
    history = CaptureHistory.from_runs([range(20), range(20, 45), range(45, 70)])
    report = diagnose(history)
    messages = [f.message for f in report.design]
    assert any("no entity was found by more than one run" in m for m in messages)
    assert sum("share no entity" in m for m in messages) == 3
    assert report.recaptures == 0
    for method in ("chapman", "chao2", "loglinear"):
        check = _check(report, method)
        assert check.violations[0].startswith("no overlap between runs")


def test_contained_run_and_unequal_sizes_are_reported() -> None:
    history = CaptureHistory.from_runs([range(100), range(20), range(10, 110)])
    report = diagnose(history)
    messages = [f.message for f in report.design if f.severity == "warning"]
    assert any("contained in the other" in m for m in messages)
    assert any("run sizes range from 20 to 100" in m for m in messages)
    chao2 = _check(report, "chao2")
    assert any("factor of three" in note for note in chao2.violations)


def test_few_recaptures_and_empty_runs_are_reported() -> None:
    history = CaptureHistory.from_runs([range(10), range(8, 20), [], range(19, 30)])
    report = diagnose(history)
    messages = [f.message for f in report.design]
    assert any(m.startswith("empty run(s): run3") for m in messages)
    assert any("only 3 re-found entities" in m for m in messages)
    chapman = _check(report, "chapman")
    assert any("shared entities between the two samples" in note for note in chapman.violations)


def test_single_run_and_no_entities() -> None:
    report = diagnose(CaptureHistory.from_runs([range(5)]))
    assert [f.severity for f in report.design] == ["error"]
    assert report.pairs == ()
    assert not _check(report, "chapman").applicable
    with pytest.raises(InsufficientDataError, match="no entities"):
        diagnose(CaptureHistory.from_runs([[], []]))


def test_repeats_inside_runs_make_the_abundance_estimators_applicable() -> None:
    history = CaptureHistory.from_matrix(np.array([[2, 0, 1], [1, 1, 0], [0, 3, 1], [1, 0, 0]]))
    report = diagnose(history)
    assert _check(report, "chao1").applicable
    assert _check(report, "chao1").ok
    single = diagnose(CaptureHistory.from_runs([range(4)]))
    assert not _check(single, "chao1").applicable


# --------------------------------------------------------------------- housekeeping


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_alpha_is_validated(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        diagnose(CaptureHistory.from_runs([range(5), range(3, 9)]), alpha=alpha)


def test_alpha_controls_the_flags() -> None:
    history = _world(
        12, n_entities=3000, n_runs=4, heterogeneity="lognormal", sigma=0.5, mean_detection=0.3
    )
    strict = diagnose(history, alpha=1e-12)
    lenient = diagnose(history, alpha=0.2)
    assert strict.heterogeneity.verdict == "none detected"
    assert lenient.heterogeneity.verdict in {"moderate", "strong"}
    assert len(strict.dependent_pairs) <= len(lenient.dependent_pairs)


@pytest.mark.parametrize(
    "runs",
    [
        [range(30), range(20, 50)],
        [range(20), range(20, 45), range(45, 70)],
        [range(50), range(50), range(25, 75)],
        [range(10), range(8, 20), [], range(19, 30)],
        [range(5)],
    ],
)
def test_report_serialises_to_strict_json(runs: list[range]) -> None:
    report = diagnose(CaptureHistory.from_runs(runs))
    encoded = json.dumps(report.to_dict(), allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["n_runs"] == len(runs)
    assert len(decoded["guidance"]) == len(GUIDANCE)
    assert {c["method"] for c in decoded["assumptions"]} >= {"chapman", "chao2", "loglinear"}


def test_diagnostics_do_not_depend_on_entity_order() -> None:
    history = _world(
        14, n_entities=800, n_runs=4, heterogeneity="lognormal", sigma=1.0, mean_detection=0.25
    )
    rng = np.random.default_rng(0)
    shuffled = CaptureHistory.from_matrix(history.counts[rng.permutation(history.n_observed)])
    first, second = diagnose(history), diagnose(shuffled)
    assert first.heterogeneity.lr_statistic == pytest.approx(second.heterogeneity.lr_statistic)
    assert [p.p_value for p in first.pairs] == pytest.approx([p.p_value for p in second.pairs])
