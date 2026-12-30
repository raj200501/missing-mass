"""Public Python API."""

from __future__ import annotations

import math

import pytest

from missing_mass import CaptureHistory, InsufficientDataError, Record, Run
from missing_mass.api import (
    METHODS,
    as_history,
    bootstrap_estimate,
    default_method,
    estimate,
    estimate_all,
)
from missing_mass.estimators import chao2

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


def test_as_history_accepts_the_three_input_shapes() -> None:
    keys = [["a", "b", "c"], ["b", "c", "d"]]
    from_keys = as_history(keys)
    assert from_keys.n_observed == 4
    runs = [
        Run("q1", (Record(name="Acme Robotics", url="https://acme.example"),)),
        Run("q2", (Record(name="ACME Robotics Inc", url="https://www.acme.example/about"),)),
    ]
    resolved = as_history(runs)
    assert resolved.n_observed == 1
    assert resolved.run_ids == ("q1", "q2")
    assert as_history(from_keys) is from_keys
    with pytest.raises(TypeError):
        as_history(["abc", "def"])  # type: ignore[arg-type]


def test_default_method_rule() -> None:
    assert default_method(CaptureHistory.from_runs([["a"], ["a"]])) == "chapman"
    assert default_method(THREE) == "loglinear"
    assert default_method(CaptureHistory.from_matrix([[1] * 13])) == "chao2"
    assert default_method(CaptureHistory.from_runs([["a", "a"]])) == "chao1"


def test_estimate_dispatches_by_name_and_reports_recall() -> None:
    e = estimate(THREE, "chao2")
    assert e.method == "chao2"
    assert e.n_hat == pytest.approx(65 + (2 / 3) * 45 * 44 / 38)
    assert e.recall == pytest.approx(65 / e.n_hat)
    low, high = e.recall_ci
    assert low == pytest.approx(65 / e.ci_high)
    assert high == pytest.approx(65 / e.ci_low)
    auto = estimate(THREE)
    assert auto.details["selected_by"] == "auto"
    assert auto.method == "loglinear"
    for name in METHODS:
        if name in ("chao1", "ace"):
            continue
        assert estimate(THREE, name).n_hat >= 65


def test_estimate_options_are_validated() -> None:
    assert estimate(THREE, "chao2", bias_corrected=False).n_hat == pytest.approx(
        65 + (2 / 3) * 2025 / 36
    )
    with pytest.raises(ValueError, match="does not accept"):
        estimate(THREE, "chapman", bias_corrected=False)
    with pytest.raises(ValueError, match="unknown method"):
        estimate(THREE, "nope")
    with pytest.raises(ValueError, match="level"):
        estimate(THREE, "chao2", level=1.5)


def test_estimate_rejects_inputs_that_carry_no_information() -> None:
    with pytest.raises(InsufficientDataError, match="no runs"):
        estimate([])
    with pytest.raises(InsufficientDataError, match="no entities"):
        estimate([[], []])
    with pytest.raises(InsufficientDataError, match="single run"):
        estimate([["a", "b", "c"]])
    # one run with repeats still supports the abundance estimators
    assert estimate([["a", "a", "b", "c", "c", "d"]]).method == "chao1"


def test_bootstrap_interval_brackets_the_estimate_and_is_reproducible() -> None:
    a = estimate(THREE, "chao2", bootstrap=200, seed=5)
    b = estimate(THREE, "chao2", bootstrap=200, seed=5)
    c = estimate(THREE, "chao2", bootstrap=200, seed=6)
    assert a.interval_method == "bootstrap"
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)
    assert (a.ci_low, a.ci_high) != (c.ci_low, c.ci_high)
    assert 65 <= a.ci_low <= a.n_hat <= a.ci_high
    assert a.details["bootstrap_replicates"] == 200
    analytic = estimate(THREE, "chao2")
    assert a.n_hat == analytic.n_hat
    assert a.se == pytest.approx(analytic.se, rel=0.5)
    with pytest.raises(ValueError, match="at least 20"):
        bootstrap_estimate(THREE, chao2, n_boot=5)


def test_bootstrap_skips_non_finite_point_estimates() -> None:
    disjoint = CaptureHistory.from_runs([["a", "b"], ["c"], ["d"]])
    e = estimate(disjoint, "schumacher-eschmeyer", bootstrap=50)
    assert math.isinf(e.n_hat)
    assert any("bootstrap skipped" in w for w in e.warnings)


def test_estimate_all_reports_failures_as_messages() -> None:
    out = estimate_all(THREE)
    assert set(out) == set(METHODS)
    assert all(not isinstance(value, str) for value in out.values())
    two = estimate_all(CaptureHistory.from_patterns({(1, 0): 30, (0, 1): 20, (1, 1): 10}))
    assert isinstance(two["schumacher-eschmeyer"], str)  # needs three runs
    assert not isinstance(two["chapman"], str)


def test_to_dict_is_strict_json() -> None:
    import json

    disjoint = CaptureHistory.from_runs([["a", "b"], ["c"]])
    payload = estimate(disjoint, "chapman").to_dict()
    text = json.dumps(payload, allow_nan=False)
    assert json.loads(text)["ci"][1] is None


def test_package_exports_the_entry_points_as_functions() -> None:
    import missing_mass

    for name in ("estimate", "estimate_all", "forecast", "should_stop", "diagnose"):
        assert callable(getattr(missing_mass, name)), name
        assert name in missing_mass.__all__
    # Importing the submodules must not replace the functions of the same kind.
    import missing_mass.diagnostics
    import missing_mass.forecasting
    import missing_mass.stopping

    assert callable(missing_mass.forecast)
    runs = [range(30), range(20, 50), range(10, 45)]
    assert missing_mass.estimate(runs).n_hat == pytest.approx(estimate(runs).n_hat)
    assert missing_mass.forecast(runs).horizon == 1
    assert missing_mass.should_stop(runs, target_recall=0.5).rule == "recall"
