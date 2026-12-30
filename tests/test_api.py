"""Public Python API."""

from __future__ import annotations

import math

import numpy as np
import pytest

from missing_mass import (
    CaptureHistory,
    InsufficientDataError,
    Record,
    Run,
    diagnose,
    forecast,
    should_stop,
)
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


def test_a_count_matrix_is_not_read_as_runs_of_entity_keys() -> None:
    rng = np.random.default_rng(3)
    matrix = (rng.random((200, 4)) < 0.3).astype(int)
    calls = (
        estimate,
        estimate_all,
        diagnose,
        lambda runs: forecast(runs, 1),
        lambda runs: should_stop(runs, target_recall=0.8),
    )
    for call in calls:
        # Read as runs, the 200 rows would be 200 runs that each returned the keys 0 and 1.
        with pytest.raises(TypeError, match=r"CaptureHistory\.from_matrix"):
            call(matrix)
    # The two readings of an array, spelled out.
    by_matrix = estimate(CaptureHistory.from_matrix(matrix))
    assert by_matrix.n_runs == 4
    rows_as_runs = estimate(np.array([[1, 2, 3], [2, 3, 4], [1, 3, 5]]).tolist())
    assert (rows_as_runs.n_runs, rows_as_runs.n_observed) == (3, 5)
    # A list of arrays is one array of entity keys per run, which is not ambiguous.
    listed = estimate([np.array([1, 2, 3]), np.array([2, 3, 4]), np.array([1, 3, 5])])
    assert (listed.n_runs, listed.n_observed) == (3, 5)
    assert listed.n_hat == rows_as_runs.n_hat


def test_arguments_of_the_wrong_kind_are_named() -> None:
    history = CaptureHistory.from_patterns(
        {(1, 0, 0): 30, (0, 1, 0): 25, (1, 1, 0): 12, (0, 1, 1): 9}
    )
    wrong_runs = (None, 5, 2.5, "abc", b"abc", {"a": ["x"], "b": ["x", "y"]}, {1: ["x"]}, [1, 2])
    for bad in wrong_runs:
        with pytest.raises(TypeError, match="runs must be a CaptureHistory"):
            estimate(bad)  # type: ignore[arg-type]
    for bad_level in ("0.95", None, [0.95], 0, 1, 95, math.nan, True):
        with pytest.raises(ValueError, match="level must be strictly between 0 and 1"):
            estimate(history, level=bad_level)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="level must be strictly between 0 and 1"):
            estimate_all(history, level=bad_level)  # type: ignore[arg-type]
    for bad_boot in (20.0, "50", True, -5, 1, 19, None):
        with pytest.raises(ValueError, match="bootstrap must be 0 or an integer of at least 20"):
            estimate(history, "chao2", bootstrap=bad_boot)  # type: ignore[arg-type]
    assert estimate(history, "chao2", bootstrap=np.int64(20), seed=1).interval_method == "bootstrap"
    # A numpy scalar is a number like any other, for every estimator and for the forecast.
    for method in ("auto", "chao2", "loglinear", "schnabel"):
        narrow = estimate(history, method, level=np.float32(0.9))
        assert narrow.level == pytest.approx(0.9)
        assert type(narrow.level) is float
        wide = estimate(history, method, level=float(np.float32(0.9)))
        assert (narrow.ci_low, narrow.ci_high) == (wide.ci_low, wide.ci_high)
    assert (
        forecast(history, 1, level=np.float32(0.9)).expected_new
        == forecast(history, 1, level=0.9).expected_new
    )
    with pytest.raises(TypeError, match="diagnose needs a CaptureHistory"):
        diagnose([["a", "b"], ["b", "c"]])  # type: ignore[arg-type]


def test_should_stop_refuses_an_unknown_method_instead_of_never_stopping() -> None:
    rng = np.random.default_rng(3)
    history = CaptureHistory.from_matrix((rng.random((200, 5)) < 0.3).astype(int))
    # A misspelt estimator used to fail at every look, which reads as "continue" for ever.
    for wrong in ("chao", "CHAO2", "", None, 3):
        with pytest.raises(ValueError, match="unknown method"):
            should_stop(history, target_recall=0.5, method=wrong)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="unknown method"):
            should_stop(history, rule="cost", budget=1.0, method=wrong)  # type: ignore[arg-type]
    for method in ("auto", "chao2", "loglinear"):
        decision = should_stop(history, target_recall=0.5, method=method)
        assert all(look.n_hat is not None and math.isfinite(look.n_hat) for look in decision.looks)
    # A numpy scalar is a number here too.
    narrow = should_stop(history, target_recall=np.float32(0.5), delta=np.float32(0.05))
    wide = should_stop(history, target_recall=float(np.float32(0.5)), delta=float(np.float32(0.05)))
    assert narrow.to_dict() == wide.to_dict()
