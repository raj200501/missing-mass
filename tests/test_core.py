"""Edges of the shared numerical helpers and of the result object."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from missing_mass import estimate, estimate_all
from missing_mass.core import (
    Estimate,
    containment_upper_limit,
    json_float,
    log_interval,
    multinomial_delta_variance,
    normal_quantile,
)
from missing_mass.history import CaptureHistory

SCHEMA = Path(__file__).resolve().parent.parent / "docs" / "SCHEMA.md"


def _estimate(n_hat: float, n_observed: int, low: float, high: float) -> Estimate:
    return Estimate(
        method="test",
        n_hat=n_hat,
        se=1.0,
        ci_low=low,
        ci_high=high,
        level=0.95,
        interval_method="log",
        n_observed=n_observed,
        n_runs=3,
    )


def test_normal_quantile_values_and_range() -> None:
    assert normal_quantile(0.95) == pytest.approx(1.959963984540054, abs=1e-12)
    assert normal_quantile(0.90) == pytest.approx(1.6448536269514722, abs=1e-12)
    assert normal_quantile(0.5) == pytest.approx(0.6744897501960817, abs=1e-12)
    for level in (0.0, 1.0, -0.1, 1.5, math.nan):
        with pytest.raises(ValueError, match="confidence level must be in"):
            normal_quantile(level)


def test_log_interval_worked_example() -> None:
    # 100 found, estimate 150 with standard error 20: f0 = 50,
    # C = exp(z * sqrt(log(1 + (20 / 50)**2))) with z = 1.959964.
    c = math.exp(1.959963984540054 * math.sqrt(math.log(1.16)))
    low, high = log_interval(150.0, 20.0, 100, 0.95)
    assert low == pytest.approx(100 + 50 / c, rel=1e-12)
    assert high == pytest.approx(100 + 50 * c, rel=1e-12)
    assert (low, high) == pytest.approx((123.4986, 206.3893), abs=1e-3)
    # The limits are symmetric around the estimate on the log scale of the unseen count.
    assert (low - 100) * (high - 100) == pytest.approx(50.0**2, rel=1e-12)


def test_log_interval_degenerate_inputs() -> None:
    assert log_interval(math.inf, 5.0, 40, 0.95) == (40.0, math.inf)
    assert log_interval(math.nan, 5.0, 40, 0.95) == (40.0, math.inf)
    assert log_interval(60.0, math.inf, 40, 0.95) == (40.0, math.inf)
    assert log_interval(60.0, math.nan, 40, 0.95) == (40.0, math.inf)
    # No sampling error: the interval is the point, never below the count.
    assert log_interval(60.0, 0.0, 40, 0.95) == (60.0, 60.0)
    assert log_interval(30.0, 0.0, 40, 0.95) == (40.0, 40.0)
    # Nothing estimated as unseen: a one-sided limit above the count.
    low, high = log_interval(40.0, 3.0, 40, 0.95)
    assert low == 40.0
    assert high == pytest.approx(40.0 + 1.959963984540054 * 3.0, rel=1e-12)
    assert log_interval(35.0, 1.0, 40, 0.95) == (40.0, 40.0)


@given(
    st.integers(min_value=1, max_value=10**6),
    st.floats(min_value=0.0, max_value=1e6),
    st.floats(min_value=1e-6, max_value=1e6),
    st.sampled_from([0.5, 0.8, 0.9, 0.95, 0.99]),
)
def test_log_interval_contains_the_estimate_and_never_undercuts_the_count(
    n_observed: int, unseen: float, se: float, level: float
) -> None:
    n_hat = n_observed + unseen
    low, high = log_interval(n_hat, se, n_observed, level)
    assert n_observed <= low <= n_hat * (1 + 1e-12)
    assert high >= n_hat * (1 - 1e-12)
    wider_low, wider_high = log_interval(n_hat, se, n_observed, 0.999)
    assert wider_low <= low + 1e-9 * n_hat
    assert wider_high >= high - 1e-9 * n_hat


def test_containment_limit_is_unbounded_when_the_bound_overflows() -> None:
    # One marked entity among 100000 at alpha = 1e-300: the limit would be near 1e305.
    assert containment_upper_limit(100000, 1, 1e-300) == math.inf
    # The same data at an ordinary level have a finite limit: 100000 / 0.025.
    assert containment_upper_limit(100000, 1, 0.025) == 4000000.0


def test_multinomial_delta_variance() -> None:
    gradient = np.array([1.0, 2.0])
    freq = np.array([3.0, 4.0])
    # sum g^2 f = 3 + 16 = 19; (sum g f)^2 / N = 11^2 / 10 = 12.1.
    assert multinomial_delta_variance(gradient, freq, 10.0) == pytest.approx(6.9, rel=1e-12)
    # A variance is never negative, whatever N-hat is plugged in.
    assert multinomial_delta_variance(np.array([1.0]), np.array([5.0]), 1.0) == 0.0
    for bad in (math.inf, math.nan, 0.0, -3.0):
        assert math.isnan(multinomial_delta_variance(gradient, freq, bad))
    with pytest.raises(ValueError, match="same shape"):
        multinomial_delta_variance(gradient, np.array([3.0, 4.0, 5.0]), 10.0)


def test_recall_of_an_estimate_at_its_edges() -> None:
    usual = _estimate(200.0, 50, 150.0, 400.0)
    assert usual.recall == 0.25
    assert usual.recall_ci == (0.125, pytest.approx(1 / 3))
    assert usual.unseen == 150.0
    nothing = _estimate(0.0, 0, 0.0, 0.0)
    assert math.isnan(nothing.recall)
    assert all(math.isnan(value) for value in nothing.recall_ci)
    unbounded = _estimate(math.inf, 50, 80.0, math.inf)
    assert unbounded.recall == 0.0
    assert unbounded.recall_ci == (0.0, 0.625)
    undefined = _estimate(math.nan, 50, 50.0, math.inf)
    assert math.isnan(undefined.recall)
    assert undefined.recall_ci == (0.0, 1.0)
    # An estimate below the count (possible for a few estimators) is capped at full recall.
    below = _estimate(40.0, 50, 50.0, 50.0)
    assert below.recall == 1.0
    assert below.recall_ci == (1.0, 1.0)


def test_warnings_are_appended_once() -> None:
    base = _estimate(200.0, 50, 150.0, 400.0)
    once = base.with_warnings("first", "", "second", "first")
    assert once.warnings == ("first", "second")
    assert once.with_warnings("second", "third").warnings == ("first", "second", "third")
    assert base.warnings == ()
    assert (once.n_hat, once.ci_low, once.ci_high, once.method) == (200.0, 150.0, 400.0, "test")


def test_to_dict_is_strict_json_for_any_details() -> None:
    result = Estimate(
        method="test",
        n_hat=math.inf,
        se=math.nan,
        ci_low=12.0,
        ci_high=math.inf,
        level=0.95,
        interval_method="log",
        n_observed=12,
        n_runs=2,
        details={
            "array": np.array([1.5, math.inf, math.nan]),
            "scalar": np.float64(2.5),
            "count": np.int64(7),
            "nested": {"tuple": (1, math.inf, np.float64(math.nan)), 3: "key becomes text"},
            "flag": True,
            "text": "kept",
        },
    )
    payload = result.to_dict()
    text = json.dumps(payload, allow_nan=False)
    back = json.loads(text)
    assert back["n_hat"] is None
    assert back["se"] is None
    assert back["ci"] == [12.0, None]
    assert back["recall"] == 0.0
    assert back["recall_ci"] == [0.0, 1.0]
    assert back["details"] == {
        "array": [1.5, None, None],
        "scalar": 2.5,
        "count": 7,
        "nested": {"tuple": [1, None, None], "3": "key becomes text"},
        "flag": True,
        "text": "kept",
    }
    assert json_float(3.0) == 3.0
    assert json_float(-math.inf) is None


def test_the_schema_lists_exactly_the_interval_methods_that_occur() -> None:
    rows = [
        row
        for row in SCHEMA.read_text(encoding="utf-8").splitlines()
        if row.startswith("| `ci`, `level`, `interval_method`")
    ]
    assert len(rows) == 1
    listed = set(re.findall(r"`([a-z]+)`", rows[0].split("how it was built", 1)[1]))
    rng = np.random.default_rng(8)
    matrix = (rng.random((300, 4)) < 0.3 * rng.lognormal(0.0, 0.5, size=(300, 1))).astype(int)
    history = CaptureHistory.from_matrix(matrix)
    produced = {
        value.interval_method
        for value in estimate_all(history).values()
        if isinstance(value, Estimate)
    }
    produced.add(estimate(history, "loglinear", interval="profile").interval_method)
    produced.add(estimate(history, "chao2", bootstrap=20, seed=1).interval_method)
    containing = CaptureHistory.from_patterns({(1, 1): 6, (0, 1): 4})
    produced.add(estimate(containing).interval_method)
    assert produced == listed
    assert listed == {"none", "log", "poisson", "t", "profile", "exact", "bootstrap"}
