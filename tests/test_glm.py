"""Tests for the Poisson regression routine in :mod:`missing_mass.glm`."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy import optimize, stats

from missing_mass.core import FloatArray, MissingMassError
from missing_mass.glm import PoissonFit, RankDeficientError, fit_poisson


def _problem(seed: int, n: int, p: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    rng = np.random.default_rng(seed)
    design = np.column_stack([np.ones(n), rng.normal(scale=0.5, size=(n, p - 1))])
    beta = np.concatenate(([1.0], rng.uniform(-1.0, 1.0, size=p - 1)))
    offset = rng.uniform(-0.5, 0.5, size=n)
    y = rng.poisson(np.exp(design @ beta + offset)).astype(np.float64)
    return design, y, offset


def _reference(
    design: FloatArray, y: FloatArray, offset: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Minimise the negative log-likelihood with scipy; return (coef, Hessian)."""

    def nll(b: FloatArray) -> float:
        eta = design @ b + offset
        return float(np.sum(np.exp(eta) - y * eta))

    def grad(b: FloatArray) -> FloatArray:
        return np.asarray(design.T @ (np.exp(design @ b + offset) - y))

    def hess(b: FloatArray) -> FloatArray:
        mu = np.exp(design @ b + offset)
        return np.asarray((design * mu[:, None]).T @ design)

    result = optimize.minimize(
        nll,
        np.zeros(design.shape[1]),
        jac=grad,
        hess=hess,
        method="trust-exact",
        options={"gtol": 1e-10, "maxiter": 1000},
    )
    coef = np.asarray(result.x)
    # The remaining Newton correction bounds the distance to the stationary point.
    correction = np.linalg.solve(hess(coef), grad(coef))
    assert float(np.max(np.abs(correction))) < 1e-7
    return coef, hess(coef)


def _check_against_reference(design: FloatArray, y: FloatArray, offset: FloatArray) -> PoissonFit:
    fit = fit_poisson(design, y, offset)
    coef, hessian = _reference(design, y, offset)
    eta = design @ coef + offset
    mu = np.exp(eta)
    positive = y > 0
    deviance = 2.0 * float(
        np.sum(y[positive] * np.log(y[positive] / mu[positive])) - np.sum(y - mu)
    )
    assert fit.converged
    np.testing.assert_allclose(fit.coef, coef, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(fit.fitted, mu, rtol=1e-6, atol=1e-9)
    assert fit.deviance == pytest.approx(deviance, rel=1e-7, abs=1e-7)
    np.testing.assert_allclose(fit.cov, np.linalg.inv(hessian), rtol=1e-5, atol=1e-10)
    assert fit.loglik == pytest.approx(float(stats.poisson.logpmf(y, mu).sum()), rel=1e-8)
    assert fit.rank == design.shape[1]
    assert fit.df_resid == design.shape[0] - design.shape[1]
    return fit


@pytest.mark.parametrize(("seed", "n", "p"), [(0, 40, 3), (1, 200, 4), (2, 15, 2), (3, 60, 1)])
def test_matches_scipy_on_fixed_seeds(seed: int, n: int, p: int) -> None:
    fit = _check_against_reference(*_problem(seed, n, p))
    assert 1 <= fit.n_iter <= 25


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    n=st.integers(min_value=12, max_value=60),
    p=st.integers(min_value=1, max_value=4),
)
def test_matches_scipy_on_random_problems(seed: int, n: int, p: int) -> None:
    design, y, offset = _problem(seed, n, p)
    # With covariates in general position the estimate exists as soon as the rows
    # with a positive count span the coefficient space.
    assume(int(np.count_nonzero(y)) >= p + 2)
    _check_against_reference(design, y, offset)


def test_two_group_example_by_hand() -> None:
    # Group means 3 (sum 9) and 8 (sum 32): beta0 = log 3, beta1 = log(8 / 3).
    y = np.array([2.0, 4.0, 3.0, 7.0, 9.0, 5.0, 11.0])
    group = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    design = np.column_stack([np.ones(7), group])
    fit = fit_poisson(design, y)
    means = np.where(group == 0, 3.0, 8.0)
    assert fit.converged
    np.testing.assert_allclose(fit.coef, [math.log(3.0), math.log(8.0 / 3.0)], rtol=1e-10)
    np.testing.assert_allclose(fit.fitted, means, rtol=1e-10)
    # Var(beta0) = 1 / 9, Var(beta0 + beta1) = 1 / 32.
    expected_cov = np.array([[1 / 9, -1 / 9], [-1 / 9, 1 / 9 + 1 / 32]])
    np.testing.assert_allclose(fit.cov, expected_cov, rtol=1e-9)
    assert fit.deviance == pytest.approx(2.0 * float(np.sum(y * np.log(y / means))), rel=1e-10)
    assert fit.loglik == pytest.approx(float(stats.poisson.logpmf(y, means).sum()), rel=1e-12)
    assert fit.df_resid == 5


def test_offset_is_an_exposure() -> None:
    exposure = np.array([1.0, 2.0, 5.0, 10.0])
    y = np.array([3.0, 5.0, 9.0, 25.0])
    fit = fit_poisson(np.ones((4, 1)), y, np.log(exposure))
    rate = y.sum() / exposure.sum()
    assert fit.coef[0] == pytest.approx(math.log(rate), rel=1e-10)
    np.testing.assert_allclose(fit.fitted, rate * exposure, rtol=1e-10)
    assert fit.cov[0, 0] == pytest.approx(1.0 / y.sum(), rel=1e-9)


def test_constant_offset_shifts_the_intercept_only() -> None:
    design, y, offset = _problem(11, 50, 3)
    base = fit_poisson(design, y, offset)
    shifted = fit_poisson(design, y, offset + 2.5)
    assert shifted.coef[0] == pytest.approx(base.coef[0] - 2.5, abs=1e-8)
    np.testing.assert_allclose(shifted.coef[1:], base.coef[1:], atol=1e-8)
    np.testing.assert_allclose(shifted.fitted, base.fitted, rtol=1e-8)
    assert shifted.deviance == pytest.approx(base.deviance, rel=1e-8)


def test_saturated_model_fits_perfectly() -> None:
    y = np.array([1.0, 5.0, 20.0, 300.0])
    fit = fit_poisson(np.eye(4), y)
    assert fit.converged
    np.testing.assert_allclose(fit.fitted, y, rtol=1e-9)
    np.testing.assert_allclose(fit.coef, np.log(y), atol=1e-9)
    np.testing.assert_allclose(fit.cov, np.diag(1.0 / y), rtol=1e-8, atol=1e-12)
    assert fit.deviance == pytest.approx(0.0, abs=1e-9)
    assert fit.df_resid == 0
    assert fit.rank == 4

    design = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    counts = np.array([30.0, 20.0, 10.0])
    table = fit_poisson(design, counts)
    np.testing.assert_allclose(table.fitted, counts, rtol=1e-9)
    assert math.exp(table.coef[0]) == pytest.approx(60.0, rel=1e-9)


def test_zero_counts_with_a_finite_estimate() -> None:
    design = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    fit = fit_poisson(design, [0, 4, 0, 6])
    assert fit.converged
    np.testing.assert_allclose(fit.coef, [math.log(2.0), math.log(1.5)], rtol=1e-9)
    assert fit.deviance == pytest.approx(2.0 * (4 * math.log(2) + 6 * math.log(2)), rel=1e-9)


def test_all_zero_response_is_flagged_not_converged() -> None:
    design = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    fit = fit_poisson(design, np.zeros(4))
    assert not fit.converged
    assert float(fit.fitted.max()) < 1e-6
    assert 0.0 <= fit.deviance < 1e-6
    assert math.isfinite(fit.loglik)
    assert fit.loglik == pytest.approx(0.0, abs=1e-6)
    assert bool(np.all(np.isfinite(fit.coef)))


def test_zero_margin_is_flagged_not_converged() -> None:
    # Every row with the second indicator has a zero count: its coefficient
    # runs to minus infinity while the fitted means converge.
    design = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    fit = fit_poisson(design, [3, 5, 0, 0])
    assert not fit.converged
    np.testing.assert_allclose(fit.fitted[:2], [4.0, 4.0], rtol=1e-6)
    assert float(fit.fitted[2:].max()) < 1e-6
    assert fit.coef[1] < -15.0
    assert fit.n_iter < 100


def test_collinear_design_is_rejected() -> None:
    design, y, _ = _problem(5, 30, 3)
    collinear = np.column_stack([design, design[:, 1] - 2.0 * design[:, 2]])
    with pytest.raises(RankDeficientError, match="rank 3 but 4 columns"):
        fit_poisson(collinear, y)
    with pytest.raises(RankDeficientError):
        fit_poisson(np.column_stack([design, np.zeros(30)]), y)
    with pytest.raises(RankDeficientError):
        fit_poisson(np.ones((2, 3)), [1, 2])
    assert issubclass(RankDeficientError, ValueError)
    assert issubclass(RankDeficientError, MissingMassError)


@pytest.mark.parametrize(
    ("design", "y", "offset", "message"),
    [
        (np.ones((3, 1)), [1, -1, 2], None, "non-negative"),
        (np.ones((3, 1)), [1, math.nan, 2], None, "finite"),
        (np.array([[1.0], [math.inf], [1.0]]), [1, 2, 3], None, "finite"),
        (np.ones((3, 1)), [1, 2], None, "3 rows but y has 2"),
        (np.ones(3), [1, 2, 3], None, "2-D"),
        (np.ones((3, 1)), [[1, 2, 3]], None, "1-D"),
        (np.ones((0, 1)), [], None, "at least one row"),
        (np.ones((3, 0)), [1, 2, 3], None, "at least one row"),
        (np.ones((3, 1)), [1, 2, 3], [0.0, 0.0], "offset must have shape"),
        (np.ones((3, 1)), [1, 2, 3], [0.0, math.nan, 0.0], "finite"),
        (np.ones((3, 1)), ["a", "b", "c"], None, "numeric"),
    ],
)
def test_malformed_input_raises_value_error(
    design: object, y: object, offset: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        fit_poisson(design, y, offset)  # type: ignore[arg-type]


def test_invalid_control_parameters() -> None:
    with pytest.raises(ValueError, match="max_iter"):
        fit_poisson(np.ones((3, 1)), [1, 2, 3], max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        fit_poisson(np.ones((3, 1)), [1, 2, 3], tol=0.0)


def test_iteration_limit_is_reported() -> None:
    design, y, offset = _problem(7, 40, 3)
    fit = fit_poisson(design, y, offset, max_iter=1)
    assert fit.n_iter == 1
    assert not fit.converged


def test_extreme_counts() -> None:
    fit = fit_poisson(np.array([[1.0, 0.0], [1.0, 1.0]]), [1e12, 3e12])
    assert fit.converged
    np.testing.assert_allclose(fit.coef, [math.log(1e12), math.log(3.0)], rtol=1e-10)

    # Twelve orders of magnitude between the cells and zeros at the low end.
    x = np.arange(10.0)
    y = np.floor(np.exp(-4.0 + 3.0 * x))
    design = np.column_stack([np.ones(10), x])
    steep = fit_poisson(design, y)
    assert steep.converged
    score = design.T @ (y - steep.fitted)
    assert float(np.max(np.abs(score))) < 1e-6 * float(y.sum())
    assert steep.coef[1] == pytest.approx(3.0, abs=0.01)


def test_non_integer_response_uses_lgamma() -> None:
    y = np.array([0.5, 2.25, 7.0])
    fit = fit_poisson(np.ones((3, 1)), y)
    mean = float(y.mean())
    expected = float(np.sum(y * math.log(mean) - mean) - sum(math.lgamma(v + 1.0) for v in y))
    assert fit.coef[0] == pytest.approx(math.log(mean), rel=1e-10)
    assert fit.loglik == pytest.approx(expected, rel=1e-10)


def test_result_is_immutable() -> None:
    fit = fit_poisson(np.ones((3, 1)), [1, 2, 3])
    with pytest.raises(dataclasses.FrozenInstanceError):
        fit.converged = False  # type: ignore[misc]
