"""Poisson regression with a log link, fitted by iteratively reweighted least squares.

The log-linear capture-recapture models of :mod:`missing_mass.loglinear` are
Poisson regressions on a table of capture-pattern counts.  This module holds
the fitting routine they share.  It is a plain numpy implementation of Fisher
scoring; no general-purpose optimiser is involved.

Model
-----
``y_i ~ Poisson(mu_i)`` independently, with ``log mu_i = x_i' beta + offset_i``.
The log-likelihood is

``l(beta) = sum_i [ y_i log mu_i - mu_i - log(y_i!) ]``

with score ``X' (y - mu)`` and Fisher information ``X' W X``, ``W = diag(mu)``.
Because the log link is canonical, observed and expected information coincide
and Fisher scoring is Newton's method.  One scoring step is the weighted least
squares regression of the working response

``z_i = eta_i - offset_i + (y_i - mu_i) / mu_i``,  ``eta_i = log mu_i``,

on ``X`` with weights ``mu_i``.

Existence of the estimate
-------------------------
The maximum-likelihood estimate is finite only if no direction ``d`` exists
with ``X d <= 0`` on the rows with ``y = 0`` and ``X d = 0`` on the rows with
``y > 0``.  When such a direction exists (a zero margin, an all-zero response)
the likelihood keeps increasing as the coefficients run to infinity along it:
the fitted means converge but the coefficients do not.  The iteration detects
this through the size of the scoring step and reports ``converged=False``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_triangular
from scipy.special import gammaln

from missing_mass.core import FloatArray, MissingMassError

__all__ = ["PoissonFit", "RankDeficientError", "fit_poisson"]

#: Linear predictors are clipped to ``[-_ETA_MAX, _ETA_MAX]`` so ``exp`` cannot overflow.
_ETA_MAX = 500.0
#: Maximum number of step halvings when a scoring step increases the deviance.
_MAX_HALVINGS = 30
#: Iterations with a converged deviance but a non-vanishing step before giving up.
_STALL_LIMIT = 8


class RankDeficientError(MissingMassError, ValueError):
    """The design matrix does not have full column rank.

    The coefficients of a rank-deficient design are not identified: infinitely
    many coefficient vectors give the same fitted means.
    """


@dataclass(frozen=True, eq=False)
class PoissonFit:
    """Result of a Poisson log-link regression.

    Attributes
    ----------
    coef:
        Coefficient vector ``beta`` (length ``p``).
    cov:
        Inverse Fisher information ``(X' W X)^-1`` with ``W = diag(fitted)``,
        the asymptotic covariance matrix of ``coef``.
    fitted:
        Fitted means ``mu_i = exp(x_i' beta + offset_i)``.
    deviance:
        ``2 * sum_i [ y_i log(y_i / mu_i) - (y_i - mu_i) ]`` with the
        convention ``0 log 0 = 0``.
    loglik:
        Full Poisson log-likelihood ``sum_i [ y_i log mu_i - mu_i - log(y_i!) ]``.
        For a non-integer response ``log(y!)`` is ``lgamma(y + 1)``.
    n_iter:
        Number of scoring iterations performed.
    converged:
        ``True`` when both the deviance and the coefficients stopped changing.
        ``False`` means the iteration limit was hit, the estimate does not
        exist (coefficients diverging because of zero counts) or the
        information matrix is numerically singular.  The fitted means of a
        diverging fit are still the limiting values; ``coef`` and ``cov`` are
        not meaningful.
    rank:
        Numerical column rank of the design (always ``p`` for a returned fit).
    df_resid:
        Residual degrees of freedom ``n - rank``.
    """

    coef: FloatArray
    cov: FloatArray
    fitted: FloatArray
    deviance: float
    loglik: float
    n_iter: int
    converged: bool
    rank: int
    df_resid: int


def _as_float_array(value: ArrayLike, name: str) -> FloatArray:
    try:
        arr = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must contain only finite numbers")
    return arr


def _validate(
    X: ArrayLike, y: ArrayLike, offset: ArrayLike | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    design = _as_float_array(X, "X")
    response = _as_float_array(y, "y")
    if design.ndim != 2:
        raise ValueError("X must be a 2-D array (observations x coefficients)")
    if response.ndim != 1:
        raise ValueError("y must be a 1-D array")
    n, p = design.shape
    if n == 0 or p == 0:
        raise ValueError("X must have at least one row and one column")
    if response.shape[0] != n:
        raise ValueError(f"X has {n} rows but y has {response.shape[0]} entries")
    if bool(np.any(response < 0.0)):
        raise ValueError("y must be non-negative")
    if offset is None:
        off = np.zeros(n, dtype=np.float64)
    else:
        off = _as_float_array(offset, "offset")
        if off.shape != (n,):
            raise ValueError(f"offset must have shape ({n},), got {off.shape}")
    return design, response, off


def _column_rank(design: FloatArray) -> int:
    """Numerical column rank, computed on columns scaled to unit length."""
    n, p = design.shape
    norms = np.sqrt(np.einsum("ij,ij->j", design, design))
    if not bool(np.all(np.isfinite(norms))):
        raise ValueError("X is too large in magnitude to be factorised")
    nonzero = norms > 0.0
    if not bool(np.any(nonzero)):
        return 0
    scaled = design[:, nonzero] / norms[nonzero]
    try:
        singular = np.linalg.svd(scaled, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise RankDeficientError("the rank of X could not be determined") from exc
    threshold = float(singular[0]) * max(n, p) * float(np.finfo(np.float64).eps)
    return int(np.count_nonzero(singular > threshold))


def _factorise(design: FloatArray, weights: FloatArray) -> tuple[FloatArray, FloatArray, bool]:
    """Scaled QR factor of ``sqrt(W) X``.

    Returns ``(basis, scale, ok)`` where ``basis = sqrt(W) X / scale`` has unit
    columns.  ``ok`` is ``False`` when the weighted design is numerically
    singular, in which case the caller falls back to a minimum-norm solve.
    """
    root = np.sqrt(weights)
    weighted = design * root[:, None]
    scale = np.sqrt(np.einsum("ij,ij->j", weighted, weighted))
    ok = bool(np.all(np.isfinite(scale))) and bool(np.all(scale > 0.0))
    if not ok:
        scale = np.where(np.isfinite(scale) & (scale > 0.0), scale, 1.0)
    return weighted / scale, scale, ok


def _triangular_ok(r: FloatArray, n: int) -> bool:
    diag = np.abs(np.diag(r))
    if not bool(np.all(np.isfinite(diag))):
        return False
    return bool(np.min(diag) > np.max(diag) * n * float(np.finfo(np.float64).eps))


def _weighted_least_squares(
    design: FloatArray, working: FloatArray, weights: FloatArray
) -> FloatArray | None:
    """Minimise ``sum_i w_i (z_i - x_i' b)**2``; ``None`` if no finite solution is found."""
    basis, scale, ok = _factorise(design, weights)
    target = working * np.sqrt(weights)
    if not bool(np.all(np.isfinite(basis))) or not bool(np.all(np.isfinite(target))):
        return None
    solution: FloatArray | None = None
    if ok:
        q, r = np.linalg.qr(basis)
        if _triangular_ok(r, design.shape[0]):
            solution = np.asarray(solve_triangular(r, q.T @ target), dtype=np.float64)
    if solution is None:
        try:
            solution = np.asarray(np.linalg.lstsq(basis, target, rcond=None)[0], dtype=np.float64)
        except np.linalg.LinAlgError:
            return None
    coef = solution / scale
    return coef if bool(np.all(np.isfinite(coef))) else None


def _inverse_information(design: FloatArray, weights: FloatArray) -> tuple[FloatArray, bool]:
    """``(X' W X)^-1`` and whether the information matrix was safely invertible."""
    p = design.shape[1]
    basis, scale, ok = _factorise(design, weights)
    if ok and bool(np.all(np.isfinite(basis))):
        r = np.asarray(np.linalg.qr(basis)[1], dtype=np.float64)
        if _triangular_ok(r, design.shape[0]):
            r_inv = np.asarray(solve_triangular(r, np.eye(p)), dtype=np.float64)
            cov = (r_inv @ r_inv.T) / np.outer(scale, scale)
            if bool(np.all(np.isfinite(cov))):
                return cov, True
    information = (design * weights[:, None]).T @ design
    if not bool(np.all(np.isfinite(information))):
        return np.full((p, p), np.nan), False
    try:
        return np.asarray(np.linalg.pinv(information, hermitian=True), dtype=np.float64), False
    except np.linalg.LinAlgError:
        return np.full((p, p), np.nan), False


def _predict(
    design: FloatArray, coef: FloatArray, offset: FloatArray
) -> tuple[FloatArray, FloatArray, bool]:
    raw = design @ coef + offset
    eta = np.clip(raw, -_ETA_MAX, _ETA_MAX)
    clipped = bool(np.any(np.abs(raw) >= _ETA_MAX)) or not bool(np.all(np.isfinite(raw)))
    eta = np.where(np.isfinite(eta), eta, 0.0)
    return eta, np.exp(eta), clipped


def _deviance(y: FloatArray, mu: FloatArray) -> tuple[float, float]:
    """Deviance and a bound on its rounding error.

    The unit deviance ``2 [y log(y / mu) - (y - mu)]`` is evaluated as
    ``2 mu [(1 + d) log1p(d) - d]`` with ``d = (y - mu) / mu``.  Near a good
    fit this loses far fewer digits than the textbook form, whose two terms
    are each of the order of ``y log y``; with counts around ``1e12`` the
    difference decides whether the convergence test can be met at all.
    """
    positive = y > 0.0
    d = np.where(positive, (y - mu) / mu, 0.0)
    a = (1.0 + d) * np.log1p(d)
    unit = np.where(positive, mu * (a - d), mu)
    magnitude = np.where(positive, mu * (np.abs(a) + np.abs(d)), 0.0)
    noise = 16.0 * float(np.finfo(np.float64).eps) * float(np.sum(magnitude))
    return 2.0 * float(np.sum(unit)), noise


def fit_poisson(
    X: ArrayLike,
    y: ArrayLike,
    offset: ArrayLike | None = None,
    *,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> PoissonFit:
    """Fit ``y_i ~ Poisson(exp(x_i' beta + offset_i))`` by maximum likelihood.

    The estimate is computed by iteratively reweighted least squares.  With
    current means ``mu`` and linear predictor ``eta`` one iteration regresses
    the working response ``z = eta - offset + (y - mu) / mu`` on ``X`` with
    weights ``mu``, using a QR factorisation of the column-scaled weighted
    design (and a minimum-norm least-squares solve when that factor is
    numerically singular).  The start is ``mu = y + 0.5``, which is valid for
    zero counts.  A step that increases the deviance is halved until it does
    not.  Linear predictors are clipped to ``[-500, 500]``.

    Convergence requires both ``|dev - dev_old| <= tol * (|dev| + 0.1)`` (plus
    a bound on the rounding error of the deviance) and a largest coefficient
    change of at most ``sqrt(tol) * max(1, max|beta|)``.  Scoring steps
    contract quadratically near a finite maximum, so the second condition
    costs at most one extra iteration there, while along a direction of
    divergence the step stays near a constant and the fit is reported as not
    converged.  A step at the level of floating-point resolution is also
    accepted as convergence.

    Parameters
    ----------
    X:
        Design matrix of shape ``(n, p)`` with full column rank.  Include a
        column of ones for an intercept.
    y:
        Non-negative response of length ``n``.  Counts are the usual case;
        non-integer values are accepted and enter the likelihood through
        ``lgamma(y + 1)``.
    offset:
        Optional known additive term of the linear predictor (for example the
        logarithm of an exposure), length ``n``.
    max_iter:
        Maximum number of scoring iterations.
    tol:
        Relative tolerance on the change in deviance.

    Returns
    -------
    PoissonFit
        Coefficients, their asymptotic covariance, fitted means and fit
        statistics.  Check ``converged`` before using ``coef`` or ``cov``.

    Raises
    ------
    ValueError
        On malformed input (wrong shapes, non-finite values, negative ``y``).
    RankDeficientError
        If ``X`` does not have full column rank (this includes ``n < p``).
    """
    design, response, off = _validate(X, y, offset)
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not (isinstance(tol, (int, float)) and math.isfinite(tol) and tol > 0.0):
        raise ValueError("tol must be a positive finite number")
    n, p = design.shape
    rank = _column_rank(design)
    if rank < p:
        raise RankDeficientError(
            f"design matrix has rank {rank} but {p} columns; the coefficients are not identified"
        )

    eta = np.log(response + 0.5)
    mu = response + 0.5
    coef = np.zeros(p, dtype=np.float64)
    have_coef = False
    dev = math.inf
    clipped = False
    converged = False
    stalled = 0
    n_iter = 0
    step_tol = math.sqrt(tol)
    step_floor = 64.0 * float(np.finfo(np.float64).eps)

    with np.errstate(all="ignore"):
        for iteration in range(1, int(max_iter) + 1):
            working = eta - off + (response - mu) / mu
            solved = _weighted_least_squares(design, working, mu)
            if solved is None:
                break
            n_iter = iteration
            new_coef = solved
            new_eta, new_mu, new_clipped = _predict(design, new_coef, off)
            new_dev, noise = _deviance(response, new_mu)
            if have_coef:
                slack = tol * (abs(dev) + 0.1) + noise
                halvings = 0
                while not new_dev <= dev + slack and halvings < _MAX_HALVINGS:
                    new_coef = 0.5 * (new_coef + coef)
                    new_eta, new_mu, new_clipped = _predict(design, new_coef, off)
                    new_dev, noise = _deviance(response, new_mu)
                    slack = tol * (abs(dev) + 0.1) + noise
                    halvings += 1
            if not math.isfinite(new_dev):
                break
            size = max(1.0, float(np.max(np.abs(new_coef))))
            step = float(np.max(np.abs(new_coef - coef))) if have_coef else math.inf
            dev_ok = abs(new_dev - dev) <= tol * (abs(new_dev) + 0.1) + noise
            step_ok = step <= step_tol * size
            coef, eta, mu, dev, clipped = new_coef, new_eta, new_mu, new_dev, new_clipped
            have_coef = True
            if (dev_ok and step_ok) or step <= step_floor * size:
                converged = True
                break
            if dev_ok:
                stalled += 1
                if stalled >= _STALL_LIMIT:
                    break
            else:
                stalled = 0

        if not have_coef:
            eta, mu, clipped = _predict(design, coef, off)
            dev = _deviance(response, mu)[0]
    cov, invertible = _inverse_information(design, mu)
    if clipped or not invertible:
        converged = False
    loglik = float(np.sum(response * eta - mu - gammaln(response + 1.0)))
    return PoissonFit(
        coef=coef,
        cov=cov,
        fitted=mu,
        deviance=max(dev, 0.0),
        loglik=loglik,
        n_iter=n_iter,
        converged=converged,
        rank=rank,
        df_resid=n - rank,
    )
