"""Public Python API: ``estimate`` and helpers.

These functions accept runs in three shapes and normalise them to a
:class:`~missing_mass.history.CaptureHistory`:

* a ``CaptureHistory`` (used as is),
* a sequence of :class:`~missing_mass.records.Run` objects (entity resolution
  is applied first),
* a sequence of collections of canonical entity keys, one collection per run.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from missing_mass import estimators as est
from missing_mass.core import Estimate, InsufficientDataError
from missing_mass.history import CaptureHistory
from missing_mass.records import Run

if TYPE_CHECKING:
    from missing_mass.resolution import ResolutionConfig

__all__ = [
    "DEFAULT_METHOD_RULE",
    "METHODS",
    "RECALL_NOTE",
    "as_history",
    "bootstrap_estimate",
    "default_method",
    "estimate",
    "estimate_all",
]

RunsLike = CaptureHistory | Sequence[Run] | Sequence[Iterable[Hashable]]
Estimator = Callable[[CaptureHistory, float], Estimate]

#: What every recall figure produced by this package is relative to.
RECALL_NOTE = (
    "Recall is relative to the discoverable universe of these runs: the entities that a "
    "pass of this kind can return. Entities that no pass can ever reach are invisible to "
    "every estimator and are not counted."
)

#: How ``method="auto"`` picks an estimator.
DEFAULT_METHOD_RULE = (
    "auto: one run with repeated detections -> chao1; two runs -> chapman; three or more "
    "runs -> chao2 (bias-corrected lower bound)"
)


def _jackknife(order: int) -> Callable[..., Estimate]:
    def run(history: CaptureHistory, level: float = 0.95) -> Estimate:
        return est.jackknife(history, level, order=order)

    return run


#: Estimators by name.  Every callable takes ``(history, level, **options)``.
METHODS: dict[str, Callable[..., Estimate]] = {
    "naive": est.naive,
    "chapman": est.chapman,
    "schnabel": est.schnabel,
    "schumacher-eschmeyer": est.schumacher_eschmeyer,
    "chao1": est.chao1,
    "chao2": est.chao2,
    "jackknife1": _jackknife(1),
    "jackknife2": _jackknife(2),
    "ace": est.ace,
    "ice": est.ice,
}

_METHOD_OPTIONS: dict[str, frozenset[str]] = {
    "chao1": frozenset({"bias_corrected"}),
    "chao2": frozenset({"bias_corrected"}),
    "ace": frozenset({"cutoff"}),
    "ice": frozenset({"cutoff"}),
}


def as_history(runs: RunsLike, resolution: ResolutionConfig | None = None) -> CaptureHistory:
    """Normalise any accepted input to a :class:`CaptureHistory`."""
    if isinstance(runs, CaptureHistory):
        return runs
    items = list(runs)
    records = [item for item in items if isinstance(item, Run)]
    if items and len(records) == len(items):
        from missing_mass.resolution import resolve

        return resolve(records, resolution).history
    keyed: list[list[Hashable]] = []
    for item in items:
        if isinstance(item, (Run, str, bytes)):
            raise TypeError(
                "runs must be a CaptureHistory, a sequence of Run objects, or a sequence of "
                "collections of entity keys (one collection per run)"
            )
        keyed.append(list(cast(Iterable[Hashable], item)))
    return CaptureHistory.from_runs(keyed)


def default_method(history: CaptureHistory) -> str:
    """Name of the estimator that ``method="auto"`` uses for this history.

    The rule is stated in :data:`DEFAULT_METHOD_RULE`; ``docs/DESIGN.md``
    explains why.
    """
    k = history.n_runs
    if k <= 1:
        return "chao1"
    if k == 2:
        return "chapman"
    return "chao2"


def _point_estimator(method: str, options: dict[str, Any]) -> Estimator:
    if method not in METHODS:
        known = ", ".join(["auto", *METHODS])
        raise ValueError(f"unknown method {method!r}; choose one of: {known}")
    allowed = _METHOD_OPTIONS.get(method, frozenset())
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"method {method!r} does not accept option(s): {sorted(unknown)}")
    fn = METHODS[method]

    def run(history: CaptureHistory, level: float) -> Estimate:
        return fn(history, level, **options)

    return run


def bootstrap_estimate(
    history: CaptureHistory,
    estimator: Estimator,
    level: float = 0.95,
    n_boot: int = 200,
    seed: int | None = 0,
) -> Estimate:
    """Percentile bootstrap interval over entities.

    The replicates resample entities from the *estimated* population: with
    ``N_hat`` the point estimate, each replicate draws ``round(N_hat)``
    entities with replacement from the ``D`` observed entities plus
    ``N_hat - D`` unseen ones and keeps those it can see
    (:meth:`CaptureHistory.resample`).  The whole estimator, model selection
    included, is rerun on every replicate, so the interval reflects selection
    uncertainty that the analytic interval of a selected model ignores.

    The returned estimate keeps the analytic point estimate, replaces the
    interval by the percentile interval of the replicates (never below the
    observed count), and reports the bootstrap standard deviation as ``se``.
    """
    if n_boot < 20:
        raise ValueError("n_boot must be at least 20")
    base = estimator(history, level)
    if not math.isfinite(base.n_hat):
        return base.with_warnings("bootstrap skipped: the point estimate is not finite")
    rng = np.random.default_rng(seed)
    population = max(round(base.n_hat), history.n_observed)
    values: list[float] = []
    failed = 0
    for _ in range(n_boot):
        replicate = history.resample(rng, population)
        try:
            values.append(estimator(replicate, level).n_hat)
        except InsufficientDataError:
            failed += 1
    if len(values) < max(20, n_boot // 2):
        return base.with_warnings(
            f"bootstrap skipped: the estimator failed on {failed} of {n_boot} replicates"
        )
    arr = np.asarray(values, dtype=np.float64)
    alpha = 1.0 - level
    low = float(np.quantile(arr, alpha / 2.0))
    high = float(np.quantile(arr, 1.0 - alpha / 2.0))
    finite = arr[np.isfinite(arr)]
    se = float(finite.std(ddof=1)) if finite.size > 1 else math.nan
    d = float(history.n_observed)
    warnings = list(base.warnings)
    if failed:
        warnings.append(f"the estimator failed on {failed} of {n_boot} bootstrap replicates")
    details = dict(base.details)
    details.update(
        {
            "bootstrap_replicates": len(values),
            "bootstrap_failed": failed,
            "analytic_se": base.se,
            "analytic_ci": [base.ci_low, base.ci_high],
            "analytic_interval_method": base.interval_method,
        }
    )
    return Estimate(
        method=base.method,
        n_hat=base.n_hat,
        se=se,
        ci_low=max(d, min(low, base.n_hat)),
        ci_high=max(high, base.n_hat),
        level=level,
        interval_method="bootstrap",
        n_observed=base.n_observed,
        n_runs=base.n_runs,
        warnings=tuple(warnings),
        details=details,
    )


def estimate(
    runs: RunsLike,
    method: str = "auto",
    *,
    level: float = 0.95,
    bootstrap: int = 0,
    seed: int | None = 0,
    resolution: ResolutionConfig | None = None,
    **options: Any,
) -> Estimate:
    """Estimate the number of discoverable entities and the recall of the runs.

    Parameters
    ----------
    runs:
        A capture history, a sequence of ``Run`` objects, or one collection of
        canonical entity keys per run.
    method:
        ``"auto"`` (see :data:`DEFAULT_METHOD_RULE`) or one of :data:`METHODS`.
    level:
        Two-sided confidence level of the interval.
    bootstrap:
        Number of bootstrap replicates; 0 keeps the analytic interval.
    seed:
        Seed of the bootstrap.
    resolution:
        Entity-resolution settings, used only when ``runs`` are ``Run`` objects.
    options:
        Estimator-specific options, for example ``bias_corrected=False`` for
        the Chao estimators.

    Returns
    -------
    Estimate
        ``n_hat`` with its standard error and interval; ``recall`` and
        ``recall_ci`` are relative to the discoverable universe
        (:data:`RECALL_NOTE`).

    Raises
    ------
    InsufficientDataError
        When the runs cannot support the estimate (no entities, a single run
        without repeated detections, too few runs for the chosen method).
    """
    if not 0.0 < level < 1.0:
        raise ValueError("level must be strictly between 0 and 1")
    history = as_history(runs, resolution)
    if history.n_runs == 0:
        raise InsufficientDataError("no runs were given")
    if history.n_observed == 0:
        raise InsufficientDataError("the runs returned no entities")
    chosen = default_method(history) if method == "auto" else method
    if method == "auto" and history.n_runs == 1 and not history.has_multiplicity:
        raise InsufficientDataError(
            "a single run in which every entity appears once carries no information about "
            "what is missing; add a second, differently formulated run"
        )
    estimator = _point_estimator(chosen, options)
    result = (
        bootstrap_estimate(history, estimator, level, bootstrap, seed)
        if bootstrap
        else estimator(history, level)
    )
    if method == "auto":
        details = dict(result.details)
        details["selected_by"] = "auto"
        result = Estimate(
            method=result.method,
            n_hat=result.n_hat,
            se=result.se,
            ci_low=result.ci_low,
            ci_high=result.ci_high,
            level=result.level,
            interval_method=result.interval_method,
            n_observed=result.n_observed,
            n_runs=result.n_runs,
            warnings=result.warnings,
            details=details,
        )
    return result


def estimate_all(
    runs: RunsLike, *, level: float = 0.95, methods: Sequence[str] | None = None
) -> dict[str, Estimate | str]:
    """Run every applicable estimator; failures are reported as messages.

    Useful for comparing estimators on one input.  The value for a method is
    either its :class:`Estimate` or the reason it could not be computed.
    """
    history = as_history(runs)
    out: dict[str, Estimate | str] = {}
    for name in methods if methods is not None else METHODS:
        try:
            out[name] = _point_estimator(name, {})(history, level)
        except InsufficientDataError as exc:
            out[name] = str(exc)
    return out
