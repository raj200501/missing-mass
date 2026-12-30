"""Diagnostics: heterogeneity, dependence between runs, assumptions, run design.

The estimators differ in what they assume.  This module looks at one capture
history and reports

* evidence that entities differ in how discoverable they are,
* evidence that specific pairs of runs are dependent,
* which estimators have an assumption violated on this input, and
* whether the runs were designed in a way that carries information at all,
  with short guidance on making passes usefully different.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from missing_mass import estimators as est
from missing_mass.core import InsufficientDataError, MissingMassError, json_float
from missing_mass.history import CaptureHistory

__all__ = [
    "GUIDANCE",
    "AssumptionCheck",
    "DesignFinding",
    "Diagnostics",
    "HeterogeneityEvidence",
    "PairDependence",
    "diagnose",
]

#: Short guidance for designing passes that carry information.
GUIDANCE: tuple[str, ...] = (
    "Make every pass blind to the others: a pass that is told to exclude what an earlier "
    "pass found has no overlap by construction and tells you nothing about what is missing.",
    "Vary how the pass looks, not only when: reformulate the query (synonyms, different "
    "attributes of the same criteria, different languages) and change the retrieval mode "
    "(keyword, semantic, a different source or index).",
    "Do not rerun an identical pass. Two identical passes overlap completely and make the "
    "universe look exhausted; they add cost and no information.",
    "Keep passes comparable in size and aim for overlap: precision of the estimate is driven "
    "by the number of re-found entities R, with a relative error of roughly 1/sqrt(R).",
    "Use at least three passes. With two, heterogeneity and dependence cannot be tested and "
    "the only available estimator assumes both away.",
    "Entities that no formulation can reach stay invisible. Widening the kinds of pass is the "
    "only way to enlarge the universe the recall figure refers to.",
)


@dataclass(frozen=True)
class HeterogeneityEvidence:
    """Evidence that entities differ in discoverability.

    ``lr_statistic`` is the likelihood-ratio statistic of the log-linear
    heterogeneity model against the independence model (one degree of
    freedom).  ``cv`` is the coefficient of variation of the detection
    probabilities estimated by the coverage estimator (0 means no evidence).
    A dependence shared equally by all runs is indistinguishable from
    heterogeneity; both show up here.
    """

    cv: float
    lr_statistic: float
    p_value: float
    testable: bool
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cv": json_float(self.cv),
            "lr_statistic": json_float(self.lr_statistic),
            "p_value": json_float(self.p_value),
            "testable": self.testable,
            "verdict": self.verdict,
        }


@dataclass(frozen=True)
class PairDependence:
    """Overlap statistics and the dependence test for one pair of runs.

    ``log_odds`` is the coefficient of the pair term added to the baseline
    log-linear model: positive when the two runs share more entities than the
    other runs explain, negative when they avoid each other.  ``p_adjusted``
    is the Holm-adjusted p-value over all pairs.
    """

    a: int
    b: int
    run_a: str
    run_b: str
    overlap: int
    jaccard: float
    containment: float
    pairwise_n: float
    log_odds: float
    se: float
    lr_statistic: float
    p_value: float
    p_adjusted: float
    flagged: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": [self.run_a, self.run_b],
            "overlap": self.overlap,
            "jaccard": json_float(self.jaccard),
            "containment": json_float(self.containment),
            "pairwise_n": json_float(self.pairwise_n),
            "log_odds": json_float(self.log_odds),
            "se": json_float(self.se),
            "lr_statistic": json_float(self.lr_statistic),
            "p_value": json_float(self.p_value),
            "p_adjusted": json_float(self.p_adjusted),
            "flagged": self.flagged,
        }


@dataclass(frozen=True)
class AssumptionCheck:
    """Whether the assumptions of one estimator hold on this input."""

    method: str
    applicable: bool
    violations: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.applicable and not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "applicable": self.applicable,
            "ok": self.ok,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class DesignFinding:
    """One observation about how the runs were designed."""

    severity: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"severity": self.severity, "message": self.message}


@dataclass(frozen=True)
class Diagnostics:
    """Full diagnostics report for one capture history."""

    n_runs: int
    n_observed: int
    recaptures: int
    heterogeneity: HeterogeneityEvidence
    dependence_baseline: str
    pairs: tuple[PairDependence, ...]
    assumptions: tuple[AssumptionCheck, ...]
    design: tuple[DesignFinding, ...]
    guidance: tuple[str, ...] = GUIDANCE

    @property
    def dependent_pairs(self) -> tuple[PairDependence, ...]:
        return tuple(p for p in self.pairs if p.flagged)

    def violated(self) -> tuple[str, ...]:
        """Names of the estimators with at least one violated assumption."""
        return tuple(c.method for c in self.assumptions if c.applicable and c.violations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_runs": self.n_runs,
            "n_observed": self.n_observed,
            "recaptures": self.recaptures,
            "heterogeneity": self.heterogeneity.to_dict(),
            "dependence_baseline": self.dependence_baseline,
            "pairs": [p.to_dict() for p in self.pairs],
            "assumptions": [c.to_dict() for c in self.assumptions],
            "design": [f.to_dict() for f in self.design],
            "guidance": list(self.guidance),
        }


def _holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjustment; ``nan`` entries are passed through."""
    indexed = [(p, i) for i, p in enumerate(p_values) if not math.isnan(p)]
    indexed.sort()
    adjusted = [math.nan] * len(p_values)
    running = 0.0
    m = len(indexed)
    for rank, (p, i) in enumerate(indexed):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[i] = running
    return adjusted


def _heterogeneity(history: CaptureHistory, alpha: float) -> tuple[HeterogeneityEvidence, bool]:
    """Likelihood-ratio test of the heterogeneity term and the coverage CV."""
    cv = math.nan
    try:
        cv = float(est.ice(history).details.get("cv", math.nan))
    except MissingMassError:
        cv = math.nan
    if history.n_runs < 3 or history.n_observed == 0:
        return HeterogeneityEvidence(cv, math.nan, math.nan, False, "untestable"), False
    from missing_mass.loglinear import LogLinearModel, fit_loglinear

    try:
        base = fit_loglinear(history, LogLinearModel())
        alt = fit_loglinear(history, LogLinearModel(heterogeneity=True))
    except (MissingMassError, ValueError):
        return HeterogeneityEvidence(cv, math.nan, math.nan, False, "untestable"), False
    if not (base.converged and alt.converged):
        return HeterogeneityEvidence(cv, math.nan, math.nan, False, "untestable"), False
    lr = max(base.deviance - alt.deviance, 0.0)
    p = float(stats.chi2.sf(lr, 1))
    coefficient = float(alt.coef[-1]) if alt.coef.size else 0.0
    if p >= alpha:
        verdict = "none detected"
    elif coefficient < 0:
        verdict = "negative association (runs avoid each other)"
    elif p < 1e-4:
        verdict = "strong"
    else:
        verdict = "moderate"
    return HeterogeneityEvidence(cv, lr, p, True, verdict), (p < alpha)


def _pairs(history: CaptureHistory, use_heterogeneity: bool, alpha: float) -> list[PairDependence]:
    k = history.n_runs
    sizes = history.run_sizes
    overlaps = history.overlap_matrix
    rows: list[dict[str, Any]] = []
    testable = k >= 3 and history.n_observed > 0
    base_dev = math.nan
    if testable:
        from missing_mass.loglinear import LogLinearModel, fit_loglinear

        try:
            base = fit_loglinear(history, LogLinearModel(heterogeneity=use_heterogeneity))
            base_dev = base.deviance if base.converged else math.nan
        except (MissingMassError, ValueError):
            testable = False
    for a in range(k):
        for b in range(a + 1, k):
            na, nb, m = int(sizes[a]), int(sizes[b]), int(overlaps[a, b])
            union = na + nb - m
            row: dict[str, Any] = {
                "a": a,
                "b": b,
                "overlap": m,
                "jaccard": m / union if union else math.nan,
                "containment": m / min(na, nb) if min(na, nb) else math.nan,
                "pairwise_n": (na + 1) * (nb + 1) / (m + 1) - 1.0 if union else math.nan,
                "log_odds": math.nan,
                "se": math.nan,
                "lr": math.nan,
                "p": math.nan,
            }
            if testable and not math.isnan(base_dev):
                try:
                    fit = fit_loglinear(
                        history,
                        LogLinearModel(pairs=((a, b),), heterogeneity=use_heterogeneity),
                    )
                except (MissingMassError, ValueError):
                    fit = None
                if fit is not None and fit.converged and fit.df_resid >= 0:
                    column = fit.column_names.index(
                        next(n for n in fit.column_names if n.startswith("pair"))
                    )
                    row["log_odds"] = float(fit.coef[column])
                    row["se"] = float(math.sqrt(max(fit.cov[column, column], 0.0)))
                    row["lr"] = max(base_dev - fit.deviance, 0.0)
                    row["p"] = float(stats.chi2.sf(row["lr"], 1))
            rows.append(row)
    adjusted = _holm([r["p"] for r in rows])
    return [
        PairDependence(
            a=r["a"],
            b=r["b"],
            run_a=history.run_ids[r["a"]],
            run_b=history.run_ids[r["b"]],
            overlap=r["overlap"],
            jaccard=r["jaccard"],
            containment=r["containment"],
            pairwise_n=r["pairwise_n"],
            log_odds=r["log_odds"],
            se=r["se"],
            lr_statistic=r["lr"],
            p_value=r["p"],
            p_adjusted=adj,
            flagged=(not math.isnan(adj)) and adj < alpha,
        )
        for r, adj in zip(rows, adjusted, strict=True)
    ]


def _design(history: CaptureHistory, pairs: Sequence[PairDependence]) -> list[DesignFinding]:
    findings: list[DesignFinding] = []
    k = history.n_runs
    sizes = history.run_sizes
    ids = history.run_ids
    if k < 2:
        findings.append(
            DesignFinding("error", "fewer than two runs: nothing can be said about what is missing")
        )
        return findings
    empty = [ids[t] for t in range(k) if sizes[t] == 0]
    if empty:
        findings.append(DesignFinding("warning", f"empty run(s): {', '.join(empty)}"))
    for p in pairs:
        both = min(int(sizes[p.a]), int(sizes[p.b]))
        if both == 0:
            continue
        if p.jaccard >= 0.98:
            findings.append(
                DesignFinding(
                    "error",
                    f"runs {p.run_a} and {p.run_b} returned the same entities "
                    f"(Jaccard {p.jaccard:.2f}); an identical pass carries no information "
                    "and makes the universe look exhausted",
                )
            )
        elif p.containment >= 0.999 and int(sizes[p.a]) != int(sizes[p.b]):
            findings.append(
                DesignFinding(
                    "warning",
                    f"one of runs {p.run_a} and {p.run_b} is contained in the other; a pass "
                    "that is a prefix or a subset of another adds little information",
                )
            )
        elif p.overlap == 0:
            findings.append(
                DesignFinding(
                    "warning",
                    f"runs {p.run_a} and {p.run_b} share no entity; if one was told to exclude "
                    "the results of the other, overlap is zero by construction and the "
                    "estimators do not apply to this pair",
                )
            )
    d = history.n_observed
    containing = [ids[t] for t in range(k) if d > 0 and int(sizes[t]) == d]
    if containing and len(containing) < k:
        findings.append(
            DesignFinding(
                "warning",
                f"run {containing[0]} returned every entity found: these runs show no entity "
                "that it misses, so the estimates stay at or near the observed count and "
                "their upper limit rests on the assumption that this run finds every entity "
                "with the same probability",
            )
        )
    positive = sizes[sizes > 0]
    if positive.size >= 2 and float(np.max(positive)) / float(np.min(positive)) > 3.0:
        findings.append(
            DesignFinding(
                "warning",
                f"run sizes range from {int(np.min(positive))} to {int(np.max(positive))}; the "
                "frequency-count estimators (chao2, ice, jackknife) treat runs as replicates "
                "and are no longer lower bounds when run sizes differ this much; prefer the "
                "log-linear models, which have a parameter per run",
            )
        )
    recaptured = int(history.recaptures.sum())
    if recaptured == 0:
        findings.append(
            DesignFinding(
                "error", "no entity was found by more than one run: the runs carry no information"
            )
        )
    elif recaptured < 10:
        findings.append(
            DesignFinding(
                "warning",
                f"only {recaptured} re-found entities in total; the relative error of any "
                f"estimate is roughly 1/sqrt({recaptured}) = {1 / math.sqrt(recaptured):.0%}",
            )
        )
    else:
        findings.append(
            DesignFinding(
                "info",
                f"{recaptured} re-found entities in total; expect a relative error of the "
                f"order of {1 / math.sqrt(recaptured):.0%} before model uncertainty",
            )
        )
    if k == 2:
        findings.append(
            DesignFinding(
                "info",
                "two runs: heterogeneity and dependence cannot be tested; a third, "
                "differently formulated run makes both testable",
            )
        )
    return findings


def _assumptions(
    history: CaptureHistory,
    heterogeneity: HeterogeneityEvidence,
    heterogeneous: bool,
    pairs: Sequence[PairDependence],
) -> list[AssumptionCheck]:
    k = history.n_runs
    d = history.n_observed
    q = history.incidence_freq
    sizes = history.run_sizes
    flagged = [p for p in pairs if p.flagged and p.log_odds > 0] or [p for p in pairs if p.flagged]
    sign = "positive" if flagged and flagged[0].log_odds > 0 else "negative"
    dependent = (
        f"{sign} dependence between runs "
        + ", ".join(f"{p.run_a}/{p.run_b}" for p in flagged[:4])
        + (" and others" if len(flagged) > 4 else "")
    )
    hetero = (
        f"discoverability is heterogeneous (likelihood-ratio p = {heterogeneity.p_value:.2g}); "
        "this estimator assumes equal discoverability and will be too low"
    )
    untested = "with two runs neither homogeneity nor independence can be checked"
    no_overlap = k >= 2 and int(q[2:].sum()) == 0 and d > 0
    positive = sizes[sizes > 0]
    unequal = positive.size >= 2 and float(np.max(positive)) / float(np.min(positive)) > 3.0
    checks: list[AssumptionCheck] = []

    def add(method: str, applicable: bool, notes: list[str]) -> None:
        if applicable and no_overlap:
            notes.insert(0, "no overlap between runs: the estimate is not informative")
        checks.append(AssumptionCheck(method, applicable, tuple(notes)))

    homogeneous_family = (
        ("chapman", 2),
        ("schnabel", 2),
        ("schumacher-eschmeyer", 3),
        ("loglinear-independence", 2),
    )
    for method, need in homogeneous_family:
        notes: list[str] = []
        if k == 2:
            notes.append(untested)
        if heterogeneous:
            notes.append(hetero)
        if flagged:
            notes.append(dependent)
        if method == "chapman" and k >= 2 and d > 0:
            pooled = (
                history if k == 2 else history.pool([range((k + 1) // 2), range((k + 1) // 2, k)])
            )
            m = pooled.overlap(0, 1)
            if 0 < m < 7:
                notes.append(f"only {m} shared entities between the two samples (fewer than 7)")
        add(method, k >= need and d > 0, notes)

    for method in ("chao2", "jackknife1", "jackknife2", "ice"):
        notes = []
        if unequal:
            notes.append(
                "run sizes differ by more than a factor of three; runs are treated as "
                "replicates, so the estimate is inflated and is no longer a lower bound"
            )
        if flagged:
            notes.append(dependent + "; these estimators assume independent runs")
        if method == "chao2" and k >= 2 and int(q[2]) == 0 and int(q[1]) > 0:
            notes.append("no entity was found by exactly two runs: lower bound only")
        if method.startswith("jackknife") and heterogeneous and heterogeneity.cv > 1.0:
            notes.append("strong heterogeneity (cv above 1): the jackknife is too low")
        if method == "ice":
            try:
                cov = float(est.ice(history).details.get("coverage", math.nan))
            except MissingMassError:
                cov = math.nan
            if cov < 0.5:
                notes.append(f"estimated coverage {cov:.2f} is below 0.5: unstable")
        add(method, k >= 2 and d > 0, notes)

    repeats = history.total_detections > d
    for method in ("chao1", "ace"):
        notes = []
        if not repeats:
            notes.append("needs repeated detections; every entity was returned exactly once")
        elif k > 1 and not history.has_multiplicity:
            notes.append(
                "no repeats inside a run: the abundance form duplicates the incidence form "
                "without its small-sample correction; prefer chao2 or ice"
            )
        add(method, repeats and d > 0, notes)

    notes = []
    if k == 2:
        notes.append("only the independence model is estimable with two runs")
    if k > 12:
        notes.append("more than twelve runs: the capture-pattern table is too large")
    add("loglinear", 2 <= k <= 12 and d > 0, notes)

    notes = []
    if heterogeneous and heterogeneity.cv > 1.5:
        notes.append(
            "very strong heterogeneity (cv above 1.5): a single common interaction term is "
            "a coarse model and the estimate is likely still too low"
        )
    add("loglinear-heterogeneity", 3 <= k <= 12 and d > 0, notes)
    return checks


def diagnose(history: CaptureHistory, alpha: float = 0.05) -> Diagnostics:
    """Diagnose one capture history.

    Parameters
    ----------
    history:
        The runs to examine.
    alpha:
        Significance level for the heterogeneity test and for the
        Holm-adjusted pairwise dependence tests.

    Notes
    -----
    Heterogeneity is tested by the likelihood ratio of the log-linear model
    with a common pairwise term against the independence model.  Dependence
    of a pair of runs is tested by adding that pair's interaction to a
    baseline model, which is the heterogeneity model when the heterogeneity
    test is significant and the independence model otherwise; the p-values
    are Holm-adjusted over all pairs.  Both tests need at least three runs.
    """
    given: object = history
    if not isinstance(given, CaptureHistory):
        raise TypeError(
            "diagnose needs a CaptureHistory (build one with CaptureHistory.from_runs or "
            f"CaptureHistory.from_matrix), got {type(given).__name__}"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    if history.n_observed == 0:
        raise InsufficientDataError("the runs returned no entities; nothing to diagnose")
    heterogeneity, heterogeneous = _heterogeneity(history, alpha)
    use_het = heterogeneous and history.n_runs >= 3
    pairs = _pairs(history, use_het, alpha)
    design = _design(history, pairs)
    assumptions = _assumptions(history, heterogeneity, heterogeneous, pairs)
    return Diagnostics(
        n_runs=history.n_runs,
        n_observed=history.n_observed,
        recaptures=int(np.sum(history.recaptures)),
        heterogeneity=heterogeneity,
        dependence_baseline="heterogeneity" if use_het else "independence",
        pairs=tuple(pairs),
        assumptions=tuple(assumptions),
        design=tuple(design),
    )
