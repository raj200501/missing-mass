"""Retrieval replay: real retrieval behaviour against enumerable ground truth.

The corpus of :mod:`missing_mass.bench.corpus` holds several thousand
fictional companies, each described by a few short documents, and a set of
information needs whose ground truth is enumerable from the entity attributes.
Every need comes with a pool of query formulations.  A *pass* runs one
formulation through BM25, keeps the top documents and retains the candidates
that satisfy the need; the records of a pass carry only what its documents
show (a surface name, sometimes a URL), so entity resolution has to work
before capture histories can be formed.

Two reference figures bracket the quantity the estimators aim at, the recall
over the entities that passes of this kind can return:

``true recall (discoverable)``
    found entities over the union of what *all* formulations in the pool
    return.  The pool is finite, so this union is a lower bound on the
    discoverable universe and the figure is an upper bound on the recall.
``true recall (all)``
    found entities over the full ground truth, including entities that no
    formulation retrieves.  This is a lower bound on the recall over the
    discoverable universe; the gap between the two figures is the
    discoverable-universe caveat made concrete.

Every experiment is evaluated twice: with the identities produced by entity
resolution, which is what a user of the package gets, and with the true entity
identities, which isolates the error of the estimators from the error of the
resolution step.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from missing_mass.api import estimate
from missing_mass.bench.corpus import PassResult, build_corpus, run_pass
from missing_mass.core import Estimate, MissingMassError
from missing_mass.forecasting import forecast_yield
from missing_mass.history import CaptureHistory
from missing_mass.records import Run
from missing_mass.resolution import resolve
from missing_mass.stopping import evaluate_stopping

__all__ = ["IDENTITIES", "METHODS_COMPARED", "replay_markdown", "run_replay"]

LEVEL = 0.95

#: Identity variants every experiment is evaluated with.
IDENTITIES: tuple[str, ...] = ("resolved", "true")

#: Estimators compared in the aggregate tables ("auto" is the documented default).
METHODS_COMPARED: tuple[str, ...] = (
    "naive",
    "chapman",
    "chao2",
    "ice",
    "jackknife1",
    "loglinear-independence",
    "loglinear-heterogeneity",
    "auto",
)

_HEADLINE_METHODS: tuple[str, ...] = ("naive", "chapman", "chao2", "auto")


@dataclass(frozen=True)
class _Need:
    need_id: str
    truth_size: int
    universe: frozenset[str]
    passes: tuple[PassResult, ...]


def _collect(seed: int, n_entities: int, top_k: int, n_needs: int | None) -> list[_Need]:
    corpus = build_corpus(seed, n_entities)
    index = corpus.index()
    out: list[_Need] = []
    for need in corpus.needs[:n_needs]:
        passes = tuple(run_pass(corpus, index, need, f, top_k) for f in need.formulations)
        universe = frozenset(e for p in passes for e in p.entity_ids)
        out.append(_Need(need.need_id, len(need.truth), universe, passes))
    return out


def _run_ids(passes: Sequence[PassResult]) -> list[str]:
    return [f"pass{i + 1}" for i in range(len(passes))]


def _history(passes: Sequence[PassResult]) -> CaptureHistory:
    """Entity-resolved capture history of a sequence of passes (cost: documents evaluated)."""
    runs = [
        Run(run_id, p.run.records, float(p.n_retrieved))
        for run_id, p in zip(_run_ids(passes), passes, strict=True)
    ]
    return resolve(runs).history


def _true_history(passes: Sequence[PassResult]) -> CaptureHistory:
    """Capture history built from the true entity identities."""
    return CaptureHistory.from_runs(
        [set(p.entity_ids) for p in passes],
        _run_ids(passes),
        [float(p.n_retrieved) for p in passes],
    )


def _found(passes: Sequence[PassResult]) -> set[str]:
    return {e for p in passes for e in p.entity_ids}


def _safe_estimate(history: CaptureHistory, method: str) -> Estimate | None:
    try:
        return estimate(history, method, level=LEVEL)
    except MissingMassError:
        return None


def _method_rows(history: CaptureHistory, methods: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for method in methods:
        e = _safe_estimate(history, method)
        if e is None:
            continue
        low, high = e.recall_ci
        out[method] = {
            "n_hat": e.n_hat if math.isfinite(e.n_hat) else None,
            "recall": e.recall,
            "recall_low": low,
            "recall_high": high,
            "model": e.details.get("model"),
        }
    return out


def _case(
    need: _Need,
    passes: Sequence[PassResult],
    methods: Sequence[str],
    identities: Sequence[str] = IDENTITIES,
) -> dict[str, Any]:
    """Estimates of every method for one set of passes, with both reference recalls.

    ``identities`` names the identity variants to evaluate: ``"resolved"``
    (entity resolution on what the records show) and ``"true"`` (the true
    entity identities).
    """
    builders = {"resolved": _history, "true": _true_history}
    histories = {identity: builders[identity](passes) for identity in identities}
    found = _found(passes)
    resolved = histories.get("resolved")
    return {
        "need": need.need_id,
        "k": len(passes),
        "truth": need.truth_size,
        "discoverable": len(need.universe),
        "found_true": len(found),
        "found_resolved": resolved.n_observed if resolved is not None else len(found),
        "true_recall_discoverable": len(found) / len(need.universe) if need.universe else math.nan,
        "true_recall_all": len(found) / need.truth_size,
        "methods": {
            identity: _method_rows(history, methods) for identity, history in histories.items()
        },
    }


def _aggregate(
    cases: Sequence[dict[str, Any]], methods: Sequence[str], identity: str
) -> list[dict[str, Any]]:
    """Error and interval statistics by number of passes and estimator."""
    rows: list[dict[str, Any]] = []
    for k in sorted({c["k"] for c in cases}):
        subset = [c for c in cases if c["k"] == k]
        for method in methods:
            have = [c for c in subset if method in c["methods"][identity]]
            if not have:
                continue
            m = [c["methods"][identity][method] for c in have]
            recall = np.array([x["recall"] for x in m], dtype=np.float64)
            low = np.array([x["recall_low"] for x in m], dtype=np.float64)
            high = np.array([x["recall_high"] for x in m], dtype=np.float64)
            disc = np.array([c["true_recall_discoverable"] for c in have], dtype=np.float64)
            full = np.array([c["true_recall_all"] for c in have], dtype=np.float64)
            above = low > disc
            below = high < full
            rows.append(
                {
                    "k": k,
                    "method": method,
                    "cases": len(have),
                    "mean_true_recall_discoverable": float(disc.mean()),
                    "mean_true_recall_all": float(full.mean()),
                    "mean_estimated_recall": float(recall.mean()),
                    "mean_error_discoverable": float((recall - disc).mean()),
                    "mean_abs_error_discoverable": float(np.abs(recall - disc).mean()),
                    "mean_error_all": float((recall - full).mean()),
                    "mean_abs_error_all": float(np.abs(recall - full).mean()),
                    "coverage_discoverable": float(np.mean((low <= disc) & (disc <= high))),
                    "coverage_all": float(np.mean((low <= full) & (full <= high))),
                    "interval_above_discoverable": float(above.mean()),
                    "interval_below_all": float(below.mean()),
                    "consistent_with_bracket": float(np.mean(~above & ~below)),
                    "mean_interval_width": float((high - low).mean()),
                }
            )
    return rows


def _stopping(needs: Sequence[_Need], max_passes: int) -> dict[str, Any]:
    """Replay both stopping rules over the first ``max_passes`` formulations."""
    target, delta = 0.8, 0.1
    budget = 40.0  # evaluated documents per new entity
    settings: tuple[tuple[str, dict[str, Any]], ...] = (
        (
            "recall >= 0.8, corrected (basel)",
            {"rule": "recall", "target_recall": target, "delta": delta, "schedule": "basel"},
        ),
        (
            "recall >= 0.8, uncorrected",
            {"rule": "recall", "target_recall": target, "delta": delta, "schedule": "none"},
        ),
        ("cost <= 40 per new entity, point", {"rule": "cost", "budget": budget, "delta": None}),
        (
            "cost <= 40 per new entity, confident",
            {"rule": "cost", "budget": budget, "delta": delta, "schedule": "basel"},
        ),
    )
    per_need: list[dict[str, Any]] = []
    totals = {
        label: {
            "cost": 0.0,
            "oracle_cost": 0.0,
            "fired": 0,
            "premature": 0,
            "below_target_all": 0,
            "late_cost": 0.0,
            "missed": 0,
        }
        for label, _ in settings
    }
    fixed_cost = 0.0
    for need in needs:
        passes = need.passes[:max_passes]
        history = _history(passes)
        costs = [float(p.n_retrieved) for p in passes]
        fixed_cost += sum(costs)
        found_after: list[int] = []
        seen: set[str] = set()
        for p in passes:
            seen |= set(p.entity_ids)
            found_after.append(len(seen))
        recall_after = [f / len(need.universe) for f in found_after]
        recall_after_all = [f / need.truth_size for f in found_after]
        new_in = [found_after[0]] + [b - a for a, b in pairwise(found_after)]

        def over_budget(t: int, new_in: list[int] = new_in, costs: list[float] = costs) -> bool:
            """Whether pass ``t`` (0-based) costs more than the budget per new entity."""
            return new_in[t] == 0 or costs[t] / new_in[t] > budget

        # Oracles, defined on the truth.  Recall: first pass at which the true
        # recall reaches the target.  Cost: the number of passes after which
        # the next pass would cost more than the budget per new entity.
        recall_oracle = next((t + 1 for t, r in enumerate(recall_after) if r >= target), None)
        cost_oracle = next((t for t in range(1, len(passes)) if over_budget(t)), None)
        row: dict[str, Any] = {
            "need": need.need_id,
            "discoverable": len(need.universe),
            "truth": need.truth_size,
            "recall_after": recall_after,
            "recall_after_all": recall_after_all,
            "new_per_pass": new_in,
            "recall_oracle": recall_oracle,
            "cost_oracle": cost_oracle,
            "rules": {},
        }
        for label, kwargs in settings:
            decision = evaluate_stopping(
                history, lambda h, level: estimate(h, "auto", level=level), **kwargs
            )
            stopped = decision.stopped_at
            oracle = recall_oracle if kwargs["rule"] == "recall" else cost_oracle
            used = stopped if stopped is not None else len(passes)
            spent = sum(costs[:used])
            oracle_used = oracle if oracle is not None else len(passes)
            t = totals[label]
            t["cost"] += spent
            t["oracle_cost"] += sum(costs[:oracle_used])
            premature = False
            if stopped is not None:
                t["fired"] += 1
                if kwargs["rule"] == "recall":
                    premature = recall_after[stopped - 1] < target
                    t["below_target_all"] += recall_after_all[stopped - 1] < target
                else:
                    premature = stopped < len(passes) and not over_budget(stopped)
                if premature:
                    t["premature"] += 1
                    t["missed"] += max(0, found_after[oracle_used - 1] - found_after[stopped - 1])
            if used > oracle_used:
                t["late_cost"] += sum(costs[oracle_used:used])
            row["rules"][label] = {
                "stopped_at": stopped,
                "recall_at_stop": recall_after[used - 1],
                "recall_at_stop_all": recall_after_all[used - 1],
                "premature": premature,
            }
        per_need.append(row)
    summary = [
        {
            "rule": label,
            "kind": kwargs["rule"],
            "needs": len(needs),
            "fired": t["fired"],
            "premature": t["premature"],
            "stops_below_target_all": t["below_target_all"] if kwargs["rule"] == "recall" else None,
            "entities_missed_by_premature_stops": t["missed"],
            "cost": t["cost"],
            "fixed_cost": fixed_cost,
            "saved_vs_fixed": 1.0 - t["cost"] / fixed_cost if fixed_cost else math.nan,
            "oracle_cost": t["oracle_cost"],
            "wasted_vs_oracle": t["late_cost"],
        }
        for (label, kwargs), t in zip(settings, totals.values(), strict=True)
    ]
    return {
        "max_passes": max_passes,
        "target_recall": target,
        "delta": delta,
        "budget": budget,
        "summary": summary,
        "per_need": per_need,
    }


def _forecast(needs: Sequence[_Need], max_passes: int) -> dict[str, Any]:
    """Predicted against realised number of new entities in the next pass."""
    rows: list[tuple[float, float, float, float, bool, bool]] = []
    for need in needs:
        passes = need.passes[:max_passes]
        full = _history(passes)
        cumulative = full.cumulative_observed
        for t in range(2, len(passes)):
            prefix = full.prefix(t)
            try:
                fc = forecast_yield(prefix, 1, level=LEVEL)
            except MissingMassError:
                continue
            actual = float(cumulative[t] - cumulative[t - 1])
            low, high = fc.prediction_interval_next
            rows.append(
                (
                    fc.expected_new[0],
                    actual,
                    fc.lower_next,
                    fc.upper_next,
                    low <= actual <= high,
                    fc.lower_next <= actual <= fc.upper_next,
                )
            )
    if not rows:
        return {"cases": 0}
    arr = np.asarray([r[:4] for r in rows], dtype=np.float64)
    return {
        "cases": len(rows),
        "mean_predicted": float(arr[:, 0].mean()),
        "mean_actual": float(arr[:, 1].mean()),
        "mean_lower_bound": float(arr[:, 2].mean()),
        "mean_upper_bound": float(arr[:, 3].mean()),
        "mean_abs_error": float(np.abs(arr[:, 0] - arr[:, 1]).mean()),
        "prediction_interval_coverage": float(np.mean([r[4] for r in rows])),
        "actual_between_bounds": float(np.mean([r[5] for r in rows])),
        "level": LEVEL,
    }


def run_replay(
    *, smoke: bool = False, seed: int = 20260101, top_k: int = 200, draws: int | None = None
) -> dict[str, Any]:
    """Run the retrieval replay and return a JSON-ready dictionary."""
    started = time.perf_counter()
    n_entities = 1500 if smoke else 6000
    needs = _collect(seed, n_entities, top_k, 3 if smoke else None)
    headline_k = 4
    headline = [_case(n, n.passes[:headline_k], _HEADLINE_METHODS) for n in needs]
    n_draws = draws if draws is not None else (2 if smoke else 10)
    ks = (2, 4) if smoke else (2, 3, 4, 6, 8)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 77]))
    cases: list[dict[str, Any]] = []
    for need in needs:
        for k in ks:
            for _ in range(n_draws):
                chosen = rng.choice(len(need.passes), size=k, replace=False)
                cases.append(_case(need, [need.passes[int(i)] for i in chosen], METHODS_COMPARED))
    max_passes = 4 if smoke else 8
    return {
        "seed": seed,
        "level": LEVEL,
        "top_k": top_k,
        "n_entities": n_entities,
        "n_needs": len(needs),
        "formulations_per_need": len(needs[0].passes) if needs else 0,
        "headline_k": headline_k,
        "headline": headline,
        "draws": n_draws,
        "aggregate": {
            identity: _aggregate(cases, METHODS_COMPARED, identity) for identity in IDENTITIES
        },
        "stopping": _stopping(needs, max_passes),
        "forecast": _forecast(needs, max_passes),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }


# ------------------------------------------------------------------- reporting


def _p(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{100.0 * value:.0f}%"


def _table(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _interval_text(method: dict[str, Any] | None) -> str:
    if method is None:
        return "n/a"
    return f"{_p(method['recall'])} ({_p(method['recall_low'])} to {_p(method['recall_high'])})"


def _headline_block(results: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    hits = {"auto": [0, 0, 0], "chao2": [0, 0, 0]}
    for row in results["headline"]:
        methods = row["methods"]["resolved"]
        disc, full = row["true_recall_discoverable"], row["true_recall_all"]
        for name, counts in hits.items():
            m = methods.get(name)
            if m is None:
                continue
            counts[0] += m["recall_low"] <= disc <= m["recall_high"]
            counts[1] += m["recall_low"] <= full <= m["recall_high"]
            counts[2] += m["recall_low"] > disc
        chapman = methods.get("chapman")
        rows.append(
            [
                row["need"],
                str(row["truth"]),
                str(row["discoverable"]),
                f"{row['found_resolved']} ({row['found_true']})",
                "100%",
                _p(chapman["recall"]) if chapman else "n/a",
                _interval_text(methods.get("chao2")),
                _interval_text(methods.get("auto")),
                _p(disc),
                _p(full),
            ]
        )
    n = len(results["headline"])
    columns = (
        "need",
        "truth",
        "discoverable",
        "found (true)",
        "naive recall",
        "Chapman recall",
        "Chao2 recall (95% interval)",
        "default estimate of recall (95% interval)",
        "true recall, discoverable",
        "true recall, all",
    )
    text = (
        f"First {results['headline_k']} query formulations of each information need as the "
        f"passes (BM25, top {results['top_k']} documents per pass, {results['n_entities']} "
        "entities in the corpus), identities from entity resolution. 'found' is the number of "
        "entities after entity resolution, with the number of distinct true entities in "
        "brackets; naive recall is found over the union of all runs, which is 100% by "
        "construction; 'discoverable' is the number of relevant entities returned by at least "
        f"one of the {results['formulations_per_need']} formulations in the pool. The true "
        "recall over the universe that passes of this kind can reach lies between the last two "
        "columns. The interval of the default estimator contains the discoverable figure for "
        f"{hits['auto'][0]} of {n} needs and the all-entities figure for {hits['auto'][1]}; it "
        "lies entirely above the discoverable figure, overstating recall against both "
        f"references, for {hits['auto'][2]}. For Chao2 the three counts are "
        f"{hits['chao2'][0]}, {hits['chao2'][1]} and {hits['chao2'][2]}."
    )
    return "\n".join([text, "", *_table(columns, rows)])


def _aggregate_block(results: dict[str, Any], identity: str, source: str | None = None) -> str:
    columns = (
        "passes",
        "estimator",
        "cases",
        "mean estimated recall",
        "mean error vs discoverable (points)",
        "mean abs. error vs discoverable",
        "covers discoverable",
        "interval above discoverable",
        "mean error vs all (points)",
        "covers all",
        "interval below all",
    )
    rows = [
        [
            str(row["k"]),
            row["method"],
            str(row["cases"]),
            _p(row["mean_estimated_recall"]),
            f"{100 * row['mean_error_discoverable']:+.1f}",
            f"{100 * row['mean_abs_error_discoverable']:.1f}",
            _p(row["coverage_discoverable"]),
            _p(row["interval_above_discoverable"]),
            f"{100 * row['mean_error_all']:+.1f}",
            _p(row["coverage_all"]),
            _p(row["interval_below_all"]),
        ]
        for row in results["aggregate"][identity]
    ]
    by_k = {row["k"]: row for row in results["aggregate"][identity]}
    truth = "; ".join(
        f"{k} passes: {_p(row['mean_true_recall_discoverable'])} discoverable, "
        f"{_p(row['mean_true_recall_all'])} all"
        for k, row in sorted(by_k.items())
    )
    if source is None:
        source = (
            "identities from entity resolution (what a user of the package gets)"
            if identity == "resolved"
            else "true entity identities (isolates the estimators from entity-resolution errors)"
        )
    text = (
        f"Random subsets of the formulation pool as passes, {source}: {results['draws']} draws "
        f"per information need and number of passes, {results['n_needs']} needs. Errors are "
        "estimated minus true recall in percentage points. 'interval above discoverable' is the "
        "share of cases whose whole interval lies above the higher reference (recall "
        "overstated against both); 'interval below all' is the share whose whole interval lies "
        f"below the lower reference (understated against both). Mean true recall: {truth}."
    )
    return "\n".join([text, "", *_table(columns, rows)])


def _stopping_block(results: dict[str, Any], runs: str = "entity-resolved runs") -> str:
    stopping = results["stopping"]
    columns = (
        "rule",
        "fired (of needs)",
        "premature stops",
        "stops below target vs all entities",
        "entities missed by premature stops",
        "cost",
        "cost of running every pass",
        "saved",
        "oracle cost",
        "cost spent after the oracle would have stopped",
    )
    rows = [
        [
            row["rule"],
            f"{row['fired']} of {row['needs']}",
            str(row["premature"]),
            "n/a" if row["stops_below_target_all"] is None else str(row["stops_below_target_all"]),
            str(row["entities_missed_by_premature_stops"]),
            f"{row['cost']:.0f}",
            f"{row['fixed_cost']:.0f}",
            _p(row["saved_vs_fixed"]),
            f"{row['oracle_cost']:.0f}",
            f"{row['wasted_vs_oracle']:.0f}",
        ]
        for row in stopping["summary"]
    ]
    text = (
        f"Stopping rules replayed over the first {stopping['max_passes']} formulations of "
        f"every need, evaluated after each pass with the default estimator on {runs}. "
        "Cost is the number of documents whose match conditions had to be evaluated "
        f"(top-k per pass). The recall rule targets {stopping['target_recall']:g} with delta "
        f"{stopping['delta']:g}; a stop is premature when the true recall over the "
        "discoverable universe is below the target at that pass, and the next column counts "
        "the stops at which recall over all relevant entities is below the target. The cost "
        f"rule uses a budget of {stopping['budget']:g} evaluated documents per new entity; a "
        "stop is premature when the next pass would in fact have stayed within the budget. "
        "The rules take their first look after three passes. The oracle sees the truth and "
        "stops at the first pass that meets the criterion, from the first pass on (it runs "
        "every pass if none does)."
    )
    return "\n".join([text, "", *_table(columns, rows)])


def _forecast_block(results: dict[str, Any], runs: str = "entity-resolved runs") -> str:
    fc = results["forecast"]
    columns = (
        "mean predicted new entities",
        "mean realised",
        "mean lower bound",
        "mean upper bound",
        "mean abs. error",
        "realised inside the prediction interval",
        "realised between the two bounds",
    )
    row = [
        f"{fc['mean_predicted']:.1f}",
        f"{fc['mean_actual']:.1f}",
        f"{fc['mean_lower_bound']:.1f}",
        f"{fc['mean_upper_bound']:.1f}",
        f"{fc['mean_abs_error']:.1f}",
        _p(fc["prediction_interval_coverage"]),
        _p(fc["actual_between_bounds"]),
    ]
    text = (
        f"Yield forecast for the next pass, {fc['cases']} cases (every need, after 2 to "
        f"{results['stopping']['max_passes'] - 1} passes), {runs}."
    )
    return "\n".join([text, "", *_table(columns, [row])])


def replay_markdown(results: dict[str, Any]) -> dict[str, str]:
    """Markdown tables of the replay, keyed by block name."""
    blocks = {
        "headline": _headline_block(results),
        "aggregate": _aggregate_block(results, "resolved"),
        "aggregate_true_identities": _aggregate_block(results, "true"),
        "stopping": _stopping_block(results),
    }
    if results["forecast"].get("cases"):
        blocks["forecast"] = _forecast_block(results)
    return blocks
