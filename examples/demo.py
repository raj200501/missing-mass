"""Offline demo: estimate recall without a gold set, then check it against the truth.

Run from the repository root:

    python examples/demo.py

The script uses the four example passes in ``examples/runs`` (a simulated
closed world of 400 entities, so the true recall is known) and then repeats
the exercise on freshly simulated worlds.  Everything is local and seeded; it
finishes in a few seconds.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from missing_mass import diagnose, estimate, forecast, should_stop
from missing_mass.io import load_runs
from missing_mass.resolution import resolve
from missing_mass.simulate import WorldConfig, simulate_world

RUNS = Path(__file__).parent / "runs"


def pct(value: float) -> str:
    return f"{100 * value:5.1f}%"


def main() -> None:
    started = time.perf_counter()
    truth = json.loads((RUNS / "truth.json").read_text(encoding="utf-8"))
    loaded = load_runs(sorted(RUNS.glob("pass*.jsonl")))
    history = resolve(loaded.runs).history

    print("1. Four passes over a world of 400 entities")
    print(f"   records {loaded.n_records}, distinct entities after resolution {history.n_observed}")
    print(f"   true recall of the four passes together: {pct(truth['true_recall'])}")
    print()
    print(f"   {'estimator':<34}{'N':>8}{'recall':>9}   95% interval for recall")
    for method, label in (
        ("naive", "naive (found / union of runs)"),
        ("chapman", "Chapman (two pooled samples)"),
        ("chao2", "Chao2 lower bound"),
        ("auto", "default (log-linear, averaged)"),
    ):
        result = estimate(history, method)
        low, high = result.recall_ci
        print(
            f"   {label:<34}{result.n_hat:>8.1f}{pct(result.recall):>9}   {pct(low)} to {pct(high)}"
        )
    print()

    report = diagnose(history)
    print("2. Diagnostics")
    print(
        f"   heterogeneity: {report.heterogeneity.verdict} (p = {report.heterogeneity.p_value:.2g})"
    )
    pairs = ", ".join(f"{p.run_a}/{p.run_b}" for p in report.dependent_pairs) or "none"
    print(f"   dependent pairs of runs: {pairs}")
    print(f"   estimators with a violated assumption: {', '.join(report.violated())}")
    print()

    yield_forecast = forecast(history, horizon=2)
    low, high = yield_forecast.prediction_interval_next
    print("3. Yield forecast")
    print(
        f"   next pass: {yield_forecast.expected_new[0]:.1f} new entities expected "
        f"(95% prediction interval {low} to {high}), "
        f"{yield_forecast.cost_per_new:.3f} cost units per new entity"
    )
    print(f"   the pass after that: {yield_forecast.expected_new[1]:.1f}")
    print()

    print("4. Stopping rules")
    recall_rule = should_stop(history, rule="recall", target_recall=0.8, delta=0.05)
    cost_rule = should_stop(history, rule="cost", budget=0.25, delta=None)
    print(f"   recall >= 80% with 95% confidence: {recall_rule.message}")
    print(f"   at most 0.25 cost units per new entity: {cost_rule.message}")
    print()

    print("5. Fresh worlds with a known answer (1000 entities, 5 passes, unequal discoverability)")
    print(f"   {'seed':>6}{'found':>8}{'true recall':>14}{'estimated':>12}   95% interval")
    covered = 0
    seeds = range(1, 9)
    for seed in seeds:
        config = WorldConfig(n_entities=1000, n_runs=5, sigma=1.0, mean_detection=0.2, rho=0.3)
        world = simulate_world(config, np.random.default_rng(seed))
        result = estimate(world.history())
        low, high = result.recall_ci
        covered += low <= world.true_recall <= high
        print(
            f"   {seed:>6}{world.n_found:>8}{pct(world.true_recall):>14}{pct(result.recall):>12}"
            f"   {pct(low)} to {pct(high)}"
        )
    print(f"   the interval contains the true recall in {covered} of {len(seeds)} worlds")
    print()
    print(f"done in {time.perf_counter() - started:.1f} s")


if __name__ == "__main__":
    main()
