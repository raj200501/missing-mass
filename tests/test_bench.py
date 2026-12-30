"""Smoke tests of the simulation study, the retrieval replay and their reports."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from missing_mass.api import METHODS
from missing_mass.bench import replay as replay_module
from missing_mass.bench import sim as sim_module
from missing_mass.bench.replay import IDENTITIES, METHODS_COMPARED, replay_markdown, run_replay
from missing_mass.bench.report import (
    STUDIES,
    _strict,
    environment,
    render_replay,
    render_simulation,
    run_benchmarks,
)
from missing_mass.bench.sim import (
    ESTIMATORS,
    default_grid,
    run_simulation_study,
    scenario_table,
    simulation_markdown,
    small_grid,
    smoke_grid,
)
from missing_mass.cli import main
from missing_mass.simulate import WorldConfig, simulate_world


@pytest.fixture(scope="module")
def sim_results() -> dict[str, Any]:
    return run_simulation_study(smoke=True)


@pytest.fixture(scope="module")
def replay_results() -> dict[str, Any]:
    return run_replay(smoke=True)


def _without_timing(results: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in results.items() if key != "elapsed_seconds"}


# ------------------------------------------------------------------- simulation


def test_grids_have_the_documented_shape() -> None:
    grid = default_grid()
    assert len(grid) == 5 * 3 * 3 * 2
    assert {s.n_entities for s in grid} == {1000}
    assert {s.rho for s in grid} == {0.0, 0.3, 0.6}
    assert {s.n_runs for s in grid} == {2, 4, 6}
    assert {s.shape for s in grid} == {
        "none",
        "lognormal(0.5)",
        "lognormal(1)",
        "lognormal(1.5)",
        "zipf(1)",
    }
    assert len(small_grid()) == 10
    assert {s.n_entities for s in small_grid()} == {200}
    assert len(smoke_grid()) == 4


def test_simulation_smoke_results_are_complete(sim_results: dict[str, Any]) -> None:
    assert sim_results["estimators"] == list(ESTIMATORS)
    assert sim_results["reps"] == 5
    assert len(sim_results["grid"]) == len(smoke_grid())
    for row in sim_results["grid"]:
        assert 0.0 < row["true_recall"] < 1.0
        assert set(row["estimators"]) == set(ESTIMATORS)
        naive = row["estimators"]["naive"]
        # The naive estimate is the number found: N is always underestimated.
        assert naive["rel_bias"] < 0
        assert naive["coverage"] == 0.0
        assert naive["overstated"] == 1.0
        assert naive["recall_bias"] == pytest.approx(1.0 - row["true_recall"])
        for name, summary in row["estimators"].items():
            if summary["n"] == 0:
                # Estimators that need three runs fail on the two-run scenario.
                assert row["scenario"]["n_runs"] == 2, name
                continue
            assert 0.0 <= summary["coverage"] <= 1.0
            assert 0.0 <= summary["overstated"] <= 1.0 - summary["coverage"] + 1e-12
    assert {row["schedule"] for row in sim_results["sequential"]} == {
        "none",
        "basel",
        "bonferroni",
    }
    for row in sim_results["sequential"]:
        assert 0.0 <= row["false_stop_rate"] <= row["stop_rate"] <= 1.0
        assert row["first_look"] <= row["mean_runs"] <= row["n_runs"]
    assert {row["first_look"] for row in sim_results["sequential"]} == {2, 3}
    assert {row["threshold"] for row in sim_results["resolution"]} >= {"exact keys only", "0.90"}


def test_sequential_block_covers_dependent_passes(sim_results: dict[str, Any]) -> None:
    rows = sim_results["sequential"]
    assert {row["dependence"] for row in rows} == {"none", "pairs", "all passes"}
    assert {row["rho"] for row in rows} == {0.0, 0.3, 0.6}
    for row in rows:
        assert (row["rho"] == 0.0) == (row["dependence"] == "none")
        assert ("rho" in row["world"]) == (row["rho"] > 0.0)
    # The worlds are what their labels say.
    assert sim_module._sequence_config("none", 5).rho == 0.0
    pairs = sim_module._sequence_config("none, rho 0.6 in pairs", 5)
    assert (pairs.rho, pairs.run_groups) == (0.6, (0, 0, 1, 1, 2))
    everything = sim_module._sequence_config("lognormal(1), rho 0.6 all passes", 5)
    assert (everything.rho, everything.run_groups) == (0.6, (0, 0, 0, 0, 0))
    assert everything.heterogeneity == "lognormal"
    # Every world has a random stream of its own.
    streams = [stream for _, _, _, stream in sim_module._SEQUENCE_WORLDS.values()]
    assert len(set(streams)) == len(streams)
    assert {world for world, _, _ in sim_module._SEQUENCE_ROWS} == set(sim_module._SEQUENCE_WORLDS)


def test_the_sequential_correction_never_stops_earlier(sim_results: dict[str, Any]) -> None:
    # Rows of one world and estimator share their simulated sequences, so the
    # comparison between schedules is exact, not statistical.
    rows = sim_results["sequential"]
    keys = {(r["world"], r["estimator"], r["first_look"]) for r in rows}
    for key in keys:
        by = {
            r["schedule"]: r for r in rows if (r["world"], r["estimator"], r["first_look"]) == key
        }
        assert by["basel"]["stop_rate"] <= by["none"]["stop_rate"]
        assert by["bonferroni"]["stop_rate"] <= by["none"]["stop_rate"]
        assert by["basel"]["mean_runs"] >= by["none"]["mean_runs"]
        assert by["basel"]["false_stop_rate"] <= by["none"]["false_stop_rate"]


def test_simulation_results_do_not_depend_on_the_number_of_processes() -> None:
    one = run_simulation_study(smoke=True, reps=2, seed=11)
    three = run_simulation_study(smoke=True, reps=2, seed=11, jobs=3)
    assert one["jobs"] == 1
    assert three["jobs"] == 3
    for key in ("grid", "small", "resolution", "sequential", "reps", "seed", "estimators"):
        assert one[key] == three[key], key
    with pytest.raises(ValueError, match="jobs"):
        run_simulation_study(smoke=True, jobs=0)


def test_jobs_are_recorded_in_the_command_and_the_report(tmp_path: Path) -> None:
    messages: list[str] = []
    out = run_benchmarks(
        "sim", smoke=True, output_dir=tmp_path, reps=1, jobs=2, log=messages.append
    )
    stored = json.loads((tmp_path / "sim" / "results.json").read_text())
    assert stored["command"] == "missing-mass bench sim --smoke --reps 1 --jobs 2"
    assert stored["jobs"] == 2 == out["sim"]["jobs"]
    report = (tmp_path / "sim" / "RESULTS.md").read_text()
    assert "logical CPUs, 2 processes" in report
    single = run_benchmarks("sim", smoke=True, output_dir=tmp_path / "single", reps=1, log=print)
    assert single["sim"]["command"] == "missing-mass bench sim --smoke --reps 1"
    assert "logical CPUs, one process" in (tmp_path / "single" / "sim" / "RESULTS.md").read_text()
    with pytest.raises(ValueError, match="--jobs applies"):
        run_benchmarks("replay", smoke=True, jobs=2)
    with pytest.raises(ValueError, match="jobs must be"):
        run_benchmarks("sim", smoke=True, jobs=0)


def test_command_line_accepts_jobs_for_the_simulation_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["bench", "sim", "--smoke", "--reps", "1", "--jobs", "2"]) == 0
    out = capsys.readouterr().out
    assert "`missing-mass bench sim --smoke --reps 1 --jobs 2`" in out
    assert "2 processes" in out
    assert main(["bench", "replay", "--smoke", "--jobs", "2"]) == 2
    captured = capsys.readouterr()
    assert captured.err.count("\n") == 1
    assert "--jobs applies to 'bench sim'" in captured.err
    assert main(["bench", "sim", "--smoke", "--jobs", "0"]) == 2
    assert "jobs must be a positive integer" in capsys.readouterr().err


def test_simulation_is_deterministic_for_a_seed() -> None:
    first = run_simulation_study(smoke=True, reps=1, seed=3)
    second = run_simulation_study(smoke=True, reps=1, seed=3)
    other = run_simulation_study(smoke=True, reps=1, seed=4)
    assert _without_timing(first) == _without_timing(second)
    assert _without_timing(first)["grid"] != _without_timing(other)["grid"]


def test_simulation_report_blocks(sim_results: dict[str, Any]) -> None:
    blocks = simulation_markdown(sim_results)
    assert set(blocks) >= {"recall", "heterogeneity", "resolution", "sequential"}
    recall = blocks["recall"]
    assert "| naive | " in recall
    assert "interval overstates recall" in recall
    for name in ESTIMATORS:
        assert f"| {name} | " in recall
    table = scenario_table(sim_results)
    assert len(table.splitlines()) == 2 + len(sim_results["grid"])
    text = render_simulation({**sim_results, "environment": environment()}, "the command")
    assert text.startswith("# Simulation study")
    assert "Generated by `the command`" in text
    assert "## Every scenario" in text


def test_fit_once_reuses_the_fit_for_other_levels() -> None:
    world = simulate_world(
        WorldConfig(n_entities=300, n_runs=4, mean_detection=0.3), np.random.default_rng(5)
    )
    history = world.history()
    for name in ("chao2", "loglinear"):
        calls: list[float] = []

        def counted(h: Any, level: float, name: str = name, calls: list[float] = calls) -> Any:
            calls.append(level)
            return METHODS[name](h, level)

        cached = sim_module._FitOnce(counted)
        first = cached(history, 0.95)
        again = cached(history, 0.99)
        fresh = METHODS[name](history, 0.99)
        assert calls == [0.95]
        assert first.level == 0.95
        assert again.level == 0.99
        assert again.n_hat == pytest.approx(fresh.n_hat)
        assert again.ci_low == pytest.approx(fresh.ci_low)
        assert again.ci_high == pytest.approx(fresh.ci_high)
        # A different prefix is a different fit.
        cached(history.prefix(3), 0.9)
        assert calls == [0.95, 0.9]


# ----------------------------------------------------------------------- replay


def test_replay_smoke_results_are_consistent(replay_results: dict[str, Any]) -> None:
    assert replay_results["n_needs"] == 3
    assert replay_results["formulations_per_need"] >= 8
    assert len(replay_results["headline"]) == 3
    for row in replay_results["headline"]:
        assert row["k"] == replay_results["headline_k"]
        assert row["found_true"] <= row["discoverable"] <= row["truth"]
        # Recall over all relevant entities can never exceed recall over the
        # entities some formulation returns.
        assert row["true_recall_all"] <= row["true_recall_discoverable"] <= 1.0
        assert set(row["methods"]) == set(IDENTITIES)
        for identity in IDENTITIES:
            methods = row["methods"][identity]
            assert methods["naive"]["recall"] == 1.0
            auto = methods["auto"]
            assert 0.0 <= auto["recall_low"] <= auto["recall"] <= auto["recall_high"] <= 1.0
        # True identities never give more entities than resolution, which can only
        # fail to merge two names of one entity or merge two entities.
        assert row["found_resolved"] >= 1
    assert set(replay_results["aggregate"]) == set(IDENTITIES)
    for identity in IDENTITIES:
        rows = replay_results["aggregate"][identity]
        assert {r["method"] for r in rows} <= set(METHODS_COMPARED)
        for r in rows:
            assert r["mean_true_recall_all"] <= r["mean_true_recall_discoverable"]
            shares = (
                r["coverage_discoverable"],
                r["coverage_all"],
                r["interval_above_discoverable"],
                r["interval_below_all"],
                r["consistent_with_bracket"],
            )
            assert all(0.0 <= share <= 1.0 for share in shares)
            total = (
                r["interval_above_discoverable"]
                + r["interval_below_all"]
                + r["consistent_with_bracket"]
            )
            assert total == pytest.approx(1.0)
            assert r["mean_error_all"] >= r["mean_error_discoverable"] - 1e-12


def test_replay_stopping_summary_is_coherent(replay_results: dict[str, Any]) -> None:
    stopping = replay_results["stopping"]
    assert len(stopping["summary"]) == 4
    for row in stopping["summary"]:
        assert 0 <= row["premature"] <= row["fired"] <= row["needs"]
        assert row["cost"] <= row["fixed_cost"]
        assert row["saved_vs_fixed"] == pytest.approx(1.0 - row["cost"] / row["fixed_cost"])
        assert row["wasted_vs_oracle"] >= 0
        if row["kind"] == "cost":
            assert row["stops_below_target_all"] is None
        else:
            assert 0 <= row["stops_below_target_all"] <= row["fired"]
    by_rule = {row["rule"]: row for row in stopping["summary"]}
    corrected = by_rule["recall >= 0.8, corrected (basel)"]
    uncorrected = by_rule["recall >= 0.8, uncorrected"]
    assert corrected["fired"] <= uncorrected["fired"]
    assert corrected["cost"] >= uncorrected["cost"]
    for need in stopping["per_need"]:
        assert need["recall_after"] == sorted(need["recall_after"])
        assert sum(need["new_per_pass"]) == round(need["recall_after"][-1] * need["discoverable"])
        assert all(
            a <= d + 1e-12
            for a, d in zip(need["recall_after_all"], need["recall_after"], strict=True)
        )


def test_replay_is_deterministic_for_a_seed(replay_results: dict[str, Any]) -> None:
    again = run_replay(smoke=True)
    assert _without_timing(again) == _without_timing(replay_results)


def test_replay_report_blocks(replay_results: dict[str, Any]) -> None:
    blocks = replay_markdown(replay_results)
    assert list(blocks) == [
        "headline",
        "aggregate",
        "aggregate_true_identities",
        "stopping",
        "forecast",
    ]
    assert "Chao2 recall (95% interval)" in blocks["headline"]
    assert "true entity identities" in blocks["aggregate_true_identities"]
    assert "identities from entity resolution" in blocks["aggregate"]
    text = render_replay({**replay_results, "environment": environment()}, "the command")
    assert text.startswith("# Retrieval replay")
    assert "## The same subsets with true entity identities" in text


def test_true_and_resolved_histories_describe_the_same_passes() -> None:
    needs = replay_module._collect(20260101, 1500, 200, 1)
    passes = needs[0].passes[:3]
    resolved = replay_module._history(passes)
    true = replay_module._true_history(passes)
    assert resolved.run_ids == true.run_ids == ("pass1", "pass2", "pass3")
    assert resolved.costs is not None
    assert true.costs is not None
    assert list(resolved.costs) == list(true.costs)
    assert true.n_observed == len(replay_module._found(passes))
    assert [int(n) for n in true.run_sizes] == [len(set(p.entity_ids)) for p in passes]


# ----------------------------------------------------------------------- report


def test_environment_describes_the_run() -> None:
    env = environment()
    assert set(env) == {
        "date_utc",
        "cpu",
        "cpu_count",
        "platform",
        "python",
        "numpy",
        "scipy",
        "missing_mass",
    }
    assert env["date_utc"].endswith("UTC")
    assert env["numpy"] == np.__version__


def test_strict_json_replaces_non_finite_numbers() -> None:
    value = {"a": math.nan, "b": [1.0, math.inf, {"c": -math.inf}], "d": (2, "x"), "e": None}
    assert _strict(value) == {"a": None, "b": [1.0, None, {"c": None}], "d": [2, "x"], "e": None}


def test_run_benchmarks_validates_its_arguments() -> None:
    with pytest.raises(ValueError, match="unknown benchmark"):
        run_benchmarks("everything", smoke=True)
    with pytest.raises(ValueError, match="reps"):
        run_benchmarks("sim", smoke=True, reps=0)
    assert STUDIES == ("sim", "replay")


def test_run_benchmarks_writes_strict_json_and_a_report(tmp_path: Path) -> None:
    messages: list[str] = []
    out = run_benchmarks(
        "replay", smoke=True, output_dir=tmp_path, reps=1, seed=5, log=messages.append
    )
    assert set(out) == {"replay"}
    directory = tmp_path / "replay"
    assert sorted(p.name for p in directory.iterdir()) == ["RESULTS.md", "results.json"]

    def reject(token: str) -> float:
        raise AssertionError(f"non-finite number {token} in results.json")

    stored = json.loads((directory / "results.json").read_text(), parse_constant=reject)
    assert stored["command"] == "missing-mass bench replay --smoke --reps 1 --seed 5"
    assert stored["smoke"] is True
    assert stored["seed"] == 5
    assert stored["draws"] == 1
    assert stored["environment"]["missing_mass"]
    report = (directory / "RESULTS.md").read_text()
    assert "`missing-mass bench replay --smoke --reps 1 --seed 5`" in report
    assert any(message.startswith("wrote ") for message in messages)


def test_smoke_run_without_a_directory_only_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    messages: list[str] = []
    run_benchmarks("replay", smoke=True, reps=1, log=messages.append)
    assert list(tmp_path.iterdir()) == []
    assert any("# Retrieval replay" in message for message in messages)
