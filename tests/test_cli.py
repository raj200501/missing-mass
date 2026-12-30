"""End-to-end tests of the command-line interface."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from missing_mass.cli import main

EXAMPLES = sorted(
    str(p) for p in (Path(__file__).parent.parent / "examples" / "runs").glob("*.jsonl")
)


def _write(path: Path, rows: list[dict[str, object]]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_estimate_on_example_runs_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert len(EXAMPLES) == 4
    assert main(["estimate", *EXAMPLES]) == 0
    out = capsys.readouterr().out
    assert "4 runs, 225 distinct entities" in out
    assert "estimated total N" in out
    assert "discoverable universe" in out


def test_estimate_json_output_is_parseable(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["estimate", *EXAMPLES, "--method", "chao2", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    est = payload["estimate"]
    assert est["method"] == "chao2"
    assert est["n_observed"] == 225
    assert est["ci"][0] <= est["n_hat"] <= est["ci"][1]
    assert 0 < est["recall_ci"][0] <= est["recall"] <= est["recall_ci"][1] <= 1
    assert payload["input"]["n_runs"] == 4
    assert payload["input"]["costs"] == [2.5, 2.5, 2.5, 2.5]


def test_estimate_long_layout_and_bootstrap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [{"run": "a", "id": str(i)} for i in range(40)]
    rows += [{"run": "b", "id": str(i)} for i in range(20, 70)]
    rows += [{"run": "c", "id": str(i)} for i in range(10, 50)]
    path = _write(tmp_path / "runs.jsonl", rows)
    assert main(["estimate", path, "--method", "chao2", "--bootstrap", "50", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["estimate"]["interval_method"] == "bootstrap"
    assert payload["estimate"]["n_observed"] == 70


def test_single_run_fails_with_a_clear_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "only.jsonl", [{"name": "Acme"}, {"name": "Globex"}])
    assert main(["estimate", path]) == 2
    err = capsys.readouterr().err
    assert "single run" in err


def test_missing_file_fails_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["estimate", "/nonexistent/runs.jsonl"]) == 2
    assert "missing-mass:" in capsys.readouterr().err


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0
    assert capsys.readouterr().out.startswith("missing-mass ")


def test_estimate_all_lists_every_estimator(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["estimate", *EXAMPLES, "--all"]) == 0
    out = capsys.readouterr().out
    assert "weighted average of" in out
    for name in ("naive", "chapman", "chao2", "ice", "loglinear-heterogeneity"):
        assert f"\n  {name} " in out
    assert main(["estimate", *EXAMPLES, "--all", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    table = payload["all_estimators"]
    assert table["naive"]["recall"] == 1.0
    assert table["chao2"]["n_hat"] > 225
    assert payload["estimate"]["details"]["averaged"] is True


def test_estimate_error_is_reported_as_json_when_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path / "only.jsonl", [{"name": "Acme"}])
    assert main(["estimate", path, "--json"]) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["type"] == "InsufficientDataError"
    assert "missing-mass:" in captured.err


# ------------------------------------------------------------------ diagnose


def test_diagnose_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["diagnose", *EXAMPLES]) == 0
    out = capsys.readouterr().out
    assert "heterogeneity (do entities differ" in out
    assert "pass1 ~ pass2" in out
    assert "estimator assumptions on this input" in out
    assert "guidance for designing passes" in out
    assert main(["diagnose", *EXAMPLES, "--json", "--alpha", "0.01"]) == 0
    payload = json.loads(capsys.readouterr().out)
    report = payload["diagnostics"]
    assert report["n_runs"] == 4
    assert len(report["pairs"]) == 6
    assert report["heterogeneity"]["testable"] is True
    assert {check["method"] for check in report["assumptions"]} >= {"chapman", "loglinear"}
    assert payload["input"]["n_observed"] == 225


def test_diagnose_rejects_a_bad_alpha(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["diagnose", *EXAMPLES, "--alpha", "2"]) == 2
    assert "alpha" in capsys.readouterr().err


# ------------------------------------------------------------------ forecast


def test_forecast_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["forecast", *EXAMPLES, "--horizon", "3"]) == 0
    out = capsys.readouterr().out
    assert "yield forecast for the next 3 run(s) after 4 runs and 225 entities" in out
    assert "prediction interval" in out
    assert "per expected new entity" in out
    assert "valid range" in out
    assert main(["forecast", *EXAMPLES, "--horizon", "3", "--json", "--next-cost", "10"]) == 0
    fc = json.loads(capsys.readouterr().out)["forecast"]
    assert len(fc["expected_new"]) == 3
    assert fc["expected_new"][0] > fc["expected_new"][1] > fc["expected_new"][2] > 0
    assert fc["cumulative_new"][-1] == pytest.approx(sum(fc["expected_new"]))
    assert fc["cost_next"] == 10
    assert fc["cost_per_new"] == pytest.approx(10 / fc["expected_new"][0])


def test_forecast_refuses_a_long_horizon_unless_allowed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["forecast", *EXAMPLES, "--horizon", "20"]) == 2
    assert "horizon" in capsys.readouterr().err
    assert main(["forecast", *EXAMPLES, "--horizon", "20", "--allow-long-horizon"]) == 0
    assert "warning:" in capsys.readouterr().out


def test_forecast_with_an_estimator_is_consistent_with_its_unseen_count(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["forecast", *EXAMPLES, "--method", "chao2", "--json"]) == 0
    fc = json.loads(capsys.readouterr().out)["forecast"]
    assert fc["method"] == "plugin"
    assert main(["estimate", *EXAMPLES, "--method", "chao2", "--json"]) == 0
    unseen = json.loads(capsys.readouterr().out)["estimate"]["unseen"]
    assert 0 < fc["expected_new"][0] < unseen


# ---------------------------------------------------------------------- stop


def test_stop_recall_rule_reports_every_look(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["stop", *EXAMPLES, "--rule", "recall", "--target-recall", "0.8"]) == 0
    out = capsys.readouterr().out
    assert "rule: recall; estimator auto; total error probability 0.05" in out
    assert "CONTINUE after run 4:" in out
    assert "discoverable universe" in out
    # The first look comes after three runs.
    looks = [line.split()[0] for line in out.splitlines() if line.strip().endswith("continue")]
    assert looks == ["3", "4"]


def test_stop_exit_code_follows_the_decision(capsys: pytest.CaptureFixture[str]) -> None:
    base = ["stop", *EXAMPLES, "--rule", "recall", "--exit-code", "--json"]
    assert main([*base, "--target-recall", "0.8"]) == 1
    decision = json.loads(capsys.readouterr().out)["decision"]
    assert decision["stop"] is False
    assert [look["run_index"] for look in decision["looks"]] == [3, 4]
    assert main([*base, "--target-recall", "0.1"]) == 0
    decision = json.loads(capsys.readouterr().out)["decision"]
    assert decision["stop"] is True
    first = next(look for look in decision["looks"] if look["recall_lower"] >= 0.1)
    assert decision["stopped_at"] == first["run_index"]
    assert all(look["stop"] == (look["recall_lower"] >= 0.1) for look in decision["looks"])


def test_stop_cost_rule_point_and_confident(capsys: pytest.CaptureFixture[str]) -> None:
    base = ["stop", *EXAMPLES, "--rule", "cost", "--json"]
    assert main([*base, "--budget", "0.11", "--point"]) == 0
    point = json.loads(capsys.readouterr().out)["decision"]
    assert point["delta"] is None
    assert point["stop"] is True
    assert main([*base, "--budget", "0.11"]) == 0
    confident = json.loads(capsys.readouterr().out)["decision"]
    assert confident["delta"] == 0.05
    # The confident version needs the upper limit of the yield to be within budget.
    assert confident["stop"] is False
    assert main([*base, "--budget", "1000"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"]["stop"] is False


def test_stop_needs_the_parameter_of_its_rule(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["stop", *EXAMPLES, "--rule", "recall"]) == 2
    assert "--rule recall needs --target-recall" in capsys.readouterr().err
    assert main(["stop", *EXAMPLES, "--rule", "cost"]) == 2
    assert "--rule cost needs --budget" in capsys.readouterr().err


def test_stop_with_two_runs_makes_no_look_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    two = EXAMPLES[:2]
    assert main(["stop", *two, "--rule", "recall", "--target-recall", "0.5", "--exit-code"]) == 1
    assert "needs at least 3 runs" in capsys.readouterr().out
    forced = ["stop", *two, "--rule", "recall", "--target-recall", "0.5", "--min-runs", "2"]
    assert main([*forced, "--exit-code"]) == 0
    assert "STOP:" in capsys.readouterr().out


# ------------------------------------------------------------------- resolve


def test_resolve_text_sensitivity_and_explain(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["resolve", *EXAMPLES, "--sensitivity", "--limit", "3"]) == 0
    out = capsys.readouterr().out
    assert "4 runs, 417 records -> 225 entities" in out
    assert "entities (first 3 of 225):" in out
    assert "sensitivity of the estimate to the merge threshold" in out
    rows = out.split("sensitivity of the estimate")[1].splitlines()[2:]
    assert [row.split()[0] for row in rows] == ["exact", "0.95", "0.90", "0.85", "0.80", "0.70"]
    # More merging never increases the number of entities.
    counts = [int(row.replace("exact only", "exact").split()[1]) for row in rows]
    assert counts == sorted(counts, reverse=True)

    key = "domain:highland-works.example"
    assert main(["resolve", *EXAMPLES, "--limit", "0", "--explain", key]) == 0
    explained = capsys.readouterr().out
    assert "Highland Works" in explained
    assert "same domain key" in explained
    assert main(["resolve", *EXAMPLES, "--explain", "no-such-key"]) == 2
    assert "unknown entity key" in capsys.readouterr().err


def test_resolve_json_and_output_round_trip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_path = tmp_path / "resolved.jsonl"
    assert main(["resolve", *EXAMPLES, "--json", "--sensitivity", "--output", str(out_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stats"]["n_entities"] == 225
    assert len(payload["entities"]) == 225
    assert payload["sensitivity"][0]["threshold"] is None
    assert len(payload["sensitivity"]) == 6
    # The resolved runs carry entity keys as ids, so estimating on them needs no
    # further resolution and gives the same answer as the original runs.
    assert main(["estimate", str(out_path), "--json", "--no-fuzzy"]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert main(["estimate", *EXAMPLES, "--json"]) == 0
    original = json.loads(capsys.readouterr().out)
    assert resolved["input"]["n_observed"] == 225
    assert resolved["estimate"]["n_hat"] == pytest.approx(original["estimate"]["n_hat"])
    assert resolved["input"]["costs"] == original["input"]["costs"]


def test_no_fuzzy_and_threshold_change_the_entity_count(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["resolve", *EXAMPLES, "--json", "--no-fuzzy"]) == 0
    exact = json.loads(capsys.readouterr().out)["stats"]
    assert exact["n_fuzzy_merges"] == 0
    assert exact["n_entities"] == 235
    assert main(["resolve", *EXAMPLES, "--json", "--threshold", "0.7"]) == 0
    loose = json.loads(capsys.readouterr().out)["stats"]
    assert loose["n_entities"] < 225


# ------------------------------------------------------------------ simulate


def test_simulate_is_deterministic_and_feeds_estimate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "simulate",
        "--entities", "300",
        "--runs", "3",
        "--detection", "0.3",
        "--heterogeneity", "none",
        "--seed", "11",
    ]  # fmt: skip
    first, second = tmp_path / "a", tmp_path / "b"
    assert main([*args, "--output-dir", str(first)]) == 0
    text = capsys.readouterr().out
    assert "simulated world: 300 entities, 3 runs" in text
    assert main([*args, "--output-dir", str(second), "--json"]) == 0
    truth = json.loads(capsys.readouterr().out)
    names = ["run1.jsonl", "run2.jsonl", "run3.jsonl", "truth.json"]
    assert sorted(p.name for p in first.iterdir()) == names
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert truth["files"] == names[:3]
    assert truth["n_entities"] == 300
    assert truth["true_recall"] == pytest.approx(truth["n_found"] / 300)
    assert truth["true_recall_after_each_run"][-1] == pytest.approx(truth["true_recall"])
    assert json.loads((first / "truth.json").read_text()) == truth

    runs = [str(first / name) for name in names[:3]]
    assert main(["estimate", *runs, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["input"]["n_observed"] == truth["n_found"]
    low, high = payload["estimate"]["ci"]
    assert low <= 300 <= high

    assert main([*args, "--output-dir", str(tmp_path / "c"), "--seed", "12", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["n_found"] != truth["n_found"]


def test_simulate_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "world"
    args = [
        "simulate",
        "--output-dir", str(target),
        "--entities", "50",
        "--runs", "2",
        "--prefix", "sweep",
        "--include-ids",
        "--no-truth",
        "--cost", "4",
        "--duplicate-rate", "0.5",
    ]  # fmt: skip
    assert main(args) == 0
    capsys.readouterr()
    assert sorted(p.name for p in target.iterdir()) == ["sweep1.jsonl", "sweep2.jsonl"]
    lines = (target / "sweep1.jsonl").read_text().splitlines()
    assert json.loads(lines[0]) == {"run_cost": 4.0}
    assert all("id" in json.loads(line) for line in lines[1:])


def test_simulate_rejects_an_impossible_world(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["simulate", "--output-dir", str(tmp_path / "x"), "--detection", "1.5"]) == 2
    assert "missing-mass:" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


# --------------------------------------------------------------------- bench


def test_bench_smoke_prints_tables_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["bench", "replay", "--smoke"]) == 0
    out = capsys.readouterr().out
    assert "# Retrieval replay" in out
    assert "Generated by `missing-mass bench replay --smoke`" in out
    assert "## Stopping rules" in out
    assert list(tmp_path.iterdir()) == []


def test_bench_smoke_writes_results_when_given_a_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "out"
    assert main(["bench", "sim", "--smoke", "--reps", "2", "--output-dir", str(target)]) == 0
    out = capsys.readouterr().out
    assert f"wrote {target / 'sim' / 'results.json'}" in out
    results = json.loads((target / "sim" / "results.json").read_text())
    assert results["smoke"] is True
    assert results["reps"] == 2
    assert results["command"] == "missing-mass bench sim --smoke --reps 2"
    report = (target / "sim" / "RESULTS.md").read_text()
    assert report.startswith("# Simulation study")
    assert "## Sequential stopping" in report
    assert not (target / "replay").exists()


def test_bench_rejects_bad_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["bench", "sim", "--smoke", "--reps", "0"]) == 2
    assert "reps" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["bench", "everything"])


def test_a_reader_that_stops_early_is_not_reported_as_bad_input() -> None:
    # What `missing-mass estimate ... | head` does once head has seen enough:
    # the reading end of the pipe is closed while the command still writes.
    code = "import sys; from missing_mass.cli import main; sys.exit(main())"
    for arguments in (
        ["estimate", *EXAMPLES, "--all"],
        ["resolve", *EXAMPLES, "--sensitivity"],
        ["estimate", *EXAMPLES, "--json"],
    ):
        process = subprocess.Popen(
            [sys.executable, "-c", code, *arguments],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert process.stdout is not None
        assert process.stderr is not None
        process.stdout.close()
        errors = process.stderr.read().decode()
        status = process.wait(timeout=300)
        process.stderr.close()
        # No complaint, and the status a shell reports for a command that
        # stopped because nobody was reading (128 + SIGPIPE), not 2.
        assert errors == "", arguments
        assert status == 141, arguments


FIXTURES = Path(__file__).resolve().parent / "fixtures"
PER_RUN = [str(FIXTURES / "per_run" / f"run{t}.jsonl") for t in (1, 2, 3)]
FINDALL = [str(FIXTURES / f"findall_run_{letter}.json") for letter in "abc"]
INPUT_COMMANDS = [
    ["estimate"],
    ["diagnose"],
    ["forecast"],
    ["stop", "--rule", "recall", "--target-recall", "0.8"],
    ["resolve"],
]


def test_layout_option_on_every_command_that_reads_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    long_file = str(FIXTURES / "long.jsonl")
    for command in [*INPUT_COMMANDS, ["report", "-o", str(tmp_path / "r.html")]]:
        # One file with a run field per record: four runs under "long" and
        # under "auto", one run when the file is declared to be a single run.
        for layout, n_runs in (("long", "4 runs"), ("auto", "4 runs"), ("per-run", "1 run")):
            assert main([*command, long_file, "--layout", layout]) in (0, 2), (command, layout)
            captured = capsys.readouterr()
            if command[0] in ("estimate", "resolve", "report", "stop"):
                assert n_runs in captured.out, (command, layout)
        # One file per run under "per-run" and "auto".
        for layout in ("per-run", "auto"):
            assert main([*command, *PER_RUN, "--layout", layout]) == 0, (command, layout)
            capsys.readouterr()


def test_adapter_option_on_every_command_that_reads_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for command in [*INPUT_COMMANDS, ["report", "-o", str(tmp_path / "r.html")]]:
        assert main([*command, *FINDALL, "--adapter", "findall"]) == 0, command
        out = capsys.readouterr().out
        if command[0] in ("estimate", "resolve", "report"):
            assert "3 runs" in out, command
        assert main([*command, *PER_RUN, "--adapter", "generic"]) == 0, command
        capsys.readouterr()
    assert main(["estimate", *FINDALL, "--adapter", "findall", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["input"]["n_runs"] == 3
    assert payload["input"]["skipped_records"] == 0


def test_strict_option_on_every_command_that_reads_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    malformed = str(FIXTURES / "malformed.jsonl")
    for command in [*INPUT_COMMANDS, ["report", "-o", str(tmp_path / "r.html")]]:
        # Clean input: --strict changes nothing.
        assert main([*command, *PER_RUN]) == 0, command
        lenient = capsys.readouterr().out
        assert main([*command, *PER_RUN, "--strict"]) == 0, command
        assert capsys.readouterr().out == lenient, command
        # Malformed input: lenient reading skips and says so, strict reading
        # stops at the first malformed line and names the file and the line.
        assert main([*command, malformed, PER_RUN[1], "--strict"]) == 2, command
        err = capsys.readouterr().err
        assert err.strip() == (
            f"missing-mass: {malformed}:2: invalid JSON: Expecting value (column 35)"
        ), command
        assert main([*command, malformed, PER_RUN[1]]) in (0, 2), command
        captured = capsys.readouterr()
        if command[0] in ("estimate", "resolve"):
            assert "skipped 8 malformed record(s)" in captured.out, command


def test_text_output_is_at_most_88_columns_wide(capsys: pytest.CaptureFixture[str]) -> None:
    # Wider lines are cut off in a code block on a repository page and wrap
    # badly in a terminal; long sentences are folded, tables are narrower.
    commands = [
        ["estimate"],
        ["estimate", "--all"],
        ["diagnose"],
        ["forecast", "--horizon", "3"],
        ["forecast", "--horizon", "9", "--allow-long-horizon"],
        ["stop", "--rule", "recall", "--target-recall", "0.8"],
        ["stop", "--rule", "recall", "--target-recall", "0.3"],
        ["stop", "--rule", "cost", "--budget", "0.1"],
        ["stop", "--rule", "cost", "--budget", "0.1", "--point"],
        ["resolve"],
        ["resolve", "--sensitivity"],
    ]
    for command in commands:
        assert main([*command, *EXAMPLES]) in (0, 1), command
        lines = capsys.readouterr().out.splitlines()
        assert lines, command
        assert max(len(line) for line in lines) <= 88, command
    # Folding breaks at spaces only and keeps every word.
    assert main(["estimate", *EXAMPLES]) == 0
    folded = " ".join(capsys.readouterr().out.split())
    assert "Entities that no pass can ever reach are invisible to every estimator" in folded


def test_options_of_forecast_stop_and_simulate_that_change_the_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # forecast --next-size: a smaller pass than the past ones adds less.
    assert main(["forecast", *EXAMPLES]) == 0
    assert "next run: 20.5 new entities expected" in capsys.readouterr().out
    assert main(["forecast", *EXAMPLES, "--next-size", "50"]) == 0
    assert "next run: 10.6 new entities expected" in capsys.readouterr().out

    # stop --delta, --schedule and --max-looks decide the confidence of a look.
    rule = ["stop", *EXAMPLES, "--rule", "recall", "--target-recall", "0.8"]
    assert main([*rule, "--delta", "0.2"]) == 0
    assert "total error probability 0.2 spread over the looks" in capsys.readouterr().out
    assert main([*rule, "--schedule", "none"]) == 0
    out = capsys.readouterr().out
    assert "(schedule none)" in out
    assert "at confidence 0.95 " in out
    assert main([*rule, "--schedule", "bonferroni", "--max-looks", "3"]) == 0
    out = capsys.readouterr().out
    assert "(schedule bonferroni)" in out
    assert "at confidence 0.983333 " in out

    # simulate: the options that shape the world are recorded with the truth.
    world = [
        "simulate",
        "--output-dir",
        str(tmp_path / "world"),
        "--entities",
        "40",
        "--runs",
        "3",
        "--json",
    ]
    shape = [
        "--heterogeneity",
        "zipf",
        "--zipf-exponent",
        "1.5",
        "--sigma",
        "2.5",
        "--rho",
        "0.6",
        "--name-noise",
        "0.3",
        "--url-rate",
        "0",
    ]
    assert main([*world, *shape]) == 0
    config = json.loads(capsys.readouterr().out)["config"]
    assert config["zipf_exponent"] == 1.5
    assert config["sigma"] == 2.5
    assert config["rho"] == 0.6
    assert config["name_noise"] == 0.3
    assert config["url_rate"] == 0.0
    records = [
        json.loads(line)
        for path in sorted((tmp_path / "world").glob("run*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert not [record for record in records if "url" in record]


def test_the_package_runs_as_a_module() -> None:
    # `python -m missing_mass` is the command for an environment whose scripts
    # directory is not on the path.
    done = subprocess.run(
        [sys.executable, "-m", "missing_mass", "estimate", *EXAMPLES[:2]],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("2 runs, ")
    assert "estimated recall" in done.stdout
