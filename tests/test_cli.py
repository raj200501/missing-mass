"""End-to-end tests of the command-line interface."""

from __future__ import annotations

import json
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
