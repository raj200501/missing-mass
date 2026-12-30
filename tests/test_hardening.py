"""Degenerate, malformed and extreme inputs, end to end.

Every command must either produce a result that says what is wrong with the
input or fail with one clear message.  A traceback, a silent ``nan`` or a
numpy warning is a defect.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from missing_mass.api import bootstrap_estimate, estimate, estimate_all, forecast, should_stop
from missing_mass.cli import main
from missing_mass.core import InsufficientDataError
from missing_mass.diagnostics import diagnose
from missing_mass.estimators import ace, chao1, chao2, sample_coverage
from missing_mass.history import ABUNDANCE_CAP, CaptureHistory


@pytest.fixture(autouse=True)
def _warnings_are_errors() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _ids(*values: object) -> list[dict[str, Any]]:
    return [{"id": str(value)} for value in values]


# Each case: file name -> lines (objects are serialised, strings written as they are).
CASES: dict[str, dict[str, list[Any]]] = {
    "one_empty_file": {"a.jsonl": []},
    "all_runs_empty": {"a.jsonl": [], "b.jsonl": [], "c.jsonl": []},
    "single_run_without_repeats": {"a.jsonl": _ids(*range(20))},
    "single_run_with_repeats": {"a.jsonl": _ids(*range(20), *range(8), 0, 1)},
    "one_entity_one_run": {"a.jsonl": _ids(1)},
    "one_entity_three_runs": {"a.jsonl": _ids(1), "b.jsonl": _ids(1), "c.jsonl": _ids(1)},
    "two_runs_zero_overlap": {"a.jsonl": _ids(*range(20)), "b.jsonl": _ids(*range(20, 45))},
    "two_runs_total_overlap": {"a.jsonl": _ids(*range(20)), "b.jsonl": _ids(*range(20))},
    "three_runs_zero_overlap": {
        "a.jsonl": _ids(*range(20)),
        "b.jsonl": _ids(*range(20, 45)),
        "c.jsonl": _ids(*range(45, 60)),
    },
    "three_runs_total_overlap": {
        "a.jsonl": _ids(*range(20)),
        "b.jsonl": _ids(*range(20)),
        "c.jsonl": _ids(*range(20)),
    },
    "one_empty_two_full": {
        "a.jsonl": [],
        "b.jsonl": _ids(*range(20)),
        "c.jsonl": _ids(*range(10, 30)),
    },
    "two_empty_one_full": {"a.jsonl": [], "b.jsonl": [], "c.jsonl": _ids(*range(10, 30))},
    "duplicates_inside_runs": {
        "a.jsonl": _ids(*([1, 1, 1, 2, 3] * 5)),
        "b.jsonl": _ids(*([1, 2, 2, 9] * 3)),
        "c.jsonl": _ids(3, 3, 9, 10, 11),
    },
    "one_shared_entity": {
        "a.jsonl": _ids(1, 2, 3),
        "b.jsonl": _ids(1, 4, 5),
        "c.jsonl": _ids(1, 6, 7),
    },
    "nested_runs": {
        "a.jsonl": _ids(*range(5)),
        "b.jsonl": _ids(*range(10)),
        "c.jsonl": _ids(*range(20)),
    },
    "huge_counts": {
        "a.jsonl": [{"id": "1", "count": 10**15}, {"id": "2", "count": 1}],
        "b.jsonl": [{"id": "1", "count": 3}, {"id": "3", "count": 10**12}],
        "c.jsonl": _ids(2, 3, 4),
    },
    "huge_costs": {
        "a.jsonl": [{"run_cost": 1e300}, *_ids(*range(20))],
        "b.jsonl": [{"run_cost": 1e300}, *_ids(*range(10, 30))],
        "c.jsonl": [{"run_cost": 1e-300}, *_ids(*range(5, 25))],
    },
    "zero_costs": {
        "a.jsonl": [{"run_cost": 0}, *_ids(*range(20))],
        "b.jsonl": [{"run_cost": 0}, *_ids(*range(10, 30))],
        "c.jsonl": [{"run_cost": 0}, *_ids(*range(5, 25))],
    },
    "malformed_records": {
        "a.jsonl": [
            '{"id": "1"',
            "not json",
            "[]",
            "42",
            '{"name": ""}',
            '{"id": "ok1"}',
            '{"id": "ok2", "count": -1}',
            '{"id": "ok3", "count": 1.5}',
            '{"id": "ok4", "count": "x"}',
            "",
            '{"id": "ok5", "url": 12}',
            '{"run_cost": "free"}',
            '{"run_cost": -3}',
            '{"id": "ok6", "count": 1e400}',
            '{"id": "ok7", "count": 99999999999999999999999999}',
        ],
        "b.jsonl": ['{"id": "ok1"}', '{"id": "ok6"}', '\ufeff{"id": "ok7"}', '{"id": "ok8"}\r'],
        "c.jsonl": ['{"id": "ok1"}', '{"id": "ok8"}'],
    },
    "unusual_names": {
        "a.jsonl": [
            {"name": "Ünïcødé GmbH"},
            {"name": "x" * 5000},
            {"name": "!!!"},
            {"name": "  "},
            {"name": "A"},
            {"name": "The"},
            {"name": "Inc."},
            {"name": "東京株式会社"},
        ],
        "b.jsonl": [
            {"name": "unicode gmbh"},
            {"name": "x" * 5000},
            {"name": "Unicode"},
            {"name": "東京 株式会社"},
            {"name": "a"},
        ],
        "c.jsonl": [
            {"name": "UNICODE"},
            {"name": "x" * 4999 + "y"},
            {"name": "\u0000"},
            {"name": "Inc"},
        ],
    },
    "thirteen_runs": {f"r{t:02d}.jsonl": _ids(*range(t, t + 15)) for t in range(13)},
    "thirty_runs": {f"r{t:02d}.jsonl": _ids(*range(t, t + 15)) for t in range(30)},
}

COMMANDS: list[list[str]] = [
    ["estimate"],
    ["estimate", "--all"],
    ["estimate", "--all", "--json"],
    ["estimate", "--bootstrap", "20", "--seed", "1", "--json"],
    ["estimate", "--method", "loglinear", "--json"],
    ["estimate", "--method", "chao1", "--json"],
    ["estimate", "--method", "ace"],
    ["estimate", "--method", "schnabel", "--json"],
    ["diagnose"],
    ["diagnose", "--json"],
    ["forecast"],
    ["forecast", "--json", "--horizon", "3"],
    ["forecast", "--method", "chao2", "--json"],
    ["stop", "--rule", "recall", "--target-recall", "0.8", "--method", "chao2"],
    ["stop", "--rule", "recall", "--target-recall", "0.8", "--method", "chao2", "--json"],
    ["stop", "--rule", "cost", "--budget", "1", "--method", "chao2"],
    ["stop", "--rule", "cost", "--budget", "1", "--point", "--method", "chao2", "--json"],
    ["resolve"],
    ["resolve", "--json", "--sensitivity"],
]


def _write(directory: Path, files: dict[str, list[Any]]) -> list[str]:
    paths = []
    for name, lines in files.items():
        path = directory / name
        text = "".join(
            (line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines
        )
        path.write_text(text, encoding="utf-8")
        paths.append(str(path))
    return paths


def _reject_constant(token: str) -> float:
    raise ValueError(f"non-standard JSON constant {token}")


@pytest.mark.parametrize("case", sorted(CASES))
def test_every_command_handles_degenerate_input(
    case: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write(tmp_path, CASES[case])
    for command in COMMANDS:
        code = main([command[0], *paths, *command[1:]])
        out, err = capsys.readouterr()
        label = f"{case}: {' '.join(command)}"
        assert code in (0, 2), label
        assert "Traceback" not in out + err, label
        if code == 2:
            assert err.startswith("missing-mass:"), label
            assert len(err.strip().splitlines()) == 1, label
        if "--json" in command:
            document = json.loads(out, parse_constant=_reject_constant)
            assert isinstance(document, dict), label
            assert ("error" in document) == (code == 2), label
        else:
            assert "nan" not in out.lower().split(), label
            assert "nan%" not in out.lower(), label
            assert "inf%" not in out.lower(), label


@pytest.mark.parametrize("case", sorted(CASES))
def test_report_command_handles_degenerate_input(
    case: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write(tmp_path, CASES[case])
    target = tmp_path / "report.html"
    for extra in ([], ["--all"], ["--method", "chao2", "--horizon", "1"]):
        target.unlink(missing_ok=True)
        code = main(["report", *paths, "-o", str(target), *extra])
        out, err = capsys.readouterr()
        label = f"{case}: report {' '.join(extra)}"
        assert code in (0, 2), label
        assert "Traceback" not in out + err, label
        if code == 2:
            assert err.startswith("missing-mass:"), label
            assert len(err.strip().splitlines()) == 1, label
            assert not target.exists(), label
            continue
        document = target.read_text(encoding="utf-8")
        words = set(re.findall(r"[a-z]+", document.lower()))
        assert not words & {"nan", "inf"}, label
        # Every coordinate of the picture is a finite number.
        for value in re.findall(r' (?:x|y|x1|x2|y1|y2|cx|cy|r|width|height)="([^"]*)"', document):
            assert math.isfinite(float(value)), label


@pytest.mark.parametrize(("command", "flag"), [("report", "-o"), ("resolve", "--output")])
def test_an_output_file_never_replaces_an_input_file(
    command: str, flag: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = {"a.jsonl": _ids(*range(20)), "b.jsonl": _ids(*range(10, 30))}
    paths = _write(tmp_path, files)
    before = Path(paths[0]).read_bytes()
    other_spelling = str(tmp_path / "sub" / ".." / "a.jsonl")
    (tmp_path / "sub").mkdir()
    link = tmp_path / "link.jsonl"
    link.symlink_to(Path(paths[0]))
    for target in (paths[0], other_spelling, str(link)):
        code = main([command, *paths, flag, target])
        out, err = capsys.readouterr()
        assert code == 2, target
        assert err.startswith("missing-mass:"), target
        assert "is one of the input files" in err, target
        assert len(err.strip().splitlines()) == 1, target
        assert "wrote" not in out, target
        assert Path(paths[0]).read_bytes() == before, target
    # A new file next to the inputs is fine.
    assert main([command, *paths, flag, str(tmp_path / "result.out")]) == 0
    assert (tmp_path / "result.out").stat().st_size > 0
    assert Path(paths[0]).read_bytes() == before


def test_option_values_outside_their_range_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write(tmp_path, {"a.jsonl": _ids(*range(20)), "b.jsonl": _ids(*range(10, 30))})
    report = ["-o", str(tmp_path / "r.html")]
    cases = [
        (["estimate", *paths, "--threshold", "90"], "--threshold is a similarity between 0 and 1"),
        (["report", *paths, *report, "--threshold", "1.5"], "--threshold is a similarity"),
        (["resolve", *paths, "--threshold", "2"], "--threshold is a similarity"),
        (
            ["stop", *paths, "--rule", "recall", "--target-recall", "0.8", "--threshold", "1.01"],
            "--threshold is a similarity",
        ),
        (["estimate", *paths, "--bootstrap", "-3"], "--bootstrap takes 0"),
        (["estimate", *paths, "--bootstrap", "5"], "--bootstrap takes 0"),
        (
            ["estimate", *paths, "--bootstrap", "30", "--seed", "-4"],
            "--seed must be a non-negative integer, got -4",
        ),
        (
            ["simulate", "--output-dir", str(tmp_path / "w"), "--seed", "-1"],
            "--seed must be a non-negative integer, got -1",
        ),
        (
            ["bench", "sim", "--smoke", "--out", str(tmp_path / "b"), "--seed", "-2"],
            "--seed must be a non-negative integer, got -2",
        ),
    ]
    for arguments, message in cases:
        assert main(arguments) == 2, arguments
        err = capsys.readouterr().err
        assert message in err, arguments
        assert len(err.strip().splitlines()) == 1, arguments
    assert not (tmp_path / "r.html").exists()
    assert not (tmp_path / "w").exists()
    assert not (tmp_path / "b").exists()
    # The ends of the ranges are accepted.
    assert main(["estimate", *paths, "--threshold", "1"]) == 0
    assert main(["estimate", *paths, "--bootstrap", "0"]) == 0
    assert main(["estimate", *paths, "--bootstrap", "20", "--method", "chapman"]) == 0


OUT_OF_RANGE: list[tuple[list[str], str]] = [
    (["estimate", "--level", "0"], "--level"),
    (["estimate", "--level", "nan"], "--level"),
    (["estimate", "--threshold", "-0.5"], "--threshold"),
    (["estimate", "--threshold", "nan"], "--threshold"),
    (["diagnose", "--alpha", "1.5"], "--alpha"),
    (["forecast", "--horizon", "0"], "--horizon"),
    (["forecast", "--horizon", "100"], "--allow-long-horizon"),
    (["forecast", "--level", "1"], "--level"),
    (["forecast", "--next-size", "-5"], "--next-size"),
    (["forecast", "--next-cost", "nan"], "--next-cost"),
    (["report", "--level", "2"], "--level"),
    (["stop", "--rule", "recall"], "--target-recall"),
    (["stop", "--rule", "recall", "--target-recall", "1.5"], "--target-recall"),
    (["stop", "--rule", "cost"], "--budget"),
    (["stop", "--rule", "cost", "--budget", "0"], "--budget"),
    (["stop", "--rule", "recall", "--target-recall", "0.8", "--delta", "1"], "--delta"),
    (
        ["stop", "--rule", "recall", "--target-recall", "0.8", "--schedule", "bonferroni"],
        "--max-looks",
    ),
    (
        ["stop", "--rule", "recall", "--target-recall", "0.8", "--max-looks", "0"],
        "--max-looks",
    ),
    (["stop", "--rule", "recall", "--target-recall", "0.8", "--min-runs", "0"], "--min-runs"),
    (["resolve", "--level", "7"], "--level"),
]
SIMULATE_OUT_OF_RANGE = [
    ("--sigma", "-1"),
    ("--zipf-exponent", "nan"),
    ("--rho", "1.5"),
    ("--name-noise", "-0.1"),
    ("--url-rate", "2"),
    ("--detection", "0"),
    ("--duplicate-rate", "1.5"),
    ("--cost", "-1"),
    ("--entities", "-5"),
    ("--runs", "-1"),
]
# Names of arguments of the Python API: they mean nothing on the command line.
PYTHON_NAMES = (
    "next_size",
    "next_cost",
    "target_recall",
    "max_looks",
    "min_runs",
    "allow_long_horizon",
    "n_entities",
    "n_runs",
    "mean_detection",
    "zipf_exponent",
    "name_noise",
    "url_rate",
    "duplicate_rate",
    "cost_per_run",
    "None",
)


def test_a_value_out_of_range_is_reported_with_the_name_of_its_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write(
        tmp_path,
        {
            "a.jsonl": _ids(*range(30)),
            "b.jsonl": _ids(*range(15, 45)),
            "c.jsonl": _ids(*range(25, 60)),
        },
    )
    cases = [([command[0], *paths, *command[1:]], option) for command, option in OUT_OF_RANGE]
    cases += [
        (["simulate", "--output-dir", str(tmp_path / "world"), option, value], option)
        for option, value in SIMULATE_OUT_OF_RANGE
    ]
    for argv, option in cases:
        assert main(argv) == 2, argv
        message = capsys.readouterr().err.strip()
        assert len(message.splitlines()) == 1, argv
        assert option in message, (argv, message)
        said = message.replace(str(tmp_path), "")
        assert not [name for name in PYTHON_NAMES if name in said], (argv, message)
    assert not (tmp_path / "world").exists()


def test_an_output_that_cannot_be_written_is_reported_with_its_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write(
        tmp_path,
        {
            "a.jsonl": _ids(*range(30)),
            "b.jsonl": _ids(*range(15, 45)),
            "c.jsonl": _ids(*range(25, 60)),
        },
    )
    blocker = tmp_path / "a-file"
    blocker.write_text("x", encoding="utf-8")
    cases = [
        (["report", *paths, "-o", str(tmp_path / "nowhere" / "r.html")], "nowhere"),
        (["report", *paths, "-o", str(blocker / "r.html")], "a-file"),
        (["report", *paths, "-o", str(tmp_path)], str(tmp_path)),
        (["bench", "sim", "--smoke", "--output-dir", str(blocker)], "a-file"),
    ]
    for argv, part in cases:
        assert main(argv) == 2, argv
        message = capsys.readouterr().err.strip()
        assert len(message.splitlines()) == 1, argv
        assert part in message, (argv, message)
        assert "cannot be written" in message, (argv, message)
        assert "Errno" not in message, (argv, message)


def test_bootstrap_replicates_that_would_never_finish_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write(
        tmp_path,
        {
            "a.jsonl": _ids(*range(30)),
            "b.jsonl": _ids(*range(15, 45)),
            "c.jsonl": _ids(*range(25, 60)),
        },
    )
    assert main(["estimate", *paths, "--bootstrap", "1000000000"]) == 2
    message = capsys.readouterr().err
    assert "--bootstrap" in message
    assert "100000" in message


def test_simulate_refuses_a_world_that_cannot_be_drawn_in_memory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The world is drawn in memory, about 200 bytes per entity and run: one
    # zero too many in --entities used to end with the process killed.
    target = tmp_path / "world"
    for sizes in (
        ["--entities", "100000000"],
        ["--entities", "10000001", "--runs", "1"],
        ["--entities", "3", "--runs", "4000000"],
    ):
        assert main(["simulate", "--output-dir", str(target), *sizes]) == 2, sizes
        err = capsys.readouterr().err
        assert "--entities" in err, sizes
        assert "--runs" in err, sizes
        assert "10000000" in err, sizes
        assert not target.exists(), sizes
    assert main(["simulate", "--output-dir", str(target), "--entities", "50", "--runs", "2"]) == 0
    assert sorted(path.name for path in target.iterdir()) == [
        "run1.jsonl",
        "run2.jsonl",
        "truth.json",
    ]


def test_simulate_does_not_leave_runs_of_another_world_in_the_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "world"
    base = ["simulate", "--output-dir", str(out), "--entities", "50"]
    assert main([*base, "--runs", "3"]) == 0
    first = {path.name: path.read_bytes() for path in out.iterdir()}
    assert sorted(first) == ["run1.jsonl", "run2.jsonl", "run3.jsonl", "truth.json"]
    capsys.readouterr()
    # Two runs written into the same directory would leave run3.jsonl of the
    # first world next to them, and "run*.jsonl" would then mix the two worlds.
    assert main([*base, "--runs", "2"]) == 2
    err = capsys.readouterr().err
    assert "run3.jsonl" in err
    assert len(err.strip().splitlines()) == 1
    assert {path.name: path.read_bytes() for path in out.iterdir()} == first
    assert main([*base, "--runs", "3", "--prefix", "pass"]) == 2
    assert "run1.jsonl, run2.jsonl, run3.jsonl" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in out.iterdir()} == first
    # The same command again replaces its own files; a longer one replaces and adds.
    assert main([*base, "--runs", "3"]) == 0
    assert {path.name: path.read_bytes() for path in out.iterdir()} == first
    assert main([*base, "--runs", "4"]) == 0
    names = sorted(path.name for path in out.iterdir())
    assert names == ["run1.jsonl", "run2.jsonl", "run3.jsonl", "run4.jsonl", "truth.json"]


def test_input_in_which_no_record_can_be_used_names_the_first_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _write(tmp_path, {"a.jsonl": _ids(*range(20)), "b.jsonl": _ids(*range(10, 30))})
    commands = [
        ["estimate"],
        ["estimate", "--json"],
        ["diagnose"],
        ["forecast"],
        ["report", "-o", str(tmp_path / "r.html")],
        ["stop", "--rule", "recall", "--target-recall", "0.8"],
        ["resolve"],
    ]
    # The files hold one run each; read with the other layout or as saved API
    # results, every record is malformed and nothing is left to work on.
    for wrong, reason in (
        (["--layout", "long"], "missing or empty 'run' field"),
        (["--adapter", "findall"], "not a FindAll result"),
    ):
        for command in commands:
            assert main([*command, *paths, *wrong]) == 2, (command, wrong)
            err = capsys.readouterr().err
            assert len(err.strip().splitlines()) == 1, (command, wrong)
            assert f"{paths[0]}:1: {reason}" in err, (command, wrong)
            assert "40 input record(s)" in err, (command, wrong)
            assert "--layout" in err, (command, wrong)
            assert "--adapter" in err, (command, wrong)
    assert not (tmp_path / "r.html").exists()
    # Runs that are empty without anything malformed stay what they were: a result.
    empty = _write(tmp_path, {"c.jsonl": [], "d.jsonl": []})
    assert main(["resolve", *empty]) == 0
    assert "0 records -> 0 entities" in capsys.readouterr().out


# ------------------------------------------------------------------ huge counts


def test_abundance_statistics_do_not_allocate_by_the_largest_count() -> None:
    # Entity totals: 10**15 + 3, 2, 10**12 + 1, 1, 1, 2 -> f_1 = 2, f_2 = 2.
    history = CaptureHistory.from_matrix(
        [[10**15, 3, 0], [1, 0, 1], [0, 10**12, 1], [0, 0, 1], [1, 0, 0], [1, 1, 0]]
    )
    freq = history.abundance_freq
    assert freq.size <= ABUNDANCE_CAP + 2
    assert int(freq.sum()) == history.n_observed == 6
    assert (int(freq[1]), int(freq[2])) == (2, 2)
    assert int(freq[ABUNDANCE_CAP + 1]) == 2  # the two huge totals share the last cell

    n = history.total_detections
    assert n == 10**15 + 10**12 + 10
    expected = 6 + ((n - 1) / n) * 2 * (2 - 1) / (2 * (2 + 1))
    assert chao1(history).n_hat == pytest.approx(expected, rel=1e-12)
    # ACE: every entity with a total above the cut-off counts once, whatever its total.
    small = CaptureHistory.from_matrix(
        [[50, 3, 0], [1, 0, 1], [0, 40, 1], [0, 0, 1], [1, 0, 0], [1, 1, 0]]
    )
    assert ace(history).n_hat == pytest.approx(ace(small).n_hat, rel=1e-9)
    assert ace(history).se == pytest.approx(ace(small).se, rel=1e-6)
    coverage = sample_coverage(history, form="abundance")
    assert 0.0 <= coverage.estimate <= 1.0
    assert math.isfinite(coverage.se)


def test_pooling_of_large_totals_changes_no_estimate() -> None:
    # Totals 1..5 and one above the cap: the frequency counts below the cap are untouched.
    rows = [[1, 0], [1, 1], [2, 1], [2, 2], [3, 2], [ABUNDANCE_CAP, 7]]
    history = CaptureHistory.from_matrix(rows)
    freq = history.abundance_freq
    assert [int(freq[j]) for j in range(1, 6)] == [1, 1, 1, 1, 1]
    assert int(freq[ABUNDANCE_CAP + 1]) == 1
    assert freq.size == ABUNDANCE_CAP + 2
    # A history whose totals all stay below the cap keeps the plain frequency table.
    plain = CaptureHistory.from_matrix([[1, 0], [1, 1], [2, 2]])
    assert plain.abundance_freq.tolist() == [0, 1, 1, 0, 1]


def test_ace_cutoff_is_limited_to_the_pooling_cap() -> None:
    history = CaptureHistory.from_matrix([[ABUNDANCE_CAP + 500, 0], [1, 1], [1, 0], [2, 0], [0, 1]])
    assert ace(history, cutoff=10**6).n_hat == pytest.approx(
        ace(history, cutoff=ABUNDANCE_CAP).n_hat
    )


def test_totals_that_overflow_64_bits_are_refused() -> None:
    with pytest.raises(ValueError, match="too large"):
        CaptureHistory.from_matrix([[2**62, 2**62], [1, 0]])
    with pytest.raises(ValueError, match="too large"):
        CaptureHistory.from_matrix([[2**62, 2**61, 2**61]])
    with pytest.raises(ValueError, match="too large"):
        CaptureHistory.from_matrix(np.array([[2**63 + 5, 1]], dtype=np.uint64))
    with pytest.raises(ValueError, match="too large"):
        CaptureHistory.from_matrix([[1e300, 1.0]])
    # Just below the limit is accepted and summed exactly.
    history = CaptureHistory.from_matrix([[2**61, 2**60], [1, 0]])
    assert history.total_detections == 2**61 + 2**60 + 1
    assert history.n_observed == 2


def test_matrices_that_are_not_whole_numbers_are_refused() -> None:
    for bad in ([[0.5, 1.0]], [[math.nan, 1.0]], [[math.inf, 1.0]], [["a", "b"]]):
        with pytest.raises(ValueError, match=r"whole numbers|integers"):
            CaptureHistory.from_matrix(bad)
    with pytest.raises(ValueError, match="non-negative"):
        CaptureHistory.from_matrix([[-1, 2], [1, 1]])
    # Integral floats and booleans are fine.
    assert CaptureHistory.from_matrix([[1.0, 0.0], [2.0, 1.0]]).total_detections == 4
    assert CaptureHistory.from_matrix(np.array([[True, False], [True, True]])).n_observed == 2


# -------------------------------------------------------------------- bootstrap


def test_bootstrap_with_unbounded_replicates_reports_an_unbounded_limit() -> None:
    # Three runs that share a single entity: many replicates lose that entity,
    # have no overlap at all and an unbounded estimate.
    history = CaptureHistory.from_runs([["s", "a", "b"], ["s", "c", "d"], ["s", "e", "f"]])
    result = bootstrap_estimate(history, chao2, n_boot=40, seed=1)
    assert not math.isnan(result.ci_low)
    assert not math.isnan(result.ci_high)
    assert result.ci_low >= history.n_observed
    assert result.ci_high >= result.n_hat
    for method in ("auto", "chao2", "ice", "jackknife1", "loglinear"):
        boot = estimate(history, method, bootstrap=30, seed=4)
        assert not math.isnan(boot.ci_low), method
        assert not math.isnan(boot.ci_high), method
        assert boot.ci_low <= boot.n_hat <= boot.ci_high, method


# --------------------------------------------------------------- Python API


def _history(case: str) -> CaptureHistory:
    runs = [
        [str(line["id"]) for line in lines if isinstance(line, dict) and "id" in line]
        for lines in CASES[case].values()
    ]
    return CaptureHistory.from_runs(runs)


@pytest.mark.parametrize(
    "case",
    [
        "single_run_with_repeats",
        "one_entity_three_runs",
        "two_runs_zero_overlap",
        "two_runs_total_overlap",
        "three_runs_zero_overlap",
        "three_runs_total_overlap",
        "one_empty_two_full",
        "two_empty_one_full",
        "duplicates_inside_runs",
        "one_shared_entity",
        "nested_runs",
        "thirteen_runs",
    ],
)
def test_api_results_are_consistent_on_degenerate_input(case: str) -> None:
    history = _history(case)
    d = history.n_observed
    for method, outcome in estimate_all(history).items():
        if isinstance(outcome, str):
            assert outcome, method  # the reason an estimator does not apply
            continue
        assert not math.isnan(outcome.n_hat), (case, method)
        assert outcome.n_hat >= d - 1e-9 or method.startswith("jackknife"), (case, method)
        assert not math.isnan(outcome.ci_low), (case, method)
        assert not math.isnan(outcome.ci_high), (case, method)
        assert outcome.ci_low <= outcome.ci_high, (case, method)
        assert 0.0 <= outcome.recall_ci[0] <= outcome.recall_ci[1] <= 1.0, (case, method)
    report = diagnose(history)
    json.dumps(report.to_dict(), allow_nan=True)
    if history.n_runs >= 2:
        prediction = forecast(history)
        assert all(value >= 0.0 and math.isfinite(value) for value in prediction.expected_new)
        decision = should_stop(history, target_recall=0.9, method="chao2")
        assert decision.stop in (True, False)


def test_empty_input_raises_one_documented_error() -> None:
    empty = CaptureHistory.from_runs([[], [], []])
    assert empty.n_observed == 0
    with pytest.raises(InsufficientDataError, match="entit"):
        estimate(empty)
    with pytest.raises(InsufficientDataError, match="entit"):
        diagnose(empty)
    for method, outcome in estimate_all(empty).items():
        assert isinstance(outcome, str), method
        assert outcome, method


# ------------------------------------------------------------------ large input


def test_several_hundred_thousand_detections_are_handled() -> None:
    rng = np.random.default_rng(11)
    n = 400_000
    weights = rng.lognormal(0.0, 1.0, n)
    probability = 1.0 - np.exp(-0.25 * weights / weights.mean())
    runs = [np.flatnonzero(rng.random(n) < probability).tolist() for _ in range(4)]
    total = sum(len(run) for run in runs)
    assert total > 300_000
    history = CaptureHistory.from_runs(runs)
    result = estimate(history)
    assert history.n_observed < result.n_hat
    assert result.ci_low <= result.n_hat <= result.ci_high
    # The world has 400 000 entities; an estimate within a factor of two is the
    # sanity check here, the accuracy is measured by the simulation study.
    assert 0.5 * n < result.n_hat < 2.0 * n
    assert diagnose(history).heterogeneity.verdict in {"strong", "moderate", "weak", "none"}
    assert forecast(history).expected_new[0] > 0.0
