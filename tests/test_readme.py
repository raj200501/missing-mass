"""The README and the theory document must stay true to the code."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import io
import re
from pathlib import Path
from types import ModuleType

import pytest

from missing_mass.cli import build_parser
from missing_mass.core import containment_upper_limit
from missing_mass.stopping import spending

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"


def _sync_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sync_readme", ROOT / "tools" / "sync_readme.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _blocks(language: str) -> list[str]:
    text = README.read_text(encoding="utf-8")
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.DOTALL)


def test_generated_blocks_match_their_sources() -> None:
    # Command output and tables in the README are copies; a stale copy means a
    # number in the README is no longer produced by the repository.
    text = README.read_text(encoding="utf-8")
    assert text.count("<!-- begin: ") >= 8
    assert _sync_module().render(text) == text, "run: python tools/sync_readme.py"


def test_every_table_with_measurements_is_generated() -> None:
    # A table row that holds a percentage must sit inside a generated block.
    text = README.read_text(encoding="utf-8")
    outside = re.sub(r"<!-- begin: .*?<!-- end -->", "", text, flags=re.DOTALL)
    hand_written = [line for line in outside.splitlines() if line.startswith("|")]
    assert hand_written, "the estimator guide is a hand-written table"
    assert not [line for line in hand_written if re.search(r"\d\s*%|\d\.\d", line)]


def test_code_blocks_fit_the_width_of_a_repository_page() -> None:
    # A code block does not wrap on a repository page: what is wider than
    # about 88 characters is cut off there.
    inside = False
    wide = []
    for number, line in enumerate(README.read_text(encoding="utf-8").splitlines(), start=1):
        if line.startswith("```"):
            inside = not inside
        elif inside and len(line) > 88:
            wide.append((number, len(line)))
    assert not wide


def test_python_snippets_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    snippets = _blocks("python")
    assert snippets
    for snippet in snippets:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(snippet, "README.md", "exec"), {"__name__": "readme"})
        assert buffer.getvalue().strip()


def test_commands_in_the_readme_exist() -> None:
    subcommands: set[str] = set()
    for action in build_parser()._actions:
        if action.choices is not None and action.dest == "command":
            subcommands = set(action.choices)
    assert {
        "estimate",
        "diagnose",
        "forecast",
        "report",
        "stop",
        "resolve",
        "simulate",
        "bench",
    } <= subcommands
    used = set()
    for block in _blocks("bash"):
        for line in block.splitlines():
            words = line.split()
            if words[:1] == ["missing-mass"]:
                used.add(words[1])
    assert used
    assert used <= subcommands
    # Files named outside the roadmap (which lists what does not exist yet) exist.
    text = README.read_text(encoding="utf-8")
    roadmap = re.search(r"^## Roadmap\n.*?(?=^## )", text, flags=re.DOTALL | re.MULTILINE)
    assert roadmap is not None
    described = text.replace(roadmap.group(0), "")
    for path in re.findall(r"`((?:docs|bench|examples|tools)/[\w./-]+)`", described):
        assert (ROOT / path).exists(), path


def test_required_sections_are_present_and_plain() -> None:
    text = README.read_text(encoding="utf-8")
    headings = re.findall(r"^## (.+)$", text, flags=re.MULTILINE)
    for required in (
        "The problem",
        "How it works",
        "Quickstart",
        "Results",
        "Which estimator to use when",
        "Design decisions and trade-offs",
        "Limitations",
        "Using your own runs",
        "Roadmap",
        "License",
    ):
        assert required in headings, required
    assert all(ord(ch) < 128 for ch in text), "plain ASCII only: no emojis or typographic symbols"


THEORY = ROOT / "docs" / "THEORY.md"


def test_theory_names_functions_that_exist() -> None:
    # docs/THEORY.md says which function computes each formula; a renamed or
    # removed function must not leave a dangling name behind.
    text = THEORY.read_text(encoding="utf-8")
    names = set(re.findall(r"`([a-z_]+)\.([a-z_0-9]+)`", text))
    modules = {module for module, _ in names}
    assert {"estimators", "loglinear", "core", "glm", "forecasting", "stopping", "api"} <= modules
    assert len(names) >= 20
    for module, attribute in sorted(names):
        loaded = importlib.import_module(f"missing_mass.{module}")
        assert callable(getattr(loaded, attribute)), f"{module}.{attribute}"


def test_theory_worked_numbers() -> None:
    # The two numbers quoted for the exact limit, and the sum of the error shares.
    assert containment_upper_limit(30, 3, 0.025) == 100.0
    assert containment_upper_limit(50, 50, 0.025) == 50.0
    assert sum(spending(t, 0.05) for t in range(1, 200_000)) == pytest.approx(0.05, rel=1e-5)
    text = THEORY.read_text(encoding="utf-8")
    assert "give 100; fifty entities found" in " ".join(text.split())
    assert text.isascii()
    for path in re.findall(r"\]\(([^)#]+)\)", text):
        assert (THEORY.parent / path).exists(), path
