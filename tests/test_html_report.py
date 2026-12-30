"""Tests for the static HTML report and its accumulation curve."""

from __future__ import annotations

import dataclasses
import math
import re
import xml.etree.ElementTree as ET
from html import escape
from html.parser import HTMLParser
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from missing_mass import estimate
from missing_mass.api import RECALL_NOTE, estimate_all, forecast
from missing_mass.cli import main
from missing_mass.core import Estimate, MissingMassError
from missing_mass.history import CaptureHistory
from missing_mass.html_report import _num, _tick_label, _ticks, accumulation, render_report

EXAMPLES = sorted(
    str(path) for path in (Path(__file__).parent.parent / "examples" / "runs").glob("pass*.jsonl")
)
WIDTH, HEIGHT = 760.0, 396.0
VOID = {"meta", "br", "hr", "img", "input", "link"}


class _Balance(HTMLParser):
    """Records every tag and checks that the non-void ones are closed in order."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(tag)
        else:
            self.stack.pop()


def _history(seed: int = 5, n: int = 300, k: int = 5, p: float = 0.25) -> CaptureHistory:
    rng = np.random.default_rng(seed)
    weights = rng.lognormal(0.0, 0.8, size=(n, 1))
    matrix = (rng.random((n, k)) < np.clip(p * weights, 0.0, 0.95)).astype(int)
    return CaptureHistory.from_matrix(matrix)


def _svg(document: str) -> ET.Element:
    match = re.search(r"<svg.*?</svg>", document, flags=re.DOTALL)
    assert match is not None
    return ET.fromstring(match.group(0))


def _by_class(svg: ET.Element, tag: str, css: str) -> list[ET.Element]:
    return [node for node in svg.iter(tag) if css in node.get("class", "").split()]


def _check_geometry(svg: ET.Element) -> None:
    """Every coordinate is finite and inside the view box."""
    for node in svg.iter():
        for name in ("x", "x1", "x2", "cx", "width"):
            if name in node.attrib:
                assert -0.01 <= float(node.attrib[name]) <= WIDTH + 0.01, (node.tag, name)
        for name in ("y", "y1", "y2", "cy", "height"):
            if name in node.attrib:
                assert -0.01 <= float(node.attrib[name]) <= HEIGHT + 0.01, (node.tag, name)
        if "points" in node.attrib:
            for pair in node.attrib["points"].split():
                px, py = (float(part) for part in pair.split(","))
                assert 0.0 <= px <= WIDTH
                assert 0.0 <= py <= HEIGHT


@settings(max_examples=60, deadline=None)
@given(
    st.integers(min_value=1, max_value=8).flatmap(
        lambda k: st.lists(
            st.lists(st.integers(min_value=0, max_value=3), min_size=k, max_size=k),
            min_size=1,
            max_size=25,
        )
    )
)
def test_accumulation_counts_the_entities_seen_so_far(rows: list[list[int]]) -> None:
    matrix = np.array(rows)
    if not matrix.any():
        return
    history = CaptureHistory.from_matrix(matrix)
    curve = accumulation(history)
    expected = [int((matrix[:, : t + 1].sum(axis=1) > 0).sum()) for t in range(matrix.shape[1])]
    assert list(curve) == expected
    assert curve[-1] == history.n_observed
    assert all(a <= b for a, b in pairwise(curve))


@given(st.floats(min_value=0.0, max_value=1e7, allow_nan=False))
def test_ticks_are_whole_numbers_that_cover_the_range(top: float) -> None:
    ticks = _ticks(top)
    assert ticks[0] == 0.0
    assert ticks[-1] >= top - 1e-6
    assert 2 <= len(ticks) <= 7
    steps = {round(b - a, 6) for a, b in pairwise(ticks)}
    assert len(steps) == 1
    step = steps.pop()
    assert step >= 1.0
    assert float(step).is_integer()
    assert str(int(step)).rstrip("0") in {"1", "2", "5"}
    # The axis is not longer than needed: the tick before the last is below the top.
    assert ticks[-2] < max(top, 1.0)


def test_the_report_is_one_self_contained_well_formed_document() -> None:
    history = _history()
    result = estimate(history)
    document = render_report(
        history,
        result,
        forecast=forecast(history, 2),
        comparison=estimate_all(history),
        title="Open-source projects",
    )
    assert document.startswith("<!DOCTYPE html>")
    lowered = document.lower()
    for forbidden in ("<script", "http", "url(", "@import", "<link", "<img", "<iframe", "onload"):
        assert forbidden not in lowered, forbidden
    parser = _Balance()
    parser.feed(document)
    parser.close()
    assert parser.errors == []
    assert parser.stack == []
    assert parser.tags.count("svg") == 1
    assert parser.tags.count("table") == 2
    svg = _svg(document)
    assert len(_by_class(svg, "circle", "dot")) == history.n_runs
    assert len(_by_class(svg, "circle", "open")) == 2
    assert len(_by_class(svg, "g", "pt")) == history.n_runs + 2
    _check_geometry(svg)
    assert f">{_num(result.n_hat)}<" in document
    assert f">{100 * result.recall:.1f}%<" in document
    assert escape(RECALL_NOTE) in document
    assert "<h2>All estimators</h2>" in document
    for name in estimate_all(history):
        assert f"<td>{name}</td>" in document
    assert "lies beyond the plotted range" not in document
    # Rendering is a pure function of its arguments.
    assert document == render_report(
        history,
        result,
        forecast=forecast(history, 2),
        comparison=estimate_all(history),
        title="Open-source projects",
    )


def test_points_are_drawn_to_scale() -> None:
    history = _history(seed=11, k=6)
    result = estimate(history)
    svg = _svg(render_report(history, result, forecast=forecast(history, 3)))
    curve = accumulation(history)
    dots = _by_class(svg, "circle", "dot")
    axis = float(_by_class(svg, "line", "axis")[0].attrib["y1"])
    heights = [axis - float(dot.attrib["cy"]) for dot in dots]
    scale = heights[-1] / curve[-1]
    for height, count in zip(heights, curve, strict=True):
        assert height == pytest.approx(scale * count, abs=0.11)
    xs = [float(dot.attrib["cx"]) for dot in dots]
    gaps = [b - a for a, b in pairwise(xs)]
    assert min(gaps) > 0
    assert max(gaps) - min(gaps) < 0.21
    # The reference line sits at the estimate, the forecast above the last count.
    reference = axis - float(_by_class(svg, "line", "ref")[0].attrib["y1"])
    assert reference == pytest.approx(scale * result.n_hat, abs=0.11)
    predicted = forecast(history, 3)
    ahead = [axis - float(node.attrib["cy"]) for node in _by_class(svg, "circle", "open")]
    for height, extra in zip(ahead, predicted.cumulative_new, strict=True):
        assert height == pytest.approx(scale * (curve[-1] + extra), abs=0.11)
    # The band spans the interval.
    band = _by_class(svg, "rect", "band")[0]
    top = axis - float(band.attrib["y"])
    assert top == pytest.approx(scale * result.ci_high, abs=0.11)
    assert top - float(band.attrib["height"]) == pytest.approx(scale * result.ci_low, abs=0.11)


def test_text_from_the_input_is_escaped() -> None:
    matrix = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 0], [0, 0, 1]])
    names = ['a"b<c>&d', "<script>alert(1)</script>", "plain"]
    history = CaptureHistory.from_matrix(matrix, run_ids=names)
    document = render_report(
        history, estimate(history), title="<b>Bold</b> & co", notes=["<i>note</i>"]
    )
    assert "<script" not in document
    for tag in ("<b>", "<i>", "<c>"):
        assert tag not in document
    assert "&lt;b&gt;Bold&lt;/b&gt; &amp; co" in document
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in document
    assert "a&quot;b&lt;c&gt;&amp;d" in document
    assert "&lt;i&gt;note&lt;/i&gt;" in document
    parser = _Balance()
    parser.feed(document)
    assert parser.errors == []
    assert parser.stack == []
    _svg(document)


@pytest.mark.parametrize("upper", [math.inf, 1e9])
def test_an_interval_beyond_the_plotted_range_is_clipped_and_stated(upper: float) -> None:
    history = _history(seed=2)
    result = dataclasses.replace(estimate(history), ci_high=upper)
    document = render_report(history, result, forecast=forecast(history, 1))
    assert "lies beyond the plotted range" in document
    assert ("unbounded" if math.isinf(upper) else "1,000,000,000") in document
    svg = _svg(document)
    _check_geometry(svg)
    band = _by_class(svg, "rect", "band")[0]
    grid_top = min(float(node.attrib["y1"]) for node in _by_class(svg, "line", "grid"))
    assert float(band.attrib["y"]) == pytest.approx(grid_top, abs=0.11)


def test_a_run_that_returned_everything_without_a_forecast() -> None:
    history = CaptureHistory.from_patterns(
        {(0, 0, 0, 1): 2, (1, 0, 0, 1): 1, (1, 1, 0, 1): 3, (1, 0, 1, 1): 3, (1, 1, 1, 1): 6}
    )
    result = estimate(history)
    document = render_report(history, result)
    assert (result.n_hat, result.ci_high) == (15.0, 17.0)
    assert "95% interval 15 to 17" in document
    assert "(method: exact)" in document
    assert "returned every entity found" in document
    assert "forecast" not in document
    svg = _svg(document)
    assert _by_class(svg, "circle", "open") == []
    assert len(_by_class(svg, "polyline", "line")) == 1
    _check_geometry(svg)


def test_a_single_run_with_repeated_detections() -> None:
    history = CaptureHistory.from_matrix(np.array([[1], [2], [1], [3], [1], [2], [1], [1]]))
    result = estimate(history)
    assert result.method == "chao1"
    document = render_report(history, result)
    svg = _svg(document)
    assert len(_by_class(svg, "circle", "dot")) == 1
    _check_geometry(svg)
    assert ">in 1 run<" in document


def test_an_estimate_without_a_finite_value_draws_no_reference_line() -> None:
    history = _history(seed=4, k=3)
    base = estimate(history)
    result = Estimate(
        method=base.method,
        n_hat=math.inf,
        se=math.nan,
        ci_low=float(base.n_observed),
        ci_high=math.inf,
        level=base.level,
        interval_method=base.interval_method,
        n_observed=base.n_observed,
        n_runs=base.n_runs,
    )
    document = render_report(history, result)
    svg = _svg(document)
    assert _by_class(svg, "line", "ref") == []
    assert _by_class(svg, "rect", "band") == []
    _check_geometry(svg)
    assert ">unbounded<" in document


def test_many_runs_keep_their_markers_apart() -> None:
    history = _history(seed=9, n=500, k=70, p=0.05)
    svg = _svg(render_report(history, estimate(history, "chao2"), forecast=forecast(history, 3)))
    dots = _by_class(svg, "circle", "dot")
    assert len(dots) == 70
    xs = [float(dot.attrib["cx"]) for dot in dots]
    step = xs[1] - xs[0]
    assert 2 * float(dots[0].attrib["r"]) <= step + 0.11
    labels = [node for node in svg.iter("text") if node.get("text-anchor") == "middle"]
    assert len(labels) <= 16
    _check_geometry(svg)


def test_report_command_writes_the_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "report.html"
    assert main(["report", *EXAMPLES, "-o", str(out), "--all", "--title", "Example runs"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"wrote {out} (4 runs, 225 distinct entities)"
    document = out.read_text(encoding="utf-8")
    assert "<title>Example runs</title>" in document
    assert "<h2>All estimators</h2>" in document
    svg = _svg(document)
    assert len(_by_class(svg, "circle", "dot")) == 4
    assert len(_by_class(svg, "circle", "open")) == 3
    assert "1: pass1" in document
    assert "7: forecast" in document


def test_report_command_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "plain.html"
    arguments = ["report", *EXAMPLES, "-o", str(out)]
    assert main([*arguments, "--horizon", "0", "--method", "chao2", "--level", "0.9"]) == 0
    document = out.read_text(encoding="utf-8")
    assert "estimator chao2, 90% intervals" in document
    assert "forecast" not in document
    assert "All estimators" not in document
    assert main([*arguments, "--horizon", "2"]) == 0
    assert len(_by_class(_svg(out.read_text(encoding="utf-8")), "circle", "open")) == 2
    capsys.readouterr()
    assert main([*arguments, "--horizon", "9"]) == 2
    error = capsys.readouterr().err
    assert error.count("\n") == 1
    assert "--horizon 9 exceeds twice the 4 runs made" in error
    assert main([*arguments, "--horizon", "-1"]) == 2
    assert "--horizon must not be negative" in capsys.readouterr().err
    assert main(["report", str(tmp_path / "absent.jsonl"), "-o", str(out)]) == 2
    assert "file not found" in capsys.readouterr().err


def test_report_command_default_output_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["report", *EXAMPLES]) == 0
    assert (tmp_path / "missing-mass-report.html").is_file()
    assert "wrote missing-mass-report.html" in capsys.readouterr().out


def test_axis_labels_are_compact_for_large_counts() -> None:
    assert [_tick_label(v, 800.0) for v in (0.0, 200.0, 800.0)] == ["0", "200", "800"]
    assert [_tick_label(v, 8000.0) for v in (0.0, 2000.0, 8000.0)] == ["0", "2,000", "8,000"]
    assert [_tick_label(v, 40000.0) for v in (0.0, 10000.0, 40000.0)] == ["0", "10K", "40K"]
    assert [_tick_label(v, 250000.0) for v in (50000.0, 250000.0)] == ["50K", "250K"]
    assert [_tick_label(v, 3e6) for v in (0.0, 500000.0, 3e6)] == ["0", "0.5M", "3M"]
    history = CaptureHistory.from_patterns({(1, 0): 12000, (0, 1): 10000, (1, 1): 8000})
    svg = _svg(render_report(history, estimate(history), forecast=forecast(history, 2)))
    ticks = [node for node in svg.iter("text") if node.get("text-anchor") == "end"]
    assert len(ticks) >= 3
    for node in ticks:
        text = node.text or ""
        assert text == "0" or text.endswith("K"), text
        # A right-aligned label must not start left of the picture.
        assert float(node.attrib["x"]) - 6.7 * len(text) >= 0.0
    _check_geometry(svg)
    document = render_report(history, estimate(history), forecast=forecast(history, 2))
    # Counts are written the same way in the figures, the table and the notes.
    for text in (">30,000<", "<td>20,000</td>", "<td>18,000</td>", "<td>8,000</td>"):
        assert text in document, text
    body = re.sub(r"<(svg|style).*?</\1>", "", document, flags=re.DOTALL)
    assert not re.search(r"\b\d{5,}\b", body)


def test_counts_of_runs_are_worded_in_singular_and_plural() -> None:
    history = _history(seed=6, k=2)
    document = render_report(history, estimate(history), forecast=forecast(history, 1))
    assert ">in 2 runs<" in document
    assert "reliable for up to 2 runs ahead" in document
    assert "run(s)" not in document
    single = CaptureHistory.from_matrix(np.array([[1], [2], [1], [3], [1], [2], [1], [1]]))
    assert '<p class="sub">1 run, estimator chao1' in render_report(single, estimate(single))


@settings(max_examples=80, deadline=None)
@given(
    st.integers(min_value=1, max_value=7).flatmap(
        lambda k: st.lists(
            st.lists(st.integers(min_value=0, max_value=2), min_size=k, max_size=k),
            min_size=1,
            max_size=40,
        )
    ),
    st.integers(min_value=0, max_value=3),
)
def test_any_history_renders_to_a_well_formed_picture(rows: list[list[int]], horizon: int) -> None:
    matrix = np.array(rows)
    if not matrix.any():
        return
    history = CaptureHistory.from_matrix(matrix)
    try:
        result = estimate(history)
    except MissingMassError:
        return
    predicted = None
    if horizon:
        try:
            predicted = forecast(history, horizon, allow_long_horizon=True)
        except MissingMassError:
            predicted = None
    document = render_report(history, result, forecast=predicted)
    parser = _Balance()
    parser.feed(document)
    assert parser.errors == []
    assert parser.stack == []
    svg = _svg(document)
    _check_geometry(svg)
    assert len(_by_class(svg, "circle", "dot")) == history.n_runs
    assert len(_by_class(svg, "circle", "open")) == (0 if predicted is None else horizon)
    words = set(re.findall(r"[a-z]+", document.lower()))
    assert not words & {"nan", "inf"}
