"""The results figure must stay a picture of the committed public replay."""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "public" / "results.json"
FIGURE = ROOT / "docs" / "figures" / "public_replay.svg"
NAMESPACE = "http://www.w3.org/2000/svg"
SVG = "{" + NAMESPACE + "}"


def _figure_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "results_figure", ROOT / "tools" / "results_figure.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _results() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(RESULTS.read_text(encoding="utf-8"))
    return loaded


def _one(parent: ET.Element, tag: str, kind: str) -> ET.Element:
    found = [child for child in parent.iter(SVG + tag) if child.get("class") == kind]
    assert len(found) == 1, f"expected one {tag}.{kind}, found {len(found)}"
    return found[0]


def _columns(root: ET.Element) -> list[ET.Element]:
    return [group for group in root.iter(SVG + "g") if group.get("class") == "query"]


def test_committed_figure_matches_the_committed_results() -> None:
    # The figure is a copy of the results; a stale copy shows numbers that the
    # repository no longer produces.
    expected = _figure_module().render(_results())
    assert FIGURE.read_text(encoding="utf-8") == expected, "run: python tools/results_figure.py"


@pytest.mark.parametrize(
    ("holder", "field"),
    [
        ("default", "recall"),
        ("default", "recall_low"),
        ("default", "recall_high"),
        ("row", "true_recall_discoverable"),
        ("row", "true_recall_all"),
    ],
)
def test_a_changed_number_changes_the_figure(holder: str, field: str) -> None:
    module = _figure_module()
    results = _results()
    changed = copy.deepcopy(results)
    row = changed["headline"][0]
    target = row["methods"]["true"]["auto"] if holder == "default" else row
    target[field] = target[field] - 0.05 if target[field] > 0.5 else target[field] + 0.05
    assert module.render(changed) != module.render(results)


def test_figure_is_self_contained() -> None:
    text = FIGURE.read_text(encoding="utf-8")
    root = ET.fromstring(text)
    assert root.tag == SVG + "svg"
    assert root.get("role") == "img"
    assert root.get("viewBox") == "0 0 860 430"
    assert root.find(SVG + "title") is not None
    assert root.find(SVG + "desc") is not None
    assert text.isascii()
    assert text.endswith("</svg>\n")
    assert text.count("http") == 1
    assert f'xmlns="{NAMESPACE}"' in text
    for forbidden in ("<script", "url(", "<image", "href", "@import", "@font-face", "<foreign"):
        assert forbidden not in text, forbidden
    assert len(list(root.iter(SVG + "style"))) == 1
    sizes = [float(element.get("font-size", "0")) for element in root.iter(SVG + "text")]
    assert sizes
    assert min(sizes) >= 11
    # Coordinates are written with one decimal so that the file is stable.
    coordinates = re.findall(r'\b(?:x|y|x1|x2|y1|y2|cx|cy)="([^"]*)"', text)
    assert coordinates
    assert all(re.fullmatch(r"\d+\.\d", value) for value in coordinates)


def test_picture_agrees_with_the_data() -> None:
    module = _figure_module()
    results = _results()
    root = ET.fromstring(FIGURE.read_text(encoding="utf-8"))
    columns = _columns(root)
    assert len(columns) == results["n_needs"] == len(results["headline"]) == 24

    by_name = {row["need"]: row for row in results["headline"]}
    names = [column.get("data-query") for column in columns]
    assert sorted(names) == sorted(by_name)
    order = [by_name[name]["true_recall_discoverable"] for name in names]
    assert order == sorted(order)

    # The scale is read off the picture: the 0% axis and the dashed 100% line.
    zero = float(_one(root, "line", "axis").get("y1", ""))
    full = float(_one(root, "line", "naive").get("y1", ""))
    assert (zero, full) == (module.PLOT_BOTTOM, module.PLOT_TOP)

    def close(drawn: str | None, recall: float) -> bool:
        assert drawn == f"{module.y_of(recall):.1f}"
        return abs(float(drawn) - (zero - recall * (zero - full))) <= 0.05 + 1e-9

    inside_picture = 0
    inside_data = 0
    for column in columns:
        row = by_name[column.get("data-query")]
        default = row["methods"]["true"]["auto"]
        interval = _one(column, "line", "interval")
        tick = _one(column, "line", "discoverable")
        dot = _one(column, "circle", "estimate")
        diamond = _one(column, "path", "all")
        assert close(dot.get("cy"), default["recall"])
        assert close(interval.get("y1"), default["recall_high"])
        assert close(interval.get("y2"), default["recall_low"])
        assert close(tick.get("y1"), row["true_recall_discoverable"])
        assert tick.get("y1") == tick.get("y2")
        assert interval.get("x1") == interval.get("x2") == dot.get("cx")
        points = [float(value) for value in re.findall(r"\d+\.\d", diamond.get("d", ""))]
        assert len(points) == 8
        assert close(f"{points[3]:.1f}", row["true_recall_all"])
        xs = [float(tick.get("x1", "")), float(tick.get("x2", "")), *points[0::2]]
        ys = [float(interval.get("y1", "")), float(interval.get("y2", "")), *points[1::2]]
        ys += [float(dot.get("cy", "")), float(tick.get("y1", ""))]
        assert all(module.PLOT_LEFT <= x <= module.PLOT_RIGHT for x in xs)
        assert all(module.PLOT_TOP <= y <= module.PLOT_BOTTOM for y in ys)
        top, bottom = float(interval.get("y1", "")), float(interval.get("y2", ""))
        inside_picture += top <= float(tick.get("y1", "")) <= bottom
        inside_data += (
            default["recall_low"] <= row["true_recall_discoverable"] <= (default["recall_high"])
        )

    assert inside_picture == inside_data == module.covered(module.queries(results)) == 20
    labels = [element.text or "" for element in root.iter(SVG + "text")]
    assert any("for 20 of 24 queries" in label for label in labels)
    assert any(label == "24 queries, ordered by discoverable recall" for label in labels)


def test_check_reports_a_stale_copy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    module = _figure_module()
    assert module.main(["--check"]) == 0
    committed = FIGURE.read_text(encoding="utf-8")
    duplicate = tmp_path / "public_replay.svg"
    shutil.copyfile(FIGURE, duplicate)
    assert module.main(["--check", "--output", str(duplicate)]) == 0
    capsys.readouterr()

    altered = committed.replace('r="4.0"', 'r="5.0"', 1)
    assert altered != committed
    duplicate.write_text(altered, encoding="utf-8")
    assert module.main(["--check", "--output", str(duplicate)]) == 1
    message = capsys.readouterr().err.strip()
    assert message == f"{duplicate} is stale: run python tools/results_figure.py"
    assert duplicate.read_text(encoding="utf-8") == altered

    assert module.main(["--check", "--output", str(tmp_path / "absent.svg")]) == 1
    assert module.main(["--output", str(duplicate)]) == 0
    assert duplicate.read_text(encoding="utf-8") == committed
    assert FIGURE.read_text(encoding="utf-8") == committed
