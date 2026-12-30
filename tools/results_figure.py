"""Draw the per-query results of the public replay as one SVG file.

The figure is a picture of ``bench/public/results.json``: one column per query,
ordered by the discoverable recall, with the default estimate of recall and its
interval, the recall over the discoverable documents, the recall over all
relevant documents and the naive figure.  Nothing but the standard library is
used and the output depends only on the results file.

Usage::

    python tools/results_figure.py           # write docs/figures/public_replay.svg
    python tools/results_figure.py --check   # exit status 1 if the file is stale

The test suite runs the check, so a figure that no longer matches the committed
results fails the build.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, NamedTuple
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "bench" / "public" / "results.json"
FIGURE = ROOT / "docs" / "figures" / "public_replay.svg"

WIDTH, HEIGHT = 860, 430
PLOT_LEFT, PLOT_RIGHT = 60.0, 836.0
PLOT_TOP, PLOT_BOTTOM = 104.0, 368.0

_SERIES = "#257de0"
_INK = "#1f2328"
_INK_SECONDARY = "#59636e"
_REFERENCE_LIGHT = "#768390"
_GRID = "#e4e7eb"
_AXIS = "#b6bec8"
_SURFACE = "#ffffff"
_FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

_STYLE = (
    f"text{{fill:{_INK}}}"
    f".secondary{{fill:{_INK_SECONDARY}}}"
    f".grid{{stroke:{_GRID};stroke-width:1}}"
    f".axis{{stroke:{_AXIS};stroke-width:1}}"
    f".naive{{stroke:{_INK_SECONDARY};stroke-width:1.5;stroke-dasharray:6 4}}"
    f".interval{{stroke:{_SERIES};stroke-width:2}}"
    f".estimate{{fill:{_SERIES};stroke:{_SURFACE};stroke-width:2}}"
    f".discoverable{{stroke:{_INK};stroke-width:3}}"
    f".all{{fill:{_SURFACE};stroke:{_REFERENCE_LIGHT};stroke-width:2}}"
)


class Query(NamedTuple):
    """What the figure shows for one query."""

    name: str
    estimate: float
    low: float
    high: float
    discoverable: float
    everything: float

    @property
    def covered(self) -> bool:
        """Whether the interval contains the discoverable recall."""
        return self.low <= self.discoverable <= self.high


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemExit(f"results_figure: {what} is not a number")
    if not 0.0 <= value <= 1.0:
        raise SystemExit(f"results_figure: {what} is outside 0..1")
    return float(value)


def _order(query: Query) -> tuple[float, int, str]:
    digits = "".join(ch for ch in query.name if ch.isdigit())
    return (query.discoverable, int(digits) if digits else 0, query.name)


def queries(results: dict[str, Any]) -> list[Query]:
    """The plotted rows, ordered by the discoverable recall."""
    out: list[Query] = []
    for row in results["headline"]:
        name = str(row["need"])
        methods = row["methods"]["true"]
        default = methods["auto"]
        if _number(methods["naive"]["recall"], f"naive recall of {name}") != 1.0:
            raise SystemExit(f"results_figure: naive recall of {name} is not 100%")
        out.append(
            Query(
                name=name,
                estimate=_number(default["recall"], f"estimate of {name}"),
                low=_number(default["recall_low"], f"lower limit of {name}"),
                high=_number(default["recall_high"], f"upper limit of {name}"),
                discoverable=_number(row["true_recall_discoverable"], f"discoverable of {name}"),
                everything=_number(row["true_recall_all"], f"recall over all of {name}"),
            )
        )
    if not out:
        raise SystemExit("results_figure: the results hold no query")
    return sorted(out, key=_order)


def covered(rows: list[Query]) -> int:
    """How many intervals contain the discoverable recall."""
    return sum(row.covered for row in rows)


def y_of(recall: float) -> float:
    """The vertical position of a recall between 0 and 1."""
    return PLOT_BOTTOM - recall * (PLOT_BOTTOM - PLOT_TOP)


def x_of(index: int, count: int) -> float:
    """The horizontal centre of column ``index`` out of ``count``."""
    return PLOT_LEFT + (index + 0.5) * (PLOT_RIGHT - PLOT_LEFT) / count


def _c(value: float) -> str:
    text = f"{value:.1f}"
    return "0.0" if text == "-0.0" else text


def _text(x: float, y: float, body: str, *, size: int, extra: str = "") -> str:
    return f'<text x="{_c(x)}" y="{_c(y)}" font-size="{size}"{extra}>{escape(body)}</text>'


def _diamond(x: float, y: float, half: float = 5.0) -> str:
    points = ((x, y - half), (x + half, y), (x, y + half), (x - half, y))
    return "M" + " L".join(f"{_c(px)} {_c(py)}" for px, py in points) + " Z"


def _legend(y: float) -> list[str]:
    first, second, third = PLOT_LEFT, PLOT_LEFT + 230, PLOT_LEFT + 500
    return [
        '<g class="legend">',
        f'<line class="interval" x1="{_c(first + 6)}" y1="{_c(y - 9)}" '
        f'x2="{_c(first + 6)}" y2="{_c(y + 9)}"/>',
        f'<circle class="estimate" cx="{_c(first + 6)}" cy="{_c(y)}" r="4.0"/>',
        _text(first + 20, y + 4, "default estimate, 95% interval", size=12),
        f'<line class="discoverable" x1="{_c(second)}" y1="{_c(y)}" '
        f'x2="{_c(second + 18)}" y2="{_c(y)}"/>',
        _text(second + 26, y + 4, "recall over discoverable documents", size=12),
        f'<path class="all" d="{_diamond(third + 6, y)}"/>',
        _text(third + 20, y + 4, "recall over all relevant documents", size=12),
        "</g>",
    ]


def render(results: dict[str, Any]) -> str:
    """The SVG text for ``results`` (the parsed ``bench/public/results.json``)."""
    rows = queries(results)
    count = len(rows)
    inside = covered(rows)
    name = str(results["collection"]["name"])
    passes = int(results["headline_k"])
    level = f"{float(results['level']):.0%}"
    middle = (PLOT_LEFT + PLOT_RIGHT) / 2
    title = f"{name} replay: estimated recall after {passes} passes, one column per query"
    summary = (
        f"The {level} interval of the default estimate contains the discoverable recall "
        f"for {inside} of {count} queries."
    )
    description = (
        f"One column for each of {count} {name} queries, ordered by the discoverable recall. "
        f"Each column shows the default estimate of recall after {passes} passes as a dot on "
        f"its {level} interval, the recall over the relevant documents that the formulations "
        "in the pool return as a horizontal tick, and the recall over all relevant documents "
        f"as an open diamond. {summary} The naive figure is 100% for every query."
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" aria-labelledby="figure-title '
        f'figure-desc" font-family="{_FONT}">',
        f'<title id="figure-title">{escape(title)}</title>',
        f'<desc id="figure-desc">{escape(description)}</desc>',
        f"<style>{_STYLE}</style>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" fill="{_SURFACE}"/>',
        _text(PLOT_LEFT, 28, title, size=15, extra=' font-weight="600"'),
        _text(PLOT_LEFT, 47, summary, size=12, extra=' class="secondary"'),
        *_legend(70),
        '<g class="scale">',
    ]
    for tick in _TICKS:
        y = y_of(tick)
        kind = "axis" if tick == 0.0 else "grid"
        out.append(
            f'<line class="{kind}" x1="{_c(PLOT_LEFT)}" y1="{_c(y)}" '
            f'x2="{_c(PLOT_RIGHT)}" y2="{_c(y)}"/>'
        )
        out.append(
            _text(
                PLOT_LEFT - 8,
                y + 4,
                f"{tick:.0%}",
                size=11,
                extra=' class="secondary" text-anchor="end"',
            )
        )
    out += [
        _text(
            PLOT_LEFT - 8,
            PLOT_TOP - 16,
            "recall",
            size=11,
            extra=' class="secondary" text-anchor="end"',
        ),
        "</g>",
        f'<line class="naive" x1="{_c(PLOT_LEFT)}" y1="{_c(y_of(1.0))}" '
        f'x2="{_c(PLOT_RIGHT)}" y2="{_c(y_of(1.0))}"/>',
        _text(
            middle,
            PLOT_TOP - 8,
            "naive recall: 100% for every query",
            size=11,
            extra=' class="secondary" text-anchor="middle"',
        ),
    ]
    for index, row in enumerate(rows):
        x = x_of(index, count)
        out += [
            f'<g class="query" data-query="{escape(row.name)}">',
            f'<line class="interval" x1="{_c(x)}" y1="{_c(y_of(row.high))}" '
            f'x2="{_c(x)}" y2="{_c(y_of(row.low))}"/>',
            f'<path class="all" d="{_diamond(x, y_of(row.everything))}"/>',
            f'<line class="discoverable" x1="{_c(x - 9)}" y1="{_c(y_of(row.discoverable))}" '
            f'x2="{_c(x + 9)}" y2="{_c(y_of(row.discoverable))}"/>',
            f'<circle class="estimate" cx="{_c(x)}" cy="{_c(y_of(row.estimate))}" r="4.0"/>',
            _text(
                x,
                PLOT_BOTTOM + 17,
                row.name,
                size=11,
                extra=' class="secondary" text-anchor="middle"',
            ),
            "</g>",
        ]
    out += [
        _text(
            middle,
            PLOT_BOTTOM + 42,
            f"{count} queries, ordered by discoverable recall",
            size=12,
            extra=' text-anchor="middle"',
        ),
        "</svg>",
    ]
    text = "\n".join(out) + "\n"
    if not text.isascii():
        raise SystemExit("results_figure: the figure would hold a character outside ASCII")
    return text


def _shown(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--check", action="store_true", help="do not write; fail if stale")
    parser.add_argument("--results", type=Path, default=RESULTS, help="results file to draw")
    parser.add_argument("--output", type=Path, default=FIGURE, help="SVG file to write or check")
    options = parser.parse_args(argv)
    results = json.loads(options.results.read_text(encoding="utf-8"))
    expected = render(results)
    rows = queries(results)
    shown = _shown(options.output)
    count = f"the interval contains the discoverable recall for {covered(rows)} of {len(rows)}"
    current = options.output.read_text(encoding="utf-8") if options.output.is_file() else None
    if expected == current:
        print(f"{shown} is up to date ({count} queries)")
        return 0
    if options.check:
        print(f"{shown} is stale: run python tools/results_figure.py", file=sys.stderr)
        return 1
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(expected, encoding="utf-8")
    print(f"{shown} written ({count} queries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
