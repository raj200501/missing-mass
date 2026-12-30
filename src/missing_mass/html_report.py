"""Static HTML report with the species-accumulation curve of a set of runs.

The report is one self-contained file: no script, no external resource, no
network access when it is opened.  It shows the number of distinct entities
found after each run (the accumulation curve), the estimated size of the
discoverable universe with its interval as a reference line and band, the
yield forecast for the next runs as a continuation of the curve, and the
numbers behind the picture as tables.

The chart is an inline SVG.  Values appear on hover or keyboard focus through
CSS alone; every plotted number is also in the table below the chart, so
nothing depends on colour or on a pointer.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from html import escape

from missing_mass import __version__
from missing_mass.api import RECALL_NOTE
from missing_mass.core import Estimate
from missing_mass.forecasting import YieldForecast
from missing_mass.history import CaptureHistory

__all__ = ["accumulation", "render_report"]

_WIDTH, _HEIGHT = 760.0, 396.0
_LEFT, _RIGHT, _TOP, _BOTTOM = 58.0, 128.0, 38.0, 46.0
_CHAR = 6.7  # width budget per character of 12px text, for boxes that hold text

_STYLE = """
:root { color-scheme: light dark; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
.report { --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --series: #257de0; --ring: rgba(11,11,11,0.10);
  max-width: 820px; margin: 0 auto; padding: 28px 20px 40px; }
@media (prefers-color-scheme: dark) {
  .report { --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
    --grid: #303030; --axis: #474747; --series: #338ced; --ring: rgba(255,255,255,0.10); }
}
h1 { font-size: 22px; font-weight: 600; margin: 0 0 4px; }
h2 { font-size: 16px; font-weight: 600; margin: 28px 0 8px; }
p { margin: 8px 0; }
.sub, .note, footer { color: var(--ink-2); font-size: 13px; }
.tiles { display: flex; flex-wrap: wrap; gap: 12px; margin: 18px 0 6px; }
.tile { flex: 1 1 200px; background: var(--surface); border: 1px solid var(--ring);
  border-radius: 8px; padding: 12px 14px; }
.tile .label { color: var(--ink-2); font-size: 13px; }
.tile .value { font-size: 26px; font-weight: 600; line-height: 1.25; }
.tile .range { color: var(--ink-2); font-size: 13px; }
.card { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px;
  padding: 14px 14px 8px; }
svg { display: block; width: 100%; height: auto; }
svg text { font: 12px system-ui, -apple-system, "Segoe UI", sans-serif; fill: var(--ink-2);
  font-variant-numeric: tabular-nums; }
svg .strong { fill: var(--ink); }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.band { fill: var(--ink-2); opacity: 0.09; }
.ref { stroke: var(--ink-2); stroke-width: 1.5; stroke-dasharray: 6 4; fill: none; }
.line { stroke: var(--series); stroke-width: 2; fill: none; stroke-linejoin: round;
  stroke-linecap: round; }
.ahead { stroke-dasharray: 2 5; }
.dot { fill: var(--series); stroke: var(--surface); stroke-width: 2; }
.open { fill: var(--surface); stroke: var(--series); stroke-width: 2; }
.pt { outline: none; }
.pt .hit { fill: transparent; }
.pt .xh, .pt .tip { visibility: hidden; pointer-events: none; }
.pt:hover .xh, .pt:hover .tip, .pt:focus .xh, .pt:focus .tip { visibility: visible; }
.xh { stroke: var(--axis); stroke-width: 1; }
.tip rect { fill: var(--surface); stroke: var(--axis); stroke-width: 1; }
table { border-collapse: collapse; width: 100%; font-size: 14px;
  font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 5px 10px; border-bottom: 1px solid var(--grid); }
th { color: var(--ink-2); font-weight: 500; }
th:first-child, td:first-child { text-align: left; }
tr.ahead td { color: var(--ink-2); }
ul { margin: 8px 0; padding-left: 20px; }
footer { margin-top: 28px; }
@media print { .pt .xh, .pt .tip { display: none; } body { background: #ffffff; } }
"""


def accumulation(history: CaptureHistory) -> tuple[int, ...]:
    """Number of distinct entities found after each run, in run order."""
    total = 0
    out = []
    for new in history.new_per_run:
        total += int(new)
        out.append(total)
    return tuple(out)


def _num(value: float, digits: int = 1) -> str:
    """A count for display: thousands separators, no trailing ``.0``."""
    if math.isnan(value):
        return "not available"
    if math.isinf(value):
        return "unbounded"
    if abs(value) >= 1000 or float(value).is_integer():
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def _tick_label(value: float, top: float) -> str:
    """Axis label: in full on an axis below 10,000, compact (10K, 1.5M) beyond."""
    if top < 10_000 or value == 0:
        return _num(value)
    if top < 1_000_000:
        return f"{value / 1_000:g}K"
    return f"{value / 1_000_000:g}M"


def _runs(count: int) -> str:
    return "1 run" if count == 1 else f"{count} runs"


def _pct(value: float) -> str:
    return "not available" if math.isnan(value) else f"{100 * value:.1f}%"


def _ticks(top: float) -> list[float]:
    """Clean axis ticks from 0 to the first tick at or above ``top``.

    The step is 1, 2 or 5 times a power of ten, never below 1 (the axis counts
    entities), and gives at most six intervals.
    """
    top = max(top, 1.0)
    magnitude = 10.0 ** math.floor(math.log10(top))
    step = magnitude
    for factor in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
        step = max(factor * magnitude, 1.0)
        if top / step <= 6.0:
            break
    count = math.ceil(top / step - 1e-9)
    return [round(i * step, 6) for i in range(count + 1)]


def _tip(cx: float, lines: Sequence[str]) -> str:
    """Tooltip box at the top of the plot, on the side of ``cx`` that has room."""
    width = max(len(line) for line in lines) * _CHAR + 18
    height = 16.0 * len(lines) + 12
    x = cx + 10 if cx + 10 + width <= _WIDTH - 4 else cx - 10 - width
    x = max(4.0, x)
    y = _TOP + 4
    parts = [f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" rx="4"/>']
    for i, line in enumerate(lines):
        css = ' class="strong"' if i == 0 else ""
        parts.append(f'<text{css} x="{x + 9:.1f}" y="{y + 19 + 16 * i:.1f}">{escape(line)}</text>')
    return f'<g class="tip">{"".join(parts)}</g>'


def _chart(history: CaptureHistory, estimate: Estimate, forecast: YieldForecast | None) -> str:
    found = accumulation(history)
    k = len(found)
    d = float(found[-1]) if found else 0.0
    ahead = [] if forecast is None else [d + c for c in forecast.cumulative_new]
    n_points = k + len(ahead)

    n_hat = estimate.n_hat
    base = max([d, *ahead, n_hat if math.isfinite(n_hat) else 0.0, 1.0])
    band_fits = math.isfinite(estimate.ci_high) and estimate.ci_high <= 2.0 * base
    ticks = _ticks(max(base, estimate.ci_high) if band_fits else base)
    top = ticks[-1]

    plot_w, plot_h = _WIDTH - _LEFT - _RIGHT, _HEIGHT - _TOP - _BOTTOM
    step = plot_w / max(n_points, 1)
    right, bottom = _LEFT + plot_w, _TOP + plot_h

    def x(i: int) -> float:
        return _LEFT + (i + 0.5) * step

    def y(value: float) -> float:
        return bottom - plot_h * min(max(value, 0.0), top) / top

    out: list[str] = []
    label = (
        f"Accumulation curve: {_num(d)} distinct entities after {k} runs; "
        f"estimated universe {_num(n_hat)}"
    )
    out.append(
        f'<svg viewBox="0 0 {_WIDTH:.0f} {_HEIGHT:.0f}" role="img" aria-label="{escape(label)}">'
    )
    for tick in ticks:
        css = "axis" if tick == 0 else "grid"
        out.append(
            f'<line class="{css}" x1="{_LEFT}" x2="{right:.1f}" y1="{y(tick):.1f}" '
            f'y2="{y(tick):.1f}"/>'
            f'<text x="{_LEFT - 8}" y="{y(tick) + 4:.1f}" text-anchor="end">'
            f"{_tick_label(tick, top)}</text>"
        )
    every = math.ceil(n_points / 14)
    for i in range(n_points):
        if i % every == 0:
            out.append(
                f'<text x="{x(i):.1f}" y="{bottom + 18:.1f}" text-anchor="middle">{i + 1}</text>'
            )
    out.append(
        f'<text x="{_LEFT + plot_w / 2:.1f}" y="{_HEIGHT - 8:.1f}" text-anchor="middle">run</text>'
        f'<text x="{_LEFT - 44}" y="{_TOP - 18:.1f}">distinct entities found</text>'
    )

    if math.isfinite(n_hat) and n_hat > 0:
        band_low = min(estimate.ci_low, top)
        band_high = estimate.ci_high if band_fits else top
        if band_high > band_low:
            out.append(
                f'<rect class="band" x="{_LEFT}" y="{y(band_high):.1f}" width="{plot_w:.1f}" '
                f'height="{y(band_low) - y(band_high):.1f}"/>'
            )
        out.append(
            f'<line class="ref" x1="{_LEFT}" x2="{right:.1f}" y1="{y(n_hat):.1f}" '
            f'y2="{y(n_hat):.1f}"/>'
            f'<text class="strong" x="{_LEFT + 8}" '
            f'y="{y(n_hat) + (16 if y(n_hat) - _TOP < 16 else -7):.1f}">'
            f"estimated universe {_num(n_hat, 0)}</text>"
        )

    if found:
        points = " ".join(f"{x(i):.1f},{y(float(v)):.1f}" for i, v in enumerate(found))
        out.append(f'<polyline class="line" points="{points}"/>')
    if ahead:
        chain = [(x(k - 1), y(d))] + [(x(k + j), y(v)) for j, v in enumerate(ahead)]
        points = " ".join(f"{px:.1f},{py:.1f}" for px, py in chain)
        out.append(f'<polyline class="line ahead" points="{points}"/>')
    radius = max(2.0, min(4.5, step / 3))
    for i, v in enumerate(found):
        out.append(f'<circle class="dot" cx="{x(i):.1f}" cy="{y(float(v)):.1f}" r="{radius:.1f}"/>')
    for j, expected in enumerate(ahead):
        out.append(
            f'<circle class="open" cx="{x(k + j):.1f}" cy="{y(expected):.1f}" '
            f'r="{radius - 0.5:.1f}"/>'
        )

    if found:
        px, py = x(k - 1), y(d)
        if bottom - py < 30:
            out.append(
                f'<text class="strong" x="{px:.1f}" y="{py - 11:.1f}" text-anchor="middle">'
                f"{_num(d)} found</text>"
            )
        else:
            out.append(
                f'<text class="strong" x="{px + 8:.1f}" y="{py + 19:.1f}">{_num(d)} found</text>'
            )
    if ahead:
        # Keep the end label clear of the reference line when the two are close.
        near = math.isfinite(n_hat) and abs(y(ahead[-1]) - y(n_hat)) < 12
        out.append(
            f'<text class="strong" x="{x(n_points - 1) + 10:.1f}" '
            f'y="{y(ahead[-1]) + (17 if near else 4):.1f}">{_num(ahead[-1], 0)} expected</text>'
        )

    for i in range(n_points):
        if i < k:
            run_id = history.run_ids[i]
            name = run_id if len(run_id) <= 28 else run_id[:27] + "..."
            lines = [
                f"run {i + 1}: {name}",
                f"{_num(float(found[i]))} found so far",
                f"{_num(float(history.new_per_run[i]))} new of "
                f"{_num(float(history.run_sizes[i]))} returned",
            ]
            cy = y(float(found[i]))
        else:
            assert forecast is not None
            j = i - k
            lines = [
                f"run {i + 1} (forecast)",
                f"{_num(ahead[j])} expected in total",
                f"{_num(forecast.expected_new[j])} new expected",
            ]
            if j == 0:
                pi_low, pi_high = forecast.prediction_interval_next
                pct = round(100 * forecast.level)
                lines.append(
                    f"{pct}% prediction interval: {_num(float(pi_low))} to "
                    f"{_num(float(pi_high))} new"
                )
            cy = y(ahead[j])
        out.append(
            f'<g class="pt" tabindex="0" aria-label="{escape("; ".join(lines))}">'
            f'<rect class="hit" x="{x(i) - step / 2:.1f}" y="{_TOP}" width="{step:.1f}" '
            f'height="{plot_h:.1f}"/>'
            f'<line class="xh" x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{_TOP}" y2="{bottom:.1f}"/>'
            f'<circle class="xh" cx="{x(i):.1f}" cy="{cy:.1f}" r="7" fill="none"/>'
            f"{_tip(x(i), lines)}</g>"
        )
    out.append("</svg>")
    return "".join(out)


def _tiles(estimate: Estimate) -> str:
    pct = round(100 * estimate.level)
    low, high = estimate.recall_ci
    tiles = [
        (
            "Distinct entities found",
            _num(float(estimate.n_observed)),
            f"in {_runs(estimate.n_runs)}",
        ),
        (
            "Estimated discoverable universe",
            _num(estimate.n_hat),
            f"{pct}% interval {_num(estimate.ci_low)} to {_num(estimate.ci_high)}",
        ),
        (
            "Estimated recall",
            _pct(estimate.recall),
            f"{pct}% interval {_pct(low)} to {_pct(high)}",
        ),
    ]
    return "".join(
        f'<div class="tile"><div class="label">{escape(label)}</div>'
        f'<div class="value">{escape(value)}</div><div class="range">{escape(note)}</div></div>'
        for label, value, note in tiles
    )


def _runs_table(history: CaptureHistory, forecast: YieldForecast | None) -> str:
    found = accumulation(history)
    with_cost = history.costs is not None
    head = ["run", "returned", "new", "seen before", "found so far"]
    if with_cost:
        head.append("cost")
    rows = ["<tr>" + "".join(f"<th>{name}</th>" for name in head) + "</tr>"]
    for i, run_id in enumerate(history.run_ids):
        cells = [
            f"{i + 1}: {escape(run_id)}",
            _num(float(history.run_sizes[i])),
            _num(float(history.new_per_run[i])),
            _num(float(history.recaptures[i])),
            _num(float(found[i])),
        ]
        if history.costs is not None:
            cells.append(f"{history.costs[i]:g}")
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    if forecast is not None:
        total = float(found[-1]) if found else 0.0
        for j, (new, cumulative) in enumerate(
            zip(forecast.expected_new, forecast.cumulative_new, strict=True)
        ):
            cells = [
                f"{len(found) + j + 1}: forecast",
                "",
                _num(new),
                "",
                _num(total + cumulative),
            ]
            if with_cost:
                cells.append("")
            rows.append('<tr class="ahead">' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "<table>" + "".join(rows) + "</table>"


def _comparison_table(comparison: Mapping[str, Estimate | str]) -> str:
    rows = ["<tr><th>estimator</th><th>universe</th><th>interval</th><th>recall</th></tr>"]
    for name, value in comparison.items():
        if isinstance(value, str):
            rows.append(f'<tr><td>{escape(name)}</td><td colspan="3">{escape(value)}</td></tr>')
            continue
        rows.append(
            f"<tr><td>{escape(name)}</td><td>{_num(value.n_hat)}</td>"
            f"<td>{_num(value.ci_low)} to {_num(value.ci_high)}</td>"
            f"<td>{_pct(value.recall)}</td></tr>"
        )
    return "<table>" + "".join(rows) + "</table>"


def render_report(
    history: CaptureHistory,
    estimate: Estimate,
    *,
    forecast: YieldForecast | None = None,
    comparison: Mapping[str, Estimate | str] | None = None,
    title: str = "Recall report",
    notes: Sequence[str] = (),
) -> str:
    """Render the report for ``history`` as one self-contained HTML document.

    Parameters
    ----------
    history:
        The capture history of the runs.
    estimate:
        The estimate to report (from :func:`missing_mass.estimate`).
    forecast:
        Optional yield forecast; drawn as a continuation of the curve.
    comparison:
        Optional results of other estimators (from
        :func:`missing_mass.api.estimate_all`), listed in a table.
    title:
        Heading and document title.
    notes:
        Extra remarks listed with the warnings (for example why a forecast is
        missing).

    Returns
    -------
    str
        The HTML document.  It contains no script and refers to no external
        resource.
    """
    pct = round(100 * estimate.level)
    remarks = [*estimate.warnings, *(forecast.warnings if forecast is not None else ()), *notes]
    body: list[str] = [
        f"<h1>{escape(title)}</h1>",
        f'<p class="sub">{_runs(estimate.n_runs)}, estimator {escape(estimate.method)}, '
        f"{pct}% intervals (method: {escape(estimate.interval_method)})</p>",
        f'<div class="tiles">{_tiles(estimate)}</div>',
        f'<p class="note">{escape(RECALL_NOTE)}</p>',
        "<h2>Accumulation curve</h2>",
        f'<div class="card">{_chart(history, estimate, forecast)}</div>',
    ]
    legend = [
        "Filled points: distinct entities found after each run.",
        f"Dashed line and band: the estimated universe and its {pct}% interval.",
    ]
    if math.isfinite(estimate.n_hat) and not (
        math.isfinite(estimate.ci_high)
        and estimate.ci_high <= _plotted_top(history, estimate, forecast)
    ):
        legend.append(
            f"The upper limit of the interval ({_num(estimate.ci_high)}) lies beyond the plotted "
            "range."
        )
    if forecast is not None:
        next_low, next_high = forecast.prediction_interval_next
        legend.append(
            "Open points: expected totals after further runs. The next run is expected to add "
            f"{_num(forecast.expected_new[0])} new entities ({round(100 * forecast.level)}% "
            f"prediction interval {_num(float(next_low))} to {_num(float(next_high))}). "
            "The forecast is reliable for up "
            f"to {_runs(forecast.valid_horizon)} ahead and assumes that future runs differ from "
            "the past ones as the past ones differ from each other."
        )
    body.append(f'<p class="note">{escape(" ".join(legend))}</p>')
    body.append("<h2>Runs</h2>")
    body.append(_runs_table(history, forecast))
    if comparison:
        body.append("<h2>All estimators</h2>")
        body.append(_comparison_table(comparison))
    if remarks:
        body.append("<h2>Warnings</h2>")
        body.append("<ul>" + "".join(f"<li>{escape(text)}</li>" for text in remarks) + "</ul>")
    body.append(f"<footer>missing-mass {escape(__version__)}</footer>")
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{_STYLE}</style></head>"
        f'<body><main class="report">{"".join(body)}</main></body></html>\n'
    )


def _plotted_top(
    history: CaptureHistory, estimate: Estimate, forecast: YieldForecast | None
) -> float:
    """Largest value of the vertical axis that the interval may reach in the chart."""
    found = accumulation(history)
    d = float(found[-1]) if found else 0.0
    base = max(d, estimate.n_hat if math.isfinite(estimate.n_hat) else 0.0, 1.0)
    if forecast is not None:
        base = max(base, d + forecast.cumulative_new[-1])
    return 2.0 * base
