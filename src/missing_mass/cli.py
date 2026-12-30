"""Command-line interface: ``missing-mass <command> ...``."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from missing_mass import __version__
from missing_mass.api import (
    DEFAULT_METHOD_RULE,
    METHODS,
    RECALL_NOTE,
    estimate,
    estimate_all,
    forecast,
    should_stop,
)
from missing_mass.core import Estimate, MissingMassError
from missing_mass.diagnostics import Diagnostics, diagnose
from missing_mass.forecasting import YieldForecast
from missing_mass.history import CaptureHistory
from missing_mass.io import InputError, LoadResult, load_runs, write_run_files, write_runs
from missing_mass.records import Record, Run
from missing_mass.resolution import Resolution, ResolutionConfig, resolve, threshold_sensitivity
from missing_mass.stopping import RULES, SCHEDULES, StopDecision

__all__ = ["main"]

EXIT_OK = 0
EXIT_CONTINUE = 1
EXIT_ERROR = 2

#: Exit status when the reader of standard output went away: what a shell
#: reports for a command stopped by SIGPIPE (128 + 13).
EXIT_PIPE = 141

#: Thresholds reported by ``resolve --sensitivity`` (above 1 means exact keys only).
SENSITIVITY_THRESHOLDS: tuple[float, ...] = (1.01, 0.95, 0.90, 0.85, 0.80, 0.70)


def _fmt(value: float | None, digits: int = 1) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    if math.isinf(value):
        return "unbounded"
    return f"{value:,.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{100.0 * value:.1f}%"


def _dump(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


# --------------------------------------------------------------------- input


def _add_input_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("paths", nargs="+", metavar="RUNS", help="JSON Lines file(s) with runs")
    parser.add_argument(
        "--layout",
        choices=("auto", "per-run", "long"),
        default="auto",
        help="per-run: one file per run; long: one record per run and entity (default: auto)",
    )
    parser.add_argument(
        "--adapter",
        choices=("generic", "findall"),
        default="generic",
        help="input format: generic JSONL records or recorded FindAll result documents",
    )
    parser.add_argument("--strict", action="store_true", help="fail on the first malformed record")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
        help="name-similarity threshold between 0 and 1 for merging near-duplicate entities "
        "(default 0.90)",
    )
    parser.add_argument(
        "--no-fuzzy", action="store_true", help="merge on exact canonical keys only"
    )


def _refuse_overwrite(output: str, inputs: Sequence[str]) -> None:
    """Fail before any work if writing ``output`` would replace an input file."""
    target = Path(output)
    for name in inputs:
        source = Path(name)
        try:
            same = target.exists() and source.exists() and target.samefile(source)
        except OSError:
            same = False
        if same:
            raise ValueError(f"{output} is one of the input files; choose another output file")


def _load(args: argparse.Namespace) -> tuple[LoadResult, Resolution]:
    if args.threshold > 1.0:
        # The Python API reads a value above 1 as "no fuzzy merging"; on the
        # command line that is far more likely to be 90 typed for 0.90.
        raise ValueError(
            f"--threshold is a similarity between 0 and 1, got {args.threshold:g}; "
            "use --no-fuzzy to switch fuzzy matching off"
        )
    loaded = load_runs(args.paths, layout=args.layout, adapter=args.adapter, strict=args.strict)
    if loaded.n_records == 0 and loaded.n_skipped > 0:
        # Nothing was accepted and something was dropped: the files do not
        # hold what the options say they hold.  Reporting "no runs" or "no
        # entities" here would hide the cause.
        first = loaded.issues[0]
        where = f"{first.path}:{first.line}" if first.line else first.path
        raise InputError(
            f"every one of the {loaded.n_skipped} input record(s) was skipped as malformed; "
            f"the first problem is {where}: {first.message}. Check --layout and --adapter"
        )
    config = ResolutionConfig(threshold=args.threshold, fuzzy=not args.no_fuzzy)
    return loaded, resolve(loaded.runs, config)


#: A line of text output wider than ``_WIDTH`` is folded to ``_FOLDED_WIDTH``.
#: 88 characters is about what a code block on a repository page shows before
#: it cuts a line off; folded lines keep to a terminal's 80.
_WIDTH = 88
_FOLDED_WIDTH = 80


def _fold(line: str) -> list[str]:
    """``line`` as it is, or broken at spaces when it is wider than ``_WIDTH``."""
    if len(line) <= _WIDTH:
        return [line]
    indent = len(line) - len(line.lstrip(" "))
    return textwrap.wrap(
        line,
        width=_FOLDED_WIDTH,
        subsequent_indent=" " * (indent + 4),
        break_long_words=False,
        break_on_hyphens=False,
    )


def _say(text: str = "") -> None:
    """Print text output for a reader; lines wider than ``_WIDTH`` are folded."""
    for line in text.split("\n"):
        print("\n".join(_fold(line)))


def _input_summary(loaded: LoadResult, resolution: Resolution) -> dict[str, Any]:
    summary: dict[str, Any] = dict(resolution.history.summary())
    summary["records"] = loaded.n_records
    summary["skipped_records"] = loaded.n_skipped
    summary["issues"] = [f"{i.path}:{i.line}: {i.message}" for i in loaded.issues[:20]]
    summary["resolution"] = dict(resolution.stats)
    return summary


def _input_lines(loaded: LoadResult, history: CaptureHistory) -> list[str]:
    lines = [f"{history.n_runs} runs, {history.n_observed} distinct entities after resolution"]
    if loaded.n_skipped:
        lines.append(
            f"skipped {loaded.n_skipped} malformed record(s); use --strict to fail instead"
        )
    return lines


def _runs_table(history: CaptureHistory) -> list[str]:
    lines = [f"  {'run':<24}{'size':>8}{'new':>8}{'seen before':>13}{'cost':>10}"]
    for t, run_id in enumerate(history.run_ids):
        cost = "-" if history.costs is None else f"{history.costs[t]:g}"
        lines.append(
            f"  {run_id[:23]:<24}{int(history.run_sizes[t]):>8}{int(history.new_per_run[t]):>8}"
            f"{int(history.recaptures[t]):>13}{cost:>10}"
        )
    return lines


# ------------------------------------------------------------------ estimate


def _estimate_lines(result: Estimate) -> list[str]:
    pct = round(100 * result.level)
    low, high = result.recall_ci
    details = result.details
    selected = " (selected by auto)" if details.get("selected_by") == "auto" else ""
    model = details.get("model")
    head = f"method: {result.method}{selected}"
    if details.get("averaged"):
        head += f", weighted average of {details['n_models_averaged']} models (best: {model})"
    elif model:
        head += f", model {model}"
    lines = [head]
    lines.append(f"  estimated total N    {_fmt(result.n_hat)}   (se {_fmt(result.se)})")
    lines.append(
        f"  {pct}% interval for N   [{_fmt(result.ci_low)}, {_fmt(result.ci_high)}]"
        f"   ({result.interval_method})"
    )
    lines.append(f"  estimated unseen     {_fmt(result.unseen)}")
    lines.append(
        f"  estimated recall     {_pct(result.recall)}   "
        f"{pct}% interval [{_pct(low)}, {_pct(high)}]"
    )
    lines.append("  naive recall         100.0%   (found / union of all runs, by construction)")
    return lines


def _comparison_lines(history: CaptureHistory, level: float) -> list[str]:
    pct = round(100 * level)
    lines = [
        "all estimators on the same runs:",
        f"  {'method':<26}{'N':>10}{f'{pct}% interval for N':>26}{'recall':>9}",
    ]
    for name, value in estimate_all(history, level=level).items():
        if isinstance(value, str):
            lines.append(f"  {name:<26}{'n/a':>10}   ({value})")
            continue
        interval = f"[{_fmt(value.ci_low)}, {_fmt(value.ci_high)}]"
        lines.append(f"  {name:<26}{_fmt(value.n_hat):>10}{interval:>26}{_pct(value.recall):>9}")
    return lines


#: Every bootstrap replicate fits the estimator once more; beyond this many
#: the command would run for hours, and a count that large is a slip.
_MAX_BOOTSTRAP = 100_000


def _cmd_estimate(args: argparse.Namespace) -> int:
    if args.bootstrap < 0 or 0 < args.bootstrap < 20 or args.bootstrap > _MAX_BOOTSTRAP:
        raise ValueError(
            f"--bootstrap takes 0 (analytic interval) or at least 20 and at most "
            f"{_MAX_BOOTSTRAP} replicates, got {args.bootstrap}"
        )
    loaded, resolution = _load(args)
    history = resolution.history
    result = estimate(
        history, args.method, level=args.level, bootstrap=args.bootstrap, seed=args.seed
    )
    if args.json:
        payload: dict[str, Any] = {
            "input": _input_summary(loaded, resolution),
            "estimate": result.to_dict(),
            "recall_note": RECALL_NOTE,
        }
        if args.all:
            payload["all_estimators"] = {
                name: value if isinstance(value, str) else value.to_dict()
                for name, value in estimate_all(history, level=args.level).items()
            }
        _dump(payload)
        return EXIT_OK
    _say("\n".join(_input_lines(loaded, history)))
    _say("\n".join(_runs_table(history)))
    _say()
    _say("\n".join(_estimate_lines(result)))
    if args.all:
        _say()
        _say("\n".join(_comparison_lines(history, args.level)))
    _say()
    _say(RECALL_NOTE)
    for warning in result.warnings:
        _say(f"warning: {warning}")
    return EXIT_OK


# ------------------------------------------------------------------ diagnose


def _diagnostics_lines(report: Diagnostics) -> list[str]:
    het = report.heterogeneity
    lines = [
        f"{report.n_runs} runs, {report.n_observed} distinct entities, "
        f"{report.recaptures} re-detections",
        "",
        "heterogeneity (do entities differ in how discoverable they are?)",
    ]
    if het.testable:
        lines.append(
            f"  {het.verdict}: likelihood-ratio statistic {het.lr_statistic:.2f}, "
            f"p = {het.p_value:.3g}; estimated CV of detection probabilities {_fmt(het.cv, 2)}"
        )
    else:
        lines.append(f"  {het.verdict}")
    lines.append("")
    lines.append(
        f"dependence between pairs of runs (pair term added to the {report.dependence_baseline} "
        "model; p-values Holm-adjusted)"
    )
    if not report.pairs:
        lines.append("  not testable with fewer than two runs")
    else:
        lines.append(
            f"  {'runs':<34}{'overlap':>8}{'Jaccard':>9}{'log-odds':>10}{'adj. p':>10}  verdict"
        )
        for pair in report.pairs:
            label = f"{pair.run_a[:15]} ~ {pair.run_b[:15]}"
            odds = "n/a" if math.isnan(pair.log_odds) else f"{pair.log_odds:+.2f}"
            p_adj = "n/a" if math.isnan(pair.p_adjusted) else f"{pair.p_adjusted:.3g}"
            jaccard = "n/a" if math.isnan(pair.jaccard) else f"{pair.jaccard:.2f}"
            verdict = "dependent" if pair.flagged else "-"
            lines.append(
                f"  {label:<34}{pair.overlap:>8}{jaccard:>9}{odds:>10}{p_adj:>10}  {verdict}"
            )
    lines.append("")
    lines.append("estimator assumptions on this input")
    for check in report.assumptions:
        if not check.applicable:
            status = "not applicable"
        elif check.violations:
            status = "violated"
        else:
            status = "ok"
        lines.append(f"  {check.method:<26}{status}")
        lines.extend(f"      - {note}" for note in check.violations)
    lines.append("")
    lines.append("run design")
    if report.design:
        lines.extend(f"  [{finding.severity}] {finding.message}" for finding in report.design)
    else:
        lines.append("  no problems found")
    lines.append("")
    lines.append("guidance for designing passes")
    lines.extend(f"  {i}. {text}" for i, text in enumerate(report.guidance, start=1))
    return lines


def _cmd_diagnose(args: argparse.Namespace) -> int:
    loaded, resolution = _load(args)
    report = diagnose(resolution.history, alpha=args.alpha)
    if args.json:
        _dump({"input": _input_summary(loaded, resolution), "diagnostics": report.to_dict()})
        return EXIT_OK
    if loaded.n_skipped:
        _say(f"skipped {loaded.n_skipped} malformed record(s); use --strict to fail instead")
    _say("\n".join(_diagnostics_lines(report)))
    return EXIT_OK


# ------------------------------------------------------------------ forecast


def _forecast_lines(history: CaptureHistory, result: YieldForecast) -> list[str]:
    pct = round(100 * result.level)
    lines = [
        f"yield forecast for the next {result.horizon} run(s) after {history.n_runs} runs "
        f"and {history.n_observed} entities (method {result.method})",
        f"  {'run':>6}{'expected new':>15}{'cumulative':>13}",
    ]
    for step, (new, total) in enumerate(
        zip(result.expected_new, result.cumulative_new, strict=True), start=1
    ):
        lines.append(f"  {f'+{step}':>6}{new:>15.1f}{total:>13.1f}")
    low, high = result.prediction_interval_next
    lines.append("")
    lines.append(
        f"next run: {result.expected_new[0]:.1f} new entities expected "
        f"(se {_fmt(result.se_next)}); lower bound {result.lower_next:.1f}, "
        f"Good-Turing upper bound {result.upper_next:.1f}"
    )
    lines.append(f"  {pct}% prediction interval for the number actually returned: {low} to {high}")
    if result.cost_next is not None and result.cost_per_new is not None:
        text = f"  cost of the next run {result.cost_next:g}: {_fmt(result.cost_per_new, 3)} per "
        text += "expected new entity"
        if result.cost_per_new_ci is not None:
            c_low, c_high = result.cost_per_new_ci
            text += f" ({pct}% interval {_fmt(c_low, 3)} to {_fmt(c_high, 3)})"
        lines.append(text)
    lines.append(
        f"valid range: the point forecast is reliable up to {result.valid_horizon} run(s) "
        "ahead; it assumes future runs differ from the past ones as the past ones differ "
        "from each other"
    )
    lines.extend(f"warning: {note}" for note in result.warnings)
    return lines


def _cmd_forecast(args: argparse.Namespace) -> int:
    loaded, resolution = _load(args)
    history = resolution.history
    result = forecast(
        history,
        args.horizon,
        method=args.method,
        next_size=args.next_size,
        next_cost=args.next_cost,
        level=args.level,
        allow_long_horizon=args.allow_long_horizon,
    )
    if args.json:
        _dump({"input": _input_summary(loaded, resolution), "forecast": result.to_dict()})
        return EXIT_OK
    _say("\n".join(_input_lines(loaded, history)))
    _say("\n".join(_forecast_lines(history, result)))
    return EXIT_OK


# -------------------------------------------------------------------- report


def _cmd_report(args: argparse.Namespace) -> int:
    from missing_mass.html_report import render_report

    _refuse_overwrite(args.output, args.paths)
    loaded, resolution = _load(args)
    history = resolution.history
    result = estimate(history, args.method, level=args.level)
    notes: list[str] = []
    if loaded.n_skipped:
        notes.append(f"{loaded.n_skipped} malformed record(s) were skipped when reading the runs")
    horizon = min(history.n_runs, 3) if args.horizon is None else args.horizon
    if horizon < 0:
        raise ValueError("--horizon must not be negative")
    if horizon > 2 * history.n_runs:
        raise ValueError(
            f"--horizon {horizon} exceeds twice the {history.n_runs} runs made; "
            "the report does not forecast that far"
        )
    predicted: YieldForecast | None = None
    if horizon > 0:
        try:
            predicted = forecast(history, horizon, level=args.level)
        except MissingMassError as exc:
            notes.append(f"no yield forecast: {exc}")
    comparison = estimate_all(history, level=args.level) if args.all else None
    text = render_report(
        history,
        result,
        forecast=predicted,
        comparison=comparison,
        title=args.title,
        notes=notes,
    )
    path = Path(args.output)
    try:
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise InputError(_unwritable(path, exc)) from exc
    print(f"wrote {path} ({history.n_runs} runs, {history.n_observed} distinct entities)")
    return EXIT_OK


# ---------------------------------------------------------------------- stop


def _stop_lines(decision: StopDecision, method: str) -> list[str]:
    if decision.delta is None:
        control = "point estimates, no error control"
    else:
        control = (
            f"total error probability {decision.delta:g} spread over the looks "
            f"(schedule {decision.schedule})"
        )
    lines = [f"rule: {decision.rule}; estimator {method}; {control}"]
    lines.append(
        f"  {'after run':>9}{'found':>7}{'N':>9}{'recall':>8}{'recall >=':>11}"
        f"{'new next':>9}{'cost/new':>9}{'cum. cost':>10}  decision"
    )
    for look in decision.looks:
        verdict = "STOP" if look.stop else "continue"
        lines.append(
            f"  {look.run_index:>9}{look.n_observed:>7}{_fmt(look.n_hat):>9}"
            f"{_pct(look.recall_hat):>8}{_pct(look.recall_lower):>11}"
            f"{_fmt(look.expected_new):>9}{_fmt(look.cost_per_new, 3):>9}"
            f"{look.cumulative_cost:>10g}  {verdict}"
        )
    lines.append("")
    word = "stop" if decision.stop else "continue"
    message = decision.message
    lines.append(word.upper() + message[len(word) :] if message.startswith(word) else message)
    return lines


def _cmd_stop(args: argparse.Namespace) -> int:
    loaded, resolution = _load(args)
    history = resolution.history
    decision = should_stop(
        history,
        rule=args.rule,
        target_recall=args.target_recall,
        budget=args.budget,
        delta=None if args.point else args.delta,
        method=args.method,
        schedule=args.schedule,
        max_looks=args.max_looks,
        min_runs=args.min_runs,
    )
    status = EXIT_OK
    if args.exit_code and not decision.stop:
        status = EXIT_CONTINUE
    if args.json:
        _dump({"input": _input_summary(loaded, resolution), "decision": decision.to_dict()})
        return status
    _say("\n".join(_input_lines(loaded, history)))
    _say("\n".join(_stop_lines(decision, args.method)))
    if args.rule == "recall":
        _say()
        _say(RECALL_NOTE)
    return status


# ------------------------------------------------------------------- resolve


def _resolved_runs(resolution: Resolution) -> tuple[Run, ...]:
    """The runs with every record replaced by its resolved entity (key as id)."""
    history = resolution.history
    runs: list[Run] = []
    for t, run_id in enumerate(history.run_ids):
        records = tuple(
            Record(id=entity.key, name=entity.name, count=int(history.counts[i, t]))
            for i, entity in enumerate(resolution.entities)
            if history.counts[i, t] > 0
        )
        cost = None if history.costs is None else float(history.costs[t])
        runs.append(Run(run_id, records, cost))
    return tuple(runs)


def _resolve_lines(resolution: Resolution, limit: int) -> list[str]:
    stats = resolution.stats
    fuzzy = "on" if resolution.config.fuzzy else "off"
    lines = [
        f"{stats['n_runs']} runs, {stats['n_records']} records -> {stats['n_entities']} entities",
        f"  exact-key merges {stats['n_exact_merges']}, fuzzy merges {stats['n_fuzzy_merges']} "
        f"(threshold {resolution.config.threshold:g}, fuzzy {fuzzy}), "
        f"vetoed links {stats['n_vetoed']}",
        f"  duplicates inside a run {stats['n_within_run_duplicates']}, "
        f"records dropped for lack of a key {stats['n_dropped']}",
    ]
    shown = resolution.entities[:limit] if limit >= 0 else resolution.entities
    if shown:
        lines.append("")
        lines.append(f"entities (first {len(shown)} of {len(resolution.entities)}):")
        lines.append(f"  {'key':<44}{'records':>8}{'runs':>6}  name")
        for entity in shown:
            lines.append(
                f"  {entity.key[:43]:<44}{entity.n_records:>8}{len(entity.runs):>6}  {entity.name}"
                + (f"  (also: {', '.join(entity.aliases[:3])})" if entity.aliases else "")
            )
    return lines


def _sensitivity_lines(resolution: Resolution, runs: Sequence[Run], level: float) -> list[str]:
    rows = threshold_sensitivity(
        runs,
        SENSITIVITY_THRESHOLDS,
        lambda history: estimate(history, "auto", level=level),
        resolution.config,
    )
    pct = round(100 * level)
    lines = [
        "sensitivity of the estimate to the merge threshold (lower threshold: more merging):",
        f"  {'threshold':>10}{'entities':>10}{'fuzzy merges':>14}{'N':>10}"
        f"{f'{pct}% interval for N':>26}{'recall':>9}",
    ]
    for row in rows:
        label = "exact only" if row.threshold > 1.0 else f"{row.threshold:.2f}"
        interval = f"[{_fmt(row.ci_low)}, {_fmt(row.ci_high)}]"
        lines.append(
            f"  {label:>10}{row.n_entities:>10}{row.n_fuzzy_merges:>14}{_fmt(row.n_hat):>10}"
            f"{interval:>26}{_pct(row.recall):>9}"
        )
    return lines


def _cmd_resolve(args: argparse.Namespace) -> int:
    if args.output:
        _refuse_overwrite(args.output, args.paths)
    loaded, resolution = _load(args)
    if args.output:
        write_runs(_resolved_runs(resolution), args.output)
    if args.json:
        payload = resolution.to_dict()
        payload["skipped_records"] = loaded.n_skipped
        if args.sensitivity:
            payload["sensitivity"] = [
                {
                    "threshold": None if row.threshold > 1.0 else row.threshold,
                    "n_entities": row.n_entities,
                    "n_fuzzy_merges": row.n_fuzzy_merges,
                    "n_hat": row.n_hat if math.isfinite(row.n_hat) else None,
                    "ci_low": row.ci_low if math.isfinite(row.ci_low) else None,
                    "ci_high": row.ci_high if math.isfinite(row.ci_high) else None,
                    "recall": row.recall if math.isfinite(row.recall) else None,
                }
                for row in threshold_sensitivity(
                    loaded.runs,
                    SENSITIVITY_THRESHOLDS,
                    lambda history: estimate(history, "auto", level=args.level),
                    resolution.config,
                )
            ]
        _dump(payload)
        return EXIT_OK
    if loaded.n_skipped:
        _say(f"skipped {loaded.n_skipped} malformed record(s); use --strict to fail instead")
    _say("\n".join(_resolve_lines(resolution, args.limit)))
    for key in args.explain or ():
        _say()
        try:
            _say("\n".join(resolution.explain(key)))
        except KeyError:
            raise ValueError(
                f"unknown entity key {key!r}; keys are listed in the first column"
            ) from None
    if args.sensitivity:
        _say()
        _say("\n".join(_sensitivity_lines(resolution, loaded.runs, args.level)))
    if args.output:
        _say()
        print(f"wrote the resolved runs to {args.output}")
    return EXIT_OK


# ------------------------------------------------------------------ simulate


def _refuse_stale_runs(directory: str, names: Sequence[str]) -> None:
    """Refuse to write a simulated world next to run files of another one.

    Files that this invocation writes are replaced.  A run file that it would
    leave alone belongs to something else, and a glob over the directory
    would then read both as one set of runs.
    """
    target = Path(directory)
    if not target.is_dir():
        return
    stale = sorted(path.name for path in target.glob("*.jsonl") if path.name not in set(names))
    if stale:
        shown = ", ".join(stale[:3]) + (", ..." if len(stale) > 3 else "")
        raise ValueError(
            f"{directory} already holds {shown}, which this command would not replace, so the "
            "directory would mix two sets of runs; choose an empty directory or remove them"
        )


#: ``simulate`` draws the whole world in memory, about 200 bytes per entity and
#: run.  Beyond this many entity-run pairs it refuses instead of trying.
_MAX_SIMULATED_PAIRS = 10_000_000


def _cmd_simulate(args: argparse.Namespace) -> int:
    from missing_mass.simulate import WorldConfig, simulate_world

    if args.entities > 0 and args.runs > 0 and args.entities * args.runs > _MAX_SIMULATED_PAIRS:
        raise ValueError(
            f"--entities {args.entities} times --runs {args.runs} is more than the "
            f"{_MAX_SIMULATED_PAIRS} entity-run pairs this command draws in memory "
            "(about 200 bytes each); simulate a smaller world"
        )
    _refuse_stale_runs(
        args.output_dir, [f"{args.prefix}{t}.jsonl" for t in range(1, args.runs + 1)]
    )
    config = WorldConfig(
        n_entities=args.entities,
        n_runs=args.runs,
        heterogeneity=args.heterogeneity,
        sigma=args.sigma,
        zipf_exponent=args.zipf_exponent,
        mean_detection=args.detection,
        rho=args.rho,
        duplicate_rate=args.duplicate_rate,
        name_noise=args.name_noise,
        url_rate=args.url_rate,
        cost_per_run=args.cost,
    )
    world = simulate_world(config, np.random.default_rng([args.seed, 0]))
    runs = world.runs(np.random.default_rng([args.seed, 1]), include_ids=args.include_ids)
    renamed = tuple(
        Run(f"{args.prefix}{t}", run.records, run.cost) for t, run in enumerate(runs, start=1)
    )
    paths = write_run_files(renamed, args.output_dir)
    truth = {
        "n_entities": world.n_entities,
        "n_found": world.n_found,
        "true_recall": world.true_recall if world.n_entities else None,
        "true_recall_after_each_run": [world.recall_after(t) for t in range(1, world.n_runs + 1)]
        if world.n_entities
        else [],
        "seed": args.seed,
        "config": {
            "entities": args.entities,
            "runs": args.runs,
            "detection": args.detection,
            "heterogeneity": args.heterogeneity,
            "sigma": args.sigma,
            "zipf_exponent": args.zipf_exponent,
            "rho": args.rho,
            "duplicate_rate": args.duplicate_rate,
            "name_noise": args.name_noise,
            "url_rate": args.url_rate,
            "cost": args.cost,
        },
        "files": [path.name for path in paths],
    }
    truth_path: Path | None = None
    if not args.no_truth:
        truth_path = Path(args.output_dir) / "truth.json"
        truth_path.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    if args.json:
        _dump(truth)
        return EXIT_OK
    _say(
        f"simulated world: {world.n_entities} entities, {world.n_runs} runs; "
        f"{world.n_found} found by at least one run (true recall {_pct(truth['true_recall'])})"
    )
    for path, run in zip(paths, renamed, strict=True):
        print(f"  wrote {path} ({len(run.records)} records)")
    if truth_path is not None:
        print(f"  wrote {truth_path}")
    return EXIT_OK


# --------------------------------------------------------------------- bench


def _unwritable(path: str | Path, exc: OSError) -> str:
    """The message for an output file or directory that cannot be written."""
    return f"{path}: cannot be written ({exc.strerror or type(exc).__name__})"


def _cmd_bench(args: argparse.Namespace) -> int:
    from missing_mass.bench.report import run_benchmarks

    if args.output_dir is not None:
        try:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise InputError(_unwritable(args.output_dir, exc)) from exc
    run_benchmarks(
        args.which,
        smoke=args.smoke,
        output_dir=args.output_dir,
        reps=args.reps,
        seed=args.seed,
        data_dir=args.data_dir,
        download=args.download,
        jobs=args.jobs,
    )
    return EXIT_OK


# -------------------------------------------------------------------- parser


def _add_estimate(sub: Any) -> None:
    parser = sub.add_parser(
        "estimate",
        help="estimate the number of entities and the recall of the runs",
        description="Estimate the total number of discoverable entities and recall. "
        + DEFAULT_METHOD_RULE,
    )
    _add_input_options(parser)
    parser.add_argument(
        "--method", choices=("auto", *METHODS), default="auto", help="estimator (default: auto)"
    )
    parser.add_argument("--level", type=float, default=0.95, help="confidence level (default 0.95)")
    parser.add_argument(
        "--bootstrap", type=int, default=0, metavar="B", help="bootstrap replicates (0 = analytic)"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for the bootstrap")
    parser.add_argument(
        "--all", action="store_true", help="also list every estimator that applies to the runs"
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.set_defaults(func=_cmd_estimate)


def _add_diagnose(sub: Any) -> None:
    parser = sub.add_parser(
        "diagnose",
        help="report heterogeneity, dependence, violated assumptions and run design",
        description="Diagnose the runs: evidence of unequal discoverability, dependence "
        "between pairs of runs, which estimators have an assumption violated, and whether the "
        "runs were designed in a way that carries information.",
    )
    _add_input_options(parser)
    parser.add_argument(
        "--alpha", type=float, default=0.05, help="significance level of the tests (default 0.05)"
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.set_defaults(func=_cmd_diagnose)


def _add_forecast(sub: Any) -> None:
    parser = sub.add_parser(
        "forecast",
        help="forecast how many new entities further runs will return",
        description="Forecast the number of new entities in the next runs and the cost per "
        "expected new entity. The default forecast is a lower bound in expectation under "
        "exchangeable passes; --method plugs in the unseen count of an estimator instead.",
    )
    _add_input_options(parser)
    parser.add_argument("--horizon", type=int, default=1, help="number of future runs (default 1)")
    parser.add_argument(
        "--method",
        choices=("auto", *METHODS),
        default=None,
        help="make the forecast consistent with this estimator's unseen count",
    )
    parser.add_argument(
        "--next-size", type=float, default=None, help="entities a future run is expected to return"
    )
    parser.add_argument(
        "--next-cost", type=float, default=None, help="cost of a future run (default: mean past)"
    )
    parser.add_argument("--level", type=float, default=0.95, help="interval level (default 0.95)")
    parser.add_argument(
        "--allow-long-horizon",
        action="store_true",
        help="permit horizons beyond twice the number of runs made",
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.set_defaults(func=_cmd_forecast)


def _add_report(sub: Any) -> None:
    parser = sub.add_parser(
        "report",
        help="write a static HTML report with the accumulation curve",
        description="Write one self-contained HTML file (no script, no external resource) "
        "with the species-accumulation curve of the runs, the estimated universe and its "
        "interval, the yield forecast and the numbers behind them.",
    )
    _add_input_options(parser)
    parser.add_argument(
        "-o",
        "--output",
        default="missing-mass-report.html",
        metavar="FILE",
        help="file to write (default missing-mass-report.html)",
    )
    parser.add_argument(
        "--method", choices=("auto", *METHODS), default="auto", help="estimator (default: auto)"
    )
    parser.add_argument("--level", type=float, default=0.95, help="confidence level (default 0.95)")
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        metavar="H",
        help="future runs to forecast (default: as many as were made, at most 3; 0: none)",
    )
    parser.add_argument(
        "--all", action="store_true", help="add a table with every estimator that applies"
    )
    parser.add_argument("--title", default="Recall report", help="heading of the report")
    parser.set_defaults(func=_cmd_report)


def _add_stop(sub: Any) -> None:
    parser = sub.add_parser(
        "stop",
        help="apply a stopping rule to a run log",
        description="Replay a stopping rule over the runs in the order given and report "
        "whether, and after which run, it fires. Rule 'recall' stops when recall is at least "
        "--target-recall with confidence 1 - delta; rule 'cost' stops when the next run is "
        "expected to cost more than --budget per new entity. The error probability delta is "
        "spread over the looks so that looking after every run does not inflate it.",
    )
    _add_input_options(parser)
    parser.add_argument("--rule", choices=RULES, required=True, help="stopping rule")
    parser.add_argument("--target-recall", type=float, default=None, help="target for rule recall")
    parser.add_argument(
        "--budget", type=float, default=None, help="largest acceptable cost per new entity"
    )
    parser.add_argument(
        "--delta", type=float, default=0.05, help="total probability of a wrong stop (default 0.05)"
    )
    parser.add_argument(
        "--point", action="store_true", help="compare point estimates only (no error control)"
    )
    parser.add_argument(
        "--schedule", choices=SCHEDULES, default="basel", help="error-spending schedule"
    )
    parser.add_argument(
        "--max-looks", type=int, default=None, help="planned number of looks (bonferroni)"
    )
    parser.add_argument(
        "--min-runs", type=int, default=3, help="runs made before the first look (default 3)"
    )
    parser.add_argument(
        "--method", choices=("auto", *METHODS), default="auto", help="estimator (default: auto)"
    )
    parser.add_argument(
        "--exit-code",
        action="store_true",
        help="exit with status 0 when the rule says stop and 1 when it says continue",
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.set_defaults(func=_cmd_stop)


def _add_resolve(sub: Any) -> None:
    parser = sub.add_parser(
        "resolve",
        help="show how records are merged into entities",
        description="Run entity resolution on its own: counts of merges, the resolved "
        "entities, the links behind one entity (--explain) and how the estimate moves with "
        "the merge threshold (--sensitivity).",
    )
    _add_input_options(parser)
    parser.add_argument(
        "--explain", action="append", metavar="KEY", help="explain the entity with this key"
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="re-estimate at several merge thresholds",
    )
    parser.add_argument(
        "--limit", type=int, default=10, help="entities to list (default 10; -1 for all)"
    )
    parser.add_argument("--level", type=float, default=0.95, help="interval level (default 0.95)")
    parser.add_argument(
        "--output", metavar="FILE", help="write the resolved runs as JSON Lines (long layout)"
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.set_defaults(func=_cmd_resolve)


def _add_simulate(sub: Any) -> None:
    parser = sub.add_parser(
        "simulate",
        help="write the runs of a simulated closed world with a known number of entities",
        description="Draw a closed world with a known number of entities and write one JSON "
        "Lines file per run, plus truth.json with the true recall, for trying the other "
        "commands on data whose answer is known.",
    )
    parser.add_argument("--output-dir", required=True, metavar="DIR", help="where to write")
    parser.add_argument("--entities", type=int, default=400, help="true number of entities")
    parser.add_argument("--runs", type=int, default=4, help="number of runs")
    parser.add_argument(
        "--detection", type=float, default=0.25, help="mean detection probability of a run"
    )
    parser.add_argument(
        "--heterogeneity",
        choices=("none", "lognormal", "zipf"),
        default="lognormal",
        help="distribution of discoverability (default lognormal)",
    )
    parser.add_argument("--sigma", type=float, default=1.0, help="lognormal log-scale sd")
    parser.add_argument("--zipf-exponent", type=float, default=1.0, help="rank-size exponent")
    parser.add_argument(
        "--rho", type=float, default=0.0, help="latent correlation between paired runs"
    )
    parser.add_argument(
        "--duplicate-rate", type=float, default=0.0, help="chance that a run repeats an entity"
    )
    parser.add_argument("--name-noise", type=float, default=0.0, help="chance of a noisy name")
    parser.add_argument("--url-rate", type=float, default=0.7, help="chance a record has a URL")
    parser.add_argument("--cost", type=float, default=1.0, help="cost of every run")
    parser.add_argument("--seed", type=int, default=0, help="seed (default 0)")
    parser.add_argument("--prefix", default="run", help="file stem prefix (default 'run')")
    parser.add_argument(
        "--include-ids", action="store_true", help="write true entity ids (resolved input)"
    )
    parser.add_argument("--no-truth", action="store_true", help="do not write truth.json")
    parser.add_argument("--json", action="store_true", help="print the truth as JSON")
    parser.set_defaults(func=_cmd_simulate)


def _add_bench(sub: Any) -> None:
    parser = sub.add_parser(
        "bench",
        help="run the simulation study and the retrieval replays",
        description="Run the benchmarks. A full run writes results.json and RESULTS.md under "
        "<output-dir>/sim, <output-dir>/replay and <output-dir>/public (default output "
        "directory: bench). With --smoke a tiny configuration is run and the tables are "
        "printed; nothing is written unless --output-dir is given. 'all' runs the two offline "
        "studies, sim and replay. 'public' replays a public test collection with human "
        "relevance judgements, which has to be on disk (--data-dir) or is fetched with "
        "--download.",
    )
    parser.add_argument(
        "which", choices=("sim", "replay", "public", "all"), help="which study to run"
    )
    parser.add_argument("--smoke", action="store_true", help="tiny configuration, seconds")
    parser.add_argument("--output-dir", default=None, metavar="DIR", help="where to write")
    parser.add_argument(
        "--reps", type=int, default=None, help="replicates per scenario / draws per need"
    )
    parser.add_argument("--seed", type=int, default=None, help="seed of the studies")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="sim: worker processes (default 1); the results do not depend on it",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        metavar="DIR",
        help="public: directory with the test collection (default bench/public/data)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="public: download the collection into the data directory if it is not there",
    )
    parser.set_defaults(func=_cmd_bench)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="missing-mass",
        description="Estimate recall without a gold set from the overlap of repeated runs.",
    )
    parser.add_argument("--version", action="version", version=f"missing-mass {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    _add_estimate(sub)
    _add_diagnose(sub)
    _add_forecast(sub)
    _add_report(sub)
    _add_stop(sub)
    _add_resolve(sub)
    _add_simulate(sub)
    _add_bench(sub)
    return parser


def _discard_stdout() -> None:
    """Send what is left of standard output nowhere, so that the flush at exit cannot fail."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
    except (OSError, ValueError, AttributeError):
        pass


def _open_unit(value: float) -> bool:
    return 0.0 < value < 1.0


def _closed_unit(value: float) -> bool:
    return 0.0 <= value <= 1.0


def _non_negative(value: float) -> bool:
    return 0.0 <= value < math.inf


def _positive(value: float) -> bool:
    return 0.0 < value < math.inf


def _at_least_one(value: float) -> bool:
    return value >= 1


#: Attribute of the parsed arguments, the option that sets it, what a valid
#: value is, and the test for it.  NaN fails every test.
_OPTION_RULES: tuple[tuple[str, str, str, Callable[[float], bool]], ...] = (
    ("level", "--level", "a confidence level strictly between 0 and 1", _open_unit),
    ("alpha", "--alpha", "a significance level strictly between 0 and 1", _open_unit),
    ("delta", "--delta", "an error probability strictly between 0 and 1", _open_unit),
    ("target_recall", "--target-recall", "a recall above 0 and at most 1", lambda v: 0 < v <= 1),
    ("budget", "--budget", "a positive finite cost per new entity", _positive),
    ("next_size", "--next-size", "a non-negative finite number of entities", _non_negative),
    ("next_cost", "--next-cost", "a non-negative finite cost", _non_negative),
    ("threshold", "--threshold", "a similarity above 0 and at most 1", lambda v: v > 0),
    ("min_runs", "--min-runs", "a positive number of runs", _at_least_one),
    ("max_looks", "--max-looks", "a positive number of looks", _at_least_one),
    ("detection", "--detection", "a probability strictly between 0 and 1", _open_unit),
    ("sigma", "--sigma", "a non-negative finite number", _non_negative),
    ("zipf_exponent", "--zipf-exponent", "a non-negative finite number", _non_negative),
    ("rho", "--rho", "a correlation between 0 and 1", _closed_unit),
    ("duplicate_rate", "--duplicate-rate", "a probability between 0 and 1", _closed_unit),
    ("name_noise", "--name-noise", "a probability between 0 and 1", _closed_unit),
    ("url_rate", "--url-rate", "a probability between 0 and 1", _closed_unit),
    ("cost", "--cost", "a non-negative finite cost", _non_negative),
    ("entities", "--entities", "a non-negative number of entities", lambda v: v >= 0),
    ("runs", "--runs", "a non-negative number of runs", lambda v: v >= 0),
)


def _check_options(args: argparse.Namespace) -> None:
    """Refuse option values outside their range, in the words of the command line.

    The library checks the same things, but its messages name the arguments
    of the Python API (``target_recall``), which a caller of the command
    never typed.
    """
    seed = getattr(args, "seed", None)
    if seed is not None and seed < 0:
        raise ValueError(f"--seed must be a non-negative integer, got {seed}")
    for name, option, what, valid in _OPTION_RULES:
        value = getattr(args, name, None)
        if value is not None and not valid(value):
            raise ValueError(f"{option} must be {what}, got {value:g}")
    command = getattr(args, "command", None)
    if command == "forecast" and args.horizon < 1:
        raise ValueError(f"--horizon must be a positive number of runs, got {args.horizon}")
    if command == "stop":
        if args.rule == "recall" and args.target_recall is None:
            raise ValueError("--rule recall needs --target-recall, a recall above 0 and at most 1")
        if args.rule == "cost" and args.budget is None:
            raise ValueError(
                "--rule cost needs --budget, the largest acceptable cost per new entity"
            )
        if args.schedule == "bonferroni" and args.max_looks is None:
            raise ValueError("--schedule bonferroni needs --max-looks, the planned number of looks")


def _in_command_line_words(exc: Exception) -> str:
    """The message of ``exc`` for a caller of the command.

    An error of the operating system is shown as the file and the reason,
    without the error number; the one hint of the library that is written for
    Python callers is translated.
    """
    if isinstance(exc, OSError) and exc.filename is not None and exc.strerror:
        return f"{exc.filename}: {exc.strerror}"
    return str(exc).replace("pass allow_long_horizon=True", "pass --allow-long-horizon")


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``missing-mass`` command.  Returns the exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _check_options(args)
        status = int(args.func(args))
        # Flush here, so that a reader that went away is noticed inside this
        # block and not when the interpreter flushes at exit.
        sys.stdout.flush()
        return status
    except BrokenPipeError:
        # Nobody is reading any more (`missing-mass ... | head`): not an
        # error of the input, so no message and not the status for bad input.
        _discard_stdout()
        return EXIT_PIPE
    except (MissingMassError, OSError, ValueError) as exc:
        message = _in_command_line_words(exc)
        if getattr(args, "json", False):
            print(json.dumps({"error": message, "type": type(exc).__name__}, indent=2))
        print(f"missing-mass: {message}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
