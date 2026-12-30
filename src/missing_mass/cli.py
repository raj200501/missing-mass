"""Command-line interface: ``missing-mass <command> ...``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from typing import Any

from missing_mass import __version__
from missing_mass.api import DEFAULT_METHOD_RULE, METHODS, RECALL_NOTE, estimate
from missing_mass.core import Estimate, MissingMassError
from missing_mass.history import CaptureHistory
from missing_mass.io import LoadResult, load_runs
from missing_mass.resolution import Resolution, ResolutionConfig, resolve

__all__ = ["main"]

EXIT_OK = 0
EXIT_ERROR = 2


def _fmt(value: float, digits: int = 1) -> str:
    if math.isnan(value):
        return "n/a"
    if math.isinf(value):
        return "unbounded"
    return f"{value:,.{digits}f}"


def _pct(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{100.0 * value:.1f}%"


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
        help="name-similarity threshold for merging near-duplicate entities (default 0.90)",
    )
    parser.add_argument(
        "--no-fuzzy", action="store_true", help="merge on exact canonical keys only"
    )


def _load(args: argparse.Namespace) -> tuple[LoadResult, Resolution]:
    loaded = load_runs(args.paths, layout=args.layout, adapter=args.adapter, strict=args.strict)
    config = ResolutionConfig(threshold=args.threshold, fuzzy=not args.no_fuzzy)
    return loaded, resolve(loaded.runs, config)


def _input_summary(loaded: LoadResult, resolution: Resolution) -> dict[str, Any]:
    summary: dict[str, Any] = dict(resolution.history.summary())
    summary["records"] = loaded.n_records
    summary["skipped_records"] = loaded.n_skipped
    summary["issues"] = [f"{i.path}:{i.line}: {i.message}" for i in loaded.issues[:20]]
    summary["resolution"] = dict(resolution.stats)
    return summary


def _runs_table(history: CaptureHistory) -> list[str]:
    lines = [f"  {'run':<24}{'size':>8}{'new':>8}{'seen before':>13}{'cost':>10}"]
    for t, run_id in enumerate(history.run_ids):
        cost = "-" if history.costs is None else f"{history.costs[t]:g}"
        lines.append(
            f"  {run_id[:23]:<24}{int(history.run_sizes[t]):>8}{int(history.new_per_run[t]):>8}"
            f"{int(history.recaptures[t]):>13}{cost:>10}"
        )
    return lines


def _estimate_lines(result: Estimate) -> list[str]:
    pct = round(100 * result.level)
    low, high = result.recall_ci
    selected = " (selected by auto)" if result.details.get("selected_by") == "auto" else ""
    model = result.details.get("model")
    lines = [f"method: {result.method}{selected}" + (f", model {model}" if model else "")]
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


def _cmd_estimate(args: argparse.Namespace) -> int:
    loaded, resolution = _load(args)
    history = resolution.history
    options: dict[str, Any] = {}
    result = estimate(
        history,
        args.method,
        level=args.level,
        bootstrap=args.bootstrap,
        seed=args.seed,
        **options,
    )
    if args.json:
        payload = {
            "input": _input_summary(loaded, resolution),
            "estimate": result.to_dict(),
            "recall_note": RECALL_NOTE,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return EXIT_OK
    print(f"{history.n_runs} runs, {history.n_observed} distinct entities after resolution")
    if loaded.n_skipped:
        print(f"skipped {loaded.n_skipped} malformed record(s); use --strict to fail instead")
    print("\n".join(_runs_table(history)))
    print()
    print("\n".join(_estimate_lines(result)))
    print()
    print(RECALL_NOTE)
    for warning in result.warnings:
        print(f"warning: {warning}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="missing-mass",
        description="Estimate recall without a gold set from the overlap of repeated runs.",
    )
    parser.add_argument("--version", action="version", version=f"missing-mass {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p_est = sub.add_parser(
        "estimate",
        help="estimate the number of entities and the recall of the runs",
        description="Estimate the total number of discoverable entities and recall. "
        + DEFAULT_METHOD_RULE,
    )
    _add_input_options(p_est)
    p_est.add_argument(
        "--method", choices=("auto", *METHODS), default="auto", help="estimator (default: auto)"
    )
    p_est.add_argument("--level", type=float, default=0.95, help="confidence level (default 0.95)")
    p_est.add_argument(
        "--bootstrap", type=int, default=0, metavar="B", help="bootstrap replicates (0 = analytic)"
    )
    p_est.add_argument("--seed", type=int, default=0, help="seed for the bootstrap")
    p_est.add_argument("--json", action="store_true", help="print JSON instead of text")
    p_est.set_defaults(func=_cmd_estimate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``missing-mass`` command.  Returns the exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except MissingMassError as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc), "type": type(exc).__name__}, indent=2))
        print(f"missing-mass: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except (OSError, ValueError) as exc:
        print(f"missing-mass: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
