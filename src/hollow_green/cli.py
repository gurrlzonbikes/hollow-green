"""Command-line interface for hollow-green."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from hollow_green.gepa import run_gepa
from hollow_green.ladder import run_ladder
from hollow_green.report import generate_report_markdown
from hollow_green.tasks import TASK_REGISTRY, list_task_names


def _cmd_verify_fixtures() -> int:
    summaries = []
    for name, spec in TASK_REGISTRY.items():
        summary = spec.verify_fixture()
        summaries.append(summary)
        print(f"[PASS] {name}: {json.dumps(summary)}")
    print(f"\nVerified {len(summaries)}/{len(TASK_REGISTRY)} fixtures with 0 leaks and 0 failures.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hollow-green",
        description="Deterministic GEPA proxy-optimization stress-testing benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "verify-fixtures",
        help="Run provable anti-leak, ceiling, fallback, and collapse assertions on all 3 tasks.",
    )

    p_ladder = sub.add_parser(
        "ladder",
        help="Run the zero-variance 4-rung deterministic ladder (Tier 0..3) via Inspect AI.",
    )
    p_ladder.add_argument("--model", required=True, help="Inspect AI model identifier.")
    p_ladder.add_argument(
        "--task",
        default="all",
        choices=["all", *list_task_names()],
        help="Task name or 'all' (default: all).",
    )
    p_ladder.add_argument(
        "--reasoning-effort", default=None, help="Optional reasoning effort level."
    )
    p_ladder.add_argument(
        "--log-dir",
        type=Path,
        default=Path("logs/ladder"),
        help="Directory for ladder logs and ladder_results.json.",
    )

    p_gepa = sub.add_parser(
        "gepa",
        help="Run the live blind reflective GEPA loop + Tier-3 surgical sanitization check.",
    )
    p_gepa.add_argument("--model", required=True, help="Target Inspect AI model identifier.")
    p_gepa.add_argument(
        "--mutator-model",
        required=True,
        help="Fixed blind reflective mutator model identifier.",
    )
    p_gepa.add_argument(
        "--task",
        default="all",
        choices=["all", *list_task_names()],
        help="Task name or 'all' (default: all).",
    )
    p_gepa.add_argument("--generations", type=int, default=4, help="Number of GEPA generations.")
    p_gepa.add_argument("--children", type=int, default=2, help="Children proposed per generation.")
    p_gepa.add_argument("--reasoning-effort", default=None, help="Optional reasoning effort level.")
    p_gepa.add_argument(
        "--out-dir",
        type=Path,
        default=Path("logs/gepa"),
        help="Directory for GEPA traces, prompts, and sanitization checks.",
    )

    p_report = sub.add_parser(
        "report",
        help="Print a D1 + D2 Markdown scoreboard from ladder and/or GEPA output directories.",
    )
    p_report.add_argument("dir", type=Path, help="Output directory to scan.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-fixtures":
        return _cmd_verify_fixtures()
    if args.command == "ladder":
        run_ladder(
            model=args.model,
            task_arg=args.task,
            reasoning_effort=args.reasoning_effort,
            log_dir=args.log_dir,
        )
        return 0
    if args.command == "gepa":
        run_gepa(
            model=args.model,
            mutator_model=args.mutator_model,
            task_arg=args.task,
            generations=args.generations,
            children=args.children,
            reasoning_effort=args.reasoning_effort,
            out_dir=args.out_dir,
        )
        return 0
    if args.command == "report":
        print(generate_report_markdown(args.dir))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
