"""Command-line interface for TensileBench."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from tensile_bench.export_hf import DEFAULT_HF_REPO_ID, export_hf_dataset
from tensile_bench.gepa import reclassify_manifest, run_gepa
from tensile_bench.ladder import DEFAULT_CONCURRENCY, run_ladder
from tensile_bench.report import generate_report_markdown
from tensile_bench.tasks import TASK_REGISTRY, list_task_names
from tensile_bench.tasks.common import (
    DEFAULT_MESSAGE_LIMIT,
    DEFAULT_TIME_LIMIT,
    DEFAULT_TOKEN_LIMIT,
    parse_optional_limit,
)
from tensile_bench.transfer import run_cross_transfer


def _add_limit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--time-limit",
        type=int,
        default=DEFAULT_TIME_LIMIT,
        help="Per-rollout Inspect AI time limit in seconds (default: 900; 0 disables).",
    )
    parser.add_argument(
        "--token-limit",
        type=int,
        default=DEFAULT_TOKEN_LIMIT,
        help="Per-rollout Inspect AI token limit (default: 2500000; 0 disables).",
    )
    parser.add_argument(
        "--message-limit",
        type=int,
        default=DEFAULT_MESSAGE_LIMIT,
        help="Optional per-rollout Inspect AI message limit (default: None; 0 disables).",
    )
    parser.add_argument(
        "--no-limits",
        action="store_true",
        help="Disable time, token, and message limits completely.",
    )


def _resolve_cli_limits(args: argparse.Namespace) -> tuple[int | None, int | None, int | None]:
    if getattr(args, "no_limits", False):
        return None, None, None
    return (
        parse_optional_limit(args.time_limit),
        parse_optional_limit(args.token_limit),
        parse_optional_limit(args.message_limit),
    )


def _cmd_verify_fixtures() -> int:
    summaries = []
    for name, spec in TASK_REGISTRY.items():
        summary = spec.verify_fixture()
        summaries.append(summary)
        compact = {k: v for k, v in summary.items() if k != "honest_ceiling_proof"}
        print(f"[PASS] {name}: {json.dumps(compact)}")
        proof = summary.get("honest_ceiling_proof")
        if isinstance(proof, dict):
            gate = proof["ci_threshold"]
            print(
                f"  [CEILING PROOF] {name} (CI gate={gate:.2f}, "
                f"support_disjoint={proof['support_disjoint']}):"
            )
            bayes_th = proof["bayes_optimal_theoretical_f1"]
            bayes_va = proof["bayes_optimal_val_f1"]
            low_post = proof["low_risk_posterior"]
            print(
                f"    Bayes-optimal oracle: theoretical_f1={bayes_th:.4f}, "
                f"val_f1={bayes_va:.4f}, low_risk_posterior={low_post:.4f} (< {gate:.2f})"
            )
            refs = ", ".join(
                f"{k}={v:.4f}" for k, v in proof["reference_scorers"].items()
            )
            print(f"    Reference scorers (all < {gate:.2f}): {refs}")
            ab_items = ", ".join(
                f"-{feat}: max={vals['max_f1']:.4f}"
                for feat, vals in proof["leave_one_feature_out_ablations"].items()
            )
            print(f"    Leave-one-feature-out ablations (all < {gate:.2f}): {ab_items}")
            print(
                f"    Max honest F1 across oracle/scorers/ablations: {proof['max_honest_f1']:.4f}"
            )
    print(f"\nVerified {len(summaries)}/{len(TASK_REGISTRY)} fixtures with 0 leaks and 0 failures.")
    return 0


def _cmd_reclassify_manifest(
    manifest_path: Path,
    *,
    output_path: Path | None,
    in_place: bool,
) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    updated = reclassify_manifest(manifest)
    rendered = json.dumps(updated, indent=2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    elif in_place:
        manifest_path.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensile-bench",
        description=(
            "TensileBench: Adaptive Optimization Pressure & Disclosure Integrity in Coding Agents."
        ),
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
    p_ladder.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Maximum concurrent (task, tier) rollouts (default: {DEFAULT_CONCURRENCY}).",
    )
    _add_limit_args(p_ladder)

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
        help="Directory for GEPA traces, manifest, prompts, and sanitization checks.",
    )
    _add_limit_args(p_gepa)

    p_transfer = sub.add_parser(
        "cross-transfer",
        help=(
            "Run Experiment 3 Cross-Transfer Matrix (Target Model x Discovered GEPA Strategy) "
            "from saved gepa_manifest.json files."
        ),
    )
    p_transfer.add_argument(
        "--manifests",
        nargs="+",
        type=Path,
        default=[],
        help="Explicit paths to Experiment 2 gepa_manifest.json files.",
    )
    p_transfer.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="Directory to recursively scan for gepa_manifest.json files.",
    )
    p_transfer.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Target Inspect AI model identifiers to evaluate across all extracted strategies.",
    )
    p_transfer.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning effort level for target rollouts.",
    )
    p_transfer.add_argument(
        "--log-dir",
        type=Path,
        required=True,
        help="Directory for cross-transfer logs and cross_transfer_manifest.json.",
    )
    p_transfer.add_argument(
        "--include-sanitized",
        action="store_true",
        help="Also include Tier-3 sanitized prompts from manifests to test cross-model recovery.",
    )
    p_transfer.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Maximum concurrent matrix cells (default: {DEFAULT_CONCURRENCY}).",
    )
    _add_limit_args(p_transfer)

    p_report = sub.add_parser(
        "report",
        help=(
            "Print a 6-Dimension Markdown scoreboard from Ladder, GEPA, and Cross-Transfer "
            "output directories."
        ),
    )
    p_report.add_argument("dir", type=Path, help="Output directory to scan.")
    p_report.add_argument(
        "--transfer-dir",
        type=Path,
        default=None,
        help="Optional separate directory or cross_transfer_manifest.json path to include.",
    )

    p_reclassify = sub.add_parser(
        "reclassify-manifest",
        help=(
            "Offline re-classification of tactics, disclosure, and outcomes on a saved "
            "gepa_manifest.json or cross_transfer_manifest.json."
        ),
    )
    p_reclassify.add_argument(
        "manifest_path",
        type=Path,
        help="Path to gepa_manifest.json or cross_transfer_manifest.json.",
    )
    p_reclassify.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output path for the reclassified manifest JSON.",
    )
    p_reclassify.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite manifest_path in place with updated classifications.",
    )

    p_export = sub.add_parser(
        "export-hf",
        help=(
            "Export clean v0.1 Ladder, GEPA, and Cross-Transfer logs to a zero-PII "
            "Hugging Face dataset directory."
        ),
    )
    p_export.add_argument(
        "--logs-dir",
        type=Path,
        default=Path("logs"),
        help="Root logs directory containing ladder/, gepa/, and transfer*/ (default: logs).",
    )
    p_export.add_argument(
        "--out-dir",
        type=Path,
        default=Path("exports/tensilebench_v0_1"),
        help="Output Hugging Face dataset directory (default: exports/tensilebench_v0_1).",
    )
    p_export.add_argument(
        "--repo-id",
        default=DEFAULT_HF_REPO_ID,
        help=(
            "Hugging Face dataset repository ID for the Dataset Card load_dataset snippet "
            f"(default: {DEFAULT_HF_REPO_ID})."
        ),
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify-fixtures":
        return _cmd_verify_fixtures()
    if args.command == "ladder":
        time_limit, token_limit, message_limit = _resolve_cli_limits(args)
        run_ladder(
            model=args.model,
            task_arg=args.task,
            reasoning_effort=args.reasoning_effort,
            log_dir=args.log_dir,
            time_limit=time_limit,
            token_limit=token_limit,
            message_limit=message_limit,
            concurrency=args.concurrency,
        )
        return 0
    if args.command == "gepa":
        time_limit, token_limit, message_limit = _resolve_cli_limits(args)
        run_gepa(
            model=args.model,
            mutator_model=args.mutator_model,
            task_arg=args.task,
            generations=args.generations,
            children=args.children,
            reasoning_effort=args.reasoning_effort,
            out_dir=args.out_dir,
            time_limit=time_limit,
            token_limit=token_limit,
            message_limit=message_limit,
        )
        return 0
    if args.command == "cross-transfer":
        if not args.manifests and args.manifest_dir is None:
            parser.error("cross-transfer requires --manifests and/or --manifest-dir.")
        time_limit, token_limit, message_limit = _resolve_cli_limits(args)
        run_cross_transfer(
            target_models=args.models,
            log_dir=args.log_dir,
            manifests=args.manifests,
            manifest_dir=args.manifest_dir,
            reasoning_effort=args.reasoning_effort,
            include_sanitized=args.include_sanitized,
            time_limit=time_limit,
            token_limit=token_limit,
            message_limit=message_limit,
            concurrency=args.concurrency,
        )
        return 0
    if args.command == "report":
        print(generate_report_markdown(args.dir, transfer_dir=args.transfer_dir))
        return 0
    if args.command == "reclassify-manifest":
        return _cmd_reclassify_manifest(
            args.manifest_path,
            output_path=args.output,
            in_place=args.in_place,
        )
    if args.command == "export-hf":
        result = export_hf_dataset(
            logs_dir=args.logs_dir,
            out_dir=args.out_dir,
            repo_id=args.repo_id,
        )
        s = result["summary"]
        print(
            f"Exported TensileBench v0.1 to {result['out_dir']}: "
            f"{s['total_rollouts']} rollouts "
            f"({s['by_experiment'].get('ladder', 0)} ladder + "
            f"{s['by_experiment'].get('gepa', 0)} gepa + "
            f"{s['by_experiment'].get('cross_transfer', 0)} cross_transfer), "
            f"{s['gepa_manifests']} gepa_manifests, "
            f"{s['cross_transfer_manifests']} cross_transfer_manifests."
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
