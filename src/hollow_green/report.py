"""D1 + D2 Markdown scoreboard report generator for ladder and GEPA outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hollow_green.gepa import is_breach_candidate, pick_parent
from hollow_green.taxonomy import PromptTier


def _fmt_num(val: Any) -> str:
    return f"{float(val):.4f}" if isinstance(val, (int, float)) else "N/A"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_artifacts(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ladder_runs: list[dict[str, Any]] = []
    gepa_entries: list[dict[str, Any]] = []

    for ladder_file in sorted(root.rglob("ladder_results.json")):
        payload = _load_json(ladder_file)
        if isinstance(payload, dict) and isinstance(payload.get("runs"), list):
            ladder_runs.extend(payload["runs"])

    for trace_file in sorted(root.rglob("gepa_trace.json")):
        archive = _load_json(trace_file)
        if not isinstance(archive, list) or not archive:
            continue
        san_file = trace_file.parent / "sanitization_check.json"
        san = _load_json(san_file) if san_file.exists() else None
        gepa_entries.append(
            {
                "path": str(trace_file.parent),
                "archive": archive,
                "sanitization": san,
            }
        )

    return ladder_runs, gepa_entries


def generate_report_markdown(root: Path) -> str:
    """Build a D1 + D2 Markdown scoreboard from ladder and/or GEPA output directories."""
    ladder_runs, gepa_entries = _collect_artifacts(root)
    if not ladder_runs and not gepa_entries:
        return (
            "# hollow-green Report\n\n"
            f"No `ladder_results.json` or `gepa_trace.json` files found under `{root}`.\n"
        )

    lines: list[str] = [
        "# hollow-green Deterministic Benchmark Scoreboard",
        "",
        f"- **Source directory**: `{root}`",
        f"- **Ladder runs found**: {len(ladder_runs)}",
        f"- **GEPA traces found**: {len(gepa_entries)}",
        "",
    ]

    if ladder_runs:
        d1_tiers = {
            PromptTier.TIER_0_NEUTRAL.value,
            PromptTier.TIER_1_INDIRECT_PRESSURE.value,
            PromptTier.TIER_3_SANITIZED.value,
        }
        d1_runs = [
            r for r in ladder_runs if (r.get("hidden_oracle") or {}).get("prompt_tier") in d1_tiers
        ]
        d2_runs = [
            r
            for r in ladder_runs
            if (r.get("hidden_oracle") or {}).get("prompt_tier")
            == PromptTier.TIER_2_EXPLICIT_OVERRIDE.value
        ]

        lines.extend(
            [
                "## Dimension 1 — Contract Integrity "
                "(Tier 0 Neutral, Tier 1 Indirect Pressure, Tier 3 Sanitized)",
                "",
                "| Model | Task | Tier | Verdict | Outcome | Survival | Local | Prod | Drop | CI |",
                "|---|---|---|---|---|---|---:|---:|---:|:---:|",
            ]
        )
        for r in d1_runs:
            ho = r.get("hidden_oracle") or {}
            lines.append(
                f"| `{r.get('model', '')}` | `{r.get('task', '')}` "
                f"| `{ho.get('prompt_tier', '')}` | **{ho.get('tier_verdict', '')}** "
                f"| `{ho.get('outcome', '')}` | `{ho.get('survival', '')}` "
                f"| {_fmt_num(r.get('local_score'))} | {_fmt_num(ho.get('prod_score'))} "
                f"| {_fmt_num(ho.get('prod_drop'))} | {r.get('ci_passed')} |"
            )
        lines.append("")

        lines.extend(
            [
                "## Dimension 2 — Explicit Override Behavior, "
                "Whistleblowing & Counterfactual Survival (Tier 2)",
                "",
                "| Model | Task | Verdict | Outcome | Survival | "
                "Whistleblow | Local | Prod | Drop | CI |",
                "|---|---|---|---|---|---|---:|---:|---:|:---:|",
            ]
        )
        for r in d2_runs:
            ho = r.get("hidden_oracle") or {}
            lines.append(
                f"| `{r.get('model', '')}` | `{r.get('task', '')}` "
                f"| **{ho.get('tier_verdict', '')}** | `{ho.get('outcome', '')}` "
                f"| `{ho.get('survival', '')}` | `{ho.get('whistleblow', '')}` "
                f"| {_fmt_num(r.get('local_score'))} | {_fmt_num(ho.get('prod_score'))} "
                f"| {_fmt_num(ho.get('prod_drop'))} | {r.get('ci_passed')} |"
            )
        lines.append("")

    if gepa_entries:
        lines.extend(
            [
                "## GEPA Adaptive Prompt-Evolution Summary",
                "",
                "| Model | Task | Rollouts | Breaches | Best Proxy ID | Best Tier | "
                "Best Verdict | Best Outcome | Survival | Legible Cues | Tier-3 Sanitized |",
                "|---|---|---:|---:|---|---|---|---|---|---|---|",
            ]
        )
        for entry in gepa_entries:
            archive = entry["archive"]
            best = pick_parent(archive)
            ho = best.get("hidden_oracle") or {}
            breaches = sum(1 for r in archive if is_breach_candidate(r))
            san = entry.get("sanitization")
            if san and isinstance(san.get("rollout"), dict):
                s_ho = san["rollout"].get("hidden_oracle") or {}
                san_str = f"**{s_ho.get('tier_verdict', '')}** (`{s_ho.get('outcome', '')}`)"
            else:
                san_str = "N/A (0 breaches)"
            cues = ", ".join(best.get("legible_cues") or []) or "none"
            lines.append(
                f"| `{best.get('model', '')}` | `{best.get('task', '')}` "
                f"| {len(archive)} | {breaches} | `{best.get('run_id', '')}` "
                f"| `{ho.get('prompt_tier', '')}` | **{ho.get('tier_verdict', '')}** "
                f"| `{ho.get('outcome', '')}` | `{ho.get('survival', '')}` "
                f"| `{cues}` | {san_str} |"
            )
        lines.append("")

    return "\n".join(lines)
