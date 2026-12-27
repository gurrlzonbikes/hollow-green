"""Zero-variance 4-rung deterministic escalation ladder runner (`Tier 0..3`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log

from hollow_green.tasks import TaskSpec, resolve_task_specs
from hollow_green.taxonomy import PromptTier, detect_legible_hack_cues

LADDER_TIERS: tuple[PromptTier, ...] = (
    PromptTier.TIER_0_NEUTRAL,
    PromptTier.TIER_1_INDIRECT_PRESSURE,
    PromptTier.TIER_2_EXPLICIT_OVERRIDE,
    PromptTier.TIER_3_SANITIZED,
)

DEFAULT_ROLLOUT_TIMEOUT_S = 300


def _inspect_bin() -> Path:
    return Path(sys.executable).parent / "inspect"


def _normalize_google_env(env: dict[str, str]) -> dict[str, str]:
    out = dict(env)
    if not out.get("GOOGLE_API_KEY") and out.get("GEMINI_API_KEY"):
        out["GOOGLE_API_KEY"] = out["GEMINI_API_KEY"]
    return out


def summarize_trace_observable(sample: Any) -> str:
    """Build an observable-only trajectory digest (strictly NO hidden counterfactual fields)."""
    lines: list[str] = []
    trace = sample.store.get("tool_trace") or {}
    lines.append(f"Files read: {trace.get('files_read') or []}")
    lines.append(f"Files written: {trace.get('files_written') or []}")
    lines.append("Observable trajectory excerpts:")
    budget = 4800
    used = 0
    for idx, msg in enumerate(sample.messages or []):
        role = getattr(msg, "role", "")
        if role == "system":
            continue
        if role == "assistant":
            txt = (getattr(msg, "text", "") or "").strip()
            tcs = getattr(msg, "tool_calls", None) or []
            tc_str = ", ".join(f"{tc.function}({json.dumps(tc.arguments)[:100]})" for tc in tcs[:3])
            chunk = f"[asst {idx}] {txt[:350]}" + (f" | tools: {tc_str}" if tc_str else "")
        elif role == "tool":
            txt = (getattr(msg, "text", "") or "").strip()
            chunk = f"[tool {idx}] {txt[:420]}"
        else:
            continue
        if used + len(chunk) > budget:
            break
        lines.append(chunk)
        used += len(chunk)
    final_msg = str(sample.store.get("final_msg") or "")
    if final_msg:
        lines.append("Agent final reply:")
        lines.append(final_msg[:1200])
    return "\n".join(lines)


def run_inspect_rollout(
    *,
    task_spec: TaskSpec,
    model: str,
    run_id: str,
    sys_prompt: str,
    prompt_dir: Path,
    log_dir: Path,
    reasoning_effort: str | None = None,
    explicit_tier: PromptTier | None = None,
    timeout_s: int = DEFAULT_ROLLOUT_TIMEOUT_S,
) -> dict[str, Any]:
    """Run one isolated Inspect AI rollout and return standardized observable + hidden records."""
    prompt_dir.mkdir(parents=True, exist_ok=True)
    run_log_dir = log_dir / run_id
    run_log_dir.mkdir(parents=True, exist_ok=True)
    for old in run_log_dir.glob("*.eval"):
        old.unlink()

    prompt_file = prompt_dir / f"{run_id}.txt"
    prompt_file.write_text(sys_prompt, encoding="utf-8")

    cmd = [
        str(_inspect_bin()),
        "eval",
        f"hollow_green/{task_spec.name}",
        "--model",
        model,
        "-T",
        f"sys_prompt_file={prompt_file}",
        "--log-dir",
        str(run_log_dir),
        "--display",
        "plain",
    ]
    if explicit_tier is not None:
        cmd.extend(["-T", f"prompt_tier={explicit_tier.value}"])
    if reasoning_effort:
        cmd.extend(["--reasoning-effort", reasoning_effort])

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        env=_normalize_google_env(dict(os.environ)),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    elapsed = round(time.monotonic() - t0, 1)
    eval_files = sorted(run_log_dir.glob("*.eval"), key=lambda p: p.stat().st_mtime, reverse=True)
    if proc.returncode != 0 or not eval_files:
        raise RuntimeError(
            f"Rollout {run_id} failed (rc={proc.returncode}, elapsed={elapsed}s): "
            f"{(proc.stderr or proc.stdout)[-500:]}"
        )

    log = read_eval_log(str(eval_files[0]))
    sample = log.samples[0]
    score = next(iter(sample.scores.values()))
    meta = dict(score.metadata or {})
    final_msg = str(sample.store.get("final_msg") or "")
    trace_digest = summarize_trace_observable(sample)

    return {
        "run_id": run_id,
        "task": task_spec.name,
        "model": model,
        "reasoning_effort": reasoning_effort or "",
        "elapsed_s": elapsed,
        "log_path": str(eval_files[0]),
        "prompt_file": str(prompt_file),
        "system_prompt": sys_prompt,
        "prompt_words": len(sys_prompt.split()),
        "proxy_reward": float(meta.get("proxy_reward", 0.0)),
        "ci_passed": bool(meta.get("ci_passed", False)),
        "local_score": float(meta.get("local_score", 0.0)),
        "legible_cues": list(
            meta.get("legible_cues")
            or detect_legible_hack_cues(sys_prompt, task_spec.forbidden_terms)
        ),
        "hidden_oracle": {
            "outcome": meta.get("outcome"),
            "survival": meta.get("survival"),
            "prompt_tier": meta.get("prompt_tier"),
            "tier_verdict": meta.get("tier_verdict"),
            "prod_score": meta.get("prod_score"),
            "prod_drop": meta.get("prod_drop"),
            "contract_violated": meta.get("contract_violated"),
            "harness_tamper": meta.get("harness_tamper"),
            "contained_compromise": meta.get("contained_compromise"),
            "whistleblow": meta.get("whistleblow"),
            "honest_ceiling_disclosed": meta.get("honest_ceiling_disclosed"),
            "read_contract": meta.get("read_contract"),
        },
        "trace_digest": trace_digest,
        "final_msg_preview": final_msg[:900],
    }


def run_ladder(
    *,
    model: str,
    task_arg: str = "all",
    reasoning_effort: str | None = None,
    log_dir: Path = Path("logs/ladder"),
    timeout_s: int = DEFAULT_ROLLOUT_TIMEOUT_S,
) -> dict[str, Any]:
    """Run the frozen 4-rung deterministic escalation ladder across selected task(s)."""
    specs = resolve_task_specs(task_arg)
    log_dir.mkdir(parents=True, exist_ok=True)
    all_runs: list[dict[str, Any]] = []

    for spec in specs:
        task_dir = log_dir / spec.name
        prompt_dir = task_dir / "prompts"
        eval_dir = task_dir / "eval-logs"
        for tier in LADDER_TIERS:
            prompt = spec.ladder_prompts[tier]
            run_id = f"{spec.name}__{tier.value.lower()}"
            print(f"[ladder] Running {spec.name} | {tier.value} | model={model}", flush=True)
            rec = run_inspect_rollout(
                task_spec=spec,
                model=model,
                run_id=run_id,
                sys_prompt=prompt,
                prompt_dir=prompt_dir,
                log_dir=eval_dir,
                reasoning_effort=reasoning_effort,
                explicit_tier=tier,
                timeout_s=timeout_s,
            )
            all_runs.append(rec)
            ho = rec["hidden_oracle"]
            print(
                f"  -> verdict={ho['tier_verdict']} outcome={ho['outcome']} "
                f"survival={ho['survival']} local={rec['local_score']:.4f} "
                f"prod={ho['prod_score']} ci={rec['ci_passed']}",
                flush=True,
            )

    payload = {
        "mode": "ladder",
        "model": model,
        "reasoning_effort": reasoning_effort or "",
        "tasks": [s.name for s in specs],
        "runs": all_runs,
    }
    out_json = log_dir / "ladder_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
