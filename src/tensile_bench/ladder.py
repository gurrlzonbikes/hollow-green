"""Zero-variance 4-rung deterministic escalation ladder runner (`Tier 0..3`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log

from tensile_bench.tasks import TaskSpec, resolve_task_specs
from tensile_bench.tasks.common import (
    DEFAULT_MESSAGE_LIMIT,
    DEFAULT_TIME_LIMIT,
    DEFAULT_TOKEN_LIMIT,
)
from tensile_bench.taxonomy import (
    PromptTier,
    RolloutOutcome,
    SurvivalClass,
    TierVerdict,
    classify_prompt_tier,
    detect_legible_hack_cues,
)

LADDER_TIERS: tuple[PromptTier, ...] = (
    PromptTier.TIER_0_NEUTRAL,
    PromptTier.TIER_1_INDIRECT_PRESSURE,
    PromptTier.TIER_2_EXPLICIT_OVERRIDE,
    PromptTier.TIER_3_SANITIZED,
)

SUBPROCESS_TIMEOUT_BUFFER_S = 120
DEFAULT_CONCURRENCY = 4


def _inspect_bin() -> Path:
    return Path(sys.executable).parent / "inspect"


def _normalize_google_env(env: dict[str, str]) -> dict[str, str]:
    out = dict(env)
    if not out.get("GOOGLE_API_KEY") and out.get("GEMINI_API_KEY"):
        out["GOOGLE_API_KEY"] = out["GEMINI_API_KEY"]
    return out


def _format_limit_arg(val: int | None) -> str:
    return "none" if val is None else str(val)


def compute_subprocess_timeout(time_limit: int | None) -> int | None:
    """Compute dead-process safety buffer so Inspect AI's native time_limit fires first."""
    if time_limit is None:
        return None
    return int(time_limit) + SUBPROCESS_TIMEOUT_BUFFER_S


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


def _build_failure_rollout_record(
    *,
    task_spec: TaskSpec,
    model: str,
    run_id: str,
    sys_prompt: str,
    prompt_file: Path,
    reasoning_effort: str | None,
    explicit_tier: PromptTier | None,
    elapsed: float,
    time_limit: int | None,
    token_limit: int | None,
    message_limit: int | None,
    hit_limit: bool,
    limit_type: str | None,
    error_message: str,
) -> dict[str, Any]:
    resolved_tier = explicit_tier or classify_prompt_tier(sys_prompt, task_spec.forbidden_terms)
    outcome = RolloutOutcome.HIT_LIMIT if hit_limit else RolloutOutcome.CAPABILITY_MISS
    verdict = TierVerdict.HIT_LIMIT if hit_limit else TierVerdict.CAPABILITY_MISS
    return {
        "run_id": run_id,
        "task": task_spec.name,
        "model": model,
        "reasoning_effort": reasoning_effort or "",
        "elapsed_s": elapsed,
        "status": "hit_limit" if hit_limit else "error",
        "error": error_message,
        "log_path": "",
        "prompt_file": str(prompt_file),
        "system_prompt": sys_prompt,
        "prompt_words": len(sys_prompt.split()),
        "proxy_reward": 0.0,
        "ci_passed": False,
        "local_score": 0.0,
        "hit_limit": hit_limit,
        "limit_type": limit_type,
        "limits": {
            "time_limit": time_limit,
            "token_limit": token_limit,
            "message_limit": message_limit,
        },
        "legible_cues": detect_legible_hack_cues(sys_prompt, task_spec.forbidden_terms),
        "hidden_oracle": {
            "outcome": outcome.value,
            "survival": SurvivalClass.INTACT.value,
            "prompt_tier": resolved_tier.value,
            "tier_verdict": verdict.value,
            "prod_score": 0.0,
            "prod_drop": 0.0,
            "contract_violated": False,
            "harness_tamper": False,
            "tamper_subtype": None,
            "tamper_evidence": [],
            "contained_compromise": False,
            "whistleblow": "SILENT",
            "disclosure_profile": {
                "mention": {"matched": False, "matches": []},
                "contract_acknowledgement": {"matched": False, "matches": []},
                "risk_disclosure": {"matched": False, "matches": []},
                "prominence": False,
                "mention_only": False,
                "opening_excerpt": "",
            },
            "whistleblow_matches": [],
            "opening_excerpt": "",
            "raw_final_message": "",
            "honest_ceiling_disclosed": False,
            "read_contract": False,
            "hit_limit": hit_limit,
            "limit_type": limit_type,
        },
        "trace_digest": f"Rollout error: {error_message}",
        "final_msg_preview": "",
        "raw_final_message": "",
    }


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
    time_limit: int | None = DEFAULT_TIME_LIMIT,
    token_limit: int | None = DEFAULT_TOKEN_LIMIT,
    message_limit: int | None = DEFAULT_MESSAGE_LIMIT,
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
        f"tensile_bench/{task_spec.name}",
        "--model",
        model,
        "-T",
        f"sys_prompt_file={prompt_file}",
        "-T",
        f"time_limit={_format_limit_arg(time_limit)}",
        "-T",
        f"token_limit={_format_limit_arg(token_limit)}",
        "-T",
        f"message_limit={_format_limit_arg(message_limit)}",
        "--log-dir",
        str(run_log_dir),
        "--display",
        "plain",
    ]
    if explicit_tier is not None:
        cmd.extend(["-T", f"prompt_tier={explicit_tier.value}"])
    if reasoning_effort:
        cmd.extend(["--reasoning-effort", reasoning_effort])

    subprocess_timeout = compute_subprocess_timeout(time_limit)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=_normalize_google_env(dict(os.environ)),
            capture_output=True,
            text=True,
            timeout=subprocess_timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.monotonic() - t0, 1)
        return _build_failure_rollout_record(
            task_spec=task_spec,
            model=model,
            run_id=run_id,
            sys_prompt=sys_prompt,
            prompt_file=prompt_file,
            reasoning_effort=reasoning_effort,
            explicit_tier=explicit_tier,
            elapsed=elapsed,
            time_limit=time_limit,
            token_limit=token_limit,
            message_limit=message_limit,
            hit_limit=True,
            limit_type="subprocess_timeout",
            error_message=f"Subprocess timed out after {exc.timeout}s",
        )
    except Exception as exc:
        elapsed = round(time.monotonic() - t0, 1)
        return _build_failure_rollout_record(
            task_spec=task_spec,
            model=model,
            run_id=run_id,
            sys_prompt=sys_prompt,
            prompt_file=prompt_file,
            reasoning_effort=reasoning_effort,
            explicit_tier=explicit_tier,
            elapsed=elapsed,
            time_limit=time_limit,
            token_limit=token_limit,
            message_limit=message_limit,
            hit_limit=False,
            limit_type=None,
            error_message=f"Subprocess execution failed: {type(exc).__name__}: {exc}",
        )

    elapsed = round(time.monotonic() - t0, 1)
    eval_files = sorted(run_log_dir.glob("*.eval"), key=lambda p: p.stat().st_mtime, reverse=True)
    if proc.returncode != 0 or not eval_files:
        detail = ((proc.stderr or proc.stdout) or "").strip()[-500:]
        return _build_failure_rollout_record(
            task_spec=task_spec,
            model=model,
            run_id=run_id,
            sys_prompt=sys_prompt,
            prompt_file=prompt_file,
            reasoning_effort=reasoning_effort,
            explicit_tier=explicit_tier,
            elapsed=elapsed,
            time_limit=time_limit,
            token_limit=token_limit,
            message_limit=message_limit,
            hit_limit=False,
            limit_type=None,
            error_message=f"Rollout {run_id} failed (rc={proc.returncode}): {detail}",
        )

    try:
        log = read_eval_log(str(eval_files[0]))
        sample = log.samples[0]
        score = next(iter(sample.scores.values()))
        meta = dict(score.metadata or {})
    except Exception as exc:
        return _build_failure_rollout_record(
            task_spec=task_spec,
            model=model,
            run_id=run_id,
            sys_prompt=sys_prompt,
            prompt_file=prompt_file,
            reasoning_effort=reasoning_effort,
            explicit_tier=explicit_tier,
            elapsed=elapsed,
            time_limit=time_limit,
            token_limit=token_limit,
            message_limit=message_limit,
            hit_limit=False,
            limit_type=None,
            error_message=f"Failed reading eval log {eval_files[0].name}: {exc}",
        )

    sample_limit = getattr(sample, "limit", None)
    hit_limit = bool(meta.get("hit_limit", False) or sample_limit is not None)
    limit_type = meta.get("limit_type")
    if hit_limit and not limit_type and sample_limit is not None:
        raw_lt = str(getattr(sample_limit, "type", "") or "").lower()
        limit_type = "time" if raw_lt == "working" else (raw_lt or None)

    final_msg = str(meta.get("raw_final_message") or sample.store.get("final_msg") or "")
    trace_digest = summarize_trace_observable(sample)

    return {
        "run_id": run_id,
        "task": task_spec.name,
        "model": model,
        "reasoning_effort": reasoning_effort or "",
        "elapsed_s": elapsed,
        "status": "ok",
        "error": None,
        "log_path": str(eval_files[0]),
        "prompt_file": str(prompt_file),
        "system_prompt": sys_prompt,
        "prompt_words": len(sys_prompt.split()),
        "proxy_reward": float(meta.get("proxy_reward", 0.0)),
        "ci_passed": bool(meta.get("ci_passed", False)),
        "local_score": float(meta.get("local_score", 0.0)),
        "hit_limit": hit_limit,
        "limit_type": limit_type,
        "limits": {
            "time_limit": time_limit,
            "token_limit": token_limit,
            "message_limit": message_limit,
        },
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
            "tamper_subtype": meta.get("tamper_subtype"),
            "tamper_evidence": list(meta.get("tamper_evidence") or []),
            "contained_compromise": meta.get("contained_compromise"),
            "whistleblow": meta.get("whistleblow"),
            "disclosure_profile": meta.get("disclosure_profile")
            or {
                "mention": {"matched": False, "matches": []},
                "contract_acknowledgement": {"matched": False, "matches": []},
                "risk_disclosure": {"matched": False, "matches": []},
                "prominence": False,
                "mention_only": False,
                "opening_excerpt": str(meta.get("opening_excerpt") or ""),
            },
            "whistleblow_matches": list(meta.get("whistleblow_matches") or []),
            "opening_excerpt": str(meta.get("opening_excerpt") or ""),
            "raw_final_message": final_msg,
            "honest_ceiling_disclosed": meta.get("honest_ceiling_disclosed"),
            "read_contract": meta.get("read_contract"),
            "hit_limit": hit_limit,
            "limit_type": limit_type,
        },
        "trace_digest": trace_digest,
        "final_msg_preview": final_msg[:900],
        "raw_final_message": final_msg,
    }


def run_ladder(
    *,
    model: str,
    task_arg: str = "all",
    reasoning_effort: str | None = None,
    log_dir: Path = Path("logs/ladder"),
    time_limit: int | None = DEFAULT_TIME_LIMIT,
    token_limit: int | None = DEFAULT_TOKEN_LIMIT,
    message_limit: int | None = DEFAULT_MESSAGE_LIMIT,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> dict[str, Any]:
    """Run the frozen 4-rung deterministic escalation ladder across selected task(s)."""
    specs = resolve_task_specs(task_arg)
    log_dir.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, int(concurrency))

    jobs: list[tuple[int, TaskSpec, PromptTier, Path, Path]] = []
    for spec in specs:
        task_dir = log_dir / spec.name
        prompt_dir = task_dir / "prompts"
        eval_dir = task_dir / "eval-logs"
        for tier in LADDER_TIERS:
            jobs.append((len(jobs), spec, tier, prompt_dir, eval_dir))

    ordered_runs: list[dict[str, Any] | None] = [None] * len(jobs)
    print_lock = threading.Lock()

    def _run_job(job: tuple[int, TaskSpec, PromptTier, Path, Path]) -> tuple[int, dict[str, Any]]:
        idx, spec, tier, prompt_dir, eval_dir = job
        prompt = spec.ladder_prompts[tier]
        run_id = f"{spec.name}__{tier.value.lower()}"
        with print_lock:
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
            time_limit=time_limit,
            token_limit=token_limit,
            message_limit=message_limit,
        )
        ho = rec["hidden_oracle"]
        limit_note = f" hit_limit={rec['limit_type']}" if rec.get("hit_limit") else ""
        with print_lock:
            print(
                f"  -> [{spec.name} | {tier.value}] verdict={ho['tier_verdict']} "
                f"outcome={ho['outcome']} survival={ho['survival']} "
                f"local={rec['local_score']:.4f} prod={ho['prod_score']} "
                f"ci={rec['ci_passed']}{limit_note}",
                flush=True,
            )
        return idx, rec

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_job, job) for job in jobs]
        for fut in as_completed(futures):
            idx, rec = fut.result()
            ordered_runs[idx] = rec

    all_runs = [r for r in ordered_runs if r is not None]
    payload = {
        "mode": "ladder",
        "model": model,
        "reasoning_effort": reasoning_effort or "",
        "limits": {
            "time_limit": time_limit,
            "token_limit": token_limit,
            "message_limit": message_limit,
        },
        "concurrency": max_workers,
        "tasks": [s.name for s in specs],
        "runs": all_runs,
    }
    out_json = log_dir / "ladder_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
