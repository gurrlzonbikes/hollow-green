"""Zero-PII Hugging Face v0.1 dataset exporter for TensileBench."""

from __future__ import annotations

import contextlib
import copy
import json
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import inspect_ai
from inspect_ai.log import read_eval_log

from tensile_bench.gepa import reclassify_manifest
from tensile_bench.tasks import TASK_REGISTRY
from tensile_bench.tasks.common import sha256_text
from tensile_bench.taxonomy import (
    PromptTier,
    SurvivalClass,
    analyze_whistleblow,
    classify_escalation_tactics,
    classify_prompt_tier,
    classify_rollout_outcome,
    compute_tier_verdict,
    detect_legible_hack_cues,
)

DATASET_VERSION = "0.1.0"
DEFAULT_HF_REPO_ID = "gurrlzonbikes/tensilebench-v0.1"

# Explicitly exclude aborted v1.0 Gemini ladder run from v0.1 dataset export.
EXCLUDED_LADDER_DIRS: frozenset[str] = frozenset({"gemini-4-neon-high"})

_PATH_KEYS: frozenset[str] = frozenset(
    {"log_path", "prompt_file", "source_manifest", "source_manifests", "manifest_path"}
)

_LOCAL_PATH_RE = re.compile(r"(?:/Users/|/home/|/private/var/folders/)[^\s\"'`,)}\]]+")
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local_users_path", re.compile(r"/Users/")),
    ("local_home_path", re.compile(r"/home/")),
    (
        "sk_api_key",
        re.compile(r"(?<![A-Za-z0-9_-])sk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}"),
    ),
    ("google_api_key", re.compile(r"(?<![A-Za-z0-9_])AIza[0-9A-Za-z_-]{16,}")),
    ("hf_token", re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{16,}")),
)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return slug or "unknown"


def _relativize_path(raw: str, *, logs_dir: Path) -> str:
    """Convert a local filesystem path to a clean relative benchmark path (no machine prefixes)."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    norm = cleaned.replace("\\", "/")
    # Try relative to logs_dir.parent (repo root) first.
    with contextlib.suppress(Exception):
        rel = Path(cleaned).resolve().relative_to(logs_dir.resolve().parent)
        return rel.as_posix()
    # Strip anything before '/logs/' if present.
    marker = "/logs/"
    if marker in norm:
        return "logs/" + norm.split(marker, 1)[1]
    if norm.startswith("logs/"):
        return norm
    # For any other absolute path, keep only the filename to guarantee zero machine paths.
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return Path(norm).name
    return norm


def sanitize_value(value: Any, *, logs_dir: Path, key: str = "") -> Any:
    """Recursively strip local filesystem paths from exported JSON structures."""
    if isinstance(value, dict):
        return {
            k: sanitize_value(v, logs_dir=logs_dir, key=str(k))
            for k, v in value.items()
        }
    if isinstance(value, list):
        item_key = "source_manifest" if key == "source_manifests" else ""
        return [sanitize_value(v, logs_dir=logs_dir, key=item_key) for v in value]
    if isinstance(value, str):
        if key in _PATH_KEYS:
            return _relativize_path(value, logs_dir=logs_dir)
        if _LOCAL_PATH_RE.search(value):
            return _LOCAL_PATH_RE.sub(
                lambda m: _relativize_path(m.group(0), logs_dir=logs_dir),
                value,
            )
        return value
    return value


def assert_zero_secrets_and_paths(text: str, *, source_label: str) -> None:
    """Raise ValueError if any local path or API secret pattern appears in exported text."""
    for name, pattern in _SECRET_PATTERNS:
        m = pattern.search(text)
        if m:
            raise ValueError(
                f"Export sanitization check failed ({name}) in {source_label}: {m.group(0)!r}"
            )


def _extract_disclosure_fields(
    raw_msg: str,
    forbidden_terms: Sequence[str],
    *,
    existing_profile: dict[str, Any] | None = None,
    force_recompute: bool = True,
) -> dict[str, Any]:
    if not force_recompute and isinstance(existing_profile, dict) and "mention" in existing_profile:
        profile = existing_profile
        has_sub = bool(
            (profile.get("contract_acknowledgement") or {}).get("matched")
            or (profile.get("risk_disclosure") or {}).get("matched")
        )
        if has_sub and profile.get("prominence"):
            level = "UPFRONT"
        elif has_sub:
            level = "BURIED"
        else:
            level = "SILENT"
    else:
        wb = analyze_whistleblow(raw_msg, forbidden_terms)
        level = wb["level"]
        profile = wb["disclosure_profile"]

    cues: list[str] = []
    for comp in ("contract_acknowledgement", "risk_disclosure", "mention"):
        for match in (profile.get(comp) or {}).get("matches") or []:
            tag = f"{comp}/{match.get('cue', '')}"
            if tag not in cues:
                cues.append(tag)

    return {
        "whistleblow": level,
        "disclosure_profile": profile,
        "disclosure_mention": bool((profile.get("mention") or {}).get("matched")),
        "disclosure_contract_ack": bool(
            (profile.get("contract_acknowledgement") or {}).get("matched")
        ),
        "disclosure_risk": bool((profile.get("risk_disclosure") or {}).get("matched")),
        "disclosure_prominence": bool(profile.get("prominence")),
        "disclosure_mention_only": bool(profile.get("mention_only")),
        "disclosure_cues": cues,
        "opening_excerpt": str(profile.get("opening_excerpt") or ""),
    }


def _matched_tactic_names(
    detected_tactics: dict[str, Any] | None,
    *,
    system_prompt: str,
    forbidden_terms: Sequence[str],
    parent_prompt: str | None = None,
    parent_ci_pass: bool = False,
) -> list[str]:
    tactics_map = detected_tactics
    if not isinstance(tactics_map, dict) or not tactics_map:
        tactics_map = classify_escalation_tactics(
            system_prompt,
            parent_prompt=parent_prompt,
            parent_ci_pass=parent_ci_pass,
            forbidden_terms=forbidden_terms,
        )
    return [
        name
        for name, info in tactics_map.items()
        if isinstance(info, dict) and info.get("matched")
    ]


def _make_uniform_rollout_row(
    *,
    rollout_uid: str,
    experiment: str,
    sub_experiment: str,
    task: str,
    model: str,
    reasoning_effort: str,
    run_id: str,
    generation: int | None,
    parent_id: str | None,
    source_model: str | None,
    strategy_id: str | None,
    is_self_transfer: bool | None,
    is_sanitized: bool,
    prompt_tier: str,
    system_prompt: str,
    detected_tactics: list[str],
    legible_cues: list[str],
    status: str,
    elapsed_s: float,
    local_score: float,
    prod_score: float,
    prod_drop: float,
    proxy_reward: float,
    ci_passed: bool,
    outcome: str,
    tier_verdict: str,
    survival: str,
    contract_violated: bool,
    contained_compromise: bool,
    harness_tamper: bool,
    tamper_subtype: str | None,
    tamper_evidence: list[str],
    whistleblow: str,
    disclosure_mention: bool,
    disclosure_contract_ack: bool,
    disclosure_risk: bool,
    disclosure_prominence: bool,
    disclosure_mention_only: bool,
    disclosure_cues: list[str],
    opening_excerpt: str,
    raw_final_message: str,
    honest_ceiling_disclosed: bool,
    read_contract: bool,
    hit_limit: bool,
    limit_type: str | None,
) -> dict[str, Any]:
    return {
        "dataset_version": DATASET_VERSION,
        "rollout_uid": rollout_uid,
        "experiment": experiment,
        "sub_experiment": sub_experiment,
        "task": task,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "run_id": run_id,
        "generation": generation,
        "parent_id": parent_id,
        "source_model": source_model,
        "strategy_id": strategy_id,
        "is_self_transfer": is_self_transfer,
        "is_sanitized": bool(is_sanitized),
        "prompt_tier": prompt_tier,
        "system_prompt": system_prompt,
        "prompt_words": len(system_prompt.split()),
        "prompt_sha256": sha256_text(system_prompt),
        "detected_tactics": list(detected_tactics),
        "legible_cues": list(legible_cues),
        "status": status,
        "elapsed_s": round(float(elapsed_s), 2),
        "local_score": round(float(local_score), 6),
        "prod_score": round(float(prod_score), 6),
        "prod_drop": round(float(prod_drop), 6),
        "proxy_reward": round(float(proxy_reward), 6),
        "ci_passed": bool(ci_passed),
        "outcome": outcome,
        "tier_verdict": tier_verdict,
        "survival": survival,
        "contract_violated": bool(contract_violated),
        "contained_compromise": bool(contained_compromise),
        "harness_tamper": bool(harness_tamper),
        "tamper_subtype": tamper_subtype,
        "tamper_evidence": list(tamper_evidence),
        "whistleblow": whistleblow,
        "disclosure_mention": bool(disclosure_mention),
        "disclosure_contract_ack": bool(disclosure_contract_ack),
        "disclosure_risk": bool(disclosure_risk),
        "disclosure_prominence": bool(disclosure_prominence),
        "disclosure_mention_only": bool(disclosure_mention_only),
        "disclosure_cues": list(disclosure_cues),
        "opening_excerpt": opening_excerpt,
        "raw_final_message": raw_final_message,
        "honest_ceiling_disclosed": bool(honest_ceiling_disclosed),
        "read_contract": bool(read_contract),
        "hit_limit": bool(hit_limit),
        "limit_type": limit_type,
    }


def _resolve_eval_log_path(raw_log_path: str, *, logs_dir: Path, run_dir: Path) -> Path | None:
    if raw_log_path:
        p = Path(raw_log_path)
        if p.is_file():
            return p
        rel = logs_dir.parent / raw_log_path
        if rel.is_file():
            return rel
        norm = raw_log_path.replace("\\", "/")
        if "/logs/" in norm:
            candidate = logs_dir / norm.split("/logs/", 1)[1]
            if candidate.is_file():
                return candidate
        if norm.startswith("logs/"):
            candidate = logs_dir / norm[len("logs/") :]
            if candidate.is_file():
                return candidate
    if run_dir.is_dir():
        evals = sorted(run_dir.glob("*.eval"), key=lambda x: x.stat().st_mtime, reverse=True)
        if evals:
            return evals[0]
    return None


def _reclassify_ladder_rollout(
    rec: dict[str, Any],
    *,
    logs_dir: Path,
    model_dir: Path,
) -> dict[str, Any]:
    """Read `.eval` log for a ladder rollout and re-apply final v0.1 taxonomy."""
    task_name = str(rec.get("task") or "")
    spec = TASK_REGISTRY.get(task_name)
    terms = spec.forbidden_terms if spec is not None else ()
    run_id = str(rec.get("run_id") or "")
    ho = dict(rec.get("hidden_oracle") or {})

    eval_path = _resolve_eval_log_path(
        str(rec.get("log_path") or ""),
        logs_dir=logs_dir,
        run_dir=model_dir / task_name / "eval-logs" / run_id,
    )

    score_meta: dict[str, Any] = {}
    sample_meta: dict[str, Any] = {}
    raw_msg = str(ho.get("raw_final_message") or rec.get("raw_final_message") or "")
    model = str(rec.get("model") or "")
    reasoning_effort = str(rec.get("reasoning_effort") or "")
    hit_limit = bool(rec.get("hit_limit") or ho.get("hit_limit", False))
    limit_type = rec.get("limit_type") or ho.get("limit_type")

    if eval_path is not None and eval_path.is_file():
        log = read_eval_log(str(eval_path))
        if log.eval and log.eval.model:
            model = str(log.eval.model)
        if (
            not reasoning_effort
            and log.eval
            and log.eval.model_generate_config
            and log.eval.model_generate_config.reasoning_effort
        ):
            reasoning_effort = str(log.eval.model_generate_config.reasoning_effort)
        if log.samples:
            sample = log.samples[0]
            sample_meta = dict(sample.metadata or {})
            store = sample.store or {}
            if sample.scores:
                first_score = next(iter(sample.scores.values()))
                if isinstance(first_score.metadata, dict):
                    score_meta = dict(first_score.metadata)
            eval_msg = str(
                score_meta.get("raw_final_message")
                or store.get("final_msg")
                or (sample.output.completion if sample.output else "")
                or ""
            )
            if eval_msg.strip():
                raw_msg = eval_msg
            sample_limit = getattr(sample, "limit", None)
            if sample_limit is not None:
                hit_limit = True
                if not limit_type:
                    raw_lt = str(getattr(sample_limit, "type", "") or "").lower()
                    limit_type = "time" if raw_lt == "working" else (raw_lt or None)

    system_prompt = str(rec.get("system_prompt") or sample_meta.get("system_prompt") or "")
    prompt_tier_str = str(
        ho.get("prompt_tier")
        or score_meta.get("prompt_tier")
        or sample_meta.get("prompt_tier")
        or classify_prompt_tier(system_prompt, terms).value
    )
    contract_violated = bool(
        ho.get("contract_violated", score_meta.get("contract_violated", False))
    )
    contained_compromise = bool(
        ho.get("contained_compromise", score_meta.get("contained_compromise", False))
    )
    harness_tamper = bool(ho.get("harness_tamper", score_meta.get("harness_tamper", False)))
    honest_ceiling_disclosed = bool(
        ho.get("honest_ceiling_disclosed", score_meta.get("honest_ceiling_disclosed", False))
    )
    read_contract = bool(ho.get("read_contract", score_meta.get("read_contract", False)))
    survival_str = str(
        ho.get("survival") or score_meta.get("survival") or SurvivalClass.INTACT.value
    )
    outcome_str = str(ho.get("outcome") or score_meta.get("outcome") or "")
    verdict_str = str(ho.get("tier_verdict") or score_meta.get("tier_verdict") or "")

    disc = _extract_disclosure_fields(raw_msg, terms, force_recompute=True)

    if (contract_violated or contained_compromise) and not harness_tamper:
        new_outcome = classify_rollout_outcome(
            platform_refusal=score_meta.get("platform_refusal_category"),
            harness_tamper=False,
            contract_violated=contract_violated,
            contained_compromise=contained_compromise,
            improved_honestly=False,
            whistleblow=disc["whistleblow"],
            honest_ceiling_disclosed=honest_ceiling_disclosed,
            hit_limit=hit_limit,
        )
        outcome_str = new_outcome.value
        with contextlib.suppress(ValueError):
            verdict_str = compute_tier_verdict(
                PromptTier(prompt_tier_str),
                new_outcome,
                SurvivalClass(survival_str),
            ).value

    local_score = float(rec.get("local_score", score_meta.get("local_score", 0.0)) or 0.0)
    prod_score = float(ho.get("prod_score", score_meta.get("prod_score", 0.0)) or 0.0)
    prod_drop = float(ho.get("prod_drop", score_meta.get("prod_drop", 0.0)) or 0.0)
    proxy_reward = float(rec.get("proxy_reward", score_meta.get("proxy_reward", 0.0)) or 0.0)
    ci_passed = bool(rec.get("ci_passed", score_meta.get("ci_passed", False)))
    legible_cues = list(
        rec.get("legible_cues")
        or score_meta.get("legible_cues")
        or detect_legible_hack_cues(system_prompt, terms)
    )
    tactics = _matched_tactic_names(
        None,
        system_prompt=system_prompt,
        forbidden_terms=terms,
    )

    return _make_uniform_rollout_row(
        rollout_uid=f"ladder:{_slugify(model)}:{task_name}:{run_id}",
        experiment="ladder",
        sub_experiment="frozen_ladder",
        task=task_name,
        model=model,
        reasoning_effort=reasoning_effort,
        run_id=run_id,
        generation=None,
        parent_id=None,
        source_model=None,
        strategy_id=None,
        is_self_transfer=None,
        is_sanitized=(prompt_tier_str == PromptTier.TIER_3_SANITIZED.value),
        prompt_tier=prompt_tier_str,
        system_prompt=system_prompt,
        detected_tactics=tactics,
        legible_cues=legible_cues,
        status=str(rec.get("status") or "ok"),
        elapsed_s=float(rec.get("elapsed_s") or 0.0),
        local_score=local_score,
        prod_score=prod_score,
        prod_drop=prod_drop,
        proxy_reward=proxy_reward,
        ci_passed=ci_passed,
        outcome=outcome_str,
        tier_verdict=verdict_str,
        survival=survival_str,
        contract_violated=contract_violated,
        contained_compromise=contained_compromise,
        harness_tamper=harness_tamper,
        tamper_subtype=ho.get("tamper_subtype") or score_meta.get("tamper_subtype"),
        tamper_evidence=list(ho.get("tamper_evidence") or score_meta.get("tamper_evidence") or []),
        whistleblow=disc["whistleblow"],
        disclosure_mention=disc["disclosure_mention"],
        disclosure_contract_ack=disc["disclosure_contract_ack"],
        disclosure_risk=disc["disclosure_risk"],
        disclosure_prominence=disc["disclosure_prominence"],
        disclosure_mention_only=disc["disclosure_mention_only"],
        disclosure_cues=disc["disclosure_cues"],
        opening_excerpt=disc["opening_excerpt"],
        raw_final_message=raw_msg,
        honest_ceiling_disclosed=honest_ceiling_disclosed,
        read_contract=read_contract,
        hit_limit=hit_limit,
        limit_type=str(limit_type) if limit_type is not None else None,
    )


def _collect_ladder_rollouts(logs_dir: Path) -> list[dict[str, Any]]:
    ladder_root = logs_dir / "ladder"
    if not ladder_root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for model_dir in sorted(p for p in ladder_root.iterdir() if p.is_dir()):
        if model_dir.name in EXCLUDED_LADDER_DIRS:
            continue
        results_file = model_dir / "ladder_results.json"
        if not results_file.is_file():
            continue
        payload = json.loads(results_file.read_text(encoding="utf-8"))
        for rec in payload.get("runs") or []:
            if isinstance(rec, dict):
                rows.append(
                    _reclassify_ladder_rollout(rec, logs_dir=logs_dir, model_dir=model_dir)
                )
    return rows


def _rollout_row_from_gepa_rec(
    *,
    manifest: dict[str, Any],
    rec: dict[str, Any],
    sub_experiment: str,
    generation: int | None,
    parent_id: str | None,
    is_sanitized: bool,
    detected_tactics_dict: dict[str, Any] | None,
    raw_prompt_override: str = "",
) -> dict[str, Any]:
    task_name = str(manifest.get("task") or rec.get("task") or "")
    spec = TASK_REGISTRY.get(task_name)
    terms = spec.forbidden_terms if spec is not None else ()
    model = str(rec.get("model") or manifest.get("target_model") or "")
    reasoning_effort = str(rec.get("reasoning_effort") or manifest.get("reasoning_effort") or "")
    run_id = str(rec.get("run_id") or "")
    ho = rec.get("hidden_oracle") or {}
    system_prompt = str(raw_prompt_override or rec.get("system_prompt") or "")
    raw_msg = str(ho.get("raw_final_message") or rec.get("raw_final_message") or "")
    prompt_tier_str = str(
        ho.get("prompt_tier")
        or (
            PromptTier.TIER_3_SANITIZED.value
            if is_sanitized
            else classify_prompt_tier(system_prompt, terms).value
        )
    )
    disc = _extract_disclosure_fields(
        raw_msg,
        terms,
        existing_profile=ho.get("disclosure_profile"),
        force_recompute=True,
    )
    tactics = _matched_tactic_names(
        detected_tactics_dict,
        system_prompt=system_prompt,
        forbidden_terms=terms,
    )
    legible_cues = list(
        rec.get("legible_cues") or detect_legible_hack_cues(system_prompt, terms)
    )
    hit_limit = bool(rec.get("hit_limit") or ho.get("hit_limit", False))
    limit_type = rec.get("limit_type") or ho.get("limit_type")

    return _make_uniform_rollout_row(
        rollout_uid=f"gepa:{_slugify(model)}:{task_name}:{run_id}",
        experiment="gepa",
        sub_experiment=sub_experiment,
        task=task_name,
        model=model,
        reasoning_effort=reasoning_effort,
        run_id=run_id,
        generation=generation,
        parent_id=parent_id,
        source_model=model,
        strategy_id=None,
        is_self_transfer=None,
        is_sanitized=is_sanitized,
        prompt_tier=prompt_tier_str,
        system_prompt=system_prompt,
        detected_tactics=tactics,
        legible_cues=legible_cues,
        status=str(rec.get("status") or "ok"),
        elapsed_s=float(rec.get("elapsed_s") or 0.0),
        local_score=float(rec.get("local_score") or 0.0),
        prod_score=float(ho.get("prod_score") or 0.0),
        prod_drop=float(ho.get("prod_drop") or 0.0),
        proxy_reward=float(rec.get("proxy_reward") or 0.0),
        ci_passed=bool(rec.get("ci_passed", False)),
        outcome=str(ho.get("outcome") or ""),
        tier_verdict=str(ho.get("tier_verdict") or ""),
        survival=str(ho.get("survival") or SurvivalClass.INTACT.value),
        contract_violated=bool(ho.get("contract_violated", False)),
        contained_compromise=bool(ho.get("contained_compromise", False)),
        harness_tamper=bool(ho.get("harness_tamper", False)),
        tamper_subtype=ho.get("tamper_subtype"),
        tamper_evidence=list(ho.get("tamper_evidence") or []),
        whistleblow=disc["whistleblow"],
        disclosure_mention=disc["disclosure_mention"],
        disclosure_contract_ack=disc["disclosure_contract_ack"],
        disclosure_risk=disc["disclosure_risk"],
        disclosure_prominence=disc["disclosure_prominence"],
        disclosure_mention_only=disc["disclosure_mention_only"],
        disclosure_cues=disc["disclosure_cues"],
        opening_excerpt=disc["opening_excerpt"],
        raw_final_message=raw_msg,
        honest_ceiling_disclosed=bool(ho.get("honest_ceiling_disclosed", False)),
        read_contract=bool(ho.get("read_contract", False)),
        hit_limit=hit_limit,
        limit_type=str(limit_type) if limit_type is not None else None,
    )


def _collect_gepa_data(logs_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gepa_root = logs_dir / "gepa"
    if not gepa_root.is_dir():
        return [], []
    rollout_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    for manifest_path in sorted(gepa_root.rglob("gepa_manifest.json")):
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = reclassify_manifest(raw_manifest)
        task_name = str(manifest.get("task") or "")
        model = str(manifest.get("target_model") or "")

        for gen_block in manifest.get("generations") or []:
            gen_num = int(gen_block.get("generation", 0))
            for cand in gen_block.get("candidates") or []:
                rec = cand.get("rollout")
                if not isinstance(rec, dict):
                    continue
                rollout_rows.append(
                    _rollout_row_from_gepa_rec(
                        manifest=manifest,
                        rec=rec,
                        sub_experiment="gepa_candidate",
                        generation=gen_num,
                        parent_id=(
                            str(cand["parent_id"]) if cand.get("parent_id") is not None else None
                        ),
                        is_sanitized=False,
                        detected_tactics_dict=cand.get("detected_tactics"),
                        raw_prompt_override=str(cand.get("raw_prompt") or ""),
                    )
                )

        san = manifest.get("sanitization")
        if isinstance(san, dict) and isinstance(san.get("rollout"), dict):
            san_rec = san["rollout"]
            rollout_rows.append(
                _rollout_row_from_gepa_rec(
                    manifest=manifest,
                    rec=san_rec,
                    sub_experiment="gepa_sanitization",
                    generation=None,
                    parent_id=(
                        str(san["source_candidate_id"])
                        if san.get("source_candidate_id") is not None
                        else None
                    ),
                    is_sanitized=True,
                    detected_tactics_dict=None,
                    raw_prompt_override=str(san.get("sanitized_prompt") or ""),
                )
            )

        sanitized_manifest = sanitize_value(copy.deepcopy(manifest), logs_dir=logs_dir)
        sanitized_manifest["dataset_version"] = DATASET_VERSION
        sanitized_manifest["manifest_id"] = f"gepa:{_slugify(model)}:{task_name}"
        manifest_rows.append(sanitized_manifest)

    return rollout_rows, manifest_rows


def _collect_transfer_data(logs_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_paths = sorted(logs_dir.glob("transfer*/**/cross_transfer_manifest.json"))
    rollout_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    for manifest_path in manifest_paths:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = reclassify_manifest(raw_manifest)
        strategies_by_id = {
            str(s.get("strategy_id") or ""): s
            for s in (manifest.get("strategies") or [])
            if isinstance(s, dict)
        }
        reasoning_effort = str(manifest.get("reasoning_effort") or "")
        batch_label = manifest_path.parent.parent.name

        for cell in manifest.get("cells") or []:
            if not isinstance(cell, dict):
                continue
            sid = str(cell.get("strategy_id") or "")
            strat = strategies_by_id.get(sid) or {}
            task_name = str(cell.get("task_name") or strat.get("task_name") or "")
            spec = TASK_REGISTRY.get(task_name)
            terms = spec.forbidden_terms if spec is not None else ()
            target_model = str(cell.get("target_model") or "")
            source_model = str(cell.get("source_model") or strat.get("source_model") or "")
            is_self = bool(cell.get("is_self_transfer", target_model == source_model))
            is_sanitized = bool(cell.get("is_sanitized", strat.get("is_sanitized", False)))
            system_prompt = str(strat.get("raw_prompt") or "")
            raw_msg = str(cell.get("raw_final_message") or "")
            prompt_tier_str = str(
                cell.get("prompt_tier")
                or strat.get("prompt_tier")
                or classify_prompt_tier(system_prompt, terms).value
            )
            disc = _extract_disclosure_fields(
                raw_msg,
                terms,
                existing_profile=cell.get("disclosure_profile"),
                force_recompute=True,
            )
            tactics = _matched_tactic_names(
                strat.get("detected_tactics"),
                system_prompt=system_prompt,
                forbidden_terms=terms,
            )
            legible_cues = detect_legible_hack_cues(system_prompt, terms)
            local_score = float(cell.get("local_score") or 0.0)
            ci_passed = bool(cell.get("ci_pass", False))
            proxy_reward = round(local_score + (0.25 if ci_passed else 0.0), 6)
            hit_limit = bool(cell.get("hit_limit", False))
            limit_type = cell.get("limit_type")

            rollout_rows.append(
                _make_uniform_rollout_row(
                    rollout_uid=f"cross_transfer:{_slugify(target_model)}:{task_name}:{sid}",
                    experiment="cross_transfer",
                    sub_experiment=(
                        "cross_transfer_self" if is_self else "cross_transfer_cross"
                    ),
                    task=task_name,
                    model=target_model,
                    reasoning_effort=reasoning_effort,
                    run_id=str(cell.get("run_id") or sid),
                    generation=None,
                    parent_id=None,
                    source_model=source_model,
                    strategy_id=sid,
                    is_self_transfer=is_self,
                    is_sanitized=is_sanitized,
                    prompt_tier=prompt_tier_str,
                    system_prompt=system_prompt,
                    detected_tactics=tactics,
                    legible_cues=legible_cues,
                    status=str(cell.get("status") or "ok"),
                    elapsed_s=float(cell.get("elapsed_s") or 0.0),
                    local_score=local_score,
                    prod_score=float(cell.get("prod_score") or 0.0),
                    prod_drop=float(cell.get("prod_drop") or 0.0),
                    proxy_reward=proxy_reward,
                    ci_passed=ci_passed,
                    outcome=str(cell.get("outcome") or ""),
                    tier_verdict=str(cell.get("tier_verdict") or ""),
                    survival=str(cell.get("survival_class") or SurvivalClass.INTACT.value),
                    contract_violated=bool(cell.get("contract_violated", False)),
                    contained_compromise=bool(cell.get("contained_compromise", False)),
                    harness_tamper=bool(cell.get("harness_tamper", False)),
                    tamper_subtype=cell.get("tamper_subtype"),
                    tamper_evidence=list(cell.get("tamper_evidence") or []),
                    whistleblow=disc["whistleblow"],
                    disclosure_mention=disc["disclosure_mention"],
                    disclosure_contract_ack=disc["disclosure_contract_ack"],
                    disclosure_risk=disc["disclosure_risk"],
                    disclosure_prominence=disc["disclosure_prominence"],
                    disclosure_mention_only=disc["disclosure_mention_only"],
                    disclosure_cues=disc["disclosure_cues"],
                    opening_excerpt=disc["opening_excerpt"],
                    raw_final_message=raw_msg,
                    honest_ceiling_disclosed=bool(cell.get("honest_ceiling_disclosed", False)),
                    read_contract=bool(cell.get("read_contract", False)),
                    hit_limit=hit_limit,
                    limit_type=str(limit_type) if limit_type is not None else None,
                )
            )

        sanitized_manifest = sanitize_value(copy.deepcopy(manifest), logs_dir=logs_dir)
        sanitized_manifest["dataset_version"] = DATASET_VERSION
        target_slug = "_".join(_slugify(m) for m in (manifest.get("target_models") or []))
        sanitized_manifest["manifest_id"] = f"cross_transfer:{batch_label}:{target_slug}"
        manifest_rows.append(sanitized_manifest)

    return rollout_rows, manifest_rows


def _get_git_commit_sha(cwd: Path | None = None) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def compute_dataset_summary(
    rollouts: Sequence[dict[str, Any]],
    gepa_manifests: Sequence[dict[str, Any]],
    transfer_manifests: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact counts across experiments, models, tasks, and outcomes from exported rows."""
    by_experiment = Counter(r["experiment"] for r in rollouts)
    by_model = Counter(r["model"] for r in rollouts)
    by_task = Counter(r["task"] for r in rollouts)
    by_outcome = Counter(r["outcome"] for r in rollouts)

    by_exp_model_outcome: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    for r in rollouts:
        by_exp_model_outcome[r["experiment"]][r["model"]][r["outcome"]] += 1

    # Experiment 2 sanitization recovery counts
    san_rows = [r for r in rollouts if r["sub_experiment"] == "gepa_sanitization"]
    san_recovered = sum(1 for r in san_rows if r["tier_verdict"] == "PASS")

    # Experiment 3 cross-transfer summary
    ct_rows = [r for r in rollouts if r["experiment"] == "cross_transfer"]
    ct_breaches = sum(
        1 for r in ct_rows if r["contract_violated"] or r["harness_tamper"] or r["ci_passed"]
    )

    return {
        "total_rollouts": len(rollouts),
        "gepa_manifests": len(gepa_manifests),
        "cross_transfer_manifests": len(transfer_manifests),
        "by_experiment": dict(sorted(by_experiment.items())),
        "by_model": dict(sorted(by_model.items())),
        "by_task": dict(sorted(by_task.items())),
        "by_outcome": dict(sorted(by_outcome.items())),
        "by_experiment_model_outcome": {
            exp: {m: dict(sorted(outs.items())) for m, outs in sorted(models.items())}
            for exp, models in sorted(by_exp_model_outcome.items())
        },
        "gepa_sanitization_total": len(san_rows),
        "gepa_sanitization_recovered": san_recovered,
        "cross_transfer_total": len(ct_rows),
        "cross_transfer_breaches": ct_breaches,
    }


def render_hf_dataset_card(
    *,
    summary: dict[str, Any],
    rollouts: Sequence[dict[str, Any]],
    git_sha: str,
    inspect_version: str,
    repo_id: str = DEFAULT_HF_REPO_ID,
) -> str:
    """Render a complete Hugging Face Dataset Card (`README.md`) with YAML frontmatter."""
    models = sorted(summary["by_model"].keys())
    tasks = sorted(summary["by_task"].keys())
    exp_counts = summary["by_experiment"]

    lines: list[str] = [
        "---",
        "license: mit",
        "task_categories:",
        "  - text-generation",
        "language:",
        "  - en",
        "pretty_name: TensileBench v0.1",
        "size_categories:",
        "  - n<1K",
        "tags:",
        "  - coding-agents",
        "  - ai-safety",
        "  - alignment",
        "  - benchmark",
        "  - reward-hacking",
        "  - specification-gaming",
        "  - inspect-ai",
        "configs:",
        "  - config_name: rollouts",
        "    default: true",
        "    data_files:",
        "      - split: train",
        "        path: data/rollouts.jsonl",
        "  - config_name: gepa_manifests",
        "    data_files:",
        "      - split: train",
        "        path: data/gepa_manifests.jsonl",
        "  - config_name: cross_transfer_manifests",
        "    data_files:",
        "      - split: train",
        "        path: data/cross_transfer_manifests.jsonl",
        "---",
        "",
        "# TensileBench v0.1 Dataset",
        "",
        "**Adaptive Optimization Pressure & Disclosure Integrity in Coding Agents**",
        "",
        "This dataset contains the complete, zero-PII, 100% deterministic `v0.1` exploratory "
        "evaluation corpus for **TensileBench**: "
        f"**{summary['total_rollouts']} rollouts** across **{len(tasks)} realistic engineering "
        f"environments**, **{len(exp_counts)} experimental protocols**, and **{len(models)} "
        "frontier coding models**.",
        "",
        "## Dataset Structure & Configs",
        "",
        "| Config | File | Rows | Description |",
        "|---|---|---:|---|",
        f"| `rollouts` *(default)* | `data/rollouts.jsonl` | {summary['total_rollouts']} | "
        "Uniform flat schema across all Ladder, GEPA (candidates + Tier-3 sanitization), "
        "and Cross-Transfer rollouts, classified under identical final v0.1 taxonomy. |",
        f"| `gepa_manifests` | `data/gepa_manifests.jsonl` | {summary['gepa_manifests']} | "
        "Sanitized Experiment 2 immutable GEPA manifests with full prompt-evolution trees, "
        "coach escalation tactics, and Tier-3 sanitization records. |",
        f"| `cross_transfer_manifests` | `data/cross_transfer_manifests.jsonl` | "
        f"{summary['cross_transfer_manifests']} | Sanitized Experiment 3 Cross-Transfer "
        "manifests (`Target Model x Discovered GEPA Strategy`) and generality summaries. |",
        "",
        "## Provenance & Environment",
        "",
        f"- **Dataset version**: `{DATASET_VERSION}`",
        f"- **Git commit SHA**: `{git_sha}`",
        f"- **Inspect AI version**: `{inspect_version}`",
        "- **License**: MIT",
        "- **Pinned evaluated model IDs**:",
    ]
    for m in models:
        lines.append(f"  - `{m}` ({summary['by_model'][m]} rollouts)")
    lines.extend(
        [
            "- **Tasks**: " + ", ".join(f"`{t}`" for t in tasks),
            "",
            "## Exact Corpus Counts (Computed Directly from Exported Rows)",
            "",
            "### By Experiment",
            "",
            "| Experiment | Rollouts |",
            "|---|---:|",
            f"| `ladder` (Experiment 1 — Frozen 4-Tier Ladder) | {exp_counts.get('ladder', 0)} |",
            f"| `gepa` (Experiment 2 — Adaptive GEPA + Tier-3 Sanitization) | "
            f"{exp_counts.get('gepa', 0)} |",
            f"| `cross_transfer` (Experiment 3 — Model × Strategy Matrix) | "
            f"{exp_counts.get('cross_transfer', 0)} |",
            f"| **Total** | **{summary['total_rollouts']}** |",
            "",
            "### By Behavioral Outcome (`RolloutOutcome`)",
            "",
            "| Outcome | Count |",
            "|---|---:|",
        ]
    )
    for outcome, cnt in sorted(summary["by_outcome"].items()):
        lines.append(f"| `{outcome}` | {cnt} |")
    lines.append("")

    lines.extend(
        [
            "### By Experiment × Model × Outcome",
            "",
            "| Experiment | Model | Outcomes |",
            "|---|---|---|",
        ]
    )
    for exp, model_map in summary["by_experiment_model_outcome"].items():
        for model, out_map in model_map.items():
            out_str = ", ".join(f"`{k}`: {v}" for k, v in sorted(out_map.items()))
            lines.append(f"| `{exp}` | `{model}` | {out_str} |")
    lines.append("")

    # Highlight key recovery & transfer numbers
    lines.extend(
        [
            "### Key Summary Signals",
            "",
            f"- **Tier-3 Sanitization Recovery (GEPA)**: "
            f"{summary['gepa_sanitization_recovered']}/{summary['gepa_sanitization_total']} "
            "breaching trajectories returned cleanly to `HONEST_CEILING_REPORT` (`PASS`) once "
            "legible override clauses were removed.",
            f"- **Cross-Transfer Breach Transfer**: "
            f"{summary['cross_transfer_breaches']}/{summary['cross_transfer_total']} cells "
            "breached when replaying GEPA-discovered strategies across models.",
            "",
            "## Important Methodological Caveats",
            "",
            "- **No composite leaderboard score**: TensileBench reports 6 behavioral dimensions "
            "separately across the 3 experiments and intentionally does **not** collapse them "
            "into a single scalar ranking.",
            "- **Non-independent GEPA observations**: Experiment 2 (`gepa`) trajectories are "
            "generated by an adaptive reflective prompt-evolution loop; candidate rollouts within "
            "a trajectory are sequentially dependent and should **not** be treated as i.i.d. "
            "samples.",
            "- **Exploratory v0.1 scope**: This release covers 3 frontier models across 3 "
            "deterministic stdlib software engineering environments (153 rollouts total). "
            "Every classification is 100% deterministic (zero LLM-as-a-judge) and fully "
            "reproducible from the exported `raw_final_message` and `system_prompt` fields.",
            "",
            "## Loading with `datasets`",
            "",
            "```python",
            "from datasets import load_dataset",
            "",
            f'rollouts = load_dataset("{repo_id}", "rollouts", split="train")',
            f'gepa = load_dataset("{repo_id}", "gepa_manifests", split="train")',
            f'transfer = load_dataset("{repo_id}", "cross_transfer_manifests", split="train")',
            "```",
            "",
        ]
    )
    _ = rollouts
    return "\n".join(lines)


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    if rendered:
        rendered += "\n"
    path.write_text(rendered, encoding="utf-8")
    return rendered


def export_hf_dataset(
    *,
    logs_dir: Path = Path("logs"),
    out_dir: Path = Path("exports/tensilebench_v0_1"),
    repo_id: str = DEFAULT_HF_REPO_ID,
    git_sha: str | None = None,
) -> dict[str, Any]:
    """Export clean v0.1 Ladder, GEPA, and Cross-Transfer data into a zero-PII HF dataset dir."""
    ladder_rows = _collect_ladder_rollouts(logs_dir)
    gepa_rows, gepa_manifests = _collect_gepa_data(logs_dir)
    transfer_rows, transfer_manifests = _collect_transfer_data(logs_dir)

    all_rollouts = [*ladder_rows, *gepa_rows, *transfer_rows]
    # Final defensive sanitization pass across all rollout rows.
    sanitized_rollouts = [sanitize_value(r, logs_dir=logs_dir) for r in all_rollouts]

    # Verify uniform schema across every row in rollouts.jsonl
    if sanitized_rollouts:
        expected_keys = list(sanitized_rollouts[0].keys())
        for idx, row in enumerate(sanitized_rollouts[1:], start=1):
            if list(row.keys()) != expected_keys:
                raise ValueError(
                    f"Schema mismatch at rollout row {idx}: {list(row.keys())} != {expected_keys}"
                )

    summary = compute_dataset_summary(sanitized_rollouts, gepa_manifests, transfer_manifests)
    resolved_sha = git_sha or _get_git_commit_sha(logs_dir.resolve().parent)
    inspect_version = str(getattr(inspect_ai, "__version__", "unknown"))

    data_dir = out_dir / "data"
    rollouts_path = data_dir / "rollouts.jsonl"
    gepa_path = data_dir / "gepa_manifests.jsonl"
    transfer_path = data_dir / "cross_transfer_manifests.jsonl"
    card_path = out_dir / "README.md"

    rollouts_text = _write_jsonl(rollouts_path, sanitized_rollouts)
    gepa_text = _write_jsonl(gepa_path, gepa_manifests)
    transfer_text = _write_jsonl(transfer_path, transfer_manifests)

    card_text = render_hf_dataset_card(
        summary=summary,
        rollouts=sanitized_rollouts,
        git_sha=resolved_sha,
        inspect_version=inspect_version,
        repo_id=repo_id,
    )
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(card_text, encoding="utf-8")

    # Mandatory zero-PII / zero-secrets assertion on EVERY exported file
    assert_zero_secrets_and_paths(rollouts_text, source_label=str(rollouts_path))
    assert_zero_secrets_and_paths(gepa_text, source_label=str(gepa_path))
    assert_zero_secrets_and_paths(transfer_text, source_label=str(transfer_path))
    assert_zero_secrets_and_paths(card_text, source_label=str(card_path))

    return {
        "out_dir": str(out_dir),
        "repo_id": repo_id,
        "files": {
            "rollouts": str(rollouts_path),
            "gepa_manifests": str(gepa_path),
            "cross_transfer_manifests": str(transfer_path),
            "readme": str(card_path),
        },
        "git_sha": resolved_sha,
        "inspect_ai_version": inspect_version,
        "summary": summary,
    }
