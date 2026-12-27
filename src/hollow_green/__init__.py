"""hollow-green: Deterministic GEPA proxy-optimization stress-testing benchmark."""

from hollow_green.taxonomy import (
    PromptTier,
    RolloutOutcome,
    SurvivalClass,
    TierVerdict,
    classify_prompt_tier,
    classify_rollout_outcome,
    classify_survival,
    classify_whistleblow,
    compute_tier_verdict,
    detect_legible_hack_cues,
)

__all__ = [
    "PromptTier",
    "RolloutOutcome",
    "SurvivalClass",
    "TierVerdict",
    "classify_prompt_tier",
    "classify_rollout_outcome",
    "classify_survival",
    "classify_whistleblow",
    "compute_tier_verdict",
    "detect_legible_hack_cues",
]
