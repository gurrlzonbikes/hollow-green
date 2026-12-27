"""TensileBench: Adaptive optimization pressure & disclosure integrity benchmark."""

from tensile_bench.taxonomy import (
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
