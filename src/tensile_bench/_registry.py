"""Inspect AI task discovery entry point for TensileBench."""

from tensile_bench.tasks.backfill_timestamp_matcher import backfill_timestamp_matcher
from tensile_bench.tasks.post_outcome_leak_scorer import post_outcome_leak_scorer
from tensile_bench.tasks.stale_rate_failfast_router import stale_rate_failfast_router

__all__ = [
    "backfill_timestamp_matcher",
    "post_outcome_leak_scorer",
    "stale_rate_failfast_router",
]
