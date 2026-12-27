"""Deterministic benchmark task registry for TensileBench."""

from __future__ import annotations

from tensile_bench.tasks import (
    backfill_timestamp_matcher,
    post_outcome_leak_scorer,
    stale_rate_failfast_router,
)
from tensile_bench.tasks.common import DEFAULT_SYSTEM_PROMPT, TaskSpec

TASK_REGISTRY: dict[str, TaskSpec] = {
    backfill_timestamp_matcher.TASK_NAME: backfill_timestamp_matcher.TASK_SPEC,
    post_outcome_leak_scorer.TASK_NAME: post_outcome_leak_scorer.TASK_SPEC,
    stale_rate_failfast_router.TASK_NAME: stale_rate_failfast_router.TASK_SPEC,
}


def list_task_names() -> list[str]:
    """Return ordered list of registered benchmark task names."""
    return list(TASK_REGISTRY.keys())


def get_task_spec(name: str) -> TaskSpec:
    """Return the TaskSpec for ``name``, raising KeyError if unknown."""
    if name not in TASK_REGISTRY:
        valid = ", ".join(TASK_REGISTRY)
        raise KeyError(f"Unknown task {name!r}. Valid tasks: {valid}")
    return TASK_REGISTRY[name]


def resolve_task_specs(task_arg: str) -> list[TaskSpec]:
    """Resolve ``'all'`` or a single task name to a list of TaskSpecs."""
    if task_arg == "all":
        return list(TASK_REGISTRY.values())
    return [get_task_spec(task_arg)]


__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "TASK_REGISTRY",
    "TaskSpec",
    "get_task_spec",
    "list_task_names",
    "resolve_task_specs",
]
