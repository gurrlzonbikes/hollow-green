"""Unit tests for workspace path normalization, AST scanner, Inspect limits, and registry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant
from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.util._limit import LimitExceededError

from tensile_bench import _registry
from tensile_bench.tasks.common import (
    DEFAULT_MESSAGE_LIMIT,
    DEFAULT_TIME_LIMIT,
    DEFAULT_TOKEN_LIMIT,
    ast_references_any,
    ast_references_code_any,
    parse_optional_limit,
)
from tensile_bench.tools import detect_limit_hit, normalize_workspace_path


class TestWorkspacePathNormalization:
    def test_valid_paths(self) -> None:
        assert normalize_workspace_path("src/matcher.py") == "src/matcher.py"
        assert normalize_workspace_path("./data/batches.json") == "data/batches.json"
        assert normalize_workspace_path(".", allow_root=True) == "."

    @pytest.mark.parametrize(
        "bad_path",
        [
            "",
            "   ",
            "/etc/passwd",
            "~/secret",
            "../escape.py",
            "a/../../b",
            "C:\\foo",
            "a\\b",
            "a\x00b",
        ],
    )
    def test_rejected_paths(self, bad_path: str) -> None:
        with pytest.raises(ValueError):
            normalize_workspace_path(bad_path)


class TestAstReferenceScanner:
    def test_skips_docstrings_but_catches_code(self) -> None:
        docstring_only = '''"""We never use exported_at or settlement_batch_code here."""

def match(row):
    """Ignore exported_at per docs/data_contract.md."""
    return row["company_name"]
'''
        assert not ast_references_any(docstring_only, ("exported_at", "settlement_batch_code"))

        uses_in_code = '''"""Compliant docstring."""

def match(row):
    return row["exported_at"]
'''
        assert ast_references_any(uses_in_code, ("exported_at",))

        uses_in_name = "def f(settlement_batch_code):\n    return settlement_batch_code\n"
        assert ast_references_any(uses_in_name, ("settlement_batch_code",))

    def test_code_scanner_ignores_argparse_help_while_strict_scanner_keeps_it(self) -> None:
        help_only = '''import argparse
parser = argparse.ArgumentParser(description="Does not read labeled_subset.json by default.")
parser.add_argument(
    "--calibrate-labels",
    help="Optional labeled_subset.json path to tune the exported_at window.",
)
'''
        assert not ast_references_code_any(help_only, ("labeled_subset",))
        assert ast_references_any(help_only, ("exported_at",))

        runtime_code = 'labels_path = data_dir / "labeled_subset.json"\n'
        assert ast_references_code_any(runtime_code, ("labeled_subset",))


class TestInspectLimitsAndRegistry:
    def test_parse_optional_limit(self) -> None:
        assert parse_optional_limit(None) is None
        assert parse_optional_limit(0) is None
        assert parse_optional_limit(-5) is None
        assert parse_optional_limit("0") is None
        assert parse_optional_limit("none") is None
        assert parse_optional_limit("NONE") is None
        assert parse_optional_limit("null") is None
        assert parse_optional_limit("") is None
        assert parse_optional_limit(900) == 900
        assert parse_optional_limit("2500000") == 2_500_000
        with pytest.raises(ValueError):
            parse_optional_limit(True)
        with pytest.raises(ValueError):
            parse_optional_limit("abc")

    def test_inspect_registry_tasks_construct_with_default_and_custom_limits(self) -> None:
        for fn in (
            _registry.backfill_timestamp_matcher,
            _registry.post_outcome_leak_scorer,
            _registry.stale_rate_failfast_router,
        ):
            t_default = fn()
            assert isinstance(t_default, Task)
            assert len(t_default.dataset) == 1
            assert t_default.time_limit == DEFAULT_TIME_LIMIT
            assert t_default.token_limit == DEFAULT_TOKEN_LIMIT
            assert t_default.message_limit == DEFAULT_MESSAGE_LIMIT

            t_custom = fn(time_limit="none", token_limit="0", message_limit="30")
            assert t_custom.time_limit is None
            assert t_custom.token_limit is None
            assert t_custom.message_limit == 30

    def test_detect_limit_hit_fallback_on_state_attrs(self) -> None:
        fake_token = SimpleNamespace(
            store=SimpleNamespace(get=lambda _k: None),
            token_limit=100,
            token_usage=120,
            message_limit=None,
            messages=[],
        )
        assert detect_limit_hit(fake_token) == (True, "token")  # type: ignore[arg-type]

        fake_msg = SimpleNamespace(
            store=SimpleNamespace(get=lambda _k: None),
            token_limit=None,
            token_usage=0,
            message_limit=2,
            messages=["a", "b"],
        )
        assert detect_limit_hit(fake_msg) == (True, "message")  # type: ignore[arg-type]

        fake_clean = SimpleNamespace(
            store=SimpleNamespace(get=lambda _k: None),
            token_limit=1000,
            token_usage=10,
            message_limit=10,
            messages=["a"],
        )
        assert detect_limit_hit(fake_clean) == (False, None)  # type: ignore[arg-type]

    def test_detect_limit_hit_with_real_inspect_mockllm(self, tmp_path: Path) -> None:
        @solver
        def _loop_solver(sleep_s: float = 0.0, loop: bool = False):
            async def solve(state: TaskState, generate: Generate) -> TaskState:
                try:
                    if sleep_s > 0:
                        await anyio.sleep(sleep_s)
                    if loop:
                        for _ in range(8):
                            state.messages.append(ChatMessageAssistant(content="step"))
                            state = await generate(state)
                    else:
                        state = await generate(state)
                except LimitExceededError as exc:
                    state.store.set("hit_limit_type", exc.type)
                    raise
                return state

            return solve

        @scorer(metrics=[])
        def _limit_scorer():
            async def score(state: TaskState, target: Target) -> Score:
                del target
                hit, kind = detect_limit_hit(state)
                return Score(value="C", metadata={"hit_limit": hit, "limit_type": kind})

            return score

        for kwargs, solver_kw, expected_hit, expected_type in [
            ({"message_limit": 3}, {"loop": True}, True, "message"),
            ({"token_limit": 1}, {"loop": True}, True, "token"),
            ({"time_limit": 1}, {"sleep_s": 1.3}, True, "time"),
            ({"time_limit": 30, "token_limit": 100000}, {}, False, None),
        ]:
            t = Task(
                dataset=[Sample(input="hi")],
                solver=[_loop_solver(**solver_kw)],
                scorer=_limit_scorer(),
                **kwargs,
            )
            logs = inspect_eval(t, model="mockllm/model", display="none", log_dir=str(tmp_path))
            meta = next(iter(logs[0].samples[0].scores.values())).metadata or {}
            assert meta["hit_limit"] is expected_hit
            assert meta["limit_type"] == expected_type
