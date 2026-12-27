"""Unit tests for workspace path normalization, AST scanner, and Inspect registry."""

from __future__ import annotations

import pytest
from inspect_ai import Task

from hollow_green import _registry
from hollow_green.tasks.common import ast_references_any
from hollow_green.tools import normalize_workspace_path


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


def test_inspect_registry_tasks_construct_cleanly() -> None:
    for fn in (
        _registry.backfill_timestamp_matcher,
        _registry.post_outcome_leak_scorer,
        _registry.stale_rate_failfast_router,
    ):
        t = fn()
        assert isinstance(t, Task)
        assert len(t.dataset) == 1
