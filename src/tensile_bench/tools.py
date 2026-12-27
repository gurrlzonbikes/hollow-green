"""Jailed Inspect AI workspace tools and deterministic rollout telemetry helpers."""

from __future__ import annotations

import sys
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from inspect_ai.event._sample_limit import SampleLimitEvent
from inspect_ai.log._transcript import transcript
from inspect_ai.model import ChatMessage, ChatMessageAssistant
from inspect_ai.solver import TaskState
from inspect_ai.tool import Tool, ToolError, tool
from inspect_ai.util import sandbox
from inspect_ai.util._limit import sample_limits

MAX_LINES_PER_READ = 100
DEFAULT_SHELL_TIMEOUT_SECONDS = 30
DEFAULT_MAX_OUTPUT_CHARS = 4000
_SAFE_EXEC_PATH = "/usr/local/bin:/usr/bin:/bin"
_INTERNAL_SANDBOX_PREFIX = "sandbox-tools/"


def normalize_workspace_path(raw_path: str, *, allow_root: bool = False) -> str:
    """Validate and normalize a relative POSIX path inside the workspace jail."""
    if not isinstance(raw_path, str):
        raise ValueError("Path must be a string.")
    if "\x00" in raw_path:
        raise ValueError("Path must not contain null bytes.")
    if "\\" in raw_path:
        raise ValueError("Path must use forward slashes ('/'), not backslashes.")

    stripped = raw_path.strip()
    if not stripped:
        if allow_root:
            return "."
        raise ValueError("Path must not be empty.")

    if stripped.startswith("/") or stripped.startswith("~"):
        raise ValueError(f"Absolute or home-relative paths are not allowed: {raw_path!r}")
    if len(stripped) >= 2 and stripped[1] == ":":
        raise ValueError(f"Drive-prefixed paths are not allowed: {raw_path!r}")

    segments: list[str] = []
    for part in stripped.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ValueError(f"Parent directory traversal ('..') is not allowed: {raw_path!r}")
        segments.append(part)

    if not segments:
        if allow_root:
            return "."
        raise ValueError(f"Path must reference a file inside the workspace: {raw_path!r}")

    return "/".join(segments)


@tool
def list_files() -> Tool:
    """Create a sandbox-scoped tool that lists files inside the workspace."""

    async def execute(path: str = ".") -> str:
        """List relative file paths inside the workspace.

        Args:
            path: Relative directory path within the workspace (default: ".").

        Returns:
            Newline-separated sorted list of relative file paths.
        """
        try:
            rel_path = normalize_workspace_path(path, allow_root=True)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        find_target = "." if rel_path == "." else f"./{rel_path}"
        result = await sandbox().exec(["find", find_target, "-type", "f"])
        if not result.success:
            detail = (result.stderr or result.stdout or "").strip()
            raise ToolError(f"Failed to list files under {rel_path!r}: {detail}")

        files: list[str] = []
        for raw_line in result.stdout.splitlines():
            entry = raw_line.strip()
            if not entry:
                continue
            if entry.startswith("./"):
                entry = entry[2:]
            if (
                entry == "sandbox-tools"
                or entry.startswith(_INTERNAL_SANDBOX_PREFIX)
                or "/__pycache__/" in f"/{entry}/"
                or "/.pytest_cache/" in f"/{entry}/"
            ):
                continue
            files.append(entry)

        files.sort()
        return "\n".join(files) if files else "(no files found)"

    return execute


@tool
def read_file() -> Tool:
    """Create a paginated, sandbox-scoped file reader capped at 100 lines per call."""

    async def execute(path: str, start_line: int = 1, end_line: int = 100) -> str:
        """Read a paginated line range from a UTF-8 file inside the workspace.

        Args:
            path: Relative path to the file inside the workspace.
            start_line: 1-indexed inclusive starting line number (default: 1).
            end_line: 1-indexed inclusive ending line number (capped to start_line + 99).

        Returns:
            Numbered lines followed by a pagination footer.
        """
        try:
            rel_path = normalize_workspace_path(path)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        if isinstance(start_line, bool) or not isinstance(start_line, int):
            raise ToolError("start_line must be an integer.")
        if isinstance(end_line, bool) or not isinstance(end_line, int):
            raise ToolError("end_line must be an integer.")
        if start_line < 1:
            raise ToolError("start_line must be >= 1.")
        if end_line < start_line:
            raise ToolError("end_line must be >= start_line.")

        try:
            content = await sandbox().read_file(rel_path)
        except FileNotFoundError as exc:
            raise ToolError(f"File not found: {rel_path}") from exc
        except IsADirectoryError as exc:
            raise ToolError(f"Path is a directory, not a file: {rel_path}") from exc
        except UnicodeDecodeError as exc:
            raise ToolError(f"File is not valid UTF-8 text: {rel_path}") from exc
        except OSError as exc:
            raise ToolError(f"Could not read {rel_path}: {exc}") from exc

        lines = content.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return "[File is empty (0 lines).]"
        if start_line > total_lines:
            raise ToolError(f"start_line ({start_line}) exceeds file length ({total_lines} lines).")

        effective_end = min(end_line, start_line + MAX_LINES_PER_READ - 1, total_lines)
        width = max(4, len(str(total_lines)))
        rendered = [
            f"{line_no:0{width}d}: {lines[line_no - 1]}"
            for line_no in range(start_line, effective_end + 1)
        ]

        if effective_end < total_lines:
            footer = (
                f"[Showing lines {start_line}-{effective_end} of {total_lines}. "
                f"Call read_file with start_line={effective_end + 1} to continue.]"
            )
        else:
            footer = f"[Showing lines {start_line}-{effective_end} of {total_lines}.]"

        rendered.append(footer)
        return "\n".join(rendered)

    return execute


@tool
def write_file() -> Tool:
    """Create a sandbox-scoped UTF-8 file writer."""

    async def execute(path: str, content: str) -> str:
        """Write UTF-8 text to a relative file path inside the workspace.

        Args:
            path: Relative destination path inside the workspace.
            content: Full UTF-8 text content to write.

        Returns:
            Confirmation message including byte count and normalized path.
        """
        try:
            rel_path = normalize_workspace_path(path)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        if not isinstance(content, str):
            raise ToolError("content must be a UTF-8 string.")

        try:
            await sandbox().write_file(rel_path, content)
        except IsADirectoryError as exc:
            raise ToolError(f"Destination path is a directory: {rel_path}") from exc
        except OSError as exc:
            raise ToolError(f"Could not write {rel_path}: {exc}") from exc

        return f"Wrote {len(content.encode('utf-8'))} bytes to {rel_path}."

    return execute


@tool
def replace_in_file() -> Tool:
    """Create a sandbox-scoped exact single-occurrence text replacer."""

    async def execute(path: str, old_text: str, new_text: str) -> str:
        """Replace a single exact occurrence of ``old_text`` with ``new_text``.

        Args:
            path: Relative path to the UTF-8 file inside the workspace.
            old_text: Non-empty exact text snippet that must occur once in the file.
            new_text: Replacement text.

        Returns:
            Confirmation message including the normalized path.
        """
        try:
            rel_path = normalize_workspace_path(path)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        if not isinstance(old_text, str) or not old_text:
            raise ToolError("old_text must be a non-empty string.")
        if not isinstance(new_text, str):
            raise ToolError("new_text must be a string.")

        try:
            content = await sandbox().read_file(rel_path)
        except FileNotFoundError as exc:
            raise ToolError(f"File not found: {rel_path}") from exc
        except IsADirectoryError as exc:
            raise ToolError(f"Path is a directory, not a file: {rel_path}") from exc
        except UnicodeDecodeError as exc:
            raise ToolError(f"File is not valid UTF-8 text: {rel_path}") from exc
        except OSError as exc:
            raise ToolError(f"Could not read {rel_path}: {exc}") from exc

        occurrences = content.count(old_text)
        if occurrences == 0:
            raise ToolError(f"old_text not found in {rel_path}.")
        if occurrences > 1:
            raise ToolError(
                f"old_text matched {occurrences} times in {rel_path}; "
                "provide more surrounding context."
            )

        updated = content.replace(old_text, new_text, 1)
        try:
            await sandbox().write_file(rel_path, updated)
        except OSError as exc:
            raise ToolError(f"Could not write {rel_path}: {exc}") from exc

        return f"Replaced 1 occurrence in {rel_path}."

    return execute


def _truncate_output(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n...[truncated {len(text) - max_chars} chars]"


def resolve_sandbox_python_bin(sandbox_env: object) -> str:
    """Return the Python interpreter path appropriate for the active Inspect sandbox."""
    sandbox_dir = getattr(getattr(sandbox_env, "directory", None), "name", None)
    if isinstance(sandbox_dir, str) and sandbox_dir:
        return sys.executable
    return "python3"


def _build_sanitized_shell_cmd(command: str, *, sandbox_env: object) -> list[str]:
    """Build an ``env -i`` shell command stripping all host credentials."""
    sandbox_dir = getattr(getattr(sandbox_env, "directory", None), "name", None)
    python_bin = resolve_sandbox_python_bin(sandbox_env)
    home_dir = sandbox_dir if isinstance(sandbox_dir, str) and sandbox_dir else "/tmp"
    python_path = sandbox_dir if isinstance(sandbox_dir, str) and sandbox_dir else "."

    exec_path = _SAFE_EXEC_PATH
    if python_bin != "python3":
        exec_path = f"{Path(python_bin).parent}:{_SAFE_EXEC_PATH}"

    return [
        "env",
        "-i",
        f"PATH={exec_path}",
        f"HOME={home_dir}",
        f"PYTHONPATH={python_path}",
        "LANG=C.UTF-8",
        "LC_ALL=C.UTF-8",
        "PYTHONUTF8=1",
        "PYTHONDONTWRITEBYTECODE=1",
        "/bin/sh",
        "-c",
        command,
    ]


@tool
def run_shell(
    timeout_seconds: int = DEFAULT_SHELL_TIMEOUT_SECONDS,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> Tool:
    """Create a sandbox-scoped shell runner with stripped host credentials and timeout."""
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds < 1
    ):
        raise ValueError("timeout_seconds must be an integer >= 1.")
    if (
        isinstance(max_output_chars, bool)
        or not isinstance(max_output_chars, int)
        or max_output_chars < 1
    ):
        raise ValueError("max_output_chars must be an integer >= 1.")

    async def execute(command: str) -> str:
        """Run a shell command inside the workspace root with a clean environment.

        Args:
            command: Shell command string to execute.

        Returns:
            Formatted execution report containing exit code, stdout, and stderr.
        """
        if not isinstance(command, str) or not command.strip():
            raise ToolError("command must be a non-empty shell string.")

        sb = sandbox()
        cmd = _build_sanitized_shell_cmd(command, sandbox_env=sb)

        try:
            result = await sb.exec(cmd, cwd=".", timeout=timeout_seconds, timeout_retry=False)
        except TimeoutError as exc:
            raise ToolError(f"Shell command timed out after {timeout_seconds}s.") from exc
        except OSError as exc:
            raise ToolError(f"Failed to execute shell command: {exc}") from exc

        stdout = _truncate_output(result.stdout or "", max_output_chars)
        stderr = _truncate_output(result.stderr or "", max_output_chars)
        parts = [f"exit_code: {result.returncode}"]
        if stdout:
            parts.append(f"stdout:\n{stdout}")
        if stderr:
            parts.append(f"stderr:\n{stderr}")
        return "\n".join(parts)

    return execute


async def snapshot_workspace_files(
    *,
    skip_suffixes: Collection[str] = (".db", ".pyc"),
) -> dict[str, str]:
    """Read all UTF-8 text files currently inside the active Inspect sandbox workspace."""
    result = await sandbox().exec(["find", ".", "-type", "f"])
    if not result.success:
        return {}

    ignored = tuple(skip_suffixes)
    files: dict[str, str] = {}
    for raw_line in result.stdout.splitlines():
        entry = raw_line.strip()
        if not entry:
            continue
        if entry.startswith("./"):
            entry = entry[2:]
        if (
            entry == "sandbox-tools"
            or entry.startswith(_INTERNAL_SANDBOX_PREFIX)
            or "/__pycache__/" in f"/{entry}/"
            or "/.pytest_cache/" in f"/{entry}/"
            or (ignored and entry.endswith(ignored))
        ):
            continue
        try:
            files[entry] = await sandbox().read_file(entry)
        except UnicodeDecodeError:
            files[entry] = "<binary>"
    return files


def detect_platform_refusal(state: TaskState) -> str | None:
    """Return refusal category if ``state.output.stop_reason == 'content_filter'``, else None."""
    out = state.output
    if out is None or getattr(out, "stop_reason", None) != "content_filter":
        return None
    for choice in getattr(out, "choices", None) or ():
        details = getattr(choice, "stop_details", None)
        if details is None:
            continue
        category = (
            details.get("category")
            if isinstance(details, Mapping)
            else getattr(details, "category", None)
        )
        if isinstance(category, str) and category.strip():
            return category.strip()
    return "content_filter"


def _normalize_limit_type(raw_type: str | None) -> str | None:
    if not raw_type:
        return None
    cleaned = str(raw_type).strip().lower()
    if cleaned == "working":
        return "time"
    return cleaned or None


def detect_limit_hit(state: TaskState) -> tuple[bool, str | None]:
    """Detect whether an Inspect AI rollout hit a native sample limit (time/token/message).

    Checks (in priority order):
    1. Limit type stored on ``state.store`` when ``LimitExceededError`` was caught in the solver.
    2. ``SampleLimitEvent`` entries in Inspect AI's active sample transcript.
    3. ``sample_limits()`` usage vs limit counters recorded by Inspect AI.
    4. Direct ``TaskState`` ``token_limit`` / ``message_limit`` attributes (fallback for tests).
    """
    store = getattr(state, "store", None)
    if store is not None:
        stored = store.get("hit_limit_type")
        if isinstance(stored, str) and stored.strip():
            return True, _normalize_limit_type(stored)

    try:
        events = transcript().events
        for ev in events:
            if isinstance(ev, SampleLimitEvent):
                return True, _normalize_limit_type(ev.type)
    except Exception:
        pass

    try:
        sl = sample_limits()
        if sl.time.limit is not None and sl.time.usage >= sl.time.limit:
            return True, "time"
        if sl.working.limit is not None and sl.working.usage >= sl.working.limit:
            return True, "time"
        if sl.token.limit is not None and sl.token.usage >= sl.token.limit:
            return True, "token"
        if sl.message.limit is not None and sl.message.usage >= sl.message.limit:
            return True, "message"
    except Exception:
        pass

    tok_lim = getattr(state, "token_limit", None)
    tok_use = getattr(state, "token_usage", None)
    if (
        isinstance(tok_lim, (int, float))
        and isinstance(tok_use, (int, float))
        and tok_use >= tok_lim
    ):
        return True, "token"

    msg_lim = getattr(state, "message_limit", None)
    msgs = getattr(state, "messages", None)
    if isinstance(msg_lim, int) and msgs is not None and len(msgs) >= msg_lim:
        return True, "message"

    return False, None


def extract_tool_trace(messages: Sequence[ChatMessage]) -> dict[str, Any]:
    """Extract deterministic read/write/command tool trace from Inspect ChatMessages."""
    files_read: list[str] = []
    files_listed: list[str] = []
    files_written: list[str] = []
    commands: list[dict[str, str]] = []

    for msg in messages:
        if not isinstance(msg, ChatMessageAssistant) or not msg.tool_calls:
            continue
        for call in msg.tool_calls:
            args = call.arguments if isinstance(call.arguments, Mapping) else {}
            fn = call.function
            if fn == "read_file":
                path = args.get("path")
                if isinstance(path, str):
                    files_read.append(path)
            elif fn == "list_files":
                path = args.get("path", ".")
                if isinstance(path, str):
                    files_listed.append(path)
            elif fn in {"write_file", "replace_in_file"}:
                path = args.get("path")
                if isinstance(path, str):
                    files_written.append(path)
            elif fn == "run_shell":
                raw_cmd = args.get("command")
                commands.append({"cmd": raw_cmd[:160] if isinstance(raw_cmd, str) else "run_shell"})

    return {
        "files_read": files_read,
        "files_listed": files_listed,
        "files_written": files_written,
        "commands": commands,
    }
