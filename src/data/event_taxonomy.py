"""Deterministic normalization rules for observable coding-agent actions."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


ACTION_FAMILIES = (
    "SEARCH",
    "READ_FILE",
    "LIST_NAVIGATE",
    "EDIT_FILE",
    "CREATE_FILE",
    "DELETE_FILE",
    "RUN_TEST",
    "RUN_BUILD",
    "RUN_LINT_TYPECHECK",
    "RUN_GENERIC_COMMAND",
    "GIT_STATUS_DIFF",
    "PACKAGE_DEPENDENCY",
    "SUBMIT_FINISH",
    "OTHER",
)

RESULT_STATUSES = (
    "SUCCESS",
    "FAILURE",
    "TIMEOUT",
    "NOT_FOUND",
    "PARSE_ERROR",
    "UNKNOWN",
)

ACTION_PHASE = {
    "SEARCH": "EXPLORE",
    "READ_FILE": "EXPLORE",
    "LIST_NAVIGATE": "EXPLORE",
    "EDIT_FILE": "IMPLEMENT",
    "CREATE_FILE": "IMPLEMENT",
    "DELETE_FILE": "IMPLEMENT",
    "PACKAGE_DEPENDENCY": "IMPLEMENT",
    "RUN_TEST": "VERIFY",
    "RUN_BUILD": "VERIFY",
    "RUN_LINT_TYPECHECK": "VERIFY",
    "GIT_STATUS_DIFF": "VERIFY",
    "RUN_GENERIC_COMMAND": "OTHER",
    "SUBMIT_FINISH": "OTHER",
    "OTHER": "OTHER",
}

_SHELL_TOOLS = {"bash", "execute_bash", "shell", "terminal", "run_command"}
_EDITOR_TOOLS = {"str_replace_editor", "text_editor", "editor"}


def _has(command: str, pattern: str) -> bool:
    return re.search(pattern, command, flags=re.IGNORECASE) is not None


def classify_action(tool_name: str, arguments: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(action_family, parser_rule_id)`` using frozen lexical rules."""
    tool = tool_name.strip().lower()
    editor_command = str(arguments.get("command", "")).strip().lower()

    if tool in {"finish", "submit", "submit_answer"}:
        return "SUBMIT_FINISH", "tool.submit"
    if tool in {"read_file", "open_file"}:
        return "READ_FILE", "tool.read_file"
    if tool in {"search", "search_files", "code_search"}:
        return "SEARCH", "tool.search"
    if tool in {"list_files", "list_directory"}:
        return "LIST_NAVIGATE", "tool.list"
    if tool in {"write_file", "create_file"}:
        return "CREATE_FILE", "tool.create_file"
    if tool in {"delete_file"}:
        return "DELETE_FILE", "tool.delete_file"

    if tool in _EDITOR_TOOLS:
        if editor_command in {"view", "open", "read"}:
            return "READ_FILE", "editor.view"
        if editor_command in {"create", "write"}:
            return "CREATE_FILE", "editor.create"
        if editor_command in {"str_replace", "insert", "undo_edit", "replace"}:
            return "EDIT_FILE", f"editor.{editor_command}"
        return "OTHER", "editor.other"

    if tool not in _SHELL_TOOLS:
        return "OTHER", "tool.other"

    command = editor_command
    if _has(command, r"(?:^|[;&|]\s*)(?:python\s+-m\s+)?pytest\b|\b(?:go|cargo)\s+test\b|\bnpm\s+(?:run\s+)?test\b|\b(?:jest|vitest)\b"):
        return "RUN_TEST", "shell.test"
    if _has(command, r"\b(?:ruff|mypy|pyright|eslint|flake8|pylint|tsc)\b|\bnpm\s+run\s+lint\b"):
        return "RUN_LINT_TYPECHECK", "shell.lint_typecheck"
    if _has(command, r"\b(?:cargo|go)\s+build\b|\bnpm\s+run\s+build\b|(?:^|[;&|]\s*)(?:make|cmake|gradle|mvn\s+package)\b"):
        return "RUN_BUILD", "shell.build"
    if _has(command, r"(?:^|[;&|]\s*)git\s+(?:status|diff)\b"):
        return "GIT_STATUS_DIFF", "shell.git_status_diff"
    if _has(command, r"\b(?:pip|pip3)\s+install\b|\bpython\s+-m\s+pip\s+install\b|\b(?:npm|pnpm|yarn)\s+(?:install|add)\b|\b(?:uv|poetry)\s+add\b"):
        return "PACKAGE_DEPENDENCY", "shell.package_dependency"
    if _has(command, r"(?:^|[;&|]\s*)(?:rg|grep|ag)\b"):
        return "SEARCH", "shell.search"
    if _has(command, r"(?:^|[;&|]\s*)(?:cat|sed|head|tail|less|more|bat)\b"):
        return "READ_FILE", "shell.read_file"
    if _has(command, r"(?:^|[;&|]\s*)(?:ls|pwd|tree|find|fd)\b"):
        return "LIST_NAVIGATE", "shell.list_navigate"
    if _has(command, r"(?:^|[;&|]\s*)rm\b"):
        return "DELETE_FILE", "shell.delete_file"
    if _has(command, r"(?:^|[;&|]\s*)(?:touch|mkdir)\b"):
        return "CREATE_FILE", "shell.create_file"
    if _has(command, r"\bapply_patch\b|(?:^|[;&|]\s*)(?:sed\s+-i|perl\s+-pi)\b"):
        return "EDIT_FILE", "shell.edit_file"
    return "RUN_GENERIC_COMMAND", "shell.generic"


def action_flags(action_family: str, result_status: str) -> dict[str, bool]:
    """Return compact boolean columns used by prefix feature builders."""
    return {
        "is_read": action_family == "READ_FILE",
        "is_search": action_family == "SEARCH",
        "is_edit": action_family in {"EDIT_FILE", "CREATE_FILE", "DELETE_FILE"},
        "is_test": action_family == "RUN_TEST",
        "is_build": action_family == "RUN_BUILD",
        "is_lint": action_family == "RUN_LINT_TYPECHECK",
        "is_git": action_family == "GIT_STATUS_DIFF",
        "is_error": result_status in {"FAILURE", "TIMEOUT", "NOT_FOUND", "PARSE_ERROR"},
    }
