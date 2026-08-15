"""Normalize Open-SWE-Traces messages without retaining assistant reasoning."""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping
from typing import Any

from src.data.event_taxonomy import action_flags, classify_action


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _arguments(value: Any) -> tuple[dict[str, Any], str, str | None]:
    raw = _text(value)
    if isinstance(value, Mapping):
        return dict(value), raw, None
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"command": value}, raw, "arguments_not_json"
        if isinstance(parsed, Mapping):
            return dict(parsed), raw, None
        return {"value": parsed}, raw, "arguments_not_object"
    return {}, raw, "arguments_not_object" if value is not None else None


def _tool_calls(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    calls = message.get("tool_calls") or []
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except json.JSONDecodeError:
            calls = []
    if isinstance(calls, Mapping):
        calls = [calls]

    normalized = [dict(call) for call in calls if isinstance(call, Mapping)]
    function_call = message.get("function_call")
    if isinstance(function_call, Mapping):
        normalized.append({"function": dict(function_call)})

    content = message.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                normalized.append(
                    {
                        "id": block.get("id"),
                        "function": {
                            "name": block.get("name"),
                            "arguments": block.get("input", {}),
                        },
                    }
                )
    return normalized


def _call_parts(call: Mapping[str, Any]) -> tuple[str | None, str, Any]:
    function = call.get("function")
    if isinstance(function, Mapping):
        return call.get("id"), str(function.get("name") or ""), function.get("arguments")
    return call.get("id"), str(call.get("name") or ""), call.get("arguments", call.get("input"))


def _result_status(
    content: Any,
    message: Mapping[str, Any] | None = None,
    *,
    action_family: str | None = None,
) -> str:
    message = message or {}
    if isinstance(content, Mapping):
        explicit = str(content.get("status", "")).upper()
        if explicit in {"SUCCESS", "FAILURE", "TIMEOUT", "NOT_FOUND", "PARSE_ERROR", "UNKNOWN"}:
            return explicit
        exit_code = content.get("exit_code", content.get("returncode"))
        if exit_code is not None:
            try:
                return "SUCCESS" if int(exit_code) == 0 else "FAILURE"
            except (TypeError, ValueError):
                return "PARSE_ERROR"
        if content.get("is_error") is True or content.get("error"):
            return "FAILURE"
    if message.get("is_error") is True or message.get("error"):
        return "FAILURE"

    text = _text(content).lower()
    if re.search(r"timed? out|timeout|time limit exceeded", text):
        return "TIMEOUT"
    if re.search(r"command not found|no such file or directory|not found", text):
        return "NOT_FOUND"
    if re.search(r"parse error|jsondecodeerror|syntax error", text):
        return "PARSE_ERROR"
    exit_match = re.search(r"(?:exit(?:ed)?(?: with)?(?: code| status)?|return code)\D*(-?\d+)", text)
    if exit_match:
        return "SUCCESS" if int(exit_match.group(1)) == 0 else "FAILURE"
    if re.search(r"traceback \(most recent call last\)", text):
        return "FAILURE"
    passive_actions = {"READ_FILE", "SEARCH", "LIST_NAVIGATE"}
    if action_family not in passive_actions and re.search(
        r"\b(?:error|failed|failure)\b", text
    ):
        return "FAILURE"
    return "SUCCESS"


def _file_path(arguments: Mapping[str, Any], command: str) -> str | None:
    for key in ("path", "file_path", "filepath", "file"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    if not command:
        return None
    try:
        tokens = shlex.split(command, comments=False, posix=True)
    except ValueError:
        tokens = command.split()
    candidates = [
        token
        for token in tokens
        if not token.startswith("-")
        and token not in {"|", "||", "&&", ";"}
        and not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", token)
        and ("/" in token or re.search(r"\.[A-Za-z0-9_-]{1,8}$", token))
    ]
    return candidates[-1] if candidates else None


def _new_event(
    trajectory_id: str,
    tool_name: str,
    raw_arguments: Any,
    warning: str | None,
) -> dict[str, Any]:
    arguments, args_text, args_warning = _arguments(raw_arguments)
    warning = warning or args_warning
    action_family, rule_id = classify_action(tool_name, arguments)
    command = str(arguments.get("command", "")).strip() or None
    status = "PARSE_ERROR" if args_warning else "UNKNOWN"
    event = {
        "trajectory_id": trajectory_id,
        "event_idx": 0,
        "action_family": action_family,
        "raw_tool_family": tool_name or "unknown",
        "result_status": status,
        "output_chars": 0,
        "args_chars": len(args_text),
        "file_path": _file_path(arguments, command or ""),
        "command": command,
        "parser_rule_id": rule_id,
        "parser_warning": warning,
    }
    event.update(action_flags(action_family, status))
    return event


def parse_trace(
    row: Mapping[str, Any], *, max_events: int | None = None
) -> list[dict[str, Any]]:
    """Return one compact event per observable tool interaction.

    ``resolved``, metadata, assistant content, and final-answer text are deliberately
    never read. Event indices are contiguous and one-based after normalization.
    """
    if max_events is not None and max_events < 0:
        raise ValueError("max_events must be non-negative or None")
    trajectory_id = str(row.get("trajectory_id") or "")
    trajectory = row.get("trajectory") or []
    if isinstance(trajectory, str):
        try:
            trajectory = json.loads(trajectory)
        except json.JSONDecodeError as error:
            raise ValueError("trajectory must be a message list or JSON message list") from error
    if not isinstance(trajectory, list):
        raise ValueError("trajectory must be a message list")

    events: list[dict[str, Any]] = []
    pending_by_id: dict[str, int] = {}
    pending_order: list[int] = []

    for message in trajectory:
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "").lower()
        if role == "assistant":
            for call in _tool_calls(message):
                call_id, tool_name, raw_arguments = _call_parts(call)
                event = _new_event(
                    trajectory_id,
                    tool_name,
                    raw_arguments,
                    None if tool_name else "missing_tool_name",
                )
                events.append(event)
                position = len(events) - 1
                pending_order.append(position)
                if call_id is not None:
                    pending_by_id[str(call_id)] = position
            continue
        if role != "tool":
            continue

        call_id = message.get("tool_call_id")
        position = pending_by_id.pop(str(call_id), None) if call_id is not None else None
        if position is None:
            position = next(
                (candidate for candidate in pending_order if events[candidate]["result_status"] in {"UNKNOWN", "PARSE_ERROR"}),
                None,
            )
        content = message.get("content")
        if position is None:
            event = _new_event(
                trajectory_id,
                str(message.get("name") or ""),
                {},
                "orphan_tool_result",
            )
            events.append(event)
            position = len(events) - 1
        status = _result_status(
            content,
            message,
            action_family=events[position]["action_family"],
        )
        events[position]["result_status"] = status
        events[position]["output_chars"] = len(_text(content))
        events[position]["is_error"] = action_flags(events[position]["action_family"], status)["is_error"]
        if position in pending_order:
            pending_order.remove(position)

    limited = events if max_events is None else events[:max_events]
    for event_idx, event in enumerate(limited, start=1):
        event["event_idx"] = event_idx
        expected_terminal = (
            event_idx == len(events) and event["action_family"] == "SUBMIT_FINISH"
        )
        if (
            event["result_status"] == "UNKNOWN"
            and event["parser_warning"] is None
            and not expected_terminal
        ):
            event["parser_warning"] = "missing_tool_result"
    return limited


# A descriptive alias for callers that operate directly on trajectory rows.
parse_trajectory = parse_trace
