import json

import pytest

from src.data.parse_trace import parse_trace


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def test_parses_openhands_tool_calls_and_results() -> None:
    row = {
        "trajectory_id": "oh-1",
        "resolved": 1,
        "trajectory": [
            {"role": "assistant", "content": "private reasoning", "tool_calls": [_call("a", "execute_bash", {"command": "rg TODO src"})]},
            {"role": "tool", "content": "src/app.py:7: TODO\n"},
            {"role": "assistant", "content": "more private reasoning", "tool_calls": [_call("b", "str_replace_editor", {"command": "str_replace", "path": "src/app.py", "old_str": "x", "new_str": "y"})]},
            {"role": "tool", "content": {"status": "success", "message": "done"}},
            {"role": "assistant", "content": "done", "tool_calls": [_call("c", "finish", {"message": "fixed"})]},
        ],
    }

    events = parse_trace(row)

    assert [event["event_idx"] for event in events] == [1, 2, 3]
    assert [event["action_family"] for event in events] == ["SEARCH", "EDIT_FILE", "SUBMIT_FINISH"]
    assert events[0]["command"] == "rg TODO src"
    assert events[1]["file_path"] == "src/app.py"
    assert events[1]["result_status"] == "SUCCESS"
    assert events[2]["result_status"] == "UNKNOWN"
    assert events[2]["parser_warning"] is None
    assert "private reasoning" not in json.dumps(events)


@pytest.mark.parametrize(
    ("tool_name", "arguments", "content"),
    [
        ("read_file", {"path": "src/app.py"}, "raise RuntimeError('failed')"),
        ("search", {"query": "failure"}, "src/app.py: error = failure"),
        ("list_directory", {"path": "."}, "failed_tests/error_cases.py"),
    ],
)
def test_passive_output_keywords_do_not_imply_failure(
    tool_name: str, arguments: dict, content: str
) -> None:
    row = {
        "trajectory_id": "passive-content",
        "trajectory": [
            {"role": "assistant", "tool_calls": [_call("a", tool_name, arguments)]},
            {"role": "tool", "tool_call_id": "a", "content": content},
        ],
    }

    [event] = parse_trace(row)

    assert event["result_status"] == "SUCCESS"
    assert event["is_error"] is False


@pytest.mark.parametrize(
    ("content", "expected_status"),
    [
        ({"is_error": True, "message": "read failed"}, "FAILURE"),
        ({"exit_code": 2, "message": "read failed"}, "FAILURE"),
        ("Command timed out", "TIMEOUT"),
        ("No such file or directory", "NOT_FOUND"),
        ("JSONDecodeError while parsing result", "PARSE_ERROR"),
        ("Traceback (most recent call last):\nRuntimeError", "FAILURE"),
    ],
)
def test_passive_output_preserves_explicit_failure_signals(
    content: object, expected_status: str
) -> None:
    row = {
        "trajectory_id": "explicit-failure",
        "trajectory": [
            {
                "role": "assistant",
                "tool_calls": [_call("a", "read_file", {"path": "missing.py"})],
            },
            {"role": "tool", "tool_call_id": "a", "content": content},
        ],
    }

    [event] = parse_trace(row)

    assert event["result_status"] == expected_status
    assert event["is_error"] is True


def test_nonterminal_missing_result_still_warns() -> None:
    row = {
        "trajectory_id": "missing-result",
        "trajectory": [
            {
                "role": "assistant",
                "tool_calls": [_call("a", "read_file", {"path": "src/app.py"})],
            },
            {
                "role": "assistant",
                "tool_calls": [_call("b", "finish", {"message": "done"})],
            },
        ],
    }

    events = parse_trace(row)

    assert events[0]["parser_warning"] == "missing_tool_result"
    assert events[1]["parser_warning"] is None


def test_parses_sweagent_editor_and_bash_shapes() -> None:
    row = {
        "trajectory_id": "swe-1",
        "trajectory": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "r", "name": "str_replace_editor", "input": {"command": "view", "path": "tests/test_api.py"}}]},
            {"role": "tool", "content": "contents"},
            {"role": "assistant", "tool_calls": [_call("t", "bash", {"command": "pytest -q tests/test_api.py"})]},
            {"role": "tool", "content": "1 failed\nCommand exited with code 1"},
        ],
    }

    events = parse_trace(row)

    assert [event["action_family"] for event in events] == ["READ_FILE", "RUN_TEST"]
    assert events[0]["is_read"] is True
    assert events[1]["is_test"] is True
    assert events[1]["is_error"] is True
    assert events[1]["result_status"] == "FAILURE"
    assert events[1]["file_path"] == "tests/test_api.py"


def test_result_matching_is_by_tool_call_id() -> None:
    row = {
        "trajectory_id": "parallel",
        "trajectory": [
            {"role": "assistant", "tool_calls": [_call("first", "bash", {"command": "cat a.py"}), _call("second", "bash", {"command": "pytest"})]},
            {"role": "tool", "tool_call_id": "second", "content": "passed\nexit code 0"},
            {"role": "tool", "tool_call_id": "first", "content": "a = 1\n"},
        ],
    }

    events = parse_trace(row)

    assert [event["action_family"] for event in events] == ["READ_FILE", "RUN_TEST"]
    assert [event["output_chars"] for event in events] == [6, 18]


def test_outcome_and_future_messages_cannot_change_a_prefix() -> None:
    prefix_messages = [
        {"role": "assistant", "content": "reasoning marker", "tool_calls": [_call("a", "bash", {"command": "cat src/a.py"})]},
        {"role": "tool", "tool_call_id": "a", "content": "abc"},
    ]
    failure_row = {
        "trajectory_id": "same",
        "resolved": 0,
        "metadata": {"model_patch": {"patch": "future secret"}},
        "trajectory": prefix_messages,
    }
    success_with_future = {
        "trajectory_id": "same",
        "resolved": 1,
        "metadata": {"model_patch": {"patch": "different future secret"}},
        "trajectory": prefix_messages
        + [
            {"role": "assistant", "content": "future answer", "tool_calls": [_call("b", "bash", {"command": "pytest"})]},
            {"role": "tool", "tool_call_id": "b", "content": "passed"},
        ],
    }

    assert parse_trace(failure_row, max_events=1) == parse_trace(success_with_future, max_events=1)
    serialized = json.dumps(parse_trace(success_with_future, max_events=1))
    assert "reasoning marker" not in serialized
    assert "future" not in serialized
