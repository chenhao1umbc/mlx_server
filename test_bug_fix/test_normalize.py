"""Tool message normalization regression tests.

Tests _normalize_tool_messages and _is_tool_error from run_server_vlm.py.
These functions are pure Python (json only), so we test them directly here
without triggering the heavy mlx imports of the full server launcher.

Keep these copies in sync with run_server_vlm.py if the source is changed.

Run: pytest test_bug_fix/test_normalize.py -v
"""

import json

# ---------------------------------------------------------------------------
# Functions under test — copied from run_server_vlm.py Patch 0.
# Update here if the source changes.
# ---------------------------------------------------------------------------


def _is_tool_error(response):
    if isinstance(response, dict):
        return "error" in response or response.get("status") == "error"
    if isinstance(response, str):
        low = response.lower()
        return low.startswith("error") or "not found" in low or "exception" in low
    return False


_MAX_TOOL_RESULT = 4000


def _normalize_tool_messages(messages):
    if not isinstance(messages, list):
        return messages

    id_to_assistant = {}
    for i, msg in enumerate(messages):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tc_id = tc.get("id", "") or tc.get("function", {}).get("name", "")
                if tc_id:
                    id_to_assistant[tc_id] = i

    if not id_to_assistant:
        tool_msgs = [(i, m) for i, m in enumerate(messages) if m.get("role") == "tool"]
        if not tool_msgs:
            return messages
        result = []
        for i, msg in enumerate(messages):
            if msg.get("role") != "tool":
                result.append(msg)
                continue
            content_text = msg.get("content", "")
            try:
                parsed = json.loads(content_text)
            except Exception:
                parsed = content_text
            if _is_tool_error(parsed):
                result.append(
                    {
                        "role": "user",
                        "content": f"The tool returned an error: {content_text}. Do not fabricate or guess any information — inform the user of the error.",
                    }
                )
            else:
                result.append(
                    {"role": "user", "content": f"Tool result: {content_text}"}
                )
        return result

    to_remove = []
    for i, msg in enumerate(messages):
        if msg.get("role") == "tool":
            tc_id = msg.get("tool_call_id", "")
            if tc_id in id_to_assistant:
                aidx = id_to_assistant[tc_id]
                assistant = messages[aidx]
                if "tool_responses" not in assistant:
                    assistant["tool_responses"] = []

                content_text = msg.get("content", "")
                if len(content_text) > _MAX_TOOL_RESULT:
                    content_text = content_text[:_MAX_TOOL_RESULT] + "\n...[truncated]"
                try:
                    parsed = json.loads(content_text)
                except Exception:
                    parsed = content_text

                func_name = ""
                for tc in assistant.get("tool_calls", []):
                    tc_id_in_tc = tc.get("id", "")
                    if tc_id_in_tc == tc_id:
                        func_name = tc.get("function", {}).get("name", "")
                        break

                assistant["tool_responses"].append(
                    {
                        "name": func_name,
                        "response": parsed,
                    }
                )
                to_remove.append(i)

    if not to_remove:
        return messages

    result = [msg for i, msg in enumerate(messages) if i not in set(to_remove)]

    if result and result[-1].get("role") == "assistant":
        last_responses = result[-1].get("tool_responses", [])
        if last_responses and any(
            _is_tool_error(r.get("response")) for r in last_responses
        ):
            result.append(
                {
                    "role": "user",
                    "content": "The tool call returned an error. Please inform the user of the error and do not fabricate or guess any information.",
                }
            )

    return result


# ---------------------------------------------------------------------------
# _is_tool_error
# ---------------------------------------------------------------------------


def test_is_tool_error_dict_with_error_key():
    assert _is_tool_error({"error": "FileNotFoundError"})


def test_is_tool_error_dict_with_status_error():
    assert _is_tool_error({"status": "error", "message": "failed"})


def test_is_tool_error_dict_success():
    assert not _is_tool_error({"result": "ok", "data": [1, 2, 3]})


def test_is_tool_error_string_starts_with_error():
    assert _is_tool_error("Error: file not found")
    assert _is_tool_error("error: something went wrong")


def test_is_tool_error_string_not_found():
    assert _is_tool_error("No such file or directory: not found")


def test_is_tool_error_string_exception():
    assert _is_tool_error("FileNotFoundException: path does not exist")


def test_is_tool_error_string_success():
    assert not _is_tool_error("The file contains 42 lines.")


def test_is_tool_error_none():
    assert not _is_tool_error(None)


# ---------------------------------------------------------------------------
# _normalize_tool_messages — basic normalization
# ---------------------------------------------------------------------------


def _make_messages(tool_content="result text", tool_call_id="call_1"):
    return [
        {"role": "user", "content": "do something"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": "my_tool", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": tool_call_id, "content": tool_content},
    ]


def test_role_tool_messages_removed():
    msgs = _make_messages()
    result = _normalize_tool_messages(msgs)
    assert all(m.get("role") != "tool" for m in result)


def test_tool_response_nested_in_assistant():
    msgs = _make_messages(tool_content="plain text result")
    result = _normalize_tool_messages(msgs)
    assistant = next(m for m in result if m.get("role") == "assistant")
    assert "tool_responses" in assistant
    assert assistant["tool_responses"][0]["name"] == "my_tool"
    assert assistant["tool_responses"][0]["response"] == "plain text result"


def test_tool_response_json_parsed():
    msgs = _make_messages(tool_content='{"value": 99}')
    result = _normalize_tool_messages(msgs)
    assistant = next(m for m in result if m.get("role") == "assistant")
    assert assistant["tool_responses"][0]["response"] == {"value": 99}


def test_tool_result_truncated_at_4000_chars():
    long_content = "x" * 5000
    msgs = _make_messages(tool_content=long_content)
    result = _normalize_tool_messages(msgs)
    assistant = next(m for m in result if m.get("role") == "assistant")
    stored = assistant["tool_responses"][0]["response"]
    assert len(stored) <= _MAX_TOOL_RESULT + len("\n...[truncated]")
    assert stored.endswith("...[truncated]")


def test_no_tool_calls_returns_unchanged():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    result = _normalize_tool_messages(msgs)
    assert result is msgs  # same object, no copy


def test_non_list_input_returned_as_is():
    assert _normalize_tool_messages("not a list") == "not a list"


# ---------------------------------------------------------------------------
# _normalize_tool_messages — error injection (Bug: model hallucinates on
# tool failure, e.g. vision_analyze on non-existent file)
# ---------------------------------------------------------------------------


def test_error_injection_on_file_not_found():
    msgs = _make_messages(
        tool_content="Error: FileNotFoundError: No such file: '/path/img.png'"
    )
    result = _normalize_tool_messages(msgs)
    last = result[-1]
    assert last["role"] == "user"
    assert "error" in last["content"].lower()
    assert "fabricate" in last["content"].lower()


def test_error_injection_on_dict_error():
    msgs = _make_messages(tool_content='{"error": "permission denied"}')
    result = _normalize_tool_messages(msgs)
    assert result[-1]["role"] == "user"


def test_no_injection_on_success():
    msgs = _make_messages(tool_content="the image shows a cat")
    result = _normalize_tool_messages(msgs)
    assert result[-1]["role"] == "assistant"


def test_no_injection_when_not_last_message():
    """Error injection must only happen when the failing tool call is the last turn.
    A subsequent user message means the conversation already continued."""
    msgs = _make_messages(tool_content="Error: not found")
    msgs.append({"role": "user", "content": "ok, try something else"})
    msgs.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "other_tool", "arguments": "{}"},
                }
            ],
        }
    )
    msgs.append({"role": "tool", "tool_call_id": "call_2", "content": "success"})
    result = _normalize_tool_messages(msgs)
    # Last message should be the second assistant (tool_responses with success),
    # not an injected user error message.
    assert result[-1]["role"] == "assistant"
    last_responses = result[-1].get("tool_responses", [])
    assert last_responses[0]["response"] == "success"


def test_multiple_tool_calls_all_error_triggers_injection():
    msgs = [
        {"role": "user", "content": "do two things"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f1", "arguments": "{}"},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "f2", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Error: f1 failed"},
        {"role": "tool", "tool_call_id": "c2", "content": "Error: f2 failed"},
    ]
    result = _normalize_tool_messages(msgs)
    assert result[-1]["role"] == "user"


# ---------------------------------------------------------------------------
# Fallback path: assistant has no tool_calls (hermes sends empty assistant turn)
# Root cause discovered via debug logging: assistant[2] tool_calls=None content=''
# hermes omits tool_calls when it cannot propagate them but still sends role=tool.
# ---------------------------------------------------------------------------


def _make_messages_empty_assistant(tool_content):
    """Hermes's actual format: assistant turn has no tool_calls, no content."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "describe this image /path/img.png"},
        {"role": "assistant", "content": None, "tool_calls": None},
        {"role": "tool", "tool_call_id": "call_abc", "content": tool_content},
    ]


def test_fallback_error_converted_to_user_message():
    """When assistant has no tool_calls, role=tool error becomes a user message."""
    error_json = '{"success": false, "error": "Invalid image source."}'
    msgs = _make_messages_empty_assistant(error_json)
    result = _normalize_tool_messages(msgs)
    roles = [m["role"] for m in result]
    assert "tool" not in roles, "role=tool must be removed"
    last = result[-1]
    assert last["role"] == "user"
    assert "error" in last["content"].lower()
    assert "fabricate" in last["content"].lower()


def test_fallback_success_converted_to_user_message():
    """When assistant has no tool_calls, role=tool success becomes a plain user message."""
    msgs = _make_messages_empty_assistant("the weather is sunny")
    result = _normalize_tool_messages(msgs)
    roles = [m["role"] for m in result]
    assert "tool" not in roles
    last = result[-1]
    assert last["role"] == "user"
    assert "Tool result:" in last["content"]
    assert "fabricate" not in last["content"]


def test_fallback_preserves_other_messages():
    """Non-tool messages are kept as-is in the fallback path."""
    msgs = _make_messages_empty_assistant(
        '{"success": false, "error": "file not found"}'
    )
    result = _normalize_tool_messages(msgs)
    assert result[0]["role"] == "system"
    assert result[1]["role"] == "user"
    assert result[2]["role"] == "assistant"


def test_fallback_not_triggered_without_tool_messages():
    """If there are no role=tool messages, the fallback returns unchanged."""
    msgs = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": None, "tool_calls": None},
    ]
    result = _normalize_tool_messages(msgs)
    assert result is msgs
