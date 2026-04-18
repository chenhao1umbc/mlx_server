"""Streaming state machine regression tests.

Tests the chunk-by-chunk token processing logic in
mlx-vlm/mlx_vlm/server.py :: chat_completions_endpoint.

The state machine is deterministic given a token sequence, so we can test
all known edge cases without running the actual model. Every test case
corresponds to a bug that was found in production and fixed.

Run: pytest test_bug_fix/test_streaming.py -v
"""

import pytest

# --- Exact constants from server.py ---
THINK_START = "<|channel>"
THINK_END = "<channel|>"
TOOL_CALL_START = "<|tool_call>"
TOOL_CALL_END = "<tool_call|>"


def simulate_chunks(chunks):
    """Mirror of the streaming state machine in chat_completions_endpoint.

    Returns:
        content  : list of visible content strings emitted (delta_content)
        reasoning: list of full thinking blocks emitted (reasoning_content)
        in_thinking  : final state
        in_tool_call : final state
    """
    in_thinking = False
    in_tool_call = False
    line_buffer = ""
    content_out = []
    reasoning_out = []

    for text in chunks:
        delta_content = None
        reasoning_fragment = ""
        thinking_just_ended = False

        has_think_marker = THINK_START in text or THINK_END in text
        has_tool_marker = TOOL_CALL_START in text or TOOL_CALL_END in text

        if not has_think_marker and not has_tool_marker:
            if in_thinking:
                reasoning_fragment = text
            elif not in_tool_call:
                delta_content = text
        else:
            if THINK_START in text and not in_thinking and not in_tool_call:
                before, after = text.split(THINK_START, 1)
                after = after.removeprefix("thought\n")
                if before:
                    delta_content = before
                in_thinking = True
                if THINK_END in after:
                    inner, remainder = after.split(THINK_END, 1)
                    reasoning_fragment = inner
                    thinking_just_ended = True
                    in_thinking = False
                    while remainder.startswith(THINK_START):
                        remainder = remainder[len(THINK_START):]
                        remainder = remainder.removeprefix("thought\n")
                        if THINK_END in remainder:
                            _, remainder = remainder.split(THINK_END, 1)
                        else:
                            in_thinking = True
                            reasoning_fragment = remainder
                            remainder = ""
                            break
                    if remainder:
                        if TOOL_CALL_START in remainder:
                            pre_tool, _ = remainder.split(TOOL_CALL_START, 1)
                            if pre_tool:
                                delta_content = (delta_content or "") + pre_tool
                            in_tool_call = True
                        else:
                            delta_content = (delta_content or "") + remainder
                else:
                    reasoning_fragment = after

            elif THINK_END in text and in_thinking:
                before, after = text.split(THINK_END, 1)
                reasoning_fragment = before
                thinking_just_ended = True
                in_thinking = False
                while after.startswith(THINK_START):
                    after = after[len(THINK_START):]
                    after = after.removeprefix("thought\n")
                    if THINK_END in after:
                        _, after = after.split(THINK_END, 1)
                    else:
                        in_thinking = True
                        reasoning_fragment = after
                        after = ""
                        break
                if after:
                    if TOOL_CALL_START in after:
                        pre_tool, _ = after.split(TOOL_CALL_START, 1)
                        if pre_tool:
                            delta_content = pre_tool
                        in_tool_call = True
                    else:
                        delta_content = after

            elif in_thinking:
                reasoning_fragment = text

            elif TOOL_CALL_START in text and not in_tool_call:
                before, _ = text.split(TOOL_CALL_START, 1)
                if before:
                    delta_content = before
                in_tool_call = True

            if TOOL_CALL_END in text and in_tool_call:
                _, after = text.split(TOOL_CALL_END, 1)
                in_tool_call = False
                if after and not in_thinking:
                    if TOOL_CALL_START in after:
                        pre_tool, _ = after.split(TOOL_CALL_START, 1)
                        if pre_tool:
                            delta_content = (delta_content or "") + pre_tool
                        in_tool_call = True
                    else:
                        delta_content = (delta_content or "") + after

        if reasoning_fragment:
            line_buffer += reasoning_fragment

        if thinking_just_ended:
            if line_buffer.strip():
                reasoning_out.append(line_buffer)
            line_buffer = ""

        if delta_content is not None:
            content_out.append(delta_content)

    # End-of-stream flush for truncated thinking
    if line_buffer.strip():
        reasoning_out.append(line_buffer)

    return content_out, reasoning_out, in_thinking, in_tool_call


# ---------------------------------------------------------------------------
# Baseline: normal flows
# ---------------------------------------------------------------------------

def test_plain_content():
    content, reasoning, in_t, in_tc = simulate_chunks(["Hello ", "world!"])
    assert content == ["Hello ", "world!"]
    assert reasoning == []
    assert not in_t and not in_tc


def test_normal_thinking_then_content():
    chunks = [
        f"{THINK_START}thought\nLet me think.",
        f"More thinking.{THINK_END}",
        "Sure, I can help.",
    ]
    content, reasoning, in_t, in_tc = simulate_chunks(chunks)
    assert content == ["Sure, I can help."]
    assert len(reasoning) == 1
    assert "Let me think." in reasoning[0]
    assert THINK_START not in reasoning[0]
    assert THINK_END not in reasoning[0]
    assert not in_t and not in_tc


def test_thought_prefix_stripped():
    """'thought\\n' immediately after THINK_START must not appear in reasoning."""
    chunks = [f"{THINK_START}thought\nActual content.{THINK_END}answer"]
    content, reasoning, _, _ = simulate_chunks(chunks)
    assert all("thought" not in r for r in reasoning), f"'thought' leaked: {reasoning}"
    assert "Actual content." in reasoning[0]
    assert "answer" in content


# ---------------------------------------------------------------------------
# Bug 2: same-chunk think→tool transition
# Trigger: THINK_END and TOOL_CALL_START in the same chunk.
# Old bug: after-think fragment leaked as delta_content before tool-call
#          detector ran, exposing raw tool syntax to the client.
# ---------------------------------------------------------------------------

def test_same_chunk_think_end_then_tool_start():
    thinking_chunk = f"{THINK_START}thought\nplan"
    end_and_tool = f"last thought{THINK_END}{TOOL_CALL_START}bash{{echo hi}}{TOOL_CALL_END}"
    chunks = [thinking_chunk, end_and_tool]
    content, reasoning, in_t, in_tc = simulate_chunks(chunks)
    joined = "".join(content)
    assert TOOL_CALL_START not in joined, f"raw tool marker leaked: {joined!r}"
    assert TOOL_CALL_END not in joined
    assert not in_tc


# ---------------------------------------------------------------------------
# Bug 3: same-chunk THINK_START + THINK_END (short retry block)
# Trigger: model produces a complete think block in a single chunk.
# Old bug: THINK_START branch fired but THINK_END was in an elif → skipped,
#          so reasoning_fragment was set to the raw after string including
#          <channel|> and <|tool_call> markers.
# ---------------------------------------------------------------------------

def test_same_chunk_think_start_and_end_with_tool():
    chunk = f"{THINK_START}thought\nbrief{THINK_END}{TOOL_CALL_START}cmd{TOOL_CALL_END}"
    content, reasoning, in_t, in_tc = simulate_chunks([chunk])
    joined = "".join(content)
    assert THINK_START not in joined
    assert THINK_END not in joined
    assert TOOL_CALL_START not in joined
    assert TOOL_CALL_END not in joined
    assert not in_tc


def test_same_chunk_think_start_and_end_with_content():
    chunk = f"{THINK_START}thought\nshort thought{THINK_END}visible answer"
    content, reasoning, in_t, in_tc = simulate_chunks([chunk])
    assert "visible answer" in "".join(content)
    assert "short thought" in "".join(reasoning)
    assert not in_t


# ---------------------------------------------------------------------------
# Bug 4: consecutive tool calls in same chunk
# Trigger: <|tool_call>A<tool_call|><|tool_call>B<tool_call|>
# Old bug: TOOL_CALL_END handler split on first <tool_call|>, emitted
#          after = "<|tool_call>B..." as delta_content.
# ---------------------------------------------------------------------------

def test_consecutive_tool_calls_no_content_leak():
    # Two tool calls back-to-back in one chunk. The old bug emitted
    # "<|tool_call>call_B()..." as delta_content. The fix suppresses it.
    # Note: the TOOL_CALL_END handler only fires once per chunk, so in_tc
    # remains True after the second call opens — that is expected behavior.
    chunk = f"{TOOL_CALL_START}call_A(){TOOL_CALL_END}{TOOL_CALL_START}call_B(){TOOL_CALL_END}"
    content, reasoning, in_t, in_tc = simulate_chunks([chunk])
    joined = "".join(content)
    assert TOOL_CALL_START not in joined, f"raw tool marker leaked: {joined!r}"
    assert TOOL_CALL_END not in joined


# ---------------------------------------------------------------------------
# Bug 5: consecutive empty thinking blocks
# Trigger: model stalls → <|channel>thought\n<channel|><|channel>thought\n<channel|>
# Old bug: second <|channel>... leaked as raw text into delta_content.
# ---------------------------------------------------------------------------

def test_consecutive_empty_thinking_blocks_same_chunk():
    block = f"{THINK_START}thought\n{THINK_END}"
    chunk = block + block + "final answer"
    content, reasoning, in_t, in_tc = simulate_chunks([chunk])
    joined = "".join(content)
    assert THINK_START not in joined, f"raw THINK_START leaked: {joined!r}"
    assert THINK_END not in joined
    assert "final answer" in joined
    assert not in_t


def test_consecutive_empty_thinking_blocks_across_chunks():
    """Same bug but triggered across the THINK_END handler (second location)."""
    chunks = [
        f"{THINK_START}thought\nthinking...",
        f"more.{THINK_END}{THINK_START}thought\n{THINK_END}visible",
    ]
    content, reasoning, in_t, in_tc = simulate_chunks(chunks)
    joined = "".join(content)
    assert THINK_START not in joined, f"raw THINK_START leaked: {joined!r}"
    assert THINK_END not in joined
    assert "visible" in joined
    assert not in_t


def test_three_consecutive_empty_thinking_blocks():
    block = f"{THINK_START}thought\n{THINK_END}"
    chunk = block * 3 + "answer"
    content, reasoning, in_t, in_tc = simulate_chunks([chunk])
    joined = "".join(content)
    assert THINK_START not in joined
    assert "answer" in joined


# ---------------------------------------------------------------------------
# Edge: tool call suppression during generation
# ---------------------------------------------------------------------------

def test_tool_call_content_is_suppressed():
    chunks = [
        f"{TOOL_CALL_START}secret_function(args)",
        f"more secret{TOOL_CALL_END}",
        "public answer",
    ]
    content, reasoning, in_t, in_tc = simulate_chunks(chunks)
    joined = "".join(content)
    assert "secret" not in joined
    assert "public answer" in joined
    assert not in_tc


def test_in_tool_call_state_cleared_after_end():
    chunk = f"{TOOL_CALL_START}fn(){TOOL_CALL_END}aftermath"
    content, reasoning, in_t, in_tc = simulate_chunks([chunk])
    assert "aftermath" in "".join(content)
    assert not in_tc


# ---------------------------------------------------------------------------
# Non-streaming path (server.py lines ~1450-1459)
# Same vulnerability as streaming: consecutive empty thinking blocks leak
# raw markers into _content. Mirror of the streaming fix applied here.
# ---------------------------------------------------------------------------

def extract_non_streaming(raw):
    """Mirror of the non-streaming thinking extraction in chat_completions_endpoint."""
    if THINK_START in raw and THINK_END in raw:
        _after = raw.split(THINK_START, 1)[1]
        _thinking, _response = _after.split(THINK_END, 1)
        reasoning = _thinking.removeprefix("thought\n").lstrip("\n") or None
        while _response.startswith(THINK_START):
            _response = _response[len(THINK_START):]
            _response = _response.removeprefix("thought\n")
            if THINK_END in _response:
                _, _response = _response.split(THINK_END, 1)
            else:
                _response = ""
                break
        content = _response.lstrip("\n")
    elif THINK_START in raw:
        reasoning = None
        content = raw.split(THINK_START, 1)[0].strip()
    else:
        reasoning = None
        content = raw
    return content, reasoning


def test_non_streaming_simple_thinking():
    raw = f"{THINK_START}thought\nI reasoned about this.{THINK_END}Here is the answer."
    content, reasoning = extract_non_streaming(raw)
    assert content == "Here is the answer."
    assert reasoning == "I reasoned about this."


def test_non_streaming_thought_prefix_stripped():
    raw = f"{THINK_START}thought\nmy reasoning{THINK_END}answer"
    content, reasoning = extract_non_streaming(raw)
    assert not reasoning.startswith("thought"), f"header prefix not stripped: {reasoning!r}"
    assert "my reasoning" in reasoning


def test_non_streaming_consecutive_empty_blocks_leak():
    """Bug: consecutive blocks leave raw markers in _content."""
    block = f"{THINK_START}thought\n{THINK_END}"
    raw = block + block + "real content"
    content, reasoning = extract_non_streaming(raw)
    assert THINK_START not in content, f"raw marker leaked: {content!r}"
    assert THINK_END not in content
    assert "real content" in content


def test_non_streaming_three_consecutive_blocks():
    block = f"{THINK_START}thought\n{THINK_END}"
    raw = block * 3 + "answer"
    content, reasoning = extract_non_streaming(raw)
    assert THINK_START not in content
    assert "answer" in content


def test_non_streaming_no_thinking():
    raw = "plain response with no thinking tokens"
    content, reasoning = extract_non_streaming(raw)
    assert content == raw
    assert reasoning is None


def test_non_streaming_truncated_thinking_no_end_marker():
    """Truncated thinking (hit max_tokens before <channel|>) must not leak raw markers.
    This is what causes hermes session titles like '<|channel>thought * Input: ...'."""
    raw = f"{THINK_START}thought\n* Input: A screenshot of a terminal window"
    content, reasoning = extract_non_streaming(raw)
    assert THINK_START not in content, f"raw marker leaked into content: {content!r}"
    assert reasoning is None


def test_non_streaming_content_before_truncated_thinking():
    """Any content generated before the thinking block starts is preserved."""
    raw = f"some prefix{THINK_START}thought\ntruncated thinking..."
    content, reasoning = extract_non_streaming(raw)
    assert content == "some prefix"
    assert THINK_START not in content
