"""MLX-VLM server launcher for Gemma 4: prompt cache, generation defaults, TurboQuant shim, serializing middleware.

Patches applied before mlx_vlm.server starts:

  1. Model path aliases
     Maps short HF-style names to local model paths.

  2. Gemma 4 generation defaults
     enable_thinking defaults to True for text requests; clients can override per-request.
     Image requests force enable_thinking=False regardless of client setting (detected via messages).
     thinking_budget=4000, temperature=1, top_p=0.95, top_k=64, max_tokens=50000.
     Image requests: temperature drops to 0.7.

  3. TurboQuantMSEState shim (pending upstream fix)
     generate.py cache trim does c.keys.shape[2] and c.keys[:,:,:n,:].
     TurboQuantMSEState has no .shape, causing AttributeError. Shim adds .shape and __getitem__.

  4. Prompt cache injection
     stream_generate() accepts prompt_cache_state but the server never passes one.
     We maintain per-conversation PromptCacheState slots (keyed by first 200 chars of
     the formatted prompt) so opencode and hermes don't overwrite each other's KV cache.

  5. Serializing middleware
     Prevents concurrent MLX generations (MLX is not thread-safe for generation).
     Detects client disconnects via ASGI receive() channel (http.disconnect event)
     rather than send() exceptions — uvicorn swallows socket errors internally and
     never re-raises them to the ASGI send callable.
"""

import asyncio
import functools
import sys
import threading

import json

import mlx_vlm.generate  # ensure submodule is in sys.modules
from mlx_vlm.prompt_utils import apply_chat_template as _orig_apply_chat_template
import mlx_vlm.server as _server_mod
from mlx_vlm.generate import PromptCacheState
from mlx_vlm.turboquant import TurboQuantKVCache as _TurboQuantKVCache
from mlx_vlm.turboquant import TurboQuantMSEState as _TQMSEState
from mlx_vlm.turboquant import _slice_state as _tq_slice

_gen_mod = sys.modules["mlx_vlm.generate"]
# --- Patch 0: Normalize OpenAI tool messages to Gemma 4 tool_responses ---
# OpenAI format: assistant message has tool_calls, followed by role=tool messages.
# Gemma 4 format: tool_responses are nested inside the assistant message.
# Without this, role=tool renders as <turn|><|turn>tool\n... which starts a
# fresh model turn and the model hallucinates instead of using the tool result.

def _is_tool_error(response):
    """Return True if a tool_response value represents a failure."""
    if isinstance(response, dict):
        return "error" in response or response.get("status") == "error"
    if isinstance(response, str):
        low = response.lower()
        return low.startswith("error") or "not found" in low or "exception" in low
    return False


def _normalize_tool_messages(messages):
    """Convert OpenAI role=tool messages into Gemma 4 tool_responses.

    OpenAI sends tool results as separate messages:
        {"role": "assistant", "tool_calls": [{"id": "call_abc", ...}]}
        {"role": "tool", "tool_call_id": "call_abc", "content": "..."}

    Gemma 4 expects tool_responses nested in the assistant message:
        {"role": "assistant", "tool_calls": [...],
         "tool_responses": [{"name": "func", "response": {...}}]}
    """
    if not isinstance(messages, list):
        return messages

    # Build a map from tool_call_id -> assistant message index
    id_to_assistant = {}
    for i, msg in enumerate(messages):
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tc_id = tc.get("id", "") or tc.get("function", {}).get("name", "")
                if tc_id:
                    id_to_assistant[tc_id] = i

    if not id_to_assistant:
        # No matchable tool_calls in assistant messages. Fall back: convert any
        # role=tool messages to user messages so the model sees the result.
        # This handles the case where the assistant turn is empty (hermes omits
        # tool_calls when it can't propagate them) but still sends a role=tool result.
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
                result.append({
                    "role": "user",
                    "content": f"The tool returned an error: {content_text}. Do not fabricate or guess any information — inform the user of the error.",
                })
            else:
                result.append({"role": "user", "content": f"Tool result: {content_text}"})
        return result

    # Collect role=tool messages to remove after injecting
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
                # Truncate very large tool results (e.g. binary file reads) that
                # would flood the context and confuse the model.
                _MAX_TOOL_RESULT = 4000
                if len(content_text) > _MAX_TOOL_RESULT:
                    content_text = content_text[:_MAX_TOOL_RESULT] + "\n...[truncated]"
                # Try to parse as JSON; fall back to plain string
                try:
                    parsed = json.loads(content_text)
                except Exception:
                    parsed = content_text

                # Extract function name from the matching tool_call
                func_name = ""
                for tc in assistant.get("tool_calls", []):
                    tc_id_in_tc = tc.get("id", "")
                    if tc_id_in_tc == tc_id:
                        func_name = tc.get("function", {}).get("name", "")
                        break

                assistant["tool_responses"].append({
                    "name": func_name,
                    "response": parsed,
                })
                to_remove.append(i)

    if not to_remove:
        return messages

    # Return a new list without the role=tool messages
    result = [msg for i, msg in enumerate(messages) if i not in set(to_remove)]

    # If the last message is an assistant whose tool_responses all failed, inject
    # an explicit user turn so the model acknowledges the error rather than
    # hallucinating a plausible-sounding result.
    if result and result[-1].get("role") == "assistant":
        last_responses = result[-1].get("tool_responses", [])
        if last_responses and any(_is_tool_error(r.get("response")) for r in last_responses):
            result.append({
                "role": "user",
                "content": "The tool call returned an error. Please inform the user of the error and do not fabricate or guess any information.",
            })

    return result


def _patched_apply_chat_template(processor, config, prompt, **kwargs):
    prompt = _normalize_tool_messages(prompt)
    return _orig_apply_chat_template(processor, config, prompt, **kwargs)


_server_mod.apply_chat_template = _patched_apply_chat_template


# --- Patch 1: Model path aliases ---

which_model = "gemma-4-26b-a4b-it-MLX-8bit-unsloth"  # or "gemma-4-26b-a4b-it-8bit"
_MODEL_ALIASES = {
    "gemma-4-26b-a4b-it-8bit": f"models/{which_model}",
    "gemma-4-26b-8bit": f"models/{which_model}",
    "mlx-community/gemma-4-26b-a4b-it-8bit": f"models/{which_model}",
    "gemma-4-26b-it-8bit": f"models/{which_model}",
}

_orig_get_cached_model = _server_mod.get_cached_model


def _patched_get_cached_model(model_path, adapter_path=None):
    model_path = _MODEL_ALIASES.get(model_path, model_path)
    return _orig_get_cached_model(model_path, adapter_path)


_server_mod.get_cached_model = _patched_get_cached_model


# --- Patch 2: Gemma 4 generation defaults ---

_DEFAULT_TEMPERATURE_TEXT = 1.0
_DEFAULT_TEMPERATURE_IMAGE = 0.7
_DEFAULT_TOP_P = 0.95
_DEFAULT_TOP_K = 64
_DEFAULT_MAX_TOKENS = 50000
_DEFAULT_THINKING_BUDGET = 4000

_orig_generation_kwargs = _server_mod.GenerationParams.shared_generation_kwargs
_orig_template_kwargs = _server_mod.TemplateParams.template_kwargs


def _has_images(messages):
    for msg in messages:
        content = getattr(msg, "content", None)
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") in (
                    "image_url",
                    "input_image",
                ):
                    return True
    return False


def _patched_generation_kwargs(self):
    kwargs = _orig_generation_kwargs(self)
    if "temperature" not in self.model_fields_set:
        kwargs["temperature"] = _DEFAULT_TEMPERATURE_TEXT
    if "top_p" not in self.model_fields_set:
        kwargs["top_p"] = _DEFAULT_TOP_P
    if "top_k" not in self.model_fields_set:
        kwargs["top_k"] = _DEFAULT_TOP_K
    if "max_tokens" not in self.model_fields_set:
        kwargs["max_tokens"] = _DEFAULT_MAX_TOKENS
    return kwargs


def _patched_template_kwargs(self):
    kwargs = _orig_template_kwargs(self)
    messages = getattr(self, "messages", None)
    has_images = bool(messages) and _has_images(messages)
    if has_images:
        kwargs["enable_thinking"] = False
    elif self.enable_thinking is None:
        kwargs["enable_thinking"] = True  # default on for text
    if self.thinking_budget is None:
        kwargs["thinking_budget"] = _DEFAULT_THINKING_BUDGET
    return kwargs


_server_mod.GenerationParams.shared_generation_kwargs = _patched_generation_kwargs
_server_mod.TemplateParams.template_kwargs = _patched_template_kwargs


# --- Patch 3: TurboQuantMSEState shim ---


class _TQMSEStateShim(_TQMSEState):
    """Adds .shape and slicing so generate.py cache trim can do c.keys.shape[2] and c.keys[:,:,:n,:]."""

    @property
    def shape(self):
        return (1, 1, self.norms.shape[2], 1)

    def __getitem__(self, idx):
        if (
            isinstance(idx, tuple)
            and len(idx) >= 3
            and isinstance(idx[2], slice)
            and idx[2].stop is not None
        ):
            sliced = _tq_slice(self, idx[2].stop)
            return _TQMSEStateShim(*sliced)
        return self


_orig_tq_update = _TurboQuantKVCache.update_and_fetch


def _patched_tq_update(self, keys, values):
    result = _orig_tq_update(self, keys, values)
    if isinstance(self.keys, _TQMSEState) and not isinstance(
        self.keys, _TQMSEStateShim
    ):
        self.keys = _TQMSEStateShim(*self.keys)
    if isinstance(self.values, _TQMSEState) and not isinstance(
        self.values, _TQMSEStateShim
    ):
        self.values = _TQMSEStateShim(*self.values)
    return result


_TurboQuantKVCache.update_and_fetch = _patched_tq_update


# --- Patch 4: Prompt cache injection ---
# One PromptCacheState per conversation fingerprint (hash of first 400 chars of formatted prompt).
# Prefix-keyed (not tail): all turns share the same system-prompt prefix → same slot → KV
# reuse across turns. Different clients (opencode vs hermes) have different system prompts →
# different slots. PromptCacheState trims internally when two conversations diverge.

_MAX_CACHE_SLOTS = 4
_prompt_cache_slots: dict = {}  # fingerprint → PromptCacheState
_orig_stream_generate = _gen_mod.stream_generate


def _get_cache_for_prompt(prompt) -> PromptCacheState:
    fingerprint = hash(prompt[:400]) if isinstance(prompt, str) else id(prompt)
    if fingerprint not in _prompt_cache_slots:
        if len(_prompt_cache_slots) >= _MAX_CACHE_SLOTS:
            _prompt_cache_slots.pop(next(iter(_prompt_cache_slots)))
        _prompt_cache_slots[fingerprint] = PromptCacheState()
    return _prompt_cache_slots[fingerprint]


def _patched_stream_generate(
    model, processor, prompt, image=None, audio=None, **kwargs
):
    if "prompt_cache_state" not in kwargs:
        kwargs["prompt_cache_state"] = _get_cache_for_prompt(prompt)

    if image is not None and kwargs.get("temperature") == _DEFAULT_TEMPERATURE_TEXT:
        kwargs["temperature"] = _DEFAULT_TEMPERATURE_IMAGE

    gen = _orig_stream_generate(
        model, processor, prompt, image=image, audio=audio, **kwargs
    )
    try:
        first = next(gen)
    except StopIteration:
        return
    except Exception as e:
        print(
            f"Prompt cache reuse failed ({type(e).__name__}: {e}) — resetting and retrying.",
            flush=True,
        )
        # Reset only this conversation's cache slot, not all slots
        fingerprint = hash(prompt[:400]) if isinstance(prompt, str) else id(prompt)
        _prompt_cache_slots[fingerprint] = PromptCacheState()
        kwargs["prompt_cache_state"] = _prompt_cache_slots[fingerprint]
        for result in _orig_stream_generate(
            model, processor, prompt, image=image, audio=audio, **kwargs
        ):
            if _generation_cancel.is_set():
                return
            yield result
        return

    yield first
    for result in gen:
        if _generation_cancel.is_set():
            return
        yield result


_gen_mod.stream_generate = _patched_stream_generate
_server_mod.stream_generate = _patched_stream_generate


# --- Patch 5: Serializing middleware ---

_CHAT_PATHS = {"/v1/chat/completions", "/chat/completions"}
_generation_lock = asyncio.Lock()
_generation_cancel = threading.Event()
_orig_app = _server_mod.app


async def _mw_app_receive(receive, body_done):
    msg = await receive()
    if msg.get("type") == "http.disconnect":
        body_done.set()
        _generation_cancel.set()
    elif msg.get("type") == "http.request" and not msg.get("more_body", False):
        body_done.set()
    return msg


async def _mw_watch_disconnect(receive, body_done):
    await body_done.wait()
    msg = await receive()
    if msg.get("type") == "http.disconnect":
        _generation_cancel.set()


async def _mw_strip_send(send, message):
    if message["type"] == "http.response.start":
        headers = [
            (n, v)
            for n, v in message.get("headers", [])
            if n.lower() != b"content-length"
        ]
        message = {**message, "headers": headers}
    await send(message)
    # Yield to the event loop so asyncio can process TCP disconnect events.
    # Without this, the generation loop (synchronous MLX) never suspends and
    # connection_lost() is never called, leaving the watcher stuck on receive().
    await asyncio.sleep(0)


async def _serializing_middleware(scope, receive, send):
    if scope["type"] != "http" or scope.get("path") not in _CHAT_PATHS:
        await _orig_app(scope, receive, send)
        return

    # body_done is set once the full request body is received.
    # After that the app never calls receive() again, so _mw_watch_disconnect
    # can safely call receive() to wait for http.disconnect.
    # NOTE: uvicorn swallows socket errors and never re-raises them to the ASGI
    # send callable, so we must use the receive channel for disconnect detection.
    body_done = asyncio.Event()
    watcher = asyncio.ensure_future(_mw_watch_disconnect(receive, body_done))
    try:
        async with _generation_lock:
            _generation_cancel.clear()
            try:
                await _orig_app(
                    scope,
                    functools.partial(_mw_app_receive, receive, body_done),
                    functools.partial(_mw_strip_send, send),
                )
            finally:
                watcher.cancel()
                try:
                    await watcher
                except asyncio.CancelledError:
                    pass
    except Exception:
        pass


_server_mod.app = _serializing_middleware

sys.exit(_server_mod.main())
