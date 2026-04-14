"""MLX-VLM server with vision support, TurboQuant 4-bit KV cache, and prompt caching.

Patches applied before mlx_vlm.server starts:

  1. Prompt cache injection
     stream_generate() already supports PromptCacheState (finds common prefix,
     reuses KV cache, auto-updates state after each turn) but the server never
     passes one. We inject a global PromptCacheState into every call so the KV
     cache from the previous request is reused — equivalent to mlx_lm's
     --prompt-cache-size behaviour.

  2. Cache reset on model change
     get_cached_model() is patched to reset the PromptCacheState whenever a
     different model is loaded, preventing stale cache cross-contamination.

  3. enable_thinking, thinking_budget, and sampling defaults
     TemplateParams.template_kwargs() is patched to default enable_thinking=True
     so Gemma 4 always reasons before answering without clients needing to set it.
     thinking_budget is defaulted to 12000 tokens as a hard cap.
     GenerationParams.shared_generation_kwargs() is patched to override the
     library defaults (temp=0.0 greedy, top_p=1.0) with values tuned for Gemma 4:
       temperature=0.9   — text/reasoning default; drops to 0.5 automatically for vision requests
       top_p=0.95        — nucleus sampling; no top_k so the exit token can always be sampled
       repetition_penalty=1.05 — discounts seen tokens, breaks runaway thinking loops
     GenerationParams.generation_kwargs() is patched to raise the default max_tokens
     from mlx_vlm's 256 to 50000 — 256 is exhausted by thinking alone.
     model_fields_set is checked so explicit per-request values are never overridden.
     Thinking token mapping: thinking_start_token="<|think|>" (token 98) is used as
     the input-detection probe (it IS injected into the prompt by the chat template).
     After stream_generate primes the generator, thinking_start_token_id is overridden
     to <|channel> (token 100) — the actual generated start-of-thinking delimiter —
     so ThinkingBudgetCriteria can correctly detect multi-block re-entry.
     thinking_end_token="<channel|>" (token 101) is the generated close delimiter.

  4. Thinking token rewrite middleware
     Gemma 4 embeds thinking tokens (<|channel>thought ... <channel|>) inside the
     content field. ASGI middleware intercepts /v1/chat/completions responses and
     streams each thinking token immediately as a reasoning_content delta so TTFT
     is not delayed. Tool call tokens (<|tool_call>...<tool_call|>) are suppressed
     from content (parsed server-side into the tool_calls field).

  5. TurboQuantMSEState shim
     generate.py's trim code reads c.keys.shape[2] and slices c.keys[:,:,:n,:]
     to trim the KV cache to the common prefix. TurboQuantMSEState is a NamedTuple
     with no .shape attribute, causing AttributeError on every cache reuse attempt.
     _TQMSEStateShim subclasses TurboQuantMSEState, adds a .shape property and a
     __getitem__ that delegates to _slice_state. TurboQuantKVCache.update_and_fetch
     is patched to wrap self.keys/values with the shim after every update so the
     trim path always succeeds.
"""

import asyncio
import copy
import json
import sys
import threading

# mlx_vlm/__init__.py does `from .generate import stream_generate`, which shadows
# the submodule name. Use sys.modules to get the actual module object for patching.
import mlx_vlm.generate  # ensure submodule is in sys.modules
import mlx_vlm.server as _server_mod

_gen_mod = sys.modules["mlx_vlm.generate"]

from mlx_vlm.generate import PromptCacheState
from mlx_vlm.turboquant import TurboQuantKVCache as _TurboQuantKVCache
from mlx_vlm.turboquant import TurboQuantMSEState as _TQMSEState
from mlx_vlm.turboquant import _slice_state as _tq_slice


class _TQMSEStateShim(_TQMSEState):
    """TurboQuantMSEState subclass that exposes .shape and slicing.

    generate.py's cache trim code does:
        cached_len = c.keys.shape[2]
        c.keys = c.keys[:, :, :prefix_len, :]
    TurboQuantMSEState is a NamedTuple with no .shape, causing AttributeError.
    This shim adds .shape and delegates __getitem__ to _slice_state.
    """

    @property
    def shape(self):
        # Return a synthetic shape tuple; only index [2] (seq_len) is used.
        return (1, 1, self.norms.shape[2], 1)

    def __getitem__(self, idx):
        # Handle c.keys[:, :, :prefix_len, :] — slice on axis 2.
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

_prompt_cache_state = PromptCacheState()
_orig_stream_generate = _gen_mod.stream_generate


def _patched_stream_generate(
    model, processor, prompt, image=None, audio=None, **kwargs
):
    global _prompt_cache_state
    if "prompt_cache_state" not in kwargs:
        kwargs["prompt_cache_state"] = _prompt_cache_state

    # Use a lower temperature for vision requests so the model stays grounded
    # in image details rather than being creative. Only applies when the client
    # did not set temperature explicitly (i.e. it equals our text default).
    if image is not None and kwargs.get("temperature") == _DEFAULT_TEMPERATURE:
        kwargs["temperature"] = _DEFAULT_IMAGE_TEMPERATURE

    # In a growing conversation the cached prefix equals the cached length, so
    # PromptCacheState reuse never needs to trim the TurboQuant cache — only new
    # tokens are prefilled.  Guard the rare partial-match case (where trim would
    # be attempted and would fail on quantized tensors) with a retry.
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
        _prompt_cache_state = PromptCacheState()
        kwargs["prompt_cache_state"] = _prompt_cache_state
        for result in _orig_stream_generate(
            model, processor, prompt, image=image, audio=audio, **kwargs
        ):
            if _generation_cancel.is_set():
                return
            yield result
        return
    # generate.py uses thinking_start_token as a prompt probe (<|think|>, token 98)
    # to confirm thinking is active, then stores the same ID in ThinkingBudgetCriteria
    # for re-entry detection. The probe must be <|think|> (in the prompt), but the
    # actual generated re-entry token is <|channel> (100). Fix it now so that if the
    # model exits thinking and re-enters (multi-block), the criteria re-activates.
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    _crit = getattr(tok, "thinking_budget_criteria", None)
    if _crit is not None:
        _crit.thinking_start_token_id = _THINK_CHANNEL_TOKEN_ID
    yield first
    for result in gen:
        if _generation_cancel.is_set():
            return
        yield result


_gen_mod.stream_generate = _patched_stream_generate
_server_mod.stream_generate = _patched_stream_generate

_MODEL_ALIASES = {
    "gemma-4-26b-a4b-it-8bit": "models/gemma-4-26b-a4b-it-8bit",
    "gemma4-26b-8bit": "models/gemma-4-26b-a4b-it-8bit",
    "gemma-4-26b-8bit": "models/gemma-4-26b-a4b-it-8bit",
    "mlx-community/gemma-4-26b-a4b-it-8bit": "models/gemma-4-26b-a4b-it-8bit",
}

_orig_get_cached_model = _server_mod.get_cached_model


def _patched_get_cached_model(model_path, adapter_path=None):
    global _prompt_cache_state
    model_path = _MODEL_ALIASES.get(model_path, model_path)
    cache_key = (model_path, adapter_path)
    if (
        _server_mod.model_cache.get("cache_key") != cache_key
        and _server_mod.model_cache
    ):
        print("Model changed — resetting prompt cache state.", flush=True)
        _prompt_cache_state = PromptCacheState()
    return _orig_get_cached_model(model_path, adapter_path)


_server_mod.get_cached_model = _patched_get_cached_model

_orig_template_kwargs = _server_mod.TemplateParams.template_kwargs
_orig_generation_kwargs = _server_mod.GenerationParams.shared_generation_kwargs
_orig_generation_kwargs_full = _server_mod.VLMRequest.generation_kwargs

_DEFAULT_THINKING_BUDGET = 12000
_DEFAULT_MAX_TOKENS = 50000  # mlx_vlm default is 256, far too low with thinking enabled
# Sampling defaults tuned for Gemma 4 — balanced instruction following and reasoning.
# model_fields_set is used to detect whether the client explicitly sent a value;
# if not, we inject our default so the library default (temp=0.0) is never used.
_DEFAULT_TEMPERATURE = 0.9  # text / reasoning
_DEFAULT_IMAGE_TEMPERATURE = 0.5  # vision requests — factual detail over creativity
_DEFAULT_TOP_P = 0.95
_DEFAULT_REPETITION_PENALTY = 1.05


def _patched_template_kwargs(self):
    kwargs = _orig_template_kwargs(self)
    if self.enable_thinking is None:
        kwargs["enable_thinking"] = True
    if self.thinking_budget is None:
        kwargs["thinking_budget"] = _DEFAULT_THINKING_BUDGET
    # mlx_vlm defaults to Qwen3's <think>/</ think> delimiters.  Override with
    # Gemma 4's actual tokens so ThinkingBudgetCriteria can (a) find the start
    # token in the prompt to confirm thinking is active, and (b) force <channel|>
    # when the budget is exceeded instead of injecting a foreign </think> string.
    if "thinking_start_token" not in self.model_fields_set:
        kwargs["thinking_start_token"] = "<|think|>"
    if "thinking_end_token" not in self.model_fields_set:
        kwargs["thinking_end_token"] = _THINK_END
    return kwargs


def _patched_generation_kwargs(self):
    kwargs = _orig_generation_kwargs(self)
    if "temperature" not in self.model_fields_set:
        kwargs["temperature"] = _DEFAULT_TEMPERATURE
    if "top_p" not in self.model_fields_set:
        kwargs["top_p"] = _DEFAULT_TOP_P
    if self.repetition_penalty is None:
        kwargs["repetition_penalty"] = _DEFAULT_REPETITION_PENALTY
    return kwargs


def _patched_generation_kwargs_full(self):
    kwargs = _orig_generation_kwargs_full(self)
    # mlx_vlm's DEFAULT_MAX_TOKENS is 256 — far too low with 12K thinking budget.
    # Default to 50K (output budget) when the client did not explicitly set max_tokens.
    if "max_tokens" not in self.model_fields_set:
        kwargs["max_tokens"] = _DEFAULT_MAX_TOKENS
    return kwargs


_server_mod.TemplateParams.template_kwargs = _patched_template_kwargs
_server_mod.GenerationParams.shared_generation_kwargs = _patched_generation_kwargs
_server_mod.VLMRequest.generation_kwargs = _patched_generation_kwargs_full

# Gemma 4 thinking and tool-call delimiters emitted by the chat template.
# <|channel>thought / <channel|> are the generated open/close thinking tokens
# (equiv to <think> / </think>). <|think|> is the prompt-injected activation token.
_THINK_START = "<|channel>thought"
_THINK_END = "<channel|>"
_THINK_CHANNEL_TOKEN_ID = 100  # <|channel> — generated start-of-thinking token
_TOOL_START = "<|tool_call>"
_TOOL_END = "<tool_call|>"
_CHAT_PATHS = {"/v1/chat/completions", "/chat/completions"}


def _split_full_text(text: str) -> tuple[str, str]:
    """Split a complete (non-streaming) text into (reasoning, content)."""
    start = text.find(_THINK_START)
    if start == -1:
        return "", text
    end = text.find(_THINK_END, start + len(_THINK_START))
    if end == -1:
        return text[start + len(_THINK_START) :], ""
    reasoning = text[start + len(_THINK_START) : end]
    content = text[:start] + text[end + len(_THINK_END) :]
    return reasoning, content


def _rewrite_sse_events(text: str, state: dict) -> str:
    """
    Process SSE body text. Thinking tokens are streamed immediately as
    reasoning_content deltas (one per token) so TTFT is not delayed.
    Tool call tokens are still suppressed (parsed server-side).
    """
    events = text.split("\n\n")
    out = []
    for event in events:
        stripped = event.strip()
        if not stripped:
            out.append(event)
            continue
        if not stripped.startswith("data: "):
            out.append(event)
            continue
        data_str = stripped[6:]
        if data_str == "[DONE]":
            out.append(event)
            continue
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            out.append(event)
            continue
        out.extend(_process_stream_chunk(chunk, state))

    return "\n\n".join(out)


def _process_stream_chunk(chunk: dict, state: dict) -> list[str]:
    """Return list of SSE event strings for this chunk.

    Thinking tokens  → emitted immediately as reasoning_content deltas.
    Tool call tokens → suppressed (server parses them into tool_calls field).
    """
    choices = chunk.get("choices", [])
    if not choices:
        return ["data: " + json.dumps(chunk, ensure_ascii=False)]

    choice = choices[0]
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return ["data: " + json.dumps(chunk, ensure_ascii=False)]

    # Final chunk: fix finish_reason when tool calls are present.
    if choice.get("finish_reason") == "stop" and delta.get("tool_calls"):
        chunk = copy.deepcopy(chunk)
        chunk["choices"][0]["finish_reason"] = "tool_calls"
        return ["data: " + json.dumps(chunk, ensure_ascii=False)]

    raw = delta.get("content") or ""
    if not raw:
        # Suppress empty-content structural chunks while inside a thinking block.
        if state["in_thinking"]:
            return []
        # Pass the first role-bearing chunk so clients can initialize the message,
        # then suppress all subsequent empty-content chunks until real output begins.
        # The duplicates are decoded special tokens (<|channel>, thought) that the
        # tokenizer silences, creating noise before opencode sees any reasoning.
        if state["seen_role"]:
            return []
        if delta.get("role"):
            state["seen_role"] = True
        return ["data: " + json.dumps(chunk, ensure_ascii=False)]

    out_events = []
    i = 0

    orig_role = chunk["choices"][0]["delta"].get("role")

    while i < len(raw):
        if not state["in_thinking"] and not state["in_tool_call"]:
            t_idx = raw.find(_THINK_START, i)
            tc_idx = raw.find(_TOOL_START, i)
            if t_idx == -1 and tc_idx == -1:
                # Pure content — emit as-is.
                c = copy.deepcopy(chunk)
                c["choices"][0]["delta"] = (
                    {"role": orig_role, "content": raw[i:]}
                    if orig_role
                    else {"content": raw[i:]}
                )
                out_events.append("data: " + json.dumps(c, ensure_ascii=False))
                break
            if t_idx != -1 and (tc_idx == -1 or t_idx <= tc_idx):
                if i < t_idx:
                    c = copy.deepcopy(chunk)
                    c["choices"][0]["delta"] = (
                        {"role": orig_role, "content": raw[i:t_idx]}
                        if orig_role
                        else {"content": raw[i:t_idx]}
                    )
                    out_events.append("data: " + json.dumps(c, ensure_ascii=False))
                state["in_thinking"] = True
                i = t_idx + len(_THINK_START)
            else:
                if i < tc_idx:
                    c = copy.deepcopy(chunk)
                    c["choices"][0]["delta"] = (
                        {"role": orig_role, "content": raw[i:tc_idx]}
                        if orig_role
                        else {"content": raw[i:tc_idx]}
                    )
                    out_events.append("data: " + json.dumps(c, ensure_ascii=False))
                state["in_tool_call"] = True
                i = tc_idx + len(_TOOL_START)

        elif state["in_thinking"]:
            idx = raw.find(_THINK_END, i)
            if idx == -1:
                # Still thinking — emit remaining as reasoning_content immediately.
                if i < len(raw):
                    r = copy.deepcopy(chunk)
                    r["choices"][0]["delta"] = {"reasoning_content": raw[i:]}
                    out_events.append("data: " + json.dumps(r, ensure_ascii=False))
                break
            # Emit thinking up to the end token, then exit thinking mode.
            if i < idx:
                r = copy.deepcopy(chunk)
                r["choices"][0]["delta"] = {"reasoning_content": raw[i:idx]}
                out_events.append("data: " + json.dumps(r, ensure_ascii=False))
            state["in_thinking"] = False
            i = idx + len(_THINK_END)

        else:  # in_tool_call — suppress until end token
            idx = raw.find(_TOOL_END, i)
            if idx == -1:
                state["tool_call_buf"] += raw[i:]
                break
            state["tool_call_buf"] = ""
            state["in_tool_call"] = False
            i = idx + len(_TOOL_END)

    return out_events


def _rewrite_json_body(text: str) -> str:
    """Rewrite a non-streaming JSON response body."""
    try:
        body = json.loads(text)
    except json.JSONDecodeError:
        return text
    for choice in body.get("choices", []):
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        raw = msg.get("content") or ""
        if not raw:
            continue
        reasoning, content = _split_full_text(raw)
        msg["content"] = content
        if reasoning.strip():
            msg["reasoning_content"] = reasoning
    return json.dumps(body, ensure_ascii=False)


class _ThinkingMiddleware:
    """ASGI middleware: moves Gemma 4 thinking tokens into reasoning_content."""

    def __init__(self, app):
        self._app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path", "") not in _CHAT_PATHS:
            await self._app(scope, receive, send)
            return

        state = {
            "in_thinking": False,
            "in_tool_call": False,
            "tool_call_buf": "",
            "is_sse": False,
            "seen_role": False,   # suppress duplicate empty role chunks before thinking
        }
        disconnected = asyncio.Event()
        watcher: asyncio.Task | None = None

        async def _watch_disconnect():
            # By the time this task starts, the request body has already been
            # consumed by the app. The next receive() blocks until the client
            # closes the connection, at which point we stop sending and cancel
            # the MLX generator thread via the threading.Event.
            try:
                while True:
                    msg = await receive()
                    if msg["type"] == "http.disconnect":
                        disconnected.set()
                        _generation_cancel.set()
                        return
            except Exception:
                disconnected.set()
                _generation_cancel.set()

        async def rewrite_send(message):
            nonlocal watcher
            if disconnected.is_set():
                # Client gone — drop the message silently to stop socket errors.
                return
            if message["type"] == "http.response.start":
                # Request body consumed; safe to start watching for disconnect now.
                watcher = asyncio.create_task(_watch_disconnect())
                headers = []
                for name, value in message.get("headers", []):
                    if (
                        name.lower() == b"content-type"
                        and b"text/event-stream" in value
                    ):
                        state["is_sse"] = True
                    # Drop content-length — body grows after rewrite.
                    if name.lower() != b"content-length":
                        headers.append((name, value))
                message = {**message, "headers": headers}
                try:
                    await send(message)
                except Exception:
                    disconnected.set()
                return
            if message["type"] != "http.response.body":
                try:
                    await send(message)
                except Exception:
                    disconnected.set()
                return
            body = message.get("body", b"")
            if body:
                text = body.decode("utf-8", errors="replace")
                if state["is_sse"]:
                    text = _rewrite_sse_events(text, state)
                else:
                    text = _rewrite_json_body(text)
                message = {**message, "body": text.encode("utf-8")}
            try:
                await send(message)
            except Exception:
                disconnected.set()
            # Yield the event loop so the disconnect watcher task can run.
            # Without this, uvicorn's buffered writes mean send() never truly
            # blocks, the event loop never cycles, and the watcher never fires.
            await asyncio.sleep(0)

        try:
            async with _generation_lock:
                _generation_cancel.clear()
                await self._app(scope, receive, rewrite_send)
        finally:
            if watcher is not None:
                watcher.cancel()
                try:
                    await watcher
                except asyncio.CancelledError:
                    pass


_generation_lock = asyncio.Lock()
# threading.Event so it is visible from both the asyncio event loop and the
# MLX generator thread. asyncio.Event cannot cross thread boundaries.
_generation_cancel = threading.Event()
_server_mod.app = _ThinkingMiddleware(_server_mod.app)

sys.exit(_server_mod.main())
