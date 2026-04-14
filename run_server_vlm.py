"""MLX-VLM server launcher with Gemma 4 defaults, prompt caching, and TurboQuant support.

Patches applied before mlx_vlm.server starts:

  1. Prompt cache injection
     stream_generate() accepts prompt_cache_state but the server never passes one.
     We inject a global PromptCacheState so the KV cache is reused across turns.

  2. Cache reset on model change
     get_cached_model() is patched to reset the PromptCacheState whenever a
     different model is loaded, preventing stale cache cross-contamination.

  3. Sampling and generation defaults tuned for Gemma 4
     enable_thinking=True and thinking_budget=12000 are injected when the client
     does not send them explicitly (model_fields_set check).
     temperature=0.9, top_p=0.95, repetition_penalty=1.05 replace the library
     defaults (temp=0.0 greedy); vision requests automatically drop to 0.5.
     max_tokens defaults to 50000 (mlx_vlm ships with 256, exhausted by thinking).

  4. TurboQuantMSEState shim (pending upstream fix)
     generate.py's cache trim path does c.keys.shape[2] and c.keys[:,:,:n,:].
     TurboQuantMSEState is a NamedTuple with no .shape, causing AttributeError
     on every cache-reuse attempt. The shim adds .shape and __getitem__.

  5. Serializing middleware
     Prevents concurrent MLX generations (MLX is not thread-safe for generation).
     Also detects client disconnects and cancels the active generation.
"""

import asyncio
import sys
import threading

import mlx_vlm.generate  # ensure submodule is in sys.modules
import mlx_vlm.server as _server_mod

_gen_mod = sys.modules["mlx_vlm.generate"]

from mlx_vlm.generate import PromptCacheState
from mlx_vlm.turboquant import TurboQuantKVCache as _TurboQuantKVCache
from mlx_vlm.turboquant import TurboQuantMSEState as _TQMSEState
from mlx_vlm.turboquant import _slice_state as _tq_slice


# ---------------------------------------------------------------------------
# Patch 4 (pending upstream): TurboQuantMSEState shim
# ---------------------------------------------------------------------------

class _TQMSEStateShim(_TQMSEState):
    """TurboQuantMSEState subclass that exposes .shape and slicing.

    generate.py's cache trim code does:
        cached_len = c.keys.shape[2]
        c.keys = c.keys[:, :, :prefix_len, :]
    TurboQuantMSEState is a NamedTuple with no .shape, causing AttributeError.
    """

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
    if isinstance(self.keys, _TQMSEState) and not isinstance(self.keys, _TQMSEStateShim):
        self.keys = _TQMSEStateShim(*self.keys)
    if isinstance(self.values, _TQMSEState) and not isinstance(self.values, _TQMSEStateShim):
        self.values = _TQMSEStateShim(*self.values)
    return result


_TurboQuantKVCache.update_and_fetch = _patched_tq_update


# ---------------------------------------------------------------------------
# Patch 1: Prompt cache injection
# ---------------------------------------------------------------------------

_prompt_cache_state = PromptCacheState()
_orig_stream_generate = _gen_mod.stream_generate


def _patched_stream_generate(model, processor, prompt, image=None, audio=None, **kwargs):
    global _prompt_cache_state
    if "prompt_cache_state" not in kwargs:
        kwargs["prompt_cache_state"] = _prompt_cache_state

    if image is not None and kwargs.get("temperature") == _DEFAULT_TEMPERATURE:
        kwargs["temperature"] = _DEFAULT_IMAGE_TEMPERATURE

    gen = _orig_stream_generate(model, processor, prompt, image=image, audio=audio, **kwargs)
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
        for result in _orig_stream_generate(model, processor, prompt, image=image, audio=audio, **kwargs):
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


# ---------------------------------------------------------------------------
# Patch 2: Cache reset on model change + model aliases
# ---------------------------------------------------------------------------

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
    if _server_mod.model_cache.get("cache_key") != cache_key and _server_mod.model_cache:
        print("Model changed — resetting prompt cache state.", flush=True)
        _prompt_cache_state = PromptCacheState()
    return _orig_get_cached_model(model_path, adapter_path)


_server_mod.get_cached_model = _patched_get_cached_model


# ---------------------------------------------------------------------------
# Patch 3: Sampling and generation defaults
# ---------------------------------------------------------------------------

_DEFAULT_THINKING_BUDGET = 12000
_DEFAULT_MAX_TOKENS = 50000
_DEFAULT_TEMPERATURE = 0.9
_DEFAULT_IMAGE_TEMPERATURE = 0.5
_DEFAULT_TOP_P = 0.95
_DEFAULT_REPETITION_PENALTY = 1.05

_orig_template_kwargs = _server_mod.TemplateParams.template_kwargs
_orig_generation_kwargs = _server_mod.GenerationParams.shared_generation_kwargs
_orig_generation_kwargs_full = _server_mod.VLMRequest.generation_kwargs


def _patched_template_kwargs(self):
    kwargs = _orig_template_kwargs(self)
    if self.enable_thinking is None:
        kwargs["enable_thinking"] = True
    if self.thinking_budget is None:
        kwargs["thinking_budget"] = _DEFAULT_THINKING_BUDGET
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
    if "max_tokens" not in self.model_fields_set:
        kwargs["max_tokens"] = _DEFAULT_MAX_TOKENS
    return kwargs


_server_mod.TemplateParams.template_kwargs = _patched_template_kwargs
_server_mod.GenerationParams.shared_generation_kwargs = _patched_generation_kwargs
_server_mod.VLMRequest.generation_kwargs = _patched_generation_kwargs_full


# ---------------------------------------------------------------------------
# Patch 5: Serializing middleware (concurrency + disconnect cancellation)
# ---------------------------------------------------------------------------

_CHAT_PATHS = {"/v1/chat/completions", "/chat/completions"}


class _SerializingMiddleware:
    """Serializes MLX generations and cancels on client disconnect."""

    def __init__(self, app):
        self._app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path", "") not in _CHAT_PATHS:
            await self._app(scope, receive, send)
            return

        disconnected = asyncio.Event()
        watcher: asyncio.Task | None = None

        async def _watch_disconnect():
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

        async def _guarded_send(message):
            nonlocal watcher
            if disconnected.is_set():
                return
            if message["type"] == "http.response.start":
                watcher = asyncio.create_task(_watch_disconnect())
                headers = [
                    (n, v)
                    for n, v in message.get("headers", [])
                    if n.lower() != b"content-length"
                ]
                message = {**message, "headers": headers}
            try:
                await send(message)
            except Exception:
                disconnected.set()
            await asyncio.sleep(0)

        try:
            async with _generation_lock:
                _generation_cancel.clear()
                await self._app(scope, receive, _guarded_send)
        finally:
            if watcher is not None:
                watcher.cancel()
                try:
                    await watcher
                except asyncio.CancelledError:
                    pass


_generation_lock = asyncio.Lock()
_generation_cancel = threading.Event()
_server_mod.app = _SerializingMiddleware(_server_mod.app)

sys.exit(_server_mod.main())
