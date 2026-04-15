"""MLX-VLM server launcher for Gemma 4: prompt cache, generation defaults, TurboQuant shim, serializing middleware.

Patches applied before mlx_vlm.server starts:

  1. Model path aliases
     Maps short HF-style names to local model paths.

  2. Gemma 4 generation defaults
     enable_thinking defaults to False (clients opt in per-request). Image requests force
     enable_thinking=False regardless of client setting (detected via messages).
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
     Detects client disconnects and cancels the active generation.
"""

import asyncio
import sys
import threading

import mlx_vlm.generate  # ensure submodule is in sys.modules
import mlx_vlm.server as _server_mod
from mlx_vlm.generate import PromptCacheState
from mlx_vlm.turboquant import TurboQuantKVCache as _TurboQuantKVCache
from mlx_vlm.turboquant import TurboQuantMSEState as _TQMSEState
from mlx_vlm.turboquant import _slice_state as _tq_slice

_gen_mod = sys.modules["mlx_vlm.generate"]


# --- Patch 1: Model path aliases ---

_MODEL_ALIASES = {
    "gemma-4-26b-a4b-it-8bit": "models/gemma-4-26b-a4b-it-8bit",
    "gemma-4-26b-8bit": "models/gemma-4-26b-a4b-it-8bit",
    "mlx-community/gemma-4-26b-a4b-it-8bit": "models/gemma-4-26b-a4b-it-8bit",
    "gemma-4-26b-it-8bit": "models/gemma-4-26b-a4b-it-8bit",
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
                if isinstance(item, dict) and item.get("type") in ("image_url", "input_image"):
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
    if bool(messages) and _has_images(messages):
        kwargs["enable_thinking"] = False  # force off for images even if client requested it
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
    if isinstance(self.keys, _TQMSEState) and not isinstance(self.keys, _TQMSEStateShim):
        self.keys = _TQMSEStateShim(*self.keys)
    if isinstance(self.values, _TQMSEState) and not isinstance(self.values, _TQMSEStateShim):
        self.values = _TQMSEStateShim(*self.values)
    return result


_TurboQuantKVCache.update_and_fetch = _patched_tq_update


# --- Patch 4: Prompt cache injection ---
# One PromptCacheState per conversation fingerprint (first 200 chars of formatted prompt).
# Prevents hermes/opencode from overwriting each other's KV cache.

_MAX_CACHE_SLOTS = 4
_prompt_cache_slots: dict = {}  # fingerprint → PromptCacheState
_orig_stream_generate = _gen_mod.stream_generate


def _get_cache_for_prompt(prompt) -> PromptCacheState:
    fingerprint = prompt[:200] if isinstance(prompt, str) else id(prompt)
    if fingerprint not in _prompt_cache_slots:
        if len(_prompt_cache_slots) >= _MAX_CACHE_SLOTS:
            _prompt_cache_slots.pop(next(iter(_prompt_cache_slots)))
        _prompt_cache_slots[fingerprint] = PromptCacheState()
    return _prompt_cache_slots[fingerprint]


def _patched_stream_generate(model, processor, prompt, image=None, audio=None, **kwargs):
    if "prompt_cache_state" not in kwargs:
        kwargs["prompt_cache_state"] = _get_cache_for_prompt(prompt)

    if image is not None and kwargs.get("temperature") == _DEFAULT_TEMPERATURE_TEXT:
        kwargs["temperature"] = _DEFAULT_TEMPERATURE_IMAGE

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
        # Reset only this conversation's cache slot, not all slots
        fingerprint = prompt[:200] if isinstance(prompt, str) else id(prompt)
        _prompt_cache_slots[fingerprint] = PromptCacheState()
        kwargs["prompt_cache_state"] = _prompt_cache_slots[fingerprint]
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


# --- Patch 5: Serializing middleware ---

_CHAT_PATHS = {"/v1/chat/completions", "/chat/completions"}
_generation_lock = asyncio.Lock()
_generation_cancel = threading.Event()
_orig_app = _server_mod.app


async def _serializing_middleware(scope, receive, send):
    if scope["type"] != "http" or scope.get("path") not in _CHAT_PATHS:
        await _orig_app(scope, receive, send)
        return

    disconnected = asyncio.Event()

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
        if disconnected.is_set():
            return
        if message["type"] == "http.response.start":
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

    watcher = asyncio.create_task(_watch_disconnect())
    try:
        async with _generation_lock:
            _generation_cancel.clear()
            await _orig_app(scope, receive, _guarded_send)
    finally:
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass


_server_mod.app = _serializing_middleware

sys.exit(_server_mod.main())
