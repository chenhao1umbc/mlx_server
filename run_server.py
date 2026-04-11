"""MLX-LM server with TurboQuant V2 LEAN 4-bit KV cache.

Patch order matters:
  1. tq_patch.apply()  — install the SDPA dispatch hook before mlx_lm.server loads
  2. monkey-patch make_prompt_cache — replace the cache factory
  3. import and run mlx_lm.server.main()

Adaptive cache strategy (auto-detected per layer):
  - linear_attn layers (Qwen3.5 GatedDeltaNet):
      ArraysCache(size=2) — required by the linear attention state machine
  - self_attn layers with is_sliding=True (Gemma 4 sliding attention):
      RotatingKVCache(max_size=1024) — window enforced physically, not by mask
  - self_attn layers (Gemma 4 full attention, Qwen3.5 full attention, etc.):
      TurboQuantKVCacheV2 — 4-bit LEAN compression
"""

import sys

import mlx_lm.models.cache as _cache_mod
import turboquant.patch as tq_patch
from mlx_lm.models.cache import ArraysCache, RotatingKVCache
from turboquant.cache_v2 import TurboQuantKVCacheV2

tq_patch.apply()


def _patched_make_prompt_cache(model, max_kv_size=None):
    # Resolve the actual layer list (handles wrapped models like LanguageModel)
    layers = model.layers if hasattr(model, 'layers') else model.model.layers

    head_dim = None
    for layer in layers:
        if hasattr(layer, 'self_attn'):
            head_dim = layer.self_attn.head_dim
            break

    n_linear = 0
    n_sliding = 0
    n_full = 0
    caches = []
    for layer in layers:
        if hasattr(layer, 'linear_attn'):
            caches.append(ArraysCache(size=2))
            n_linear += 1
        elif getattr(getattr(layer, 'self_attn', None), 'is_sliding', False):
            caches.append(RotatingKVCache(max_size=1024, keep=0))
            n_sliding += 1
        else:
            caches.append(
                TurboQuantKVCacheV2(
                    head_dim=head_dim,
                    bits=4,
                    group_size=64,
                    use_rotation=False,
                    use_qjl=False,
                )
            )
            n_full += 1
    print(
        f"TurboQuant V2 LEAN 4-bit active: "
        f"{n_full} full→TurboQuantKVCacheV2, "
        f"{n_sliding} sliding→RotatingKVCache(1024), "
        f"{n_linear} linear→ArraysCache",
        flush=True,
    )
    return caches


_cache_mod.make_prompt_cache = _patched_make_prompt_cache

import mlx_lm.server as _server

sys.exit(_server.main())
