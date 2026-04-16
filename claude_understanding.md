# TurboQuant KV Cache — Technical Understanding

## What TurboQuant Does

KV cache stores keys and values for every token at every layer. At 200K context,
this dominates memory. TurboQuant compresses K/V tensors before storing them,
trading a small amount of attention quality for large memory savings.

fp16 baseline: each K or V element is 2 bytes.
3.5-bit TurboQuant: ~0.44 bytes/element → 4.5x compression.

## Bit Width Options in mlx-vlm turboquant.py

`_validate_bits` accepts any integer or .5 step ≥ 1 (1, 1.5, 2, 2.5, 3, 3.5, 4, ...).

For integer bits, `_build_codec` uses `_TurboQuantMSECodec`.
For fractional bits, keys use `floor(bits)` and values use `ceil(bits)` — both as
integer MSE codecs (no SplitCodec in the KV cache path).

### Metal kernel availability

Fast fused Metal kernel requires `32 % bits == 0`:
- Fast (Metal): 1, 2, 4, 8-bit
- Software dequant: 3, 5, 6, 7-bit and all fractional (since key uses floor)

At 3.5-bit: keys=3 (software), values=4 (Metal). Mixed.
At 5-bit: both keys and values are 5-bit (software). No Metal.
At 4-bit: both keys and values are 4-bit (Metal). Fast.

## Quality vs Bits — The Correct Mental Model

The general rule is monotonic: more bits = less quantization error = better quality.
This holds at D=128 (Llama head dim):

| Bits | PPL increase (Llama 3.1 8B) |
|------|-----------------------------|
| 4-bit | +1.4% |
| 3.5-bit | +6.7% |
| 3-bit | +8.6% |
| 2.5-bit | +35% |

**4-bit is NOT lossless.** "Near-lossless" means small degradation (~1-3%), not zero.
5-bit would be better quality than 4-bit, and closer to fp16.

### Why Gemma 3-bit appeared BETTER than fp16 (-1.1% PPL)

This is a special case for V2 3-bit rot+QJL at D=256 (Gemma head dim):
- Random rotation distributes outlier channels across all dimensions
- QJL residual correction adds controlled noise
- Together they act as a **regularizer** — they smooth the attention score
  distribution in a way that happens to reduce perplexity on the eval set
- This does NOT mean 3-bit is "better than fp16" in general; it is a
  measurement artifact of the regularization effect at large head dimensions

At D=128, no such effect — monotonic relationship holds.

## Performance vs Context Length

Benchmarks in turboquant_mlx README measured throughput at T=512–8192.
No direct benchmarks exist for T=200K in this implementation.

### What scales linearly with context length

Memory savings: proportional to T. At T=200K:
- fp16 KV per layer: 200K × 2 (K+V) × 2 bytes × head_dim × n_heads
- 3.5-bit saves ~4.5x → the difference between fitting in RAM and OOM for Gemma 4 26B

### Quality at long contexts

K/V entries from 190K tokens ago receive very low attention weights (softmax
denominator grows with T). Their quantization error is weighted down proportionally.
In practice, long-range quantization errors have less impact on output than
short-range ones. No formal benchmarks — this is a reasoned inference.

### Throughput at long contexts

At T=8192, V2 3-bit rot+QJL is ~30% of fp16 speed (bandwidth bound, not compute).
At T=200K, the KV cache does not fit in L2/L3 cache regardless — all paths become
memory-bandwidth bound. Compressed caches with Metal kernels (2-bit, 4-bit) should
maintain their speed advantage over fp16 since they move less data from unified memory.

## Current Server Configuration

`--kv-bits 5`: integer, software dequant only, slightly better quality than 4-bit,
no Metal kernel acceleration. Reasonable choice if memory is not the bottleneck
and quality matters more than generation speed.

`--kv-bits 3.5` (prior setting): best quality-to-compression per paper for D=256.
Keys=3-bit (software), values=4-bit (Metal). ~4.5x compression, ~+2% PPL.

`--kv-bits 4`: both Metal, ~3.6x compression, ~+3% PPL for Gemma, fastest.

## TurboQuantKVCache in mlx-vlm vs turboquant_mlx

`turboquant_mlx/` is the standalone reference implementation (V2/V3 paths,
Lloyd-Max codebooks, full benchmark suite).

`mlx-vlm/mlx_vlm/turboquant.py` is the mlx-vlm integration, using the MSE
codec path only (`_TurboQuantMSECodec`). It does not expose the Lloyd-Max
(V3) path. The `_SplitCodec` exists in turboquant.py but is NOT used by
`TurboQuantKVCache._ensure_codecs` — fractional bits split into floor/ceil
integer codecs instead.
