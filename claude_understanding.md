# Project Understanding: MLX-VLM Server

## What This Is

A local OpenAI-compatible inference server for Gemma 4 26B (MoE, 8-bit quantized) running
on Apple Silicon via MLX. Two clients connect to it:

- **opencode** — coding assistant, uses streaming, sends `reasoning: true`
- **hermes** — task agent, uses streaming (recently enabled), no explicit thinking params

The server runs on port 8081. The model lives at `models/gemma-4-26b-a4b-it-MLX-8bit-unsloth`
(Unsloth-quantized variant). KV cache is compressed with TurboQuant (`--kv-bits 5`, software
dequant path).

---

## restart_vlm.sh

Shell script to stop the old server and start a fresh one. Key behaviors:

**Restart lock** (`mkdir .restart.lock`): prevents double-invocations. Stale locks (from
killed processes) are auto-cleared by checking if the PID is still alive.

**Kill sequence**:
1. Kill the previous warmup subshell (stale curl fires accumulate otherwise)
2. Kill child processes of the old server PID first (MLX workers aren't visible to `pkill -f`)
3. Kill the main process by saved PID
4. Sweep by name (`pkill -f run_server_vlm.py`) — catches orphans and duplicates
5. SIGTERM, sleep 1, SIGKILL survivors, free port 8081

**Log rotation**: moves `server_vlm.log` to `.bak` before starting. Orphaned processes with
old FDs keep writing to the stale inode; the new server gets a clean file.

**Warmup**: after the server becomes healthy (`/health` 200 OK), sends one dummy inference
(`"hi"`, `max_tokens=20`, non-streaming) to load the model weights and JIT-compile the Metal
kernels. Without this, the first real user request bears the full ~30-45s load penalty.

**Interactive detection**: tails `server_vlm.log` only when stdout is a TTY (`-t 1`), so
cron/script invocations don't hang.

---

## run_server_vlm.py — The Five Patches

This file monkey-patches `mlx_vlm.server` and `mlx_vlm.generate` before starting the server,
adding behavior that belongs in the server but isn't upstream yet.

### Patch 1: Model path aliases

Maps short or HuggingFace-style model names to the actual local path
`models/gemma-4-26b-a4b-it-MLX-8bit-unsloth`. Aliases include `"gemma-4-26b-a4b-it-8bit"`,
`"gemma-4-26b-8bit"`, `"mlx-community/gemma-4-26b-a4b-it-8bit"`, and `"gemma-4-26b-it-8bit"`.
Clients (opencode, hermes) can use any of the aliases.

### Patch 2: Gemma 4 generation defaults

Overrides `GenerationParams.shared_generation_kwargs` and `TemplateParams.template_kwargs`
to inject sensible defaults when the client doesn't specify them:

- `temperature=1.0`, `top_p=0.95`, `top_k=64`, `max_tokens=50000`
- `enable_thinking=True` for text requests (default on)
- `enable_thinking=False` forced for image requests (detected by scanning `messages` for
  `image_url` / `input_image` content items)
- `thinking_budget=4000` when not set by client
- Image requests: `temperature` drops to 0.7

Only applies defaults when the field was not explicitly set by the client (`model_fields_set`
check), so per-request overrides still work.

### Patch 3: TurboQuantMSEState shim

`generate.py`'s KV cache trim code does `c.keys.shape[2]` and `c.keys[:,:,:n,:]`.
`TurboQuantMSEState` has no `.shape` attribute and no `__getitem__`, causing `AttributeError`
at runtime.

Fix: `_TQMSEStateShim` subclasses `TurboQuantMSEState` and adds:
- `.shape` property returning `(1, 1, norms.shape[2], 1)` — the T dimension is what matters
- `__getitem__` that detects `[:,:,:n,:]` slicing and calls `_tq_slice(self, n)` to truncate

Applied lazily via `_patched_tq_update`: wraps `TurboQuantKVCache.update_and_fetch` and
upgrades any raw `TurboQuantMSEState` to a shim after the first update.

### Patch 4: Prompt cache injection

`stream_generate()` accepts `prompt_cache_state` for KV prefix reuse, but the server never
passes one — every call rebuilds from scratch.

Fix: maintain a dict of up to 4 `PromptCacheState` slots keyed by the first 200 chars of the
formatted prompt (conversation fingerprint). Each new request reuses the matching slot, so
multi-turn conversations get prefix cache hits. Slots are evicted FIFO when full (4 slots
covers opencode + hermes each with a few active conversations).

If cache reuse throws (e.g. shape mismatch after model reload), the specific slot is reset
and the generation is retried from scratch.

### Patch 5: Serializing middleware

Two problems solved:

**Serialization**: MLX is not thread-safe for concurrent generation. An `asyncio.Lock`
(`_generation_lock`) ensures only one `/v1/chat/completions` request generates at a time.
The `_generation_cancel` threading Event lets the generator check for cancellation between
tokens.

**Disconnect detection**: When a client disconnects mid-generation, the GPU should stop
immediately. Two implementation traps to know:

1. **`send()` exceptions don't work**: uvicorn catches socket errors internally
   (`socket.send() raised exception.` in logs) and never re-raises them to the ASGI `send`
   callable. Catching exceptions from `await send(message)` is unreliable.

2. **`receive()` works but needs an event loop tick**: uvicorn's `receive()` returns
   `{"type": "http.disconnect"}` when `connection_lost()` fires. But `connection_lost()` is
   triggered by asyncio's I/O polling, which only happens when the event loop is idle. The
   MLX generation loop is synchronous (no awaits), so the event loop never idles.

Solution:
- `_mw_app_receive`: wraps the ASGI `receive` for the app; sets `body_done` once the full
  request body arrives (`more_body=False`), so the watcher knows it's safe to call `receive()`
- `_mw_watch_disconnect`: background task that waits for `body_done`, then calls `receive()`
  once — this blocks until the client disconnects, then sets `_generation_cancel`
- `_mw_strip_send`: wraps ASGI `send`; strips `content-length` (required for streaming) and
  adds `await asyncio.sleep(0)` after every chunk. This single-tick yield lets asyncio process
  pending I/O events (including `connection_lost()`), unblocking the watcher.

The watcher is started before the lock is acquired (so it runs while waiting), and cancelled
in the `finally` block when the request completes normally.

---

## Fork: mlx-vlm/mlx_vlm/

The server uses a fork of mlx-vlm (`chenhao1umbc/mlx-vlm`, branch `gemma4-fixes`) rather
than upstream. The fork adds:

- **TurboQuant integration** (from upstream PRs #858 and #909)
- **Gemma 4 thinking streaming — line-by-line emission**: Thinking tokens (`<|channel>` …
  `<channel|>`) are buffered in `line_buffer`. One SSE `reasoning_content` event is emitted
  per newline-terminated line; the partial last line is flushed at `<channel|>` (THINK_END)
  or end-of-stream. This gives opencode one "Thinking:" label per line of thinking, not one
  per word (per-token) and not one giant block (full-buffer). Two per-iteration flags drive
  the logic: `reasoning_fragment` (set by all three branches of the state machine) and
  `thinking_just_ended` (True only for the token that contains THINK_END).
- **ThinkingBudgetCriteria gate fix**: on turn 2+, `input_ids` is trimmed by prompt cache
  (only new tokens remain), so the `<|think|>` gate token is missing and `enable_thinking`
  gets forced to False. Fixed by capturing `full_input_ids_list` before the cache trim and
  using it for the gate check.

---

## Key Files and Paths

| Path | Purpose |
|------|---------|
| `restart_vlm.sh` | Stop + start server with all flags |
| `run_server_vlm.py` | Patches + server entry point |
| `server_vlm.log` | Current run log (rotated on restart) |
| `server_vlm.log.bak` | Previous run log |
| `.server.pid` | PID of running server process |
| `.warmup.pid` | PID of warmup subshell |
| `models/gemma-4-26b-a4b-it-MLX-8bit-unsloth/` | Model weights (Unsloth-quantized) |
| `mlx-vlm/` | Forked mlx-vlm subproject |

## Client Configuration

- **opencode**: `~/.config/opencode/opencode.json` — streaming, `reasoning: true`,
  `interleaved: {field: "reasoning_content"}`
- **hermes**: `~/.hermes/config.yaml` — streaming enabled, `show_reasoning: true`,
  `reasoning_effort: medium`
