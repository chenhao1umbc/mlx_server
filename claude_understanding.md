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

**Lock-release trap**: the lock is held via `trap 'rm -rf "$LOCKDIR"' EXIT`, which fires when
the script exits. When run interactively, `tail -f server_vlm.log` blocks indefinitely — the
script never exits, so the lock is never released. Even `bash restart_vlm.sh &` (background)
keeps the terminal's TTY on stdout, so `[ -t 1 ]` is true and the tail runs in the background
holding the lock forever. Fix: explicitly `rm -rf "$LOCKDIR"; trap - EXIT` right after the
warmup subshell is launched, before the tail section.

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

**Model path trap**: the `--model` flag must use the full directory name
`models/gemma-4-26b-a4b-it-MLX-8bit-unsloth`. The alias table in `run_server_vlm.py`
only maps short client-side names (without the `models/` prefix), so passing
`--model models/gemma-4-26b-a4b-it-8bit` at startup bypasses the alias and loads the
wrong model. The warmup then primes that wrong model; the first real request triggers an
unload/reload, wasting the warmup entirely.

**Interactive detection**: tails `server_vlm.log` only when stdout is a TTY (`-t 1`), so
cron/script invocations don't hang.

---

## run_server_vlm.py — The Six Patches

This file monkey-patches `mlx_vlm.server` and `mlx_vlm.generate` before starting the server,
adding behavior that belongs in the server but isn't upstream yet.

### Patch 0: Tool message normalization + error injection

Converts OpenAI `role=tool` messages into Gemma 4's `tool_responses` format (nested inside the
preceding assistant message). Without this, role=tool renders as a raw model turn and the model
hallucinates instead of using the tool result.

Additionally, when the last assistant message has tool_responses that indicate failure (dict with
an `"error"` key, or string starting with `"error"`/`"not found"`/`"exception"`), a synthetic
user message is appended: `"The tool call returned an error. Please inform the user of the error
and do not fabricate or guess any information."` This prevents Gemma 4 from hallucinating a
plausible-looking result when a tool like `vision_analyze` fails (e.g. file not found).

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

Fix: maintain a dict of up to 4 `PromptCacheState` slots keyed by `hash(prompt[:400])`
(hash of first 400 chars = system prompt start). Each new request reuses the matching slot,
so multi-turn conversations get prefix cache hits. Slots are evicted FIFO when full (4 slots
covers opencode + hermes each with a few active conversations).

**Fingerprint key must be the PREFIX, not the tail**: `prompt[-400:]` (tail) is unique per turn
because it contains the current user message → every turn is a cache MISS → every turn does a
full 15900-token prefill. `prompt[:400]` (prefix = system prompt start) is identical across all
turns of the same conversation → cache HIT on turn 2+ → only new tokens are prefilled. Confirmed
by tmux test: "good" (turn 2) dropped from 25s prefill to 4s total response time.

`PromptCacheState.find_prefix_length()` compares token IDs linearly and returns the length of
the common prefix. When the new prompt extends the previous turn, the prefix covers all prior
tokens and only the new ones are processed by the model. Different clients (opencode vs hermes)
have different system prompts, so `prompt[:400]` gives different fingerprints → different slots.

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

- **Streaming state machine — three fixed bugs**:
  1. *`elif` overwrite*: the THINK_START block set `in_thinking=True`, then a separate
     `elif in_thinking:` branch immediately overwrote `reasoning_fragment` with the full
     raw chunk text (including the `<|channel>` marker). Fixed by making THINK_START,
     THINK_END, and mid-thinking branches a single `if/elif/elif` chain so they are
     mutually exclusive.
  2. *Same-chunk transition (think→tool)*: when thinking ends and a tool call starts in the
     same token chunk (e.g. `"…/tmp/.<channel|><|tool_call>call:bash{…}"`), the `after`
     fragment from the THINK_END split was assigned to `delta_content` before the tool-call
     detector ran, leaking `<|tool_call>call:bash{…}` as visible content. Fixed by checking
     `_TOOL_CALL_START in after` inside the THINK_END handler and setting `in_tool_call=True`
     immediately.
  3. *Same-chunk start+end*: on tool-call retries, the model generates a short thinking
     block + tool call all in one chunk (e.g. `<|channel>thought\n<channel|><|tool_call>…`).
     The `if/elif` chain only fired THINK_START and skipped THINK_END (an `elif`), so
     `reasoning_fragment` was set to the full `after` string including raw `<channel|>` and
     `<|tool_call>` markers. These accumulated in `line_buffer` and flushed at end-of-stream
     as `reasoning_content`. Fixed by checking for THINK_END inside the THINK_START branch
     and handling it inline before falling through.
  4. *Consecutive tool calls leak*: when the model generates two tool calls back-to-back
     (`<|tool_call>A<tool_call|><|tool_call>B<tool_call|>`), the TOOL_CALL_END handler
     split on the first `<tool_call|>` and emitted `after = "<|tool_call>B…"` as
     `delta_content`, leaking the second raw tool call as visible text. Fixed by checking
     if `after` starts with `_TOOL_CALL_START` and re-entering `in_tool_call=True` instead
     of emitting.
  5. *Consecutive empty thinking blocks*: when stalling after a failed tool call, the model
     generates multiple empty thinking blocks back-to-back
     (`<|channel>thought\n<channel|><|channel>thought\n<channel|>…`). The old single-pass
     handlers only stripped one block; subsequent `<|channel>…` markers leaked as raw text
     into `delta_content` and appeared verbatim in the response. Fixed with a while loop in
     both the same-chunk THINK_START+THINK_END handler and the THINK_END handler, consuming
     all consecutive empty thinking blocks before treating the remainder as content.

- **Tool call suppression in streaming**: `_TOOL_CALL_START = "<|tool_call>"` and
  `_TOOL_CALL_END = "<tool_call|>"` are now tracked with an `in_tool_call` state flag.
  While in that state, chunk text is silently dropped from the stream (but still accumulates
  in `output_text` for post-generation `process_tool_calls` parsing). The final SSE chunk
  carries the proper OpenAI `tool_calls` array; no raw Gemma 4 tool call syntax ever
  reaches the client.

- **SSE delta serialization**: all `chunk_data.model_dump_json()` calls use
  `exclude_none=True` so reasoning-only chunks don't include `"content": null` and
  content chunks don't include `"reasoning_content": null`.
- **ThinkingBudgetCriteria gate fix**: on turn 2+, `input_ids` is trimmed by prompt cache
  (only new tokens remain), so the `<|think|>` gate token is missing and `enable_thinking`
  gets forced to False. Fixed by capturing `full_input_ids_list` before the cache trim and
  using it for the gate check.

---

## Known Issues and Quirks

### opencode — image paths typed as text are not base64-encoded

When a file path is typed into the opencode TUI (e.g. `/Users/hc/Pictures/foo.png what
is this?`), opencode sends it as plain text, not as a base64 `image_url` content block.
The model then has no image data and instead tries to use its `read` tool to open the
file. The `read` tool is a text-file tool and the result is garbage.

The online API (OpenRouter) does convert typed paths to base64 before sending. The local
provider does not. Workaround: use opencode's explicit attachment UI (drag-drop or
attachment button) rather than typing paths.

### hermes — `duckduckgo-search` tool availability

`duckduckgo-search` is available in hermes's `research` toolset but NOT in the default
`hermes chat` session. A default session produces "Unknown tool: duckduckgo-search" errors
when the model tries to call it.

For web/search tasks use `hermes chat --toolset research` (or `web`/`browser`).

### hermes — tool calls silently ignored (fixed)

The server was returning `finish_reason: "stop"` even when tool calls were present in the
final SSE chunk. Hermes (and any OpenAI-spec client) checks `finish_reason == "tool_calls"`
to decide whether to extract and execute tool calls. With `"stop"`, tool calls were ignored,
hermes saw only reasoning content and no response, and classified it as "thinking-only
response", triggering its prefill retry loop.

Fix: `mlx-vlm/mlx_vlm/server.py` now sets `finish_reason = "tool_calls"` when
`tool_calls["calls"]` is non-empty, for both streaming and non-streaming paths.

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
