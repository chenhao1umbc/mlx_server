#!/usr/bin/env bash
# Restart the MLX-VLM server (vision-capable, TurboQuant 4-bit KV cache).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

LOCKDIR="$SCRIPT_DIR/.restart.lock"
if ! mkdir "$LOCKDIR" 2>/dev/null; then
    # Lock exists — check if the owner process is still alive.
    # If not (e.g. killed by SIGKILL), the lock is stale: clear it and proceed.
    LOCK_PID_FILE="$LOCKDIR/pid"
    if [ -f "$LOCK_PID_FILE" ] && kill -0 "$(cat "$LOCK_PID_FILE")" 2>/dev/null; then
        echo "Another restart is already running — skipping."
        exit 0
    fi
    echo "Clearing stale restart lock..."
    rm -rf "$LOCKDIR"
    mkdir "$LOCKDIR"
fi
echo "$$" > "$LOCKDIR/pid"
trap 'rm -rf "$LOCKDIR"' EXIT

SERVER_PID_FILE="$SCRIPT_DIR/.server.pid"
WARMUP_PID_FILE="$SCRIPT_DIR/.warmup.pid"

echo "Stopping existing mlx-vlm server..."

# Kill previous warmup subshell so stale curl fires don't accumulate.
if [ -f "$WARMUP_PID_FILE" ]; then
    kill "$(cat "$WARMUP_PID_FILE")" 2>/dev/null || true
    rm -f "$WARMUP_PID_FILE"
fi

# Kill previous server by saved PID: children first (MLX multiprocessing workers
# not visible to pkill -f), then the main process.
if [ -f "$SERVER_PID_FILE" ]; then
    OLD_PID=$(cat "$SERVER_PID_FILE")
    if [[ "$OLD_PID" =~ ^[0-9]+$ ]]; then
        pkill -P "$OLD_PID" 2>/dev/null || true
        kill "$OLD_PID" 2>/dev/null && echo "Stopped (PID $OLD_PID)." || echo "No running vlm server found."
    fi
    rm -f "$SERVER_PID_FILE"
fi

# Always sweep by name: catches orphan grandchildren, stale PID file misses,
# and any duplicate run_server_vlm.py processes from double-invocations.
pkill -f "run_server_vlm.py" 2>/dev/null || true

# Give processes a moment to exit cleanly after SIGTERM.
sleep 1

# Force-kill any survivors.
pkill -9 -f "run_server_vlm.py" 2>/dev/null || true
lsof -ti tcp:8081 2>/dev/null | xargs kill -9 2>/dev/null || true

# Verify port is actually free before starting a new server.
sleep 1
if lsof -ti tcp:8081 2>/dev/null | grep -q .; then
    echo "ERROR: port 8081 still in use — aborting restart."
    exit 1
fi

# Rotate the log so tail -f shows only the current run.
# Any orphaned processes with old FDs keep writing to the .bak inode; the new
# server writes to a fresh server_vlm.log.
mv "$SCRIPT_DIR/server_vlm.log" "$SCRIPT_DIR/server_vlm.log.bak" 2>/dev/null || true

echo "Starting mlx-vlm server..."
cd "$SCRIPT_DIR"
nohup uv run python run_server_vlm.py \
    --model models/gemma-4-26b-a4b-it-MLX-8bit-unsloth \
    --port 8081 \
    --host 0.0.0.0 \
    --kv-quant-scheme turboquant \
    --kv-bits 5 \
    >> server_vlm.log 2>&1 &

SERVER_PID=$!
echo "$SERVER_PID" > "$SERVER_PID_FILE"
echo "PID: $SERVER_PID"

# Warm up in background: poll until healthy, then fire one dummy inference so the
# model is loaded and JIT-compiled before the first real user request arrives.
(
    for i in $(seq 1 120); do
        if curl -sf http://localhost:8081/health > /dev/null 2>&1; then
            echo "[warmup] Server healthy — loading model..." >> "$SCRIPT_DIR/server_vlm.log"
            curl -s http://localhost:8081/v1/chat/completions \
                -H "Content-Type: application/json" \
                -d '{"model":"models/gemma-4-26b-a4b-it-MLX-8bit-unsloth","messages":[{"role":"user","content":"hi"}],"max_tokens":20,"stream":false}' \
                >> "$SCRIPT_DIR/server_vlm.log" 2>&1
            echo "[warmup] Model ready." >> "$SCRIPT_DIR/server_vlm.log"
            break
        fi
        sleep 1
    done
) &
echo "$!" > "$WARMUP_PID_FILE"

# Lock is no longer needed — release it now so a second restart isn't blocked
# while the optional tail runs. The critical section (kill → start → warmup launch)
# is already complete.
rm -rf "$LOCKDIR"
trap - EXIT

# Only tail interactively — skip when called from cron or scripts
if [ -t 1 ]; then
    echo "Tailing server_vlm.log (Ctrl+C to exit, server keeps running)"
    sleep 3
    tail -f server_vlm.log
fi
