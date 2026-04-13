#!/usr/bin/env bash
# Restart the MLX-VLM server (vision-capable, TurboQuant 4-bit KV cache).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "Stopping existing mlx-vlm server..."
pkill -f "run_server_vlm.py" 2>/dev/null && echo "Stopped." || echo "No running vlm server found."

# Kill any remaining process holding port 8081 (uvicorn workers survive pkill)
lsof -ti tcp:8081 | xargs kill -9 2>/dev/null || true

sleep 2

echo "Starting mlx-vlm server..."
cd "$SCRIPT_DIR"
nohup uv run python run_server_vlm.py \
    --model models/gemma-4-26b-a4b-it-8bit \
    --port 8081 \
    --host 0.0.0.0 \
    --kv-quant-scheme turboquant \
    --kv-bits 4 \
    >> server_vlm.log 2>&1 &

echo "PID: $!"

# Warm up in background: poll until healthy, then fire one dummy inference so the
# model is loaded and JIT-compiled before the first real user request arrives.
(
    for i in $(seq 1 120); do
        if curl -sf http://localhost:8081/health > /dev/null 2>&1; then
            echo "[warmup] Server healthy — loading model..." >> "$SCRIPT_DIR/server_vlm.log"
            curl -s http://localhost:8081/v1/chat/completions \
                -H "Content-Type: application/json" \
                -d '{"model":"gemma-4-26b-a4b-it-8bit","messages":[{"role":"user","content":"hi"}],"max_tokens":20,"stream":false}' \
                >> "$SCRIPT_DIR/server_vlm.log" 2>&1
            echo "[warmup] Model ready." >> "$SCRIPT_DIR/server_vlm.log"
            break
        fi
        sleep 1
    done
) &

# Only tail interactively — skip when called from cron or scripts
if [ -t 1 ]; then
    echo "Tailing server_vlm.log (Ctrl+C to exit, server keeps running)"
    sleep 3
    tail -f server_vlm.log
fi
