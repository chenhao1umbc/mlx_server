#!/usr/bin/env bash
# Restart the MLX server. Run this when the model hangs or after a reboot.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "Stopping existing mlx server..."
pkill -f "run_server.py" 2>/dev/null && echo "Stopped." || echo "No running server found."

sleep 1

echo "Starting mlx server..."
cd "$SCRIPT_DIR"
nohup uv run python run_server.py \
    --model models/gemma-4-26b-a4b-it-8bit \
    --port 8081 \
    --host 0.0.0.0 \
    --decode-concurrency 3 \
    --prompt-concurrency 1 \
    --prompt-cache-size 4 \
    --max-tokens 65536 \
    >> server.log 2>&1 &

echo "PID: $!"

# Only tail interactively — skip when called from cron or scripts
if [ -t 1 ]; then
    echo "Tailing server.log (Ctrl+C to exit, server keeps running)"
    sleep 3
    tail -f server.log
fi
