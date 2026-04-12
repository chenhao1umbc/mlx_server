#!/usr/bin/env bash
# MLX-VLM server health check. Run via crontab every 15 minutes.
# Logs status to healthcheck_vlm.log. Auto-restarts if server is down.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG="$SCRIPT_DIR/healthcheck_vlm.log"
ENDPOINT="http://localhost:8081/health"
TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

if curl -sf --max-time 5 "$ENDPOINT" > /dev/null 2>&1; then
    echo "[$TIMESTAMP] OK" >> "$LOG"
else
    echo "[$TIMESTAMP] DOWN — triggering restart" >> "$LOG"
    bash "$SCRIPT_DIR/restart_vlm.sh" >> "$LOG" 2>&1
fi

# Keep only last 500 lines
tail -500 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
