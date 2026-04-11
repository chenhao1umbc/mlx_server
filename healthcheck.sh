#!/usr/bin/env bash
# MLX server health check. Run via crontab every 15 minutes.
# Logs status to healthcheck.log. Auto-restarts if server is down.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG="$SCRIPT_DIR/healthcheck.log"
ENDPOINT="http://localhost:8081/v1/models"
TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

if curl -sf --max-time 5 "$ENDPOINT" > /dev/null 2>&1; then
    echo "[$TIMESTAMP] OK" >> "$LOG"
else
    echo "[$TIMESTAMP] DOWN — triggering restart" >> "$LOG"
    bash "$SCRIPT_DIR/restart.sh" >> "$LOG" 2>&1
fi

# Keep only last 500 lines
tail -500 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
