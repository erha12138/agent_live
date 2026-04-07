#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 可通过环境变量覆盖，例如：LOG_DIR=/var/log/livekit ./start-livekit.sh
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs_livekit}"
LOG_FILE="${LOG_DIR}/livekit-$(date +%Y-%m-%d_%H-%M-%S).log"

mkdir -p "$LOG_DIR"

echo "Starting livekit-server, logging to: $LOG_FILE"
exec livekit-server --dev --bind 0.0.0.0 --node-ip 10.112.167.251 2>&1 | tee "$LOG_FILE"
