#!/usr/bin/env bash
# 周期性探测「静态页 + Agent worker」HTTP 健康；连续一段时间无响应则杀进程并拉起（与 start_components 行为一致）。
#
# 用法：
#   cd /path/to/livekit && ./watchdog_agent_web.sh
#   或 nohup ./watchdog_agent_web.sh >> logs/watchdog.log 2>&1 &
#
# 环境变量（可选，可与 .env 同目录时先 export 或写进 .env 后由本脚本 source）：
#   WATCHDOG_INTERVAL_SEC   探测间隔，默认 15
#   WATCHDOG_STALE_SEC      连续失败多久后重启，默认 120（从首次失败起算）
#   HTTP_PORT               web_server 端口，默认 8000
#   LIVEKIT_AGENT_HTTP_PORT Agent worker 健康检查端口，须与 agent_multimodal_rest 一致，默认 18089
#   AGENT_SCRIPT            默认 agent_multimodal_rest.py
#   LIVEKIT_AGENT_VENV_PYTHON / PYTHON  同 start_components.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${LIVEKIT_AGENT_ROOT:-$SCRIPT_DIR}"
VENV_PYTHON="${LIVEKIT_AGENT_VENV_PYTHON:-$SCRIPT_DIR/../py312_livekit/bin/python}"
PYTHON="${PYTHON:-python3}"
if [[ -x "$VENV_PYTHON" ]]; then
  PYTHON="$VENV_PYTHON"
fi

INTERVAL="${WATCHDOG_INTERVAL_SEC:-15}"
STALE_SEC="${WATCHDOG_STALE_SEC:-120}"
HTTP_PORT="${HTTP_PORT:-8000}"
AGENT_HTTP_PORT="${LIVEKIT_AGENT_HTTP_PORT:-18089}"
AGENT_SCRIPT="${AGENT_SCRIPT:-agent_multimodal_rest.py}"
AGENT_PATTERN="${AGENT_SCRIPT}"
WEB_PATTERN="web_server.py"

AGENT_LOG="$WORKDIR/logs/${AGENT_SCRIPT%.py}.log"
WEB_LOG="$WORKDIR/logs/web_client.log"
mkdir -p "$WORKDIR/logs"

if [[ -f "$WORKDIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$WORKDIR/.env"
  set +a
fi

# 覆盖 .env 中可能重复的键（命令行/外层 export 优先已在 shell 中，此处仅保证 INTERVAL 等可被 .env 覆盖）
INTERVAL="${WATCHDOG_INTERVAL_SEC:-$INTERVAL}"
STALE_SEC="${WATCHDOG_STALE_SEC:-$STALE_SEC}"
HTTP_PORT="${HTTP_PORT:-8000}"
AGENT_HTTP_PORT="${LIVEKIT_AGENT_HTTP_PORT:-$AGENT_HTTP_PORT}"

check_web() {
  curl -sf --max-time 5 "http://127.0.0.1:${HTTP_PORT}/health" >/dev/null
}

check_agent() {
  # LiveKit worker 根路径：200 且 body 含 OK（连接失败时也可能 503，仍算「进程在响应」）
  local code
  code="$(curl -s -o /tmp/lk_wd_health.$$ -w "%{http_code}" --max-time 5 "http://127.0.0.1:${AGENT_HTTP_PORT}/" || echo "000")"
  rm -f /tmp/lk_wd_health.$$
  [[ "$code" == "200" || "$code" == "503" ]]
}

start_web() {
  echo "[watchdog $(date -Iseconds)] 启动 web_server，端口 ${HTTP_PORT}"
  HTTP_PORT="$HTTP_PORT" "$PYTHON" "$WORKDIR/web_server.py" >>"$WEB_LOG" 2>&1 &
}

start_agent() {
  echo "[watchdog $(date -Iseconds)] 启动 ${AGENT_SCRIPT}"
  export MULTIMODAL_RUN_ID="${MULTIMODAL_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
  echo "[watchdog $(date -Iseconds)] MULTIMODAL_RUN_ID=${MULTIMODAL_RUN_ID}" >>"$AGENT_LOG"
  (cd "$WORKDIR" && "$PYTHON" "$WORKDIR/$AGENT_SCRIPT" dev >>"$AGENT_LOG" 2>&1 &)
}

restart_web() {
  echo "[watchdog $(date -Iseconds)] 重启 web（已连续 ${STALE_SEC}s 无健康响应）"
  pkill -f "$WEB_PATTERN" 2>/dev/null || true
  sleep 2
  start_web
}

restart_agent() {
  echo "[watchdog $(date -Iseconds)] 重启 agent（已连续 ${STALE_SEC}s 无健康响应）"
  pkill -f "$AGENT_PATTERN" 2>/dev/null || true
  sleep 2
  start_agent
}

# 自首次失败起计时；成功则清零
web_fail_since=""
agent_fail_since=""

echo "[watchdog $(date -Iseconds)] 启动 interval=${INTERVAL}s stale=${STALE_SEC}s web=http://127.0.0.1:${HTTP_PORT}/health agent=http://127.0.0.1:${AGENT_HTTP_PORT}/"

while true; do
  now=$(date +%s)

  if check_web; then
    web_fail_since=""
  else
    if [[ -z "$web_fail_since" ]]; then
      web_fail_since=$now
    fi
    if (( now - web_fail_since >= STALE_SEC )); then
      restart_web
      web_fail_since=""
    fi
  fi

  if check_agent; then
    agent_fail_since=""
  else
    if [[ -z "$agent_fail_since" ]]; then
      agent_fail_since=$now
    fi
    if (( now - agent_fail_since >= STALE_SEC )); then
      restart_agent
      agent_fail_since=""
    fi
  fi

  sleep "$INTERVAL"
done
