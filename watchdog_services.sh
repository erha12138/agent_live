#!/usr/bin/env bash
# 周期性探测「网页服务 + LiveKit Agent」HTTP 健康检查；连续失败达到阈值则杀掉并重启二者。
# 用法：在已手动或通过 start_components.sh 启动过服务的前提下，另开终端运行：
#   cd /path/to/livekit && ./watchdog_services.sh
# 或后台：nohup ./watchdog_services.sh >> logs/watchdog.log 2>&1 &
#
# 环境变量（可选，默认值见下方）：
#   WATCHDOG_INTERVAL_SEC       探测间隔（秒）
#   WATCHDOG_FAIL_STREAK        连续失败多少次后触发重启（× 间隔 ≈ 无响应判定时长）
#   WATCHDOG_GRACE_AFTER_RESTART_SEC  重启后多少秒内不计失败（给进程启动时间）
#   HTTP_PORT / LIVEKIT_AGENT_HTTP_PORT  须与 web_server.py、agent_multimodal_rest.py 一致
#   AGENT_SCRIPT                默认 agent_multimodal_rest.py

set -u
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${LIVEKIT_AGENT_ROOT:-$SCRIPT_DIR}"

VENV_PYTHON="${LIVEKIT_AGENT_VENV_PYTHON:-$SCRIPT_DIR/../py312_livekit/bin/python}"
PYTHON="${PYTHON:-python3}"
if [[ -x "$VENV_PYTHON" ]]; then
  PYTHON="$VENV_PYTHON"
fi

HTTP_PORT="${HTTP_PORT:-8000}"
LIVEKIT_AGENT_HTTP_PORT="${LIVEKIT_AGENT_HTTP_PORT:-18089}"
AGENT_SCRIPT="${AGENT_SCRIPT:-agent_multimodal_rest.py}"

WATCHDOG_INTERVAL_SEC="${WATCHDOG_INTERVAL_SEC:-30}"
WATCHDOG_FAIL_STREAK="${WATCHDOG_FAIL_STREAK:-4}"
WATCHDOG_GRACE_AFTER_RESTART_SEC="${WATCHDOG_GRACE_AFTER_RESTART_SEC:-60}"

AGENT_LOG="$WORKDIR/logs/${AGENT_SCRIPT%.py}.log"
WEB_LOG="$WORKDIR/logs/web_client.log"
AGENT_PATTERN="$AGENT_SCRIPT"
WEB_PATTERN="web_server.py"

mkdir -p "$WORKDIR/logs"

if [[ -f "$WORKDIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$WORKDIR/.env"
  set +a
fi

# 再次应用（.env 可能覆盖端口）
HTTP_PORT="${HTTP_PORT:-8000}"
LIVEKIT_AGENT_HTTP_PORT="${LIVEKIT_AGENT_HTTP_PORT:-18089}"

web_url="http://127.0.0.1:${HTTP_PORT}/health"
agent_url="http://127.0.0.1:${LIVEKIT_AGENT_HTTP_PORT}/"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] watchdog: $*"
}

http_ok() {
  local url="$1"
  local code
  code="$(curl -fsS -o /dev/null -w "%{http_code}" --connect-timeout 2 --max-time 10 "$url" 2>/dev/null || echo "000")"
  [[ "$code" == "200" ]]
}

restart_both() {
  log "触发重启：停止 $AGENT_PATTERN 与 $WEB_PATTERN"
  pkill -f "$AGENT_PATTERN" 2>/dev/null || true
  pkill -f "$WEB_PATTERN" 2>/dev/null || true
  sleep 3

  cd "$WORKDIR" || exit 1
  export MULTIMODAL_RUN_ID="${MULTIMODAL_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"

  log "启动 agent: $AGENT_SCRIPT"
  "$PYTHON" "$WORKDIR/$AGENT_SCRIPT" dev >>"$AGENT_LOG" 2>&1 &
  local apid=$!

  log "启动 web_server.py"
  HTTP_PORT="$HTTP_PORT" "$PYTHON" "$WORKDIR/web_server.py" >>"$WEB_LOG" 2>&1 &
  local wpid=$!

  log "已拉起 pid agent=$apid web=$wpid；日志 $AGENT_LOG | $WEB_LOG"
}

log "开始监控 web=$web_url agent=$agent_url 间隔=${WATCHDOG_INTERVAL_SEC}s 连续失败=${WATCHDOG_FAIL_STREAK} 次重启，重启后宽限=${WATCHDOG_GRACE_AFTER_RESTART_SEC}s"

fail_streak=0
grace_until=0

while true; do
  now_ts=$(date +%s)
  if (( now_ts < grace_until )); then
    sleep "$WATCHDOG_INTERVAL_SEC"
    continue
  fi

  web_up=true
  agent_up=true
  http_ok "$web_url" || web_up=false
  http_ok "$agent_url" || agent_up=false

  if $web_up && $agent_up; then
    if (( fail_streak > 0 )); then
      log "探测恢复（此前连续失败 ${fail_streak} 次）"
    fi
    fail_streak=0
  else
    ((fail_streak++)) || true
    log "探测失败 streak=$fail_streak/$WATCHDOG_FAIL_STREAK web_ok=$web_up agent_ok=$agent_up"
    if (( fail_streak >= WATCHDOG_FAIL_STREAK )); then
      restart_both
      fail_streak=0
      grace_until=$(( $(date +%s) + WATCHDOG_GRACE_AFTER_RESTART_SEC ))
      log "进入宽限期 ${WATCHDOG_GRACE_AFTER_RESTART_SEC}s，不计失败"
    fi
  fi

  sleep "$WATCHDOG_INTERVAL_SEC"
done
