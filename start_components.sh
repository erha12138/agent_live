#!/usr/bin/env bash
set -euo pipefail

# 项目根目录 = 本脚本所在目录（适配任意部署路径，如 /mnt/data0/livekit）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${LIVEKIT_AGENT_ROOT:-$SCRIPT_DIR}"
HTTP_PORT="${HTTP_PORT:-8000}"
ROOM_NAME="${ROOM_NAME:-}"
CLIENT_IDENTITY="${CLIENT_IDENTITY:-}"

# Prefer the repo venv python (needed for dotenv/livekit-agents deps)
VENV_PYTHON="${LIVEKIT_AGENT_VENV_PYTHON:-$SCRIPT_DIR/../py312_livekit/bin/python}"
PYTHON="${PYTHON:-python3}"
if [[ -x "$VENV_PYTHON" ]]; then
  PYTHON="$VENV_PYTHON"
fi

# 匹配并尽量避免重复启动
is_running() {
  local pattern="$1"
  if pgrep -f "$pattern" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

mkdir -p "$WORKDIR/logs"

cd "$WORKDIR"

# 每次执行生成一个 RUN_ID，用于 agent/web 共用同一落盘文件夹
export MULTIMODAL_RUN_ID="${MULTIMODAL_RUN_ID:-$(date +%Y%m%d_%H%M%S)}"

# 尝试加载本目录 .env，供 generate_token.py 读取 LIVEKIT_API_KEY/SECRET
if [[ -f "$WORKDIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$WORKDIR/.env"
  set +a
  # 调试：确认变量是否被正确加载（不打印实际值）
  if [[ -z "${LIVEKIT_API_KEY:-}" || -z "${LIVEKIT_API_SECRET:-}" ]]; then
    echo "[start_all] 警告: .env 加载后 LIVEKIT_API_KEY 或 LIVEKIT_API_SECRET 仍为空"
  fi
fi

# 可选：AGENT_SCRIPT=agent_multimodal_rest.py 使用自定义多模态 API
AGENT_SCRIPT="${AGENT_SCRIPT:-agent_gemini_realtime.py}"
AGENT_LOG="$WORKDIR/logs/${AGENT_SCRIPT%.py}.log"
WEB_LOG="$WORKDIR/logs/web_client.log"

AGENT_PATTERN="${AGENT_SCRIPT}"
WEB_PATTERN="web_server.py"

AGENT_PID=""
WEB_PID=""

if is_running "$AGENT_PATTERN"; then
  echo "[start_all] 服务端 agent 已在运行：$AGENT_PATTERN"
else
  echo "[start_all] 启动服务端 agent：$AGENT_SCRIPT"
  # dev 模式启动热重载/开发连接逻辑（由 livekit-agents 内部实现）
  # 注意：本项目的 .env 里可能配置了 HTTP(S)_PROXY 以便访问外部多模态/TTS API。
  # 但 livekit-agents worker 连接 ws://LIVEKIT_URL/agent 时，aiohttp 可能仍走代理路径并导致超时。
  # 为避免“注册 worker 失败”，启动 agent 时强制禁用代理（仅影响本子进程）。
  HTTP_PROXY="" HTTPS_PROXY="" ALL_PROXY="" http_proxy="" https_proxy="" all_proxy="" \
    NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}" no_proxy="${no_proxy:-localhost,127.0.0.1}" \
    "$PYTHON" "$WORKDIR/$AGENT_SCRIPT" dev >"$AGENT_LOG" 2>&1 &
  AGENT_PID=$!
  echo "[start_all] agent pid=$AGENT_PID，日志：$AGENT_LOG"
fi

if is_running "$WEB_PATTERN"; then
  echo "[start_all] 静态网页服务已在运行：http://localhost:${HTTP_PORT}"
else
  echo "[start_all] 启动静态网页服务（支持 source_img 落盘）..."
  HTTP_PORT="$HTTP_PORT" "$PYTHON" "$WORKDIR/web_server.py" >"$WEB_LOG" 2>&1 &
  WEB_PID=$!
  echo "[start_all] web pid=$WEB_PID，日志：$WEB_LOG"
fi

if [[ -n "$ROOM_NAME" && -n "$CLIENT_IDENTITY" ]]; then
  echo
  echo "[start_all] 生成 LiveKit token（room=$ROOM_NAME, identity=$CLIENT_IDENTITY）..."
  TOKEN_OUT="$WORKDIR/logs/token.jwt"
  set +e
  # 显式传递环境变量，避免被子进程遗漏；去掉 2>/dev/null 以便看到真实报错
  TOKEN="$(LIVEKIT_API_KEY="${LIVEKIT_API_KEY:-}" LIVEKIT_API_SECRET="${LIVEKIT_API_SECRET:-}" "$PYTHON" "$WORKDIR/generate_token.py" --room "$ROOM_NAME" --identity "$CLIENT_IDENTITY" 2>&1)"
  RC=$?
  set -e
  if [[ $RC -ne 0 || -z "$TOKEN" ]]; then
    echo "[start_all] token 生成失败，错误信息："
    echo "$TOKEN"
    echo "[start_all] 请检查：1) LIVEKIT_API_KEY/LIVEKIT_API_SECRET 是否已在 .env 中配置；2) 是否已 pip install -r requirements.txt"
  else
    printf "%s" "$TOKEN" >"$TOKEN_OUT"
    echo "[start_all] token 已写入：$TOKEN_OUT"
    echo "[start_all] 你可以打开 screen_voice_client.html 把 token 粘贴进去。"
  fi
else
  echo
  echo "[start_all] 未设置 ROOM_NAME/CLIENT_IDENTITY，不自动生成 token。"
  echo "[start_all] 设置方式示例：ROOM_NAME='your-room' CLIENT_IDENTITY='user-1' ./start_all.sh"
fi

echo
echo "[start_all] 完成启动。"
echo "[start_all] 客户端页面："
echo "[start_all]   http://localhost:${HTTP_PORT}/screen_voice_client.html"
echo
echo "[start_all] 按 Ctrl+C 停止脚本（仅会停止本次启动的子进程）。"

cleanup() {
  # 仅在本脚本启动了对应进程时才尝试停止
  if [[ -n "${AGENT_PID}" ]] && kill -0 "$AGENT_PID" >/dev/null 2>&1; then
    kill "$AGENT_PID" >/dev/null 2>&1 || true
  fi
  if [[ -n "${WEB_PID}" ]] && kill -0 "$WEB_PID" >/dev/null 2>&1; then
    kill "$WEB_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup INT TERM

# 等待后台进程退出
wait

