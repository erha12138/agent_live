#!/usr/bin/env bash
# 从任意当前目录执行均可：ROOM_NAME="room-voice-agent-001" CLIENT_IDENTITY="user-voice-001" ./start_all.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGENT_SCRIPT=agent_multimodal_rest.py ROOM_NAME='room1' CLIENT_IDENTITY='user1' bash "$SCRIPT_DIR/start_components.sh"