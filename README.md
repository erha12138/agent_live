# LiveKit 实时视频 + 多模态语音 Agent（可替换模型）

基于 [livekit/agents](https://github.com/livekit/agents) 的示例结构，提供：

1. **默认路径**：`agent_gemini_realtime.py` —— Google Gemini **Realtime**，客户端推视频 + 语音，Agent 实时理解与语音回复（与官方 `realtime_video_agent` 思路一致）。
2. **自定义路径**：`providers/multimodal_api.py`、`providers/tts_client.py` —— **多模态 HTTP** 与 **TTS HTTP** 的协议 + 占位实现 + 中文注释；你可对接无问芯穹或其它厂商（OpenAI 兼容或自建）。

## 环境

```bash
cd /path/to/livekit   # 本仓库在服务器上通常为 /mnt/data0/livekit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env：至少填写 LIVEKIT_URL、LIVEKIT_API_KEY、LIVEKIT_API_SECRET
# 使用 Gemini Realtime 时填写 GOOGLE_API_KEY
```

## 部署到其它服务器

将 Agent Worker 迁到另一台机器时，见上级目录 [DEPLOY.md](../DEPLOY.md)（环境变量、网络、验证步骤）。

## 运行

```bash
# 连接 LiveKit 云端/自建服务，热重载开发
python agent_gemini_realtime.py dev

# 仅本机麦克风/扬声器测试（见官方文档 console 模式说明）
python agent_gemini_realtime.py console
```

需设置的环境变量见 [.env.example](./.env.example)。

## 客户端

使用任意 LiveKit 客户端 SDK 发布 **摄像头视频轨 + 麦克风音频** 到同一房间即可；Agent 作为参与者加入后会订阅你的轨（`RoomOptions(video_input=True)` 打开视频输入）。

更多客户端示例见 [LiveKit 文档](https://docs.livekit.io) 与 [agents 仓库](https://github.com/livekit/agents)。

## 替换多模态模型（无问芯穹等）

1. 打开 [`providers/multimodal_api.py`](./providers/multimodal_api.py)：  
   - 使用 **`MultimodalClient` 协议** 自定义类，或  
   - 在 **`OpenAICompatibleMultimodalClient`** 上改 URL、请求体、响应解析（若与 OpenAI Chat Completions 不完全一致）。
2. 在 `.env` 中配置 `MULTIMODAL_API_BASE_URL`、`MULTIMODAL_API_KEY`、`MULTIMODAL_MODEL_ID`（名称可按你习惯改，与代码中 `os.getenv` 一致即可）。
3. **Realtime 模型**与 **HTTP 多模态** 二选一或组合：  
   - 继续用 Gemini Realtime 则无需动 `multimodal_api.py`。  
   - 若完全不用 Realtime，需自建 **STT + 周期性视频帧 + `analyze()` + TTS** 流水线；取视频帧部分请参考 livekit-agents 当前版本的 `VideoInput`/采样说明，并在 [`custom_multimodal_integration.py`](./custom_multimodal_integration.py) 中按注释拼接。

## 替换 TTS

- 若使用 LiveKit 官方插件（如 `livekit.plugins.openai.TTS` 等），在 `Agent`/`AgentSession` 上设置 `tts=...` 即可。  
- 若使用 **HTTP 自研 TTS**，实现 `providers/tts_client.TtsClient`，并参考该文件内注释将返回的 `audio_bytes` 接入会话音频输出（需结合你所安装版本的 Agents API）。

## 文件说明

| 文件 | 作用 |
|------|------|
| `agent_gemini_realtime.py` | 默认可跑：Gemini Realtime + 视频输入 |
| `providers/multimodal_api.py` | 多模态 REST 接口占位 + OpenAI 兼容示例 |
| `providers/tts_client.py` | TTS HTTP 占位 |
| `custom_multimodal_integration.py` | 自定义 REST 多模态与房间视频结合的说明与示例入口 |
