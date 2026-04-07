"""
TTS（文本转语音）HTTP 占位接口。

说明
----
- LiveKit Agents 里若使用 `livekit.plugins.*` 自带的 TTS（如 OpenAI、Cartesia 等），
  直接在 `Agent` / `AgentSession` 上配置 `tts=...` 即可，无需本文件。
- 若默认插件收费或你要对接**自建/其它厂商 HTTP TTS**，可实现 `TtsClient` 协议，
  再在自定义节点里把 PCM/MP3 推入 LiveKit 音频输出（需结合 `livekit-agents` 的音频 API，
  具体以你安装的版本文档为准）。
- 本文件只提供「请求 → 返回音频字节」的统一形状，避免与某一家 SDK 强绑定。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx


@dataclass(frozen=True)
class TtsRequest:
    """一次语音合成请求。"""

    text: str
    # 可选：语言、音色、采样率等，按你的 TTS 服务扩展
    voice_id: str | None = None
    sample_rate_hz: int | None = None
    extra: dict[str, Any] | None = None


@dataclass(frozen=True)
class TtsResult:
    """TTS 返回：原始音频字节 + MIME 类型。"""

    audio_bytes: bytes
    mime_type: str = "audio/mpeg"  # 例如 audio/pcm、audio/wav


@runtime_checkable
class TtsClient(Protocol):
    """TTS 客户端协议：实现 `synthesize` 即可接入任意后端。"""

    async def synthesize(self, req: TtsRequest) -> TtsResult:
        """将文本合成为音频。"""
        ...


class HttpJsonTtsClient:
    """
    占位实现：假设服务为 `POST {base_url}/synthesize`，JSON 入参/出参由你按实际修改。

    环境变量：
    - CUSTOM_TTS_BASE_URL
    - CUSTOM_TTS_API_KEY（若需要）

    **你必须**根据真实 API 修改 `synthesize` 内的 URL、headers、json 字段以及响应解析逻辑。
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self._base_url = (base_url or os.getenv("CUSTOM_TTS_BASE_URL", "")).rstrip("/")
        self._api_key = api_key or os.getenv("CUSTOM_TTS_API_KEY", "")
        self._timeout = timeout_s

    async def synthesize(self, req: TtsRequest) -> TtsResult:
        if not self._base_url:
            raise RuntimeError("HttpJsonTtsClient：请配置 CUSTOM_TTS_BASE_URL 或传入 base_url。")

        url = f"{self._base_url}/synthesize"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        body: dict[str, Any] = {"text": req.text}
        if req.voice_id:
            body["voice"] = req.voice_id
        if req.sample_rate_hz:
            body["sample_rate"] = req.sample_rate_hz
        if req.extra:
            body.update(req.extra)

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            # 示例 A：直接返回 audio/mpeg 二进制
            ctype = resp.headers.get("content-type", "")
            if "application/json" not in ctype.lower():
                return TtsResult(audio_bytes=resp.content, mime_type=ctype or "audio/mpeg")

            # 示例 B：JSON 内嵌 base64（需按你的服务改字段名）
            data = resp.json()
            raise NotImplementedError(
                "请根据你的 TTS 响应格式解析 audio bytes。"
                f" 当前收到 JSON keys: {list(data.keys())}"
            )


class NoOpTtsClient:
    """占位：不发起网络请求。"""

    async def synthesize(self, req: TtsRequest) -> TtsResult:
        raise NotImplementedError(
            "NoOpTtsClient：请替换为 HttpJsonTtsClient 或自研 TtsClient，"
            f"并接入 LiveKit 音频输出。文本长度={len(req.text)}。"
        )
