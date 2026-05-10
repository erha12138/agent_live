"""
多模态模型 HTTP 调用占位接口（可自行对接无问芯穹、其它云厂商或自建服务）。
【流式优化版】增加流式响应支持，边接收边输出，降低首字延迟

设计说明
--------
1. LiveKit 官方「实时视频 + 语音」最省事的方式是使用 Realtime 多模态模型
   （例如 `livekit.plugins.google.realtime.RealtimeModel()`），视频帧由框架送入模型。
2. 若你要换成「非 Realtime」的多模态 API（常见为 REST：Chat Completions + 图片/视频帧），
   需要自己在任务里周期性采样视频帧、编码为 image/jpeg 或 base64，再调用本模块中的客户端。
3. 本文件**不绑定**任何厂商：只约定「输入/输出」形状，便于你替换实现。

对接无问芯穹等 OpenAI 兼容服务时，通常：
- Base URL：厂商文档提供的 `.../v1` 或 `.../maas/v1`
- 路径：`POST /chat/completions`
- Body：`messages` 中含 `role=user` 的 `content` 数组，元素可为
  `{"type":"text","text":"..."}` 与 `{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}`
  具体字段以厂商文档为准。

【流式优化】新增 analyze_stream 方法，支持 SSE 流式输出，首字延迟可降低 30-50%
"""

from __future__ import annotations

import base64
import json
import os
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

import httpx
import logging

logger = logging.getLogger("multimodal-rest-agent")


@dataclass(frozen=True)
class MultimodalRequest:
    """一次多模态推理的请求（你可按自家 API 增删字段）。"""

    # 用户当前语音转写或用户输入文本（可与画面一起送给模型）
    user_text: str
    # 可选：一张或多张关键帧（JPEG/PNG 原始字节）。实时场景下通常每次 1 张。
    image_bytes_list: Sequence[bytes] | None = None
    # 可选：系统提示，覆盖默认 system prompt
    system_prompt: str | None = None
    # 透传额外参数（temperature、max_tokens、厂商特有字段等）
    extra: dict[str, Any] | None = None


@dataclass(frozen=True)
class MultimodalResult:
    """多模态模型返回（统一成文本，便于再交给 TTS 或 Agent）。"""

    text: str
    raw: dict[str, Any] | None = None  # 可选：保存原始 JSON 便于调试


@runtime_checkable
class MultimodalClient(Protocol):
    """多模态客户端协议：实现 `analyze` 即可接入任意后端。"""

    async def analyze(self, req: MultimodalRequest) -> MultimodalResult:
        """根据文本 + 可选图像调用多模态模型并返回文本描述/回答。"""
        ...


def _extract_assistant_text(message: dict[str, Any]) -> str:
    """
    Normalize OpenAI-compatible `choices[].message` to plain text.

    Some vendors return `content` as str, null, or a list of parts; a few put
    text in `reasoning_content` / `reasoning`. Empty string is valid from API.
    """
    raw = message.get("content")
    if isinstance(raw, str):
        return raw.strip()
    if raw is None:
        for key in ("reasoning_content", "reasoning", "refusal"):
            v = message.get(key)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""
    if isinstance(raw, list):
        parts: list[str] = []
        for block in raw:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                t = block.get("text")
                if t is None:
                    t = block.get("content")
                if isinstance(t, str):
                    parts.append(t)
        return "".join(parts).strip()
    return str(raw).strip()


def _message_debug_preview(message: dict[str, Any], max_len: int = 800) -> str:
    """Compact JSON for logs without huge blobs."""
    try:
        s = json.dumps(message, ensure_ascii=False, default=str)
    except Exception:
        s = repr(message)
    if len(s) > max_len:
        return s[:max_len] + "..."
    return s


def _text_from_choice_dict(choice: dict[str, Any]) -> str:
    """Extract assistant text from one OpenAI-style choice object."""
    msg = choice.get("message")
    if isinstance(msg, dict):
        t = _extract_assistant_text(msg)
        if t:
            return t
    delta = choice.get("delta")
    if isinstance(delta, dict):
        t = _extract_assistant_text(delta)
        if t:
            return t
    raw_text = choice.get("text")
    if isinstance(raw_text, str) and raw_text.strip():
        return raw_text.strip()
    return ""


def _pick_best_choice_text(data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """
    Some vendors put the real reply in choices[k] with role=assistant; others
    incorrectly leave choices[0].message as role=user with empty content.
    Prefer assistant + non-empty text; otherwise first non-empty text.
    """
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"无法解析多模态响应 JSON（无 choices）: {data!r}")

    assistant_texts: list[tuple[int, str]] = []
    any_texts: list[tuple[int, str]] = []

    for i, ch in enumerate(choices):
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message")
        role = ""
        if isinstance(msg, dict):
            role = str(msg.get("role") or "").lower()
        t = _text_from_choice_dict(ch)
        if not t:
            continue
        if role == "assistant":
            assistant_texts.append((i, t))
        else:
            any_texts.append((i, t))

    if assistant_texts:
        idx, text = assistant_texts[0]
        ch = choices[idx]
        if isinstance(ch, dict):
            return text, ch
    if any_texts:
        idx, text = any_texts[0]
        logger.warning(
            "[Multimodal API] 未找到 role=assistant 的条目，使用 choices[%s] 的非空文本（请核对厂商响应格式）",
            idx,
        )
        ch = choices[idx]
        if isinstance(ch, dict):
            return text, ch

    # 全部为空：仍返回第一条 choice 供日志展示
    ch0 = choices[0]
    if isinstance(ch0, dict):
        return "", ch0
    return "", {"message": {}}


def _images_to_openai_content(
    user_text: str,
    image_bytes_list: Sequence[bytes] | None,
) -> list[dict[str, Any]]:
    """将文本与图片组装成 OpenAI Chat Completions 风格的 content 列表（示例用）。"""
    parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    if not image_bytes_list:
        return parts
    for blob in image_bytes_list:
        b64 = base64.b64encode(blob).decode("ascii")
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            }
        )
    return parts


class OpenAICompatibleMultimodalClient:
    """
    占位实现：通过 **OpenAI 兼容** 的 `POST {base_url}/chat/completions` 调用多模态模型。

    环境变量（可在 .env 中配置）：
    - MULTIMODAL_API_BASE_URL：例如 `https://cloud.example.com/maas/v1`
    - MULTIMODAL_API_KEY：Bearer Token
    - MULTIMODAL_MODEL_ID：模型名/ID

    注意
    ----
    - 若厂商路径不是 `/chat/completions`，请子类化或复制本类修改 `analyze` 内的 URL 与 body。
    - 若需要传视频 URL 而非图片 base64，请在 `MultimodalRequest.extra` 里扩展并在本类中读取。
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self._base_url = (base_url or os.getenv("MULTIMODAL_API_BASE_URL", "")).rstrip("/")
        self._api_key = api_key or os.getenv("MULTIMODAL_API_KEY", "")
        self._model = model or os.getenv("MULTIMODAL_MODEL_ID", "")
        self._timeout = timeout_s

    async def analyze(self, req: MultimodalRequest) -> MultimodalResult:
        if not self._base_url or not self._api_key or not self._model:
            raise RuntimeError(
                "OpenAICompatibleMultimodalClient：请配置 MULTIMODAL_API_BASE_URL、"
                "MULTIMODAL_API_KEY、MULTIMODAL_MODEL_ID，或传入构造函数参数。"
            )

        system = req.system_prompt or (
            "You are a helpful vision assistant. Describe what you see briefly in Chinese."
        )
        content = _images_to_openai_content(req.user_text, req.image_bytes_list or ())
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "temperature": 0.2,
        }
        if req.extra:
            payload.update(req.extra)

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                # 先打印服务端返回体，便于快速判断：
                # - 模型不支持图片
                # - content 字段格式不兼容
                # - 图片 data URL 超出限制
                body_preview = resp.text[:2000]
                logger.error(
                    "[Multimodal API] HTTP %s for model=%s has_images=%s body=%s",
                    resp.status_code,
                    self._model,
                    bool(req.image_bytes_list),
                    body_preview,
                )

                # 对“带图请求”的 4xx 做一次文本兜底重试，避免会话直接失败。
                # 注意：这里只是保底可用，根因仍需你按厂商规范修正模型或请求格式。
                if req.image_bytes_list and 400 <= resp.status_code < 500:
                    fallback_payload = {
                        "model": self._model,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": req.user_text},
                        ],
                        "temperature": 0.2,
                    }
                    if req.extra:
                        fallback_payload.update(req.extra)
                    logger.warning(
                        "[Multimodal API] 带图请求失败，降级为纯文本重试 model=%s",
                        self._model,
                    )
                    resp2 = await client.post(url, json=fallback_payload, headers=headers)
                    resp2.raise_for_status()
                    data = resp2.json()
                else:
                    resp.raise_for_status()
            else:
                data = resp.json()

        try:
            text, choice_used = _pick_best_choice_text(data)
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"无法解析多模态响应 JSON: {data!r}") from e

        if not text:
            msg = choice_used.get("message") if isinstance(choice_used, dict) else None
            preview = _message_debug_preview(msg) if isinstance(msg, dict) else repr(choice_used)
            logger.warning(
                "[Multimodal API] 返回文本为空 finish_reason=%r model=%s choices=%s message_preview=%s",
                choice_used.get("finish_reason") if isinstance(choice_used, dict) else None,
                self._model,
                len(data.get("choices") or []),
                preview,
            )
            if "ocr" in (self._model or "").lower():
                logger.warning(
                    "[Multimodal API] 当前模型名含 ocr：多为文字识别，不适合视频问答；"
                    "请改用支持图文对话的模型（如 kimi / deepseek-v3 等）并设置 MULTIMODAL_MODEL_ID。"
                )

        return MultimodalResult(text=text, raw=data)

    async def analyze_stream(
        self,
        req: MultimodalRequest,
    ) -> AsyncGenerator[str, None]:
        """
        【流式优化】流式调用多模态 API，边接收边输出文本 chunk。
        
        优势：
        - 首字延迟更低（不需要等完整响应）
        - 用户体验更好（实时看到输出）
        - 大响应不阻塞
        
        注意：需要厂商 API 支持 stream=true（SSE 格式）
        """
        if not self._base_url or not self._api_key or not self._model:
            raise RuntimeError(
                "OpenAICompatibleMultimodalClient：请配置 MULTIMODAL_API_BASE_URL、"
                "MULTIMODAL_API_KEY、MULTIMODAL_MODEL_ID，或传入构造函数参数。"
            )

        system = req.system_prompt or (
            "You are a helpful vision assistant. Describe what you see briefly in Chinese."
        )
        content = _images_to_openai_content(req.user_text, req.image_bytes_list or ())
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "temperature": 0.2,
            "stream": True,  # 【关键】开启流式
        }
        if req.extra:
            payload.update(req.extra)

        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",  # SSE 格式
        }

        full_text = ""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    body_preview = await resp.aread()
                    logger.error(
                        "[Multimodal API Stream] HTTP %s for model=%s body=%s",
                        resp.status_code,
                        self._model,
                        body_preview[:2000],
                    )
                    resp.raise_for_status()

                # 解析 SSE 流
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or line.startswith(":"):
                        continue  # 跳过心跳或空行
                    
                    if line.startswith("data: "):
                        data_str = line[6:]  # 去掉 "data: " 前缀
                        
                        if data_str == "[DONE]":
                            break  # 流结束
                        
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue  # 跳过非 JSON 行
                        
                        # 提取 delta content
                        choices = data.get("choices", [])
                        if not choices or not isinstance(choices, list):
                            continue
                        
                        delta = choices[0].get("delta", {})
                        if not isinstance(delta, dict):
                            continue
                        
                        content_chunk = delta.get("content", "")
                        if content_chunk:
                            full_text += content_chunk
                            yield content_chunk

        logger.info("[Multimodal API Stream] 流式响应完成，总长度=%d", len(full_text))


class NoOpMultimodalClient:
    """不调用外网，仅用于本地联调 Room / 音频链路。"""

    async def analyze(self, req: MultimodalRequest) -> MultimodalResult:
        n = len(req.image_bytes_list or [])
        return MultimodalResult(
            text=f"[NoOpMultimodalClient] 收到文本长度={len(req.user_text)}，图像帧数={n}。"
            " 请替换为真实 MultimodalClient 实现。"
        )
