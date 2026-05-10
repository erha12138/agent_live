"""
将 MULTIMODAL_API（OpenAI 兼容多模态）包装成 livekit-agents 的 LLM 接口。
【缓存优化版】增加图片内存缓存，避免重复磁盘 I/O

用于 agent_multimodal_rest.py，替代 Google Gemini Realtime，改用你的第三方多模态 API。
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from livekit import rtc
from livekit.agents import llm
from livekit.agents.llm import ChatChunk, ChoiceDelta, CompletionUsage, ImageContent
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr

from .multimodal_api import MultimodalRequest, MultimodalResult, OpenAICompatibleMultimodalClient

logger = logging.getLogger("multimodal-rest-agent")


class _ImageCache:
    """
    图片内存缓存：避免每次 QA 都从磁盘读取相同图片。
    使用 LRU 策略，最大缓存 20 个目录的图片。
    """

    def __init__(self, max_entries: int = 20):
        self._max_entries = max_entries
        self._cache: OrderedDict[str, tuple[list[bytes], float]] = OrderedDict()
        self._lock = threading.RLock()

    def _make_key(self, img_dir: Path, limit: int) -> str:
        """用目录路径 + 修改时间 + limit 作为缓存 key"""
        try:
            mtime = img_dir.stat().st_mtime if img_dir.exists() else 0.0
        except Exception:
            mtime = 0.0
        return f"{img_dir.resolve()}:{mtime}:{limit}"

    def get(self, img_dir: Path, limit: int, loader: Any) -> list[bytes]:
        """
        获取缓存图片，如无缓存则调用 loader 加载。
        loader 是一个 callable，返回 list[bytes]
        """
        key = self._make_key(img_dir, limit)

        with self._lock:
            if key in self._cache:
                # 命中缓存：移到末尾（最近使用）
                images, mtime = self._cache.pop(key)
                self._cache[key] = (images, mtime)
                logger.debug("[ImageCache] 命中缓存: %s (%d 张图片)", img_dir, len(images))
                return images

        # 未命中：加载图片
        images = loader()

        with self._lock:
            # 淘汰最旧的缓存
            if len(self._cache) >= self._max_entries:
                self._cache.popitem(last=False)
            self._cache[key] = (images, time.time())

        logger.info("[ImageCache] 缓存新目录: %s (%d 张图片)", img_dir, len(images))
        return images

    def invalidate(self, img_dir: Path) -> None:
        """使指定目录的缓存失效"""
        with self._lock:
            keys_to_remove = [k for k in self._cache if k.startswith(str(img_dir.resolve()))]
            for k in keys_to_remove:
                del self._cache[k]


# 全局图片缓存实例
_image_cache = _ImageCache(max_entries=20)

_AUTO_IMAGE_USAGE_PROMPT = """
你是一个多模态助手。你会同时拿到：用户文本，以及同一短时间段内连续截取的一组画面（通常 5 张，按时间顺序）。

请先判断本轮问题是否需要视觉信息：
1) 若用户明确要求“看图/根据画面/截图里是什么/视频中发生了什么”等，或问题依赖视觉细节，请读取并使用图片后再回答。
2) 若问题可以仅凭文本常识或上下文直接回答（如闲聊、通用知识、纯文本改写），不要臆测图片内容，也不要为了凑信息而强行解读图片。
3) 如果需要看图但图片不足以支撑结论，请明确说明不确定点，并向用户索取更清晰或更多视角画面。
4) 回答时以自然语言给出完整结论；若题目为选择题，先给出选项字母，再用多段文字说明理由（画面中看到的依据、排除其他选项的原因、不确定处），不要只给一句带过。
5) 若用户明确要求“简要/一句话”，再压缩长度；默认给出足够细的推理与依据。
""".strip()


def _env_int(name: str, default: int, min_value: int = 1) -> int:
    """Read integer env var with safe fallback and lower bound."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("环境变量 %s=%r 不是合法整数，回退默认值 %s", name, raw, default)
        return default
    if value < min_value:
        logger.warning("环境变量 %s=%r 小于最小值 %s，使用最小值", name, raw, min_value)
        return min_value
    return value


def _load_latest_task_images(limit: int = 12) -> list[bytes]:
    """
    加载本轮请求可用的图片（带缓存优化），优先级如下：
    1) MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR 指向的目录（多为 dataset/<run>/Q_n/，内含 agent_00.jpg …）
    2) dataset 根目录下按名字排序最新的任务目录（兜底）

    limit 控制"最多取几张图"；在 Q_n 子目录下取该目录内全部 agent_*.jpg（按帧序号排序）。

    【优化】使用内存缓存，同一目录的图片只从磁盘读取一次，后续 QA 直接命中缓存。
    """
    current_dir = os.getenv("MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR", "").strip()
    if not current_dir:
        # backward compatibility
        current_dir = os.getenv("MULTIMODAL_CURRENT_TASK_IMG_DIR", "").strip()
    candidates: list[Path] = []
    if current_dir:
        candidates.append(Path(current_dir))

    if not candidates:
        dataset_root = Path(
            os.getenv(
                "MULTIMODAL_IMAGE_ROOT",
                Path(__file__).resolve().parent.parent / "dataset",
            )
        )
        if dataset_root.exists():
            dirs = sorted([p for p in dataset_root.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)
            candidates.extend(dirs[:1])

    if not candidates:
        return []

    img_dir = candidates[0]
    if not img_dir.exists():
        return []

    def _load_images_from_disk() -> list[bytes]:
        """内部函数：从磁盘加载图片"""
        # Only inject agent 对齐帧（与 source_* 一一对应）；不按字典序，按 agent_序号 排序。
        def _agent_sort_key(p: Path) -> tuple[int, str]:
            m = re.match(r"agent_(\d+)", p.stem, re.I)
            if m:
                return (int(m.group(1)), p.name)
            return (10**9, p.name)

        files = sorted(
            [
                p
                for p in img_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                and p.name.startswith("agent_")
            ],
            key=_agent_sort_key,
        )
        if not files:
            return []
        if len(files) > limit:
            # 保持"按时间顺序、从头到尾"的一致性：取最早的前 N 帧（agent_00, agent_01, ...）
            files = files[:limit]

        images: list[bytes] = []
        for f in files:
            try:
                images.append(f.read_bytes())
            except Exception:
                logger.exception("读取图片失败: %s", f)
        return images

    # 【优化】使用缓存，避免重复磁盘 I/O
    return _image_cache.get(img_dir, limit, _load_images_from_disk)



def _resolve_image_source_dir() -> Path | None:
    """Return the directory used for image loading with same fallback order."""
    current_dir = os.getenv("MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR", "").strip()
    if not current_dir:
        # backward compatibility
        current_dir = os.getenv("MULTIMODAL_CURRENT_TASK_IMG_DIR", "").strip()
    if current_dir:
        p = Path(current_dir)
        if p.exists():
            return p

    dataset_root = Path(
        os.getenv(
            "MULTIMODAL_IMAGE_ROOT",
            Path(__file__).resolve().parent.parent / "dataset",
        )
    )
    if not dataset_root.exists():
        return None
    dirs = sorted([p for p in dataset_root.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)
    return dirs[0] if dirs else None


def _image_content_to_bytes(content: ImageContent) -> bytes | None:
    """将 ImageContent 转为 JPEG bytes，供多模态 API 使用。"""
    if not hasattr(content, "image"):
        return None
    img = content.image
    if isinstance(img, bytes):
        return img
    if isinstance(img, rtc.VideoFrame):
        try:
            from PIL import Image
            converted = img
            if img.type != rtc.VideoBufferType.RGBA:
                converted = img.convert(rtc.VideoBufferType.RGBA)
            pil = Image.frombytes(
                "RGBA",
                (img.width, img.height),
                bytes(converted.data),
            ).convert("RGB")
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=85)
            return buf.getvalue()
        except Exception:
            return None
    return None


class MultimodalRestLLM(llm.LLM):
    """
    将 OpenAI 兼容的多模态 REST API 包装成 LLM 接口。
    从 chat_ctx 提取最后一条用户消息，调用 analyze()，将返回文本作为模型回复。
    """

    def __init__(
        self,
        client: OpenAICompatibleMultimodalClient | None = None,
    ) -> None:
        super().__init__()
        self._client = client or OpenAICompatibleMultimodalClient()

    @property
    def model(self) -> str:
        return "multimodal-rest"

    @property
    def provider(self) -> str:
        return "multimodal-api"

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict] = NOT_GIVEN,
    ) -> MultimodalRestLLMStream:
        return MultimodalRestLLMStream(
            llm=self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            client=self._client,
        )


class MultimodalRestLLMStream(llm.LLMStream):
    def __init__(
        self,
        llm: MultimodalRestLLM,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        conn_options: APIConnectOptions,
        client: OpenAICompatibleMultimodalClient,
    ) -> None:
        super().__init__(llm, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._client = client

    async def _run(self) -> None:
        chat_ctx = self._chat_ctx
        user_text = ""
        system_prompt = None
        image_bytes_list = []

        for item in chat_ctx.items:
            if item.type == "message":
                if item.role == "user":
                    text = (item.text_content or "").strip()
                    if text:
                        user_text = text
                elif (item.role == "developer" or item.role == "system") and system_prompt is None:
                    text = (item.text_content or "").strip()
                    if text:
                        system_prompt = text
                for c in getattr(item, "content", []) or []:
                    if isinstance(c, ImageContent):
                        b = _image_content_to_bytes(c)
                        if b:
                            image_bytes_list.append(b)

        if not user_text:
            user_text = "(用户未输入)"

        # 可配置“每轮最多送图数”，用于平衡理解效果与 token 成本。
        # 推荐从 6/12/20 逐步试；实时场景通常 8~12 已足够。
        max_images_per_turn = _env_int("MULTIMODAL_MAX_IMAGES_PER_TURN", 10, min_value=1)
        external_images = _load_latest_task_images(limit=max_images_per_turn)
        if external_images:
            image_bytes_list.extend(external_images)
            image_source_dir = _resolve_image_source_dir()
            logger.info(
                "[LLM] 注入任务图片: count=%d limit=%d dir=%s（多帧时按 agent_序号 排序后整批送入 API）",
                len(external_images),
                max_images_per_turn,
                str(image_source_dir) if image_source_dir else "(unknown)",
            )
        else:
            logger.info("[LLM] 未注入任务图片: count=0 limit=%d", max_images_per_turn)

        if system_prompt:
            system_prompt = f"{system_prompt}\n\n{_AUTO_IMAGE_USAGE_PROMPT}"
        else:
            system_prompt = _AUTO_IMAGE_USAGE_PROMPT

        req = MultimodalRequest(
            user_text=user_text,
            image_bytes_list=image_bytes_list if image_bytes_list else None,
            system_prompt=system_prompt,
        )

        logger.info("[LLM] 调用多模态 API，user_text=%r", user_text[:100] if user_text else "")
        result: MultimodalResult = await self._client.analyze(req)
        text = (result.text or "").strip()
        if text:
            logger.info("[LLM] API 返回: %s", text[:200] + "..." if len(text) > 200 else text)
        else:
            logger.warning(
                "[LLM] API 返回文本为空（可能为厂商 content 结构、安全过滤或 OCR 无输出）；"
                "请查看 multimodal_api 的 message_preview / finish_reason 日志。"
            )

        chunk_id = f"mm_{int(time.time() * 1000)}"
        self._event_ch.send_nowait(
            ChatChunk(
                id=chunk_id,
                delta=ChoiceDelta(role="assistant", content=text),
            )
        )
        self._event_ch.send_nowait(
            ChatChunk(
                id=chunk_id,
                usage=CompletionUsage(
                    completion_tokens=len(text) // 4 + 1,
                    prompt_tokens=len(user_text) // 4 + 1,
                    total_tokens=len(text) // 4 + len(user_text) // 4 + 2,
                ),
            )
        )
