"""
自定义多模态（REST）与 LiveKit 视频结合的**集成说明与占位代码**。

为什么需要这个文件？
--------------------
- `agent_gemini_realtime.py` 使用 **Realtime 一体化模型**，视频帧由插件内部处理。
- 若你改用「任意厂商的 HTTP 多模态 API」（例如 OpenAI 兼容的 chat/completions + 图片），
  通常需要自己在后台任务里：
  1. 从房间或 `AgentSession.input.video` 取得视频帧（具体 API 以你安装的 livekit-agents 版本为准）；
  2. 按固定频率 JPEG 编码；
  3. 调用 `providers.multimodal_api.OpenAICompatibleMultimodalClient.analyze(...)`；
  4. 将返回文本交给当前对话上下文，或触发 TTS 播放（见 `providers/tts_client.py`）。

本文件**不强行依赖**某一版本的 VideoInput 类型名，避免在你环境中报错；
你在接入时把「取帧」部分替换成官方文档中的写法即可。

示例伪代码（请在有 livekit-agents 的环境中补全类型与 API）
--------------------------------------------------------
```python
# async def on_frame_or_timer():
#     jpeg_bytes = await capture_one_jpeg_from_video_pipeline()
#     result = await multimodal_client.analyze(
#         MultimodalRequest(user_text=last_user_utterance, image_bytes_list=[jpeg_bytes])
#     )
#     # 将 result.text 注入 chat_ctx 或 session.say(...)
```
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

# 仅作类型与接口引用示例；实际运行集成请在 Agent 的 entrypoint / 工具函数中导入。
_HERE = Path(__file__).resolve()
_ROOT = _HERE.parent  # livekit/
# 允许直接 `python livekit/custom_multimodal_integration.py` 运行，不依赖工作目录
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from providers.multimodal_api import MultimodalRequest, OpenAICompatibleMultimodalClient  # noqa: E402


def _find_images(img_dir: Path, limit: int) -> list[Path]:
    exts = (".jpg", ".jpeg", ".png", ".webp")
    paths = [p for p in img_dir.glob("*") if p.is_file() and p.suffix.lower() in exts]
    paths.sort(key=lambda p: p.name)
    return paths[: max(1, limit)]


async def example_call_multimodal_only() -> None:
    """
    演示：只调用多模态 HTTP（不启动 LiveKit），用于验证 MULTIMODAL_* 环境变量与厂商 API。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default=str(_ROOT.parent / "img"), help="测试图片目录（默认：/mnt/data0/img）")
    ap.add_argument("--limit", type=int, default=5, help="最多发送图片张数（默认：5）")
    ap.add_argument("--text", default="请依次描述每张图片里有什么，并用 1-N 编号对应。", help="发送给模型的文本")
    args = ap.parse_args()

    # 重要：`.env.example` 只是模板；运行时请把它复制为 livekit/.env
    # 这里显式加载 livekit/.env，避免因工作目录不同导致读不到环境变量
    if load_dotenv is not None:
        load_dotenv(dotenv_path=_ROOT / ".env")

    client = OpenAICompatibleMultimodalClient()

    # 测试策略：从 ../img/ 读取最多 5 张图片，一次性送进同一轮多模态请求
    # 这样能验证：厂商模型 + OpenAI 兼容 API 是否支持“一次多图”。
    img_dir = Path(args.img_dir).expanduser().resolve()
    img_paths = _find_images(img_dir, int(args.limit))
    if not img_paths:
        raise FileNotFoundError(f"未找到测试图片：{img_dir} 下请放入 jpg/png/webp（至少 1 张）")

    image_bytes_list = [p.read_bytes() for p in img_paths]
    print(f"[test] sending images: {len(image_bytes_list)}")
    for i, p in enumerate(img_paths):
        print(f"[test]  - {i}: {p.name} ({p.stat().st_size} bytes)")

    result = await client.analyze(
        MultimodalRequest(
            user_text=str(args.text),
            image_bytes_list=image_bytes_list,  # 传入图片原始 bytes 列表（多图）
        )
    )
    print(result.text)


if __name__ == "__main__":
    import asyncio

    asyncio.run(example_call_multimodal_only())
