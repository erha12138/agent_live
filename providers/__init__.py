"""可插拔模型提供方：多模态理解、TTS 等占位接口。"""

from .multimodal_api import MultimodalClient, MultimodalRequest, MultimodalResult
from .tts_client import TtsClient, TtsRequest, TtsResult

__all__ = [
    "MultimodalClient",
    "MultimodalRequest",
    "MultimodalResult",
    "TtsClient",
    "TtsRequest",
    "TtsResult",
]
