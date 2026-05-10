"""
使用自定义多模态 REST API 的语音 Agent（替代 Gemini Realtime）。

将你的 MULTIMODAL_API（providers.multimodal_api）作为 LLM，
搭配 STT/TTS 实现语音对话。custom_multimodal_integration.py 已验证该 API 可用。

运行前
------
1. pip install -r requirements.txt（含 Pillow、livekit-plugins-openai）
2. .env 中配置：
   - MULTIMODAL_API_BASE_URL、MULTIMODAL_API_KEY、MULTIMODAL_MODEL_ID（必须）
   - OPENAI_API_KEY（用于 STT/TTS，若用 OpenAI 插件）
   或 GOOGLE_APPLICATION_CREDENTIALS（若用 Google STT/TTS）
   - MULTIMODAL_SCENE_THRESHOLD（可选，默认 0.35，越小越容易保存帧）
   - MULTIMODAL_MAX_IMAGES_PER_TURN（可选，默认 5，与 Q_n 内多帧一致）
3. 启动：python agent_multimodal_rest.py dev

视频说明
--------
默认 Chat 流程中，LLM 只收到文字（STT 转写），不自动收到视频帧。
若需「看图说话」，需后续在 session 中注入 ImageContent 或扩展 VideoInput 采样。
"""

from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime
import logging
import json
from logging.handlers import RotatingFileHandler
import sys
import time
import os
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable
import threading
from pathlib import Path
import subprocess
import threading
from typing import Any

from dotenv import load_dotenv
import re

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    cli,
    room_io,
)
from livekit.agents.voice.events import (
    ConversationItemAddedEvent,
    UserInputTranscribedEvent,
)
from livekit.agents.voice import VoiceActivityVideoSampler
from livekit.agents.voice.agent import ModelSettings
from livekit.plugins import silero

load_dotenv()

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# 与下方 stream_index 专用 logger 共用同一路径（需在首次截断时使用）
_STREAM_INDEX_LOG_PATH = LOG_DIR / "agent_multimodal_rest_stream_index.log"


def _truncate_agent_log_files_on_new_process() -> None:
    """新进程首次配置 split 日志时清空三个文件，再追加写入（与 RotatingFileHandler 配合）。"""
    for p in (
        LOG_DIR / "agent_multimodal_rest.log",
        LOG_DIR / "agent_multimodal_rest_err.log",
        _STREAM_INDEX_LOG_PATH,
    ):
        try:
            p.write_text("", encoding="utf-8")
        except OSError:
            pass


class _MaxLevelFilter(logging.Filter):
    """Allow records up to (and including) a max level."""

    def __init__(self, max_level: int) -> None:
        super().__init__()
        self._max_level = max_level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno <= self._max_level


class _MinLevelFilter(logging.Filter):
    """Allow records with level >= min_level."""

    def __init__(self, min_level: int) -> None:
        super().__init__()
        self._min_level = min_level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= self._min_level


class _DropNoisyLivekitMemoryWarning(logging.Filter):
    """
    livekit-agents 会周期性打印 'process memory usage is high' 的 WARNING。
    在本项目的容器/cgroup 环境下，这条告警非常容易触发且噪声大，但并不等价于整机内存不足。
    这里仅静音这一条，避免刷屏；其它 WARNING/ERROR 不受影响。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if record.levelno == logging.WARNING and record.name.startswith("livekit.agents"):
                msg = record.getMessage()
                if "process memory usage is high" in msg:
                    return False
        except Exception:
            # 安全起见：过滤器出错时不阻断日志
            return True
        return True


def _build_split_file_handlers() -> tuple[RotatingFileHandler, RotatingFileHandler]:
    formatter = logging.Formatter("%(asctime)s %(levelname)s:%(name)s:%(message)s")

    normal_handler = RotatingFileHandler(
        LOG_DIR / "agent_multimodal_rest.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    normal_handler.setLevel(logging.DEBUG)
    normal_handler.addFilter(_MaxLevelFilter(logging.WARNING))
    normal_handler.addFilter(_DropNoisyLivekitMemoryWarning())
    normal_handler.setFormatter(formatter)

    error_handler = RotatingFileHandler(
        LOG_DIR / "agent_multimodal_rest_err.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.addFilter(_MinLevelFilter(logging.ERROR))
    error_handler.setFormatter(formatter)
    return normal_handler, error_handler


def _setup_global_logging() -> None:
    """
    Split all project logs by level:
    - <= WARNING -> agent_multimodal_rest.log
    - >= ERROR   -> agent_multimodal_rest_err.log
    """
    root = logging.getLogger()
    if getattr(root, "_configured_multimodal_split", False):
        return

    _truncate_agent_log_files_on_new_process()

    # Clear default handlers to avoid duplicate output from root logger.
    for h in list(root.handlers):
        root.removeHandler(h)

    normal_handler, error_handler = _build_split_file_handlers()
    root.setLevel(logging.DEBUG)
    root.addHandler(normal_handler)
    root.addHandler(error_handler)
    setattr(root, "_configured_multimodal_split", True)


def _setup_agent_logger() -> logging.Logger:
    """
    Named logger for this agent. Handlers live on the root logger only (see
    _setup_global_logging) so each message is written once to the split files.
    """
    lg = logging.getLogger("multimodal-rest-agent")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    lg.propagate = True
    return lg


def _strip_livekit_console_handlers_from_root() -> None:
    """Remove dev/prod console handlers LiveKit adds so ERROR/tracebacks are not duplicated into a shell-redirected main log."""
    root = logging.getLogger()
    drop: list[logging.Handler] = []
    for h in list(root.handlers):
        if isinstance(h, logging.StreamHandler):
            stream = getattr(h, "stream", None)
            if stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
                drop.append(h)
        elif type(h).__name__ == "RichLoggingHandler":
            drop.append(h)
    for h in drop:
        root.removeHandler(h)


def _install_livekit_cli_logging_patch() -> None:
    """
    After livekit.agents.cli.cli._configure_logger runs, strip stdout/Rich handlers from root.
    Set MULTIMODAL_KEEP_AGENT_CONSOLE=1 to keep LiveKit's terminal output (errors will also print there).
    """
    if os.getenv("MULTIMODAL_KEEP_AGENT_CONSOLE", "").lower() in ("1", "true", "yes"):
        return
    try:
        from livekit.agents.cli import cli as lk_cli
    except Exception:
        return
    if getattr(lk_cli, "_multimodal_strip_console_installed", False):
        return
    _orig = lk_cli._configure_logger

    def _configure_logger_patched(c, log_level):
        _orig(c, log_level)
        _strip_livekit_console_handlers_from_root()

    lk_cli._configure_logger = _configure_logger_patched
    setattr(lk_cli, "_multimodal_strip_console_installed", True)

_setup_global_logging()
logger = logging.getLogger("multimodal-rest-agent")
logger = _setup_agent_logger()
_install_livekit_cli_logging_patch()

# 优先使用 OpenAI 的 STT/TTS（Whisper + TTS）；否则回退到 Google Cloud STT/TTS。
# 若使用无问芯穹等 OpenAI 兼容厂商，可设置：
#   OPENAI_API_KEY=你的API密钥
#   OPENAI_API_BASE=https://cloud.xxx.com/maas/v1  （若与 MULTIMODAL_API_BASE_URL 同源可共用）
_USE_OPENAI_VOICE = bool(os.getenv("OPENAI_API_KEY"))
_DEFAULT_DATASET_ROOT = Path(
    os.getenv("MULTIMODAL_IMAGE_ROOT", str(Path(__file__).resolve().parent / "dataset"))
).resolve()


def _env_float(name: str, default: float) -> float:
    """Read float env var safely; return default on invalid value."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("环境变量 %s=%r 不是合法浮点数，回退默认值 %s", name, raw, default)
        return default


def _env_int(name: str, default: int, min_value: int = 1) -> int:
    """Read int env var safely; clamp to min_value when needed."""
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


# 场景变化阈值（ffmpeg select(scene)）:
# - 越小越敏感：保存更多帧，信息更全，但会占用更多存储与多模态 token；
# - 越大越保守：只保留更明显变化，成本更低，但可能漏掉细节变化。
# 经验范围通常在 0.2 ~ 0.5 之间，默认 0.35。
_SCENE_THRESHOLD = _env_float("MULTIMODAL_SCENE_THRESHOLD", 0.35)

# 每轮请求最多注入多少张图给多模态模型（与 Q_n/ 内 agent_*.jpg 数量一致）。默认 10。
_MAX_IMAGES_PER_TURN = _env_int("MULTIMODAL_MAX_IMAGES_PER_TURN", 10, min_value=1)

# 单次用户请求截帧数量（与客户端 /source_burst 一致）
_BURST_FRAME_COUNT = _env_int("MULTIMODAL_BURST_FRAME_COUNT", 5, min_value=1)

# 限制把视频帧“转成 JPEG 并写入旁路缓冲”的频率（秒）。
# 你当前的目标是 file 模式下只做固定 clip 抽帧（默认 1fps），并且不再做 burst 对齐，
# 因此默认改为 1.0s（每秒最多 1 帧）以显著降低内存/CPU。
# 如需恢复更密的对齐缓存，可通过环境变量调小（例如 0.05～0.5）。
_FRAME_SUBMIT_INTERVAL_SEC = _env_float("MULTIMODAL_FRAME_SUBMIT_INTERVAL_SEC", 1.0)

_SYNC_MAX_DRIFT_US = _env_int("MULTIMODAL_SYNC_MAX_DRIFT_US", 250_000, min_value=1)
# 旁路 JPEG 缓冲保留窗口（秒）。
# 旧逻辑为 burst 对齐保留更长窗口；当前默认改为更小窗口以减少内存占用。
_SYNC_KEEP_TS_WINDOW_SEC = _env_float("MULTIMODAL_SYNC_KEEP_TS_WINDOW_SEC", 2.0)

_STREAM_METRICS_WINDOW_SEC = max(
    0.5, _env_float("MULTIMODAL_STREAM_INDEX_WINDOW_SEC", 1.0)
)

# 固定视频 clip 抽帧（用于 6~10s 视频：每秒一帧，落盘一次后复用）
_CLIP_FPS = max(0.1, _env_float("MULTIMODAL_CLIP_FPS", 1.0))
_CLIP_DEFAULT_MAX_SEC = _env_int("MULTIMODAL_CLIP_MAX_SECONDS", 10, min_value=1)
_CLIP_DIRNAME = (os.getenv("MULTIMODAL_CLIP_DIRNAME") or "clip").strip() or "clip"

# 丢弃异常小视频帧，避免落盘 8x8 等占位图导致多模态 API 400。
# 如确实需要处理小分辨率视频，可通过环境变量调低。
_MIN_FRAME_EDGE = _env_int("MULTIMODAL_MIN_FRAME_EDGE", 64, min_value=1)

# stream_index 文件在 _truncate_agent_log_files_on_new_process() 中已随主进程日志一并清空。

def _remove_handlers_pointing_to(path: Path) -> None:
    """
    防止其它模块/框架把日志写入同一个 metrics 文件，确保“只记录这些”。
    """
    abs_path = str(path.resolve())

    # 先处理 root
    root = logging.getLogger()
    for h in list(root.handlers):
        base = getattr(h, "baseFilename", None)
        if base and str(base) == abs_path:
            root.removeHandler(h)

    # 再处理已创建过的其它 logger
    for _, lg in logging.Logger.manager.loggerDict.items():
        if not isinstance(lg, logging.Logger):
            continue
        for h in list(lg.handlers):
            base = getattr(h, "baseFilename", None)
            if base and str(base) == abs_path:
                lg.removeHandler(h)


def _setup_stream_index_logger() -> logging.Logger:
    _remove_handlers_pointing_to(_STREAM_INDEX_LOG_PATH)
    lg = logging.getLogger("multimodal-rest-stream-index")
    lg.setLevel(logging.INFO)
    lg.propagate = False  # 防止把其它日志也带进来
    lg.handlers.clear()

    handler = RotatingFileHandler(
        _STREAM_INDEX_LOG_PATH,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setLevel(logging.INFO)
    # 该文件里只希望看到指标本身，所以只输出 message。
    handler.setFormatter(logging.Formatter("%(message)s"))
    lg.addHandler(handler)
    return lg


_stream_index_logger = _setup_stream_index_logger()


def _estimate_frame_bytes(frame: rtc.VideoFrame) -> int:
    """
    给“码率”提供一个稳定的估算来源：
    - 若 frame.data 可取到 nbytes/len，则用它
    - 否则回退到 RGBA 的 width*height*4（作为数量级估算）
    注意：这是“端到端收到帧的字节量估算”，不是编码器输出的精确码率。
    """
    data = getattr(frame, "data", None)
    if data is not None:
        try:
            nbytes = getattr(data, "nbytes", None)
            if nbytes is not None:
                return int(nbytes)
            return int(len(data))  # noqa: PLW2901
        except Exception:
            pass
    # fallback: assume RGBA
    return int(getattr(frame, "width", 0) * getattr(frame, "height", 0) * 4)


class _StreamIndexAggregator:
    def __init__(self, *, sid: str, source_name: str) -> None:
        self._sid = sid
        self._source_name = source_name
        self._lock = asyncio.Lock()
        self._reset(datetime.now(), time.monotonic())

    def _reset(self, wall_now: datetime, mono_now: float) -> None:
        self._window_start_wall = wall_now
        self._window_start_mono = mono_now
        self._frames = 0
        self._total_bytes = 0
        self._last_w = 0
        self._last_h = 0

    async def add_frame(self, frame: rtc.VideoFrame) -> None:
        async with self._lock:
            self._frames += 1
            self._total_bytes += _estimate_frame_bytes(frame)
            self._last_w = int(getattr(frame, "width", 0) or 0)
            self._last_h = int(getattr(frame, "height", 0) or 0)

            now_mono = time.monotonic()
            if (now_mono - self._window_start_mono) >= _STREAM_METRICS_WINDOW_SEC:
                await self._emit_locked(now_mono)

    async def flush(self) -> None:
        async with self._lock:
            # 不报空窗口，避免刷屏
            if self._frames <= 0:
                return
            now_mono = time.monotonic()
            await self._emit_locked(now_mono)

    async def _emit_locked(self, now_mono: float) -> None:
        elapsed_sec = max(1e-6, now_mono - self._window_start_mono)
        wall_end = datetime.now()
        fps_avg = self._frames / elapsed_sec
        bitrate_kbps = (self._total_bytes * 8) / elapsed_sec / 1000.0

        payload = {
            "sid": self._sid,
            "source": self._source_name,
            "window_sec": elapsed_sec,
            "window_start": self._window_start_wall.isoformat(timespec="milliseconds"),
            "window_end": wall_end.isoformat(timespec="milliseconds"),
            "fps_avg": fps_avg,
            "resolution": f"{self._last_w}x{self._last_h}",
            "bitrate_kbps_est": bitrate_kbps,
        }
        _stream_index_logger.info(json.dumps(payload, ensure_ascii=False))
        self._reset(wall_end, now_mono)


class _ClipFrameRecorder:
    """
    固定频率（默认 1fps）从 _FrameBuffer 的“最近一帧 JPEG”落盘到 videoN/clip/agent_00.jpg...
    - 只录一次：录完 duration_sec（或达到 max_sec）后停止
    - 后续用户提问只复用这些固定落盘图片，保证输入一致性
    """

    def __init__(self, *, clip_dir: Path, fps: float, max_sec: int) -> None:
        self._clip_dir = clip_dir
        self._fps = max(0.1, float(fps))
        self._max_sec = max(1, int(max_sec))
        self._task: asyncio.Task[None] | None = None
        self._stop_evt = asyncio.Event()
        self._done_evt = asyncio.Event()
        self._started = False
        self._duration_sec: int | None = None
        self._saved = 0
        self._lock = asyncio.Lock()

        # must be injected by caller: () -> bytes|None
        self._get_latest_jpeg = None

    @property
    def done_event(self) -> asyncio.Event:
        return self._done_evt

    @property
    def is_done(self) -> bool:
        return self._done_evt.is_set()

    @property
    def saved_count(self) -> int:
        return self._saved

    @property
    def duration_sec(self) -> int | None:
        return self._duration_sec

    async def start(self, *, duration_sec: int | None) -> None:
        async with self._lock:
            if self._started:
                return
            self._started = True
            self._duration_sec = int(duration_sec) if duration_sec and duration_sec > 0 else None
            self._clip_dir.mkdir(parents=True, exist_ok=True)
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._stop_evt.set()
        t = self._task
        if t is not None:
            with contextlib.suppress(Exception):
                await t

    def _target_frames(self) -> int:
        sec = self._duration_sec if self._duration_sec is not None else self._max_sec
        n = int(round(sec * self._fps))
        return max(1, n)

    async def _run(self) -> None:
        try:
            interval = 1.0 / self._fps
            target = self._target_frames()
            idx = 0
            loop = asyncio.get_running_loop()
            while (not self._stop_evt.is_set()) and idx < target:
                getter = self._get_latest_jpeg
                jpeg = getter() if callable(getter) else None
                if jpeg:
                    out_path = self._clip_dir / f"agent_{idx:02d}.jpg"

                    def _write_file() -> None:
                        out_path.write_bytes(jpeg)

                    await loop.run_in_executor(None, _write_file)
                    self._saved += 1
                    idx += 1
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("clip recorder failed: %s", self._clip_dir)
        finally:
            self._done_evt.set()


def _resolve_stt():
    if _USE_OPENAI_VOICE:
        try:
            from livekit.plugins import openai
            return openai.STT()
        except ImportError as e:
            raise ImportError(
                "OPENAI_API_KEY 已设置，但 livekit-plugins-openai 未安装。"
                "请执行: pip install livekit-plugins-openai"
            ) from e
    from livekit.plugins import google
    return google.STT()


def _resolve_tts():
    if _USE_OPENAI_VOICE:
        try:
            from livekit.plugins import openai
            return openai.TTS()
        except ImportError as e:
            raise ImportError(
                "OPENAI_API_KEY 已设置，但 livekit-plugins-openai 未安装。"
                "请执行: pip install livekit-plugins-openai"
            ) from e
    from livekit.plugins import google
    return google.TTS()


# 固定端口便于 watchdog 用 HTTP GET / 做存活探测（与随机端口二选一，见 .env 中 LIVEKIT_AGENT_HTTP_PORT）
_LIVEKIT_AGENT_HTTP_PORT = _env_int("LIVEKIT_AGENT_HTTP_PORT", 18089, min_value=1)
server = AgentServer(port=_LIVEKIT_AGENT_HTTP_PORT)


class FFmpegSceneFrameExtractor:
    """
    将实时视频帧喂给 ffmpeg，并仅在“画面变化明显”时落盘。

    实现策略：
    1) 先把 LiveKit 的 VideoFrame 转成 JPEG bytes（内存中完成）；
    2) 通过 image2pipe 持续写入 ffmpeg 的 stdin；
    3) 使用 ffmpeg 的 select(scene) 过滤器进行场景变化检测；
    4) 仅把通过阈值的帧保存为 scene_xxxxxx.jpg。
    """

    def __init__(
        self,
        out_dir: Path,
        scene_threshold: float = 0.35,
        submit_interval_sec: float = 0.5,
    ) -> None:
        self._out_dir = out_dir
        self._scene_threshold = scene_threshold
        self._submit_interval_sec = max(0.0, submit_interval_sec)
        self._proc: subprocess.Popen[bytes] | None = None
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=32)
        self._writer_task: asyncio.Task[None] | None = None
        self._dropped = 0
        self._frame_encode_error_count = 0
        self._running = False
        self._last_submit_ts = 0.0
        self._latest_jpeg: bytes | None = None
        self._latest_lock = threading.Lock()
        self._ts_lock = threading.Lock()
        # (webrtc_timestamp_us, receive_mono, jpeg_bytes)
        self._ts_jpegs: deque[tuple[int, float, bytes]] = deque()
        self._agent_snapshot_counter = 0

    def _next_agent_snapshot_name(self) -> str:
        self._agent_snapshot_counter += 1
        ts = datetime.now().strftime("%H%M%S_%f")
        return f"agent_{self._agent_snapshot_counter:06d}_{ts}.jpg"

    async def start(self) -> None:
        self._out_dir.mkdir(parents=True, exist_ok=True)
        # 关键过滤逻辑：
        # select=gt(scene\,threshold) 表示仅当当前帧与参考帧的差异分值 > threshold 时输出。
        # 注意这里的逗号必须转义，否则 ffmpeg 会把它当成过滤器参数分隔符。
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-i",
            "-",
            "-vf",
            f"select=gt(scene\\,{self._scene_threshold})",
            "-vsync",
            "vfr",
            "-q:v",
            "2",
            str(self._out_dir / "scene_%06d.jpg"),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._running = True
        self._writer_task = asyncio.create_task(self._writer_loop())
        logger.info("ffmpeg 场景抽帧已启动，输出目录: %s", self._out_dir)

    def submit_frame(self, frame, *, timestamp_us: int | None = None) -> None:  # noqa: ANN001
        if (not self._running) or self._proc is None or self._proc.stdin is None:
            return
        try:
            w = int(getattr(frame, "width", 0) or 0)
            h = int(getattr(frame, "height", 0) or 0)
        except Exception:
            w, h = 0, 0
        if w < _MIN_FRAME_EDGE or h < _MIN_FRAME_EDGE:
            return
        now = time.monotonic()
        if self._submit_interval_sec > 0 and (now - self._last_submit_ts) < self._submit_interval_sec:
            return
        self._last_submit_ts = now
        try:
            from PIL import Image

            # LiveKit 视频帧 -> JPEG bytes：
            # 这里统一压成 JPEG 后送进 ffmpeg，既能减少管道写入体积，也兼容 image2pipe/mjpeg 输入。
            import io

            # 当前 livekit.rtc.VideoFrame 不提供 to_ndarray()。
            # 兼容写法：先 convert 到 RGBA，再用原始 data 构造 PIL 图像。
            converted = frame
            if frame.type != rtc.VideoBufferType.RGBA:
                converted = frame.convert(rtc.VideoBufferType.RGBA)
            image = Image.frombytes(
                "RGBA",
                (frame.width, frame.height),
                bytes(converted.data),
            ).convert("RGB")

            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=85)
            jpeg_bytes = buf.getvalue()
            with self._latest_lock:
                self._latest_jpeg = jpeg_bytes
            if timestamp_us is not None:
                with self._ts_lock:
                    self._ts_jpegs.append((int(timestamp_us), now, jpeg_bytes))
                    cutoff = now - max(0.5, float(_SYNC_KEEP_TS_WINDOW_SEC))
                    while self._ts_jpegs and self._ts_jpegs[0][1] < cutoff:
                        self._ts_jpegs.popleft()
            self._queue.put_nowait(jpeg_bytes)
        except asyncio.QueueFull:
            self._dropped += 1
            if self._dropped % 20 == 0:
                logger.warning("ffmpeg 输入队列拥堵，累计丢帧=%d", self._dropped)
        except Exception:
            self._frame_encode_error_count += 1
            # 高频视频流下每帧都打 exception 会淹没关键日志，这里做节流打印。
            if self._frame_encode_error_count <= 3 or self._frame_encode_error_count % 100 == 0:
                logger.exception(
                    "submit frame to ffmpeg failed (count=%d)",
                    self._frame_encode_error_count,
                )

    async def _writer_loop(self) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        loop = asyncio.get_running_loop()
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                # stdin.write/flush 是阻塞调用，放到线程池避免卡住主事件循环。
                await loop.run_in_executor(None, self._proc.stdin.write, item)
                await loop.run_in_executor(None, self._proc.stdin.flush)
                self._queue.task_done()
        except Exception:
            logger.exception("ffmpeg writer loop failed")
        finally:
            with contextlib.suppress(Exception):
                self._proc.stdin.close()

    async def flush_pending(self, timeout_sec: float = 0.35) -> None:
        """
        尽量把队列里已接收的帧刷到 ffmpeg。
        在用户文本触发 LLM 前调用，可提升“文本与图片时序同步”。
        """
        if not self._running:
            return
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._queue.join(), timeout=timeout_sec)

    async def persist_latest_snapshot(self) -> str | None:
        """
        将最近一次收到的视频帧立即落盘，作为“用户文本时刻”的同步兜底图。
        这样即使 ffmpeg scene 检测没有命中，也能保证至少有一张最新图片可用。
        """
        with self._latest_lock:
            jpeg_bytes = self._latest_jpeg
        if not jpeg_bytes:
            return None

        path = self._out_dir / self._next_agent_snapshot_name()

        def _write_file() -> None:
            path.write_bytes(jpeg_bytes)

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _write_file)
        return str(path)

    async def persist_snapshot_near_timestamp_us(
        self,
        target_timestamp_us: int,
        *,
        max_drift_us: int = _SYNC_MAX_DRIFT_US,
    ) -> str | None:
        """
        保存与 target_timestamp_us 最接近的 WebRTC 帧（来自 VideoStream event.timestamp_us）。
        若缓存为空或最小偏差超过 max_drift_us，则返回 None。
        """
        target = int(target_timestamp_us)
        with self._ts_lock:
            items = list(self._ts_jpegs)
        if not items:
            return None

        best_ts = None
        best_jpeg = None
        best_diff = None
        for ts_us, _mono, jpeg in items:
            diff = abs(ts_us - target)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_ts = ts_us
                best_jpeg = jpeg

        if best_diff is None or best_jpeg is None or best_ts is None:
            return None
        if best_diff > int(max_drift_us):
            return None

        # Keep the filename scheme consistent with client source frames:
        # agent_<seq>_<HHMMSS_usec>.jpg
        path = self._out_dir / self._next_agent_snapshot_name()

        def _write_file() -> None:
            path.write_bytes(best_jpeg)

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, _write_file)
        return str(path)

    async def stop(self) -> None:
        self._running = False
        if self._writer_task is not None:
            with contextlib.suppress(Exception):
                self._queue.put_nowait(None)
            with contextlib.suppress(Exception):
                await self._writer_task

        if self._proc is not None:
            with contextlib.suppress(Exception):
                self._proc.wait(timeout=5)
            if self._proc.poll() is None:
                with contextlib.suppress(Exception):
                    self._proc.kill()
        logger.info("ffmpeg 场景抽帧已停止，输出目录: %s", self._out_dir)


class _MultimodalRestAgent(Agent):
    """
    未配置 AgentSession 的 `tts=` 时，部分管线仍会调用 `tts_node`；默认实现会直接 raise。
    覆盖为：无 TTS 时耗尽上游文本流（避免 tee 阻塞）、不产出音频帧。
    与 `session.output.set_audio_enabled(False)`、`RoomOptions(audio_output=False)` 互为双保险。
    """

    async def tts_node(
        self,
        text: AsyncIterable[str],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[rtc.AudioFrame, None]:
        activity = self._get_activity_or_raise()
        if activity.tts is not None:
            async for frame in Agent.default.tts_node(self, text, model_settings):
                yield frame
            return
        async for _ in text:
            pass


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    from providers.multimodal_llm import MultimodalRestLLM

    stt = _resolve_stt()
    # TTS 已关闭：不发起 OpenAI/Google TTS 请求，避免无效密钥导致会话因 401 关闭。
    # 需要语音时再取消下面一行注释，并恢复 AgentSession 的 tts= 参数。
    # tts = _resolve_tts()

    # 用于验证 livekit server 是否真的把视频帧送达给 agent。
    # 只在第一次收到视频帧时打印一次，避免刷屏。
    video_received = False
    default_video_sampler = VoiceActivityVideoSampler(speaking_fps=1.0, silent_fps=0.3)
    task_dir_name = (os.getenv("MULTIMODAL_RUN_ID") or "").strip() or datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    task_img_dir = _DEFAULT_DATASET_ROOT / task_dir_name

    # 把“当前任务的图片目录”写入环境变量，供 LLM 侧在同进程内读取。
    # 默认 dataset/<run_id>/；多图一轮为子目录 videoN/Q_m/（与 web /source_burst 一致；
    # source_00..、agent_00..、question_index.json、qa.json；全会话网络采样在任务根 network_trace.jsonl）。
    # 换本地视频时由浏览器调 /new_video_segment。
    os.environ["MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR"] = str(task_img_dir)
    os.environ["MULTIMODAL_CURRENT_TASK_IMG_DIR"] = str(task_img_dir)
    # 告诉 LLM 每轮最多注入几张图，避免一次性送图过多导致成本飙升。
    os.environ["MULTIMODAL_MAX_IMAGES_PER_TURN"] = str(_MAX_IMAGES_PER_TURN)

    # 将用户轮次与下一条 assistant 回复配对后落盘：round_dir → .../qa.json；suffix_part → qa_<suffix>.json；
    # videoN/clip（纯文本复用 clip）→ videoN/clip/qa.json（turns 数组按轮追加）。
    _qa_pending_lock = threading.Lock()
    _qa_pending_turns: deque[dict[str, Any]] = deque()

    def _is_video_clip_round_dir(rd: str) -> bool:
        """dataset/<run>/videoN/clip/ — 纯文本复用 clip 帧时的 qa 落盘目录。"""
        s = (rd or "").strip().replace("\\", "/")
        return bool(re.match(rf"^video\d+/{re.escape(_CLIP_DIRNAME)}$", s))

    def _write_qa_json(turn: dict[str, Any], assistant_reply: str) -> None:
        task_base = Path(turn["task_dir"])
        round_dir = (turn.get("round_dir") or "").strip()
        suffix = (turn.get("suffix_part") or "").strip()
        if round_dir and _is_video_clip_round_dir(round_dir):
            td = task_base / round_dir
            try:
                td.mkdir(parents=True, exist_ok=True)
            except Exception:
                logger.exception("qa mkdir failed: %s", td)
                return
            out_path = td / "qa.json"
            related_files: dict[str, Any] = {}
            try:
                for p in sorted(td.iterdir()):
                    if not p.is_file():
                        continue
                    name = p.name
                    if name.startswith("agent_") and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        stem = name.rsplit(".", 1)[0]
                        related_files[stem] = name
                    elif name.startswith("source_") and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        stem = name.rsplit(".", 1)[0]
                        related_files[stem] = name
            except Exception:
                logger.exception("qa list clip dir failed: %s", td)
            new_turn: dict[str, Any] = {
                "user_question": turn.get("user_text", ""),
                "assistant_reply": assistant_reply,
                "agent_frames_in_clip": _count_agent_jpegs_in_dir(td),
                "related_files": related_files,
                # trace 文件位于 videoN/network_trace.jsonl（与 clip 同级目录）
                "network_trace_file": "../network_trace.jsonl",
                "recorded_at": datetime.now().isoformat(timespec="seconds"),
            }
            turns: list[dict[str, Any]] = []
            if out_path.exists():
                try:
                    prev = json.loads(out_path.read_text(encoding="utf-8"))
                    if isinstance(prev, dict):
                        t = prev.get("turns")
                        if isinstance(t, list):
                            turns = [x for x in t if isinstance(x, dict)]
                        elif prev.get("user_question") is not None or prev.get("assistant_reply") is not None:
                            turns = [prev]
                except Exception:
                    logger.exception("qa read existing clip qa.json failed: %s", out_path)
            turns.append(new_turn)
            payload: dict[str, Any] = {
                "round_dir": round_dir,
                "network_trace_file": "../network_trace.jsonl",
                "turns": turns,
            }
        elif round_dir:
            td = task_base / round_dir
            try:
                td.mkdir(parents=True, exist_ok=True)
            except Exception:
                logger.exception("qa mkdir failed: %s", td)
                return
            out_path = td / "qa.json"
            agent_total = int(turn.get("agent_frames_total") or 0)
            agent_saved = int(turn.get("agent_frames_saved") or 0)

            # 支持“clip-only 问答”：前端不再上传/落盘 source_xx/agent_xx，也不再写 question_index.json。
            # 这种情况下 round_dir 是 videoN/Q_x，但送入 LLM 的图片来自 videoN/clip/。
            if agent_total <= 0 and agent_saved <= 0:
                payload = {
                    "round_dir": round_dir,
                    "user_question": turn.get("user_text", ""),
                    "assistant_reply": assistant_reply,
                    "images_source": "video_clip",
                    "clip_dir": f"../{_CLIP_DIRNAME}",
                    "network_trace_file": "../network_trace.jsonl",
                    "recorded_at": datetime.now().isoformat(timespec="seconds"),
                }
            else:
                # 兼容旧逻辑：source_burst / 对齐帧落盘
                n = int(turn.get("agent_frames_total") or turn.get("burst_frame_count") or _BURST_FRAME_COUNT)
                related: dict[str, Any] = {
                    "q_folder": round_dir,
                    "question_index": "question_index.json",
                }
                for i in range(n):
                    key = f"{i:02d}"
                    related[f"source_{key}"] = f"source_{key}.jpg"
                    related[f"agent_{key}"] = f"agent_{key}.jpg"
                payload = {
                    "round_dir": round_dir,
                    "user_question": turn.get("user_text", ""),
                    "assistant_reply": assistant_reply,
                    "agent_frames_saved": agent_saved,
                    "agent_frames_total": int(turn.get("agent_frames_total", n)),
                    "network_trace_file": "../network_trace.jsonl",
                    "related_files": related,
                    "recorded_at": datetime.now().isoformat(timespec="seconds"),
                }
        elif suffix:
            td = task_base
            try:
                td.mkdir(parents=True, exist_ok=True)
            except Exception:
                logger.exception("qa mkdir failed: %s", td)
                return
            out_path = td / f"qa_{suffix}.json"
            payload = {
                "suffix_part": suffix,
                "user_question": turn.get("user_text", ""),
                "assistant_reply": assistant_reply,
                "server_recv_ms": turn.get("server_recv_ms"),
                "agent_frame_saved": bool(turn.get("agent_frame_saved")),
                "related_files": {
                    "source_image": f"source_{suffix}.jpg",
                    "agent_image": f"agent_{suffix}.jpg",
                },
                # 兼容字段：该模式下 trace 位置不固定（通常不用）
                "network_trace_file": "network_trace.jsonl",
                "recorded_at": datetime.now().isoformat(timespec="seconds"),
            }
        else:
            return
        try:
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("[qa落盘] %s", out_path)
        except Exception:
            logger.exception("failed to write qa json: %s", out_path)

    class _FrameBuffer:
        def __init__(self, *, keep_window_sec: float, submit_interval_sec: float) -> None:
            self._keep_window_sec = max(0.5, float(keep_window_sec))
            self._submit_interval_sec = max(0.0, float(submit_interval_sec))
            self._last_submit_ts = 0.0
            self._ts_lock = threading.Lock()
            # (wallclock_ms, receive_mono, jpeg_bytes)
            self._jpegs: deque[tuple[int, float, bytes]] = deque()
            self._latest_jpeg: bytes | None = None
            self._latest_mono: float | None = None

        def submit_frame(self, frame: rtc.VideoFrame, *, timestamp_us: int | None) -> None:
            now = time.monotonic()
            if self._submit_interval_sec > 0 and (now - self._last_submit_ts) < self._submit_interval_sec:
                return
            self._last_submit_ts = now
            _ = timestamp_us  # unused: we align by wallclock_ms
            try:
                w0 = int(getattr(frame, "width", 0) or 0)
                h0 = int(getattr(frame, "height", 0) or 0)
            except Exception:
                w0, h0 = 0, 0
            if w0 < _MIN_FRAME_EDGE or h0 < _MIN_FRAME_EDGE:
                return
            try:
                from PIL import Image
                import io

                converted = frame
                if frame.type != rtc.VideoBufferType.RGBA:
                    converted = frame.convert(rtc.VideoBufferType.RGBA)
                image = Image.frombytes(
                    "RGBA",
                    (frame.width, frame.height),
                    bytes(converted.data),
                ).convert("RGB")

                buf = io.BytesIO()
                image.save(buf, format="JPEG", quality=85)
                jpeg_bytes = buf.getvalue()
                wall_ms = int(time.time() * 1000)
                with self._ts_lock:
                    # 保留 latest 用于 clip 录制（1fps 落盘），避免必须扫描 deque 才能取到最近帧
                    self._latest_jpeg = jpeg_bytes
                    self._latest_mono = now
                    self._jpegs.append((wall_ms, now, jpeg_bytes))
                    cutoff = now - self._keep_window_sec
                    while self._jpegs and self._jpegs[0][1] < cutoff:
                        self._jpegs.popleft()
            except Exception:
                logger.exception("buffer submit_frame encode failed")

        def reset_segment(self) -> None:
            """开始新视频段前清空缓存，避免复用上一段最后一帧造成 clip 首帧错位。"""
            with self._ts_lock:
                self._jpegs.clear()
                self._latest_jpeg = None
                self._latest_mono = None

        def latest_jpeg_after(self, mono_threshold: float) -> bytes | None:
            """只返回在 mono_threshold 之后收到的最新帧（用于 clip 首帧对齐）。"""
            with self._ts_lock:
                if self._latest_jpeg is None or self._latest_mono is None:
                    return None
                if self._latest_mono < mono_threshold:
                    return None
                return self._latest_jpeg

        def persist_near_server_recv_ms(
            self,
            *,
            target_server_recv_ms: int,
            out_path: Path,
            max_drift_ms: int,
        ) -> bool:
            target = int(target_server_recv_ms)
            with self._ts_lock:
                items = list(self._jpegs)
            if not items:
                return False
            best: tuple[int, float, bytes] | None = None
            best_diff: int | None = None
            for wall_ms, _mono, jpeg in items:
                diff = abs(int(wall_ms) - target)
                if best_diff is None or diff < best_diff:
                    best_diff = diff
                    best = (int(wall_ms), _mono, jpeg)
            if best is None or best_diff is None:
                return False
            if best_diff > int(max_drift_ms):
                return False
            try:
                out_path.write_bytes(best[2])
                return True
            except Exception:
                logger.exception("failed to write agent frame: %s", out_path)
                return False

    frame_buffer = _FrameBuffer(
        keep_window_sec=_SYNC_KEEP_TS_WINDOW_SEC,
        # 为了更容易命中“同一帧”，建议把 submit_interval 设小或 0（代价：CPU/IO 更高）
        submit_interval_sec=_FRAME_SUBMIT_INTERVAL_SEC,
    )

    # videoN 的 clip 录制器：每段视频只录一次，供后续多轮提问复用
    clip_recorders: dict[int, _ClipFrameRecorder] = {}
    current_video_seq: int | None = None

    def _video_seq_from_round_dir(round_dir: str) -> int | None:
        m = re.match(r"^video(\d+)(/|$)", (round_dir or "").strip())
        if not m:
            return None
        try:
            return int(m.group(1))
        except Exception:
            return None

    def _clip_dir_for_video_seq(video_seq: int) -> Path:
        return (task_img_dir / f"video{video_seq}" / _CLIP_DIRNAME).resolve()

    def _clip_has_any_frames(clip_dir: Path) -> bool:
        try:
            for p in clip_dir.iterdir():
                if p.is_file() and p.name.startswith("agent_") and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    return True
        except Exception:
            return False
        return False

    def _count_agent_jpegs_in_dir(d: Path) -> int:
        n = 0
        try:
            for p in d.iterdir():
                if p.is_file() and p.name.startswith("agent_") and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    n += 1
        except Exception:
            return 0
        return n

    def _find_latest_clip_dir() -> Path | None:
        """
        best-effort: 在当前 task_img_dir 下扫描 video*/clip，找到“最新一个”且含 agent_*.jpg 的目录。
        用于：即使 lk.control 丢失/重连，也能在本会话后续问题持续复用同一批 clip 帧。
        """
        try:
            best_seq = None
            best_dir: Path | None = None
            for p in task_img_dir.iterdir():
                if not p.is_dir():
                    continue
                m = re.match(r"^video(\d+)$", p.name)
                if not m:
                    continue
                try:
                    seq = int(m.group(1))
                except Exception:
                    continue
                cd = (p / _CLIP_DIRNAME).resolve()
                if cd.exists() and _clip_has_any_frames(cd):
                    if best_seq is None or seq > best_seq:
                        best_seq = seq
                        best_dir = cd
            return best_dir
        except Exception:
            return None

    def _frame_buffer_get_latest_jpeg() -> bytes | None:
        # 取“最近一帧 JPEG”作为 1fps 固定抽帧来源
        with frame_buffer._ts_lock:  # noqa: SLF001
            return frame_buffer._latest_jpeg  # noqa: SLF001

    async def _ensure_clip_recording_started(video_seq: int, *, duration_sec: int | None) -> _ClipFrameRecorder:
        rec = clip_recorders.get(video_seq)
        if rec is None:
            rec = _ClipFrameRecorder(
                clip_dir=_clip_dir_for_video_seq(video_seq),
                fps=_CLIP_FPS,
                max_sec=_CLIP_DEFAULT_MAX_SEC,
            )
            clip_recorders[video_seq] = rec
        # 关键：clip 录制应只使用“本段开始后”收到的帧，避免首帧被上一段尾帧污染
        start_mono = time.monotonic()
        rec._get_latest_jpeg = (  # type: ignore[assignment]
            lambda sm=start_mono: frame_buffer.latest_jpeg_after(sm)
        )
        await rec.start(duration_sec=duration_sec)
        return rec

    # 仅用于控制：客户端在本地视频开始/结束时发送 lk.control JSON，不触发 LLM
    def _lk_control_text_handler(text_reader, participant_identity: str) -> None:
        async def _process() -> None:
            try:
                raw = (await text_reader.read_all()).strip()
                if not raw:
                    return
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    return
                t = str(payload.get("type") or "").strip()
                if t == "video_clip_start":
                    vs = payload.get("video_seq")
                    if not isinstance(vs, int):
                        return
                    nonlocal current_video_seq
                    current_video_seq = vs
                    # 新段开始：先清空帧缓存，避免 clip 首帧错位为上一段最后一帧
                    frame_buffer.reset_segment()
                    dur = payload.get("duration_sec")
                    duration_sec = int(dur) if isinstance(dur, (int, float)) else None
                    rec = await _ensure_clip_recording_started(vs, duration_sec=duration_sec)
                    # 关键：即使后续 lk.chat 没带 round_dir（比如前端不再发 /source_burst），
                    # 也要让 LLM 能从 clip 目录注入固定落盘帧。
                    os.environ["MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR"] = str(_clip_dir_for_video_seq(vs))
                    logger.info(
                        "[clip] start video%d duration=%s fps=%.2f dir=%s",
                        vs,
                        duration_sec,
                        _CLIP_FPS,
                        _clip_dir_for_video_seq(vs),
                    )
                    _ = rec
                elif t == "video_clip_end":
                    vs = payload.get("video_seq")
                    if not isinstance(vs, int):
                        return
                    rec = clip_recorders.get(vs)
                    if rec is not None and not rec.is_done:
                        await rec.stop()
                    # end 时也维持指向 clip（方便“播完后继续问”）
                    os.environ["MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR"] = str(_clip_dir_for_video_seq(vs))
                    logger.info(
                        "[clip] end video%d saved=%d dir=%s",
                        vs,
                        rec.saved_count if rec else 0,
                        _clip_dir_for_video_seq(vs),
                    )
            except Exception:
                logger.exception("failed to handle lk.control text stream")

        asyncio.create_task(_process())
    extra_video_tasks: dict[str, asyncio.Task[None]] = {}
    stats_tasks: dict[str, asyncio.Task[None]] = {}
    stats_aggs: dict[str, _StreamIndexAggregator] = {}

    async def _consume_video_stats(track: rtc.Track, source_name: str, sid: str) -> None:
        """
        纯统计使用：对每个订阅到的视频 track 逐帧计数，按固定窗口输出 FPS/分辨率/码率估算。
        """
        try:
            stream = rtc.VideoStream.from_track(track=track)
            async for ev in stream:
                frame = ev.frame
                agg = stats_aggs.get(sid)
                if agg is None:
                    continue
                await agg.add_frame(frame)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "旁路视频统计失败: source=%s sid=%s",
                source_name,
                sid,
            )

    async def _consume_video_track(track: rtc.Track, source_name: str) -> None:
        try:
            stream = rtc.VideoStream.from_track(track=track)
            async for ev in stream:
                frame_buffer.submit_frame(ev.frame, timestamp_us=getattr(ev, "timestamp_us", None))
        except Exception:
            logger.exception("旁路视频取帧失败: source=%s track=%s", source_name, getattr(track, "sid", "?"))

    def _on_track_subscribed(track: Any, publication: Any, participant: Any) -> None:
        # RoomIO 默认视频输入只接收 CAMERA/SCREENSHARE。
        # 对 SOURCE_UNKNOWN（常见于串流视频）增加旁路抓帧，保证也能抽帧。
        try:
            if not isinstance(track, rtc.RemoteVideoTrack):
                return
            source = getattr(publication, "source", None)
            source_name = rtc.TrackSource.Name(source) if source is not None else "SOURCE_UNKNOWN"
            sid = getattr(track, "sid", None) or f"track-{id(track)}"

            # 对所有订阅到的视频 track 都开启统计。
            if sid not in stats_aggs:
                stats_aggs[sid] = _StreamIndexAggregator(sid=sid, source_name=source_name)
            if sid not in stats_tasks or stats_tasks[sid].done():
                stats_tasks[sid] = asyncio.create_task(_consume_video_stats(track, source_name, sid))

            if sid in extra_video_tasks and not extra_video_tasks[sid].done():
                return
            # 用于“按 client 对齐键取同一帧”的缓存：对所有视频源都启用
            extra_video_tasks[sid] = asyncio.create_task(_consume_video_track(track, source_name))
        except Exception:
            logger.exception("track_subscribed 回调异常")

    ctx.room.on("track_subscribed", _on_track_subscribed)

    def _log_once_video_sampler(frame, session_) -> bool:  # noqa: ANN001
        nonlocal video_received
        if not video_received:
            logger.info("【收到livekit server视频】")
            video_received = True
        return default_video_sampler(frame, session_)

    session = AgentSession(
        vad=silero.VAD.load(),
        stt=stt,
        llm=MultimodalRestLLM(),
        # tts=tts,  # 与上方 _resolve_tts 一并启用
        # 通过 sampler hook 来确认我们确实收到过 rtc.VideoFrame
        video_sampler=_log_once_video_sampler,
    )
    # 未配置 TTS 时必须关闭语音输出，否则生成回复仍会走 _tts_inference_task 并触发
    # RuntimeError: tts_node called but no TTS node is available
    session.output.set_audio_enabled(False)

    agent = _MultimodalRestAgent(
        instructions=(
            "You are a multimodal assistant: you understand the user's speech and text."
            " This stack uses a REST multimodal API—mostly text in chat; when images are "
            "injected for a turn, use them to answer visual questions."
            "\n\nReply in clear, natural English. For multiple-choice or explanation tasks, give "
            "enough reasoning: cite what you see in the frames, rule out alternatives when relevant, "
            "and note uncertainty. Avoid one-word answers unless the user asks for brevity only."
        ),
    )

    def _extract_text_from_item(item: object) -> str | None:
        """
        Best-effort extraction for ChatMessage-like objects.
        text_content is preferred; fall back to joining string parts from content.
        """
        if hasattr(item, "text_content"):
            try:
                return getattr(item, "text_content")
            except Exception:
                return None
        content = getattr(item, "content", None)
        if isinstance(content, list):
            parts = [c for c in content if isinstance(c, str)]
            return "\n".join(parts) if parts else None
        return None

    def _on_conversation_item_added(ev: ConversationItemAddedEvent) -> None:
        item = ev.item
        role = getattr(item, "role", None)
        text = _extract_text_from_item(item)

        if logger.isEnabledFor(logging.DEBUG) and role:
            logger.debug(
                "[conversation_item_added] role=%r text=%r", role, (text or "")[:500]
            )

        if role == "assistant" and text and text.strip():
            reply_text = text.strip()
            logger.info("[模型回复] %s", reply_text)

            with _qa_pending_lock:
                turn_for_qa: dict[str, Any] | None = (
                    _qa_pending_turns.popleft() if _qa_pending_turns else None
                )
            if turn_for_qa is not None:
                _write_qa_json(turn_for_qa, reply_text)

            # Push LLM reply back to the web client via LiveKit text topic.
            async def _safe_send() -> None:
                try:
                    await ctx.room.local_participant.send_text(reply_text, topic="lk.chat")
                except Exception:
                    logger.exception("failed to send assistant reply via lk.chat")

            asyncio.create_task(_safe_send())

    def _on_user_input_transcribed(ev: UserInputTranscribedEvent) -> None:
        """STT 终稿：与 conversation 里的 user 消息通常同内容，用此保证语音会话也能看到用户说了什么。"""
        if not ev.is_final:
            return
        t = (ev.transcript or "").strip()
        if t:
            logger.info("[用户输入] %s", t)

    session.on("conversation_item_added", _on_conversation_item_added)
    session.on("user_input_transcribed", _on_user_input_transcribed)

    # Receive arbitrary client chat text sent with topic="lk.chat" and feed it to LLM.
    # Note: RTC text stream handlers are synchronous; we spawn an async task.
    def _lk_chat_text_handler(text_reader, participant_identity: str) -> None:
        async def _process() -> None:
            try:
                raw = (await text_reader.read_all()).strip()
                if not raw:
                    return
                user_text = raw
                suffix_part: str | None = None
                server_recv_ms: int | None = None
                round_dir: str | None = None
                frames_payload: list[dict[str, int]] = []
                try:
                    payload = json.loads(raw)
                    if isinstance(payload, dict):
                        maybe_text = payload.get("text")
                        if isinstance(maybe_text, str) and maybe_text.strip():
                            user_text = maybe_text.strip()
                        if isinstance(payload.get("suffix_part"), str) and payload["suffix_part"].strip():
                            suffix_part = payload["suffix_part"].strip()
                        if isinstance(payload.get("server_recv_ms"), int):
                            server_recv_ms = int(payload["server_recv_ms"])
                        rd = payload.get("round_dir")
                        if isinstance(rd, str) and rd.strip():
                            round_dir = rd.strip()
                        fp = payload.get("frames")
                        if isinstance(fp, list):
                            for fr in fp:
                                if not isinstance(fr, dict):
                                    continue
                                sms = fr.get("server_recv_ms")
                                if not isinstance(sms, int):
                                    continue
                                slot = fr.get("slot")
                                si: int | None = None
                                if isinstance(slot, int):
                                    si = slot
                                elif isinstance(slot, str) and slot.strip().isdigit():
                                    si = int(slot.strip())
                                if si is not None:
                                    frames_payload.append({"slot": si, "server_recv_ms": sms})
                except Exception:
                    pass

                frames_payload.sort(key=lambda x: x["slot"])

                logger.info("[用户输入] %s (lk.chat from=%s)", user_text, participant_identity)

                # 与 round_dir 对齐的 video 序号（供后续 burst 对齐与 clip 等待逻辑共用）
                video_seq_for_round = _video_seq_from_round_dir(round_dir) if round_dir else None

                # 目标：同一视频段内用户问多少次，都注入同一批 clip/ 帧（按 agent_00.. 顺序，最多 limit 张）。
                # 若已指向 clip 且仍存在，保持不变；否则尝试指向当前/最新 clip；都不满足再回退 task 根目录。
                cur_dir = os.getenv("MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR", "").strip()
                cur_path = Path(cur_dir) if cur_dir else None
                if not (cur_path and cur_path.exists() and cur_path.name == _CLIP_DIRNAME and _clip_has_any_frames(cur_path)):
                    chosen_clip: Path | None = None
                    prefer_video_seq = video_seq_for_round if video_seq_for_round is not None else current_video_seq
                    if prefer_video_seq is not None:
                        cd = _clip_dir_for_video_seq(prefer_video_seq)
                        if cd.exists() and _clip_has_any_frames(cd):
                            chosen_clip = cd
                    if chosen_clip is None:
                        chosen_clip = _find_latest_clip_dir()
                    if chosen_clip is not None:
                        os.environ["MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR"] = str(chosen_clip)
                    else:
                        os.environ["MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR"] = str(task_img_dir.resolve())

                inj_src = Path(
                    (os.getenv("MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR") or "").strip() or str(task_img_dir.resolve())
                ).resolve()
                n_agent_jpg = _count_agent_jpegs_in_dir(inj_src)
                if inj_src.name == _CLIP_DIRNAME and n_agent_jpg > 0:
                    logger.info(
                        "[lk.chat] 送 LLM：已注入 clip，目录=%s，共 %d 张 agent_*.jpg（API 最多送 %d 张）",
                        inj_src,
                        n_agent_jpg,
                        _MAX_IMAGES_PER_TURN,
                    )
                elif n_agent_jpg > 0:
                    logger.info(
                        "[lk.chat] 送 LLM：已注入图片，目录=%s，共 %d 张 agent_*.jpg（API 最多送 %d 张）",
                        inj_src,
                        n_agent_jpg,
                        _MAX_IMAGES_PER_TURN,
                    )
                else:
                    logger.warning(
                        "[lk.chat] 送 LLM：未注入图片（目录 %s 内无 agent_*.jpg）",
                        inj_src,
                    )

                agent_saved_count = 0
                if round_dir and frames_payload:
                    ex_dir = (task_img_dir / round_dir).resolve()
                    try:
                        ex_dir.relative_to(task_img_dir.resolve())
                    except ValueError:
                        logger.warning("[lk.chat] round_dir 非法，已跳过对齐帧: %s", round_dir)
                        round_dir = None
                        frames_payload = []
                    else:
                        ex_dir.mkdir(parents=True, exist_ok=True)
                        for fr in frames_payload:
                            out_path = ex_dir / f"agent_{fr['slot']:02d}.jpg"
                            ok = frame_buffer.persist_near_server_recv_ms(
                                target_server_recv_ms=fr["server_recv_ms"],
                                out_path=out_path,
                                max_drift_ms=750,
                            )
                            if ok:
                                agent_saved_count += 1
                                logger.info(
                                    "[agent对齐帧] round=%s slot=%02d server_recv_ms=%s saved=%s",
                                    round_dir,
                                    fr["slot"],
                                    fr["server_recv_ms"],
                                    out_path,
                                )
                            else:
                                logger.info(
                                    "[agent对齐帧] round=%s slot=%02d server_recv_ms=%s miss(no buffer or drift too large)",
                                    round_dir,
                                    fr["slot"],
                                    fr["server_recv_ms"],
                                )
                        # 若 clip 已存在则保持指向 clip（保证一致性）；否则回退到本轮对齐帧目录 ex_dir
                        if video_seq_for_round is None:
                            os.environ["MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR"] = str(ex_dir)
                        else:
                            clip_dir = _clip_dir_for_video_seq(video_seq_for_round)
                            if not (clip_dir.exists() and _clip_has_any_frames(clip_dir)):
                                os.environ["MULTIMODAL_CURRENT_TASK_SOURCE_IMG_DIR"] = str(ex_dir)
                elif server_recv_ms is not None and suffix_part:
                    out_path = task_img_dir / f"agent_{suffix_part}.jpg"
                    ok = frame_buffer.persist_near_server_recv_ms(
                        target_server_recv_ms=server_recv_ms,
                        out_path=out_path,
                        max_drift_ms=750,
                    )
                    agent_saved_count = 1 if ok else 0
                    if ok:
                        logger.info("[agent对齐帧] suffix=%s server_recv_ms=%s saved=%s", suffix_part, server_recv_ms, out_path)
                    else:
                        logger.info("[agent对齐帧] suffix=%s server_recv_ms=%s miss(no buffer or drift too large)", suffix_part, server_recv_ms)

                # 若 clip 正在录制且用户已开始提问：尽量等 clip 录完再喂给 LLM，保证“每次提问图片输入一致”
                if video_seq_for_round is not None:
                    rec = clip_recorders.get(video_seq_for_round)
                    if rec is not None and not rec.is_done:
                        wait_sec = float(_CLIP_DEFAULT_MAX_SEC) + 2.0
                        if rec.duration_sec is not None:
                            wait_sec = float(rec.duration_sec) + 2.0
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(rec.done_event.wait(), timeout=wait_sec)

                if round_dir:
                    with _qa_pending_lock:
                        _qa_pending_turns.append(
                            {
                                "round_dir": round_dir,
                                "user_text": user_text,
                                "task_dir": str(task_img_dir),
                                "agent_frames_saved": agent_saved_count,
                                "agent_frames_total": len(frames_payload),
                                "burst_frame_count": _BURST_FRAME_COUNT,
                            }
                        )
                elif suffix_part:
                    with _qa_pending_lock:
                        _qa_pending_turns.append(
                            {
                                "suffix_part": suffix_part,
                                "user_text": user_text,
                                "server_recv_ms": server_recv_ms,
                                "task_dir": str(task_img_dir),
                                "agent_frame_saved": agent_saved_count > 0,
                            }
                        )
                else:
                    # 纯文本 lk.chat + 注入 videoN/clip（无 round_dir / suffix_part）：配对 assistant 后落盘 videoN/clip/qa.json
                    rel_clip: str | None = None
                    try:
                        inj_r = inj_src.resolve()
                        task_r = task_img_dir.resolve()
                        rel = inj_r.relative_to(task_r)
                        if len(rel.parts) == 2:
                            p0, p1 = rel.parts[0], rel.parts[1]
                            if re.match(r"^video\d+$", p0) and p1 == _CLIP_DIRNAME:
                                rel_clip = str(rel).replace("\\", "/")
                    except (ValueError, OSError):
                        pass
                    if rel_clip:
                        with _qa_pending_lock:
                            _qa_pending_turns.append(
                                {
                                    "round_dir": rel_clip,
                                    "user_text": user_text,
                                    "task_dir": str(task_img_dir),
                                }
                            )

                await session.interrupt()
                await session.generate_reply(user_input=user_text)
            except Exception:
                logger.exception("failed to handle lk.chat text stream")

        asyncio.create_task(_process())

    # Replace handler if this process is re-used for multiple jobs.
    try:
        ctx.room.unregister_text_stream_handler("lk.chat")
    except Exception:
        pass
    ctx.room.register_text_stream_handler("lk.chat", _lk_chat_text_handler)

    # Control channel (do not feed LLM)
    try:
        ctx.room.unregister_text_stream_handler("lk.control")
    except Exception:
        pass
    ctx.room.register_text_stream_handler("lk.control", _lk_control_text_handler)

    try:
        await session.start(
            agent=agent,
            room=ctx.room,
            room_options=room_io.RoomOptions(
                video_input=True,
                # 与未配置 TTS 一致：RoomIO 不要创建发布麦克风流，否则仍会走 TTS 推理
                audio_output=False,
            ),
        )
        # start 后再次关闭语音输出（防止 RoomIO 以外逻辑改状态）
        session.output.set_audio_enabled(False)

        await session.generate_reply(
            instructions=(
                "Introduce yourself in one or two short sentences and ask what the user "
                "would like to talk about today."
            ),
        )

        # 关键：保持 entrypoint 存活到房间断开，避免 finally 提前触发导致抽帧被过早停止。
        disconnected_fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        def _on_conn_state_changed(state) -> None:  # noqa: ANN001
            if state == rtc.ConnectionState.CONN_DISCONNECTED and not disconnected_fut.done():
                disconnected_fut.set_result(None)

        ctx.room.on("connection_state_changed", _on_conn_state_changed)
        try:
            if ctx.room.isconnected():
                await disconnected_fut
        finally:
            ctx.room.off("connection_state_changed", _on_conn_state_changed)
    finally:
        ctx.room.off("track_subscribed", _on_track_subscribed)
        for task in extra_video_tasks.values():
            task.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*extra_video_tasks.values(), return_exceptions=True)
        for task in stats_tasks.values():
            task.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*stats_tasks.values(), return_exceptions=True)
        # 输出最后一段窗口（即使不是完整窗口）
        for agg in stats_aggs.values():
            with contextlib.suppress(Exception):
                await agg.flush()
        # no-op


if __name__ == "__main__":
    cli.run_app(server)
