from __future__ import annotations

import json
import os
from datetime import datetime
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import time
import base64

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[misc, assignment]

_ROOT_DIR = Path(__file__).resolve().parent
if load_dotenv is not None:
    load_dotenv(_ROOT_DIR / ".env")

def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# 单次对话截帧张数（默认 5；/burst_config 与 /source_burst 使用同一值）
_BURST_N = max(1, _env_int("MULTIMODAL_BURST_FRAME_COUNT", 5))
_BURST_MAX = max(_BURST_N, max(1, _env_int("MULTIMODAL_BURST_MAX_FRAMES", 32)))
# 落盘每张 source 之间休眠，使 server_recv_ms 错开，便于 agent 侧帧缓冲对齐
_BURST_STAGGER_SEC = max(0.0, _env_float("MULTIMODAL_BURST_STAGGER_SEC", 0.05))
# 0 = 仅按「新视频段」（/new_video_segment 或客户端换片）分文件夹；>0 时每 N 个问题自动新开 video 并重置 Q_1
_QUESTIONS_PER_VIDEO_SEGMENT = max(0, _env_int("MULTIMODAL_QUESTIONS_PER_VIDEO_SEGMENT", 0))


class _AppState:
    def __init__(self) -> None:
        self.run_id = (os.getenv("MULTIMODAL_RUN_ID") or "").strip() or datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
        self.dataset_root = Path(os.getenv("MULTIMODAL_IMAGE_ROOT", _ROOT_DIR / "dataset")).resolve()
        self.task_dir = (self.dataset_root / self.run_id).resolve()
        self.task_dir.mkdir(parents=True, exist_ok=True)
        self.counter = 0
        # 单次连接内：dataset/<run_id>/video1/Q_1 …；换片或每 N 题后递增 video 并重置 Q
        self.video_seq = 1
        self.q_seq = 0
        self.questions_in_segment = 0

    def new_video_segment(self) -> None:
        """新一段视频（或新本地文件）：video2/Q_1、video3/Q_1 …"""
        self.video_seq += 1
        self.q_seq = 0
        self.questions_in_segment = 0

    def next_q_dir(self) -> str:
        """本轮目录：videoN/Q_m（内含 source_00..、agent_00..、question_index.json、qa.json）"""
        max_q = _QUESTIONS_PER_VIDEO_SEGMENT
        if max_q > 0 and self.questions_in_segment >= max_q:
            self.video_seq += 1
            self.q_seq = 0
            self.questions_in_segment = 0
        self.q_seq += 1
        self.questions_in_segment += 1
        return f"video{self.video_seq}/Q_{self.q_seq}"

    def next_source(self, suffix: str = ".jpg") -> tuple[Path, str, str]:
        self.counter += 1
        ts = datetime.now().strftime("%H%M%S_%f")
        suffix_part = f"{self.counter:06d}_{ts}"
        return (self.task_dir / f"source_{suffix_part}{suffix}", suffix_part, self.run_id)

    def trace_path_for_video_seq(self, video_seq: int | None) -> Path:
        """
        需求：每个 videoN 目录保存该视频播放期的 network trace。
        - video_seq=None 时回退到当前 _STATE.video_seq
        - 输出：dataset/<run_id>/videoN/network_trace.jsonl
        """
        vs = self.video_seq if video_seq is None else int(video_seq)
        if vs < 1:
            vs = 1
        d = (self.task_dir / f"video{vs}").resolve()
        d.mkdir(parents=True, exist_ok=True)
        return (d / "network_trace.jsonl").resolve()


_STATE = _AppState()


class Handler(SimpleHTTPRequestHandler):
    # Serve files from livekit folder
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(_ROOT_DIR), **kwargs)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "service": "web_server", "run_id": _STATE.run_id},
            )
            return
        if path == "/burst_config":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "burst_frame_count": _BURST_N,
                    "burst_max_frames": _BURST_MAX,
                    "burst_stagger_sec": _BURST_STAGGER_SEC,
                    "run_id": _STATE.run_id,
                    "questions_per_video_segment": _QUESTIONS_PER_VIDEO_SEGMENT,
                    "video_seq": _STATE.video_seq,
                },
            )
            return
        if path == "/new_video_segment":
            _STATE.new_video_segment()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "run_id": _STATE.run_id,
                    "video_seq": _STATE.video_seq,
                },
            )
            return
        if path == "/client_metrics":
            # 客户端为了调试会周期性上报统计（用 querystring），服务端不需要落盘时直接吞掉。
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        super().do_GET()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path not in ("/source_frame", "/source_burst", "/network_trace_batch", "/new_video_segment"):
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
            return

        if path == "/new_video_segment":
            cl = self.headers.get("Content-Length")
            if cl:
                try:
                    nb = int(cl)
                    if nb > 0:
                        self.rfile.read(nb)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"})
                    return
            _STATE.new_video_segment()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "run_id": _STATE.run_id,
                    "video_seq": _STATE.video_seq,
                },
            )
            return

        length = self.headers.get("Content-Length")
        if not length:
            self._send_json(HTTPStatus.LENGTH_REQUIRED, {"ok": False, "error": "missing Content-Length"})
            return
        try:
            n = int(length)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid Content-Length"})
            return
        if n <= 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "empty body"})
            return

        # Support 2 formats:
        # 1) image/jpeg binary body
        # 2) JSON: { "image_base64": "...", "mime": "image/jpeg" }
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        body = self.rfile.read(n)

        try:
            if path == "/network_trace_batch":
                if content_type != "application/json":
                    self._send_json(
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        {"ok": False, "error": f"unsupported content-type: {content_type or '(empty)'}"},
                    )
                    return
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("payload must be object")
                samples = payload.get("samples")
                if not isinstance(samples, list) or not samples:
                    raise ValueError("samples must be a non-empty list")
                vs_raw = payload.get("video_seq")
                video_seq: int | None = None
                if isinstance(vs_raw, int):
                    video_seq = vs_raw
                elif isinstance(vs_raw, float):
                    video_seq = int(vs_raw)
                out_path = _STATE.trace_path_for_video_seq(video_seq)
                try:
                    out_path.relative_to(_STATE.task_dir.resolve())
                except ValueError:
                    raise ValueError("invalid trace path") from None
                lines: list[str] = []
                for i, s in enumerate(samples):
                    if not isinstance(s, dict):
                        raise ValueError(f"samples[{i}] must be object")
                    row = dict(s)
                    row["run_id"] = _STATE.run_id
                    # 标记该条 trace 归属的视频段，便于后处理
                    row["video_seq"] = int(video_seq if video_seq is not None else _STATE.video_seq)
                    lines.append(json.dumps(row, ensure_ascii=False))
                with out_path.open("a", encoding="utf-8") as f:
                    for line in lines:
                        f.write(line + "\n")
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "run_id": _STATE.run_id,
                        "trace_path": str(out_path),
                        "appended": len(lines),
                    },
                )
                return

            if path == "/source_burst":
                if content_type != "application/json":
                    self._send_json(
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        {"ok": False, "error": f"unsupported content-type: {content_type or '(empty)'}"},
                    )
                    return
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("payload must be object")
                images = payload.get("images_base64")
                if not isinstance(images, list) or len(images) < 1:
                    raise ValueError(
                        f"images_base64 must be a non-empty list (max {_BURST_MAX} frames)"
                    )
                if len(images) > _BURST_MAX:
                    raise ValueError(f"too many frames: {len(images)} (max {_BURST_MAX})")
                n_frames = len(images)
                round_dir = _STATE.next_q_dir()
                burst_dir = (_STATE.task_dir / round_dir).resolve()
                burst_dir.mkdir(parents=True, exist_ok=True)
                frames_out: list[dict[str, Any]] = []
                for i, b64 in enumerate(images):
                    if not isinstance(b64, str) or not b64.strip():
                        raise ValueError(f"invalid base64 at index {i}")
                    if i > 0 and _BURST_STAGGER_SEC > 0:
                        time.sleep(_BURST_STAGGER_SEC)
                    server_recv_ms = int(time.time() * 1000)
                    raw_img = base64.b64decode(b64)
                    slot_name = f"{i:02d}"
                    fname = f"source_{slot_name}.jpg"
                    out_file = burst_dir / fname
                    out_file.write_bytes(raw_img)
                    frames_out.append(
                        {
                            "slot": i,
                            "server_recv_ms": server_recv_ms,
                            "basename": fname,
                            "source_path": str(out_file),
                        }
                    )
                q_idx: dict[str, Any] = {
                    "round_dir": round_dir,
                    "run_id": _STATE.run_id,
                    "server_recv_ms_first": frames_out[0]["server_recv_ms"],
                    "server_recv_ms_last": frames_out[-1]["server_recv_ms"],
                    "recorded_at": datetime.now().isoformat(timespec="milliseconds"),
                    "network_trace_file": "network_trace.jsonl",
                }
                q_client_iso = payload.get("question_client_ts_iso")
                if isinstance(q_client_iso, str) and q_client_iso.strip():
                    q_idx["question_client_ts_iso"] = q_client_iso.strip()
                q_perf = payload.get("question_client_perf_ms")
                if q_perf is not None:
                    try:
                        q_idx["question_client_perf_ms"] = float(q_perf)
                    except (TypeError, ValueError):
                        pass
                (burst_dir / "question_index.json").write_text(
                    json.dumps(q_idx, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "run_id": _STATE.run_id,
                        "round_dir": round_dir,
                        "burst_frame_count": n_frames,
                        "frames": frames_out,
                    },
                )
                return

            if content_type in ("image/jpeg", "image/jpg"):
                server_recv_ms = int(time.time() * 1000)
                source_path, suffix_part, run_id = _STATE.next_source(".jpg")
                source_path.write_bytes(body)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "run_id": run_id,
                        "suffix_part": suffix_part,
                        "server_recv_ms": server_recv_ms,
                        "source_path": str(source_path),
                    },
                )
                return

            if content_type == "application/json":
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("payload must be object")
                b64 = payload.get("image_base64")
                if not isinstance(b64, str) or not b64.strip():
                    raise ValueError("missing image_base64")
                mime = payload.get("mime") if isinstance(payload.get("mime"), str) else "image/jpeg"
                if mime not in ("image/jpeg", "image/jpg"):
                    raise ValueError("unsupported mime")
                img = base64.b64decode(b64)
                server_recv_ms = int(time.time() * 1000)
                source_path, suffix_part, run_id = _STATE.next_source(".jpg")
                source_path.write_bytes(img)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "run_id": run_id,
                        "suffix_part": suffix_part,
                        "server_recv_ms": server_recv_ms,
                        "source_path": str(source_path),
                    },
                )
                return

            self._send_json(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                {"ok": False, "error": f"unsupported content-type: {content_type or '(empty)'}"},
            )
        except Exception as e:
            err = str(e)
            if path == "/source_burst":
                print(f"[web] POST /source_burst 400: {err}", flush=True)
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": err})


def main() -> None:
    host = os.getenv("HTTP_HOST", "0.0.0.0")
    port = _env_int("HTTP_PORT", 8000)
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"[web] serving {str(_ROOT_DIR)} on http://{host}:{port} run_id={_STATE.run_id}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()

