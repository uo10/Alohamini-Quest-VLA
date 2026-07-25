#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quest 控制期间的 LeRobotDataset 数据记录与五摄像头实时预览。"""

from __future__ import annotations

import json
import socket
import threading
import time
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _local_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        value = sock.getsockname()[0]
        sock.close()
        return value
    except OSError:
        return "127.0.0.1"


class _PreviewState:
    def __init__(self) -> None:
        self.jpeg: bytes = b""
        self.frame_count = 0
        self.lock = threading.Lock()
        self.stopped = False


def _preview_handler(state: _PreviewState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = (
                    "<html><head><meta charset='utf-8'><title>AlohaMini 实时视频</title></head>"
                    "<body style='margin:0;background:#111;color:#eee;font-family:sans-serif'>"
                    "<h2 style='padding-left:16px'>AlohaMini 五摄像头实时画面</h2>"
                    "<img src='/stream.mjpg' style='width:100%;height:auto'>"
                    "</body></html>"
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/health":
                with state.lock:
                    payload = json.dumps({"ok": True, "frames": state.frame_count}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path != "/stream.mjpg":
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last_count = -1
            while not state.stopped:
                with state.lock:
                    jpeg = state.jpeg
                    frame_count = state.frame_count
                if jpeg and frame_count != last_count:
                    try:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                        last_count = frame_count
                    except (BrokenPipeError, ConnectionResetError):
                        break
                time.sleep(0.03)
    return Handler


class MjpegPreview:
    def __init__(self, camera_names: tuple[str, ...], port: int) -> None:
        self.camera_names = camera_names
        self.state = _PreviewState()
        self.server = ThreadingHTTPServer(("0.0.0.0", port), _preview_handler(self.state))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.last_update_t = 0.0
        print(f"[VIDEO] 实时预览：http://{_local_ip()}:{port}")

    @staticmethod
    def _tile(frame: Optional[np.ndarray], name: str,
              width: int = 400, height: int = 300) -> np.ndarray:
        if frame is None:
            tile = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.putText(tile, "NO FRAME", (100, height // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            image = np.asarray(frame)
            if image.ndim != 3 or image.shape[2] != 3:
                tile = np.zeros((height, width, 3), dtype=np.uint8)
            else:
                tile = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (width, 34), (0, 0, 0), -1)
        cv2.putText(tile, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 1, cv2.LINE_AA)
        return tile

    def update(self, observation: dict[str, Any]) -> None:
        now = time.monotonic()
        if now - self.last_update_t < 0.10:
            return
        self.last_update_t = now
        tiles = [self._tile(observation.get(name), name) for name in self.camera_names]
        while len(tiles) < 6:
            tiles.append(np.zeros((300, 400, 3), dtype=np.uint8))
        mosaic = np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:6])))
        ok, encoded = cv2.imencode(".jpg", mosaic, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        with self.state.lock:
            self.state.jpeg = encoded.tobytes()
            self.state.frame_count += 1

    def close(self) -> None:
        self.state.stopped = True
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=1.0)


class QuestSessionRecorder:
    def __init__(
        self,
        robot: Any,
        root: str | Path,
        fps: float,
        task: str,
        *,
        preview: bool = True,
        preview_port: int = 8080,
    ) -> None:
        self.robot = robot
        self.fps = int(round(float(fps)))
        if self.fps <= 0:
            raise ValueError("recording fps 必须大于 0")
        self.task = str(task)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_name = f"alohamini_quest_{stamp}"
        base_root = Path(root).expanduser().resolve()
        base_root.mkdir(parents=True, exist_ok=True)
        self.root = base_root / self.session_name
        self.repo_id = f"local/{self.session_name}"

        action_features = hw_to_dataset_features(robot.action_features, ACTION)
        observation_features = hw_to_dataset_features(robot.observation_features, OBS_STR)
        self.features = {**action_features, **observation_features}
        self.camera_names = tuple(
            key for key, feature in robot.observation_features.items()
            if isinstance(feature, tuple)
        )
        if not self.camera_names:
            raise RuntimeError(
                "robot.observation_features 中没有摄像头。"
                "请先运行 camera_mapping_tool.py 并重启 Host。"
            )

        self.dataset = LeRobotDataset.create(
            repo_id=self.repo_id,
            root=self.root,
            fps=self.fps,
            features=self.features,
            robot_type=robot.name,
            use_videos=True,
            image_writer_threads=max(4, len(self.camera_names)),
        )

        self.raw_path = self.root / "meta" / "quest_raw.jsonl"
        self.raw_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_file = self.raw_path.open("w", encoding="utf-8")
        self.frame_index = 0
        self.started_unix_s = time.time()
        self.started_monotonic_s = time.monotonic()
        self.closed = False
        self.preview = MjpegPreview(self.camera_names, preview_port) if preview else None
        self.manifest_path = self.root / "meta" / "quest_session.json"
        self._write_manifest(finalized=False)

        print(f"[RECORD] 数据集目录：{self.root}")
        print(f"[RECORD] 摄像头：{', '.join(self.camera_names)}")
        print("[RECORD] Ctrl+C 后会保存当前 episode 并完成视频编码。")

    def _write_manifest(self, finalized: bool) -> None:
        payload = {
            "session_name": self.session_name,
            "repo_id": self.repo_id,
            "task": self.task,
            "fps": self.fps,
            "camera_names": list(self.camera_names),
            "started_unix_s": self.started_unix_s,
            "frames": self.frame_index,
            "finalized": finalized,
        }
        self.manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def _complete_action(self, observation: dict[str, Any],
                         action: dict[str, Any]) -> dict[str, float]:
        complete: dict[str, float] = {}
        for key in self.robot.action_features:
            if key in action:
                complete[key] = float(action[key])
            elif key in observation and np.isscalar(observation[key]):
                # 左侧 ID6 不接受 Quest 指令，但仍以真实保持位置写入数据集。
                complete[key] = float(observation[key])
            elif key.endswith(".vel"):
                complete[key] = 0.0
            else:
                raise RuntimeError(f"无法补齐 action 字段：{key}")
        return complete

    def record(
        self,
        *,
        observation: dict[str, Any],
        action: dict[str, Any],
        quest_payload: dict[str, Any],
        packet_age_s: float,
        source_addr: Any,
        safety: dict[str, Any],
    ) -> None:
        if self.closed:
            return

        complete_action = self._complete_action(observation, action)
        observation_frame = build_dataset_frame(self.dataset.features, observation, prefix=OBS_STR)
        action_frame = build_dataset_frame(self.dataset.features, complete_action, prefix=ACTION)
        self.dataset.add_frame({**observation_frame, **action_frame, "task": self.task})

        scalar_state = {
            key: _jsonable(value)
            for key, value in observation.items()
            if not isinstance(value, np.ndarray)
        }
        raw_row = {
            "frame_index": self.frame_index,
            "timestamp_unix_s": time.time(),
            "timestamp_monotonic_s": time.monotonic(),
            "elapsed_s": time.monotonic() - self.started_monotonic_s,
            "packet_age_s": float(packet_age_s),
            "source_addr": _jsonable(source_addr),
            "quest": _jsonable(quest_payload),
            "observation_state": scalar_state,
            "action": _jsonable(complete_action),
            "safety": _jsonable(safety),
        }
        self.raw_file.write(json.dumps(raw_row, ensure_ascii=False) + "\n")
        if self.frame_index % self.fps == 0:
            self.raw_file.flush()
        if self.preview is not None:
            self.preview.update(observation)
        self.frame_index += 1

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.preview is not None:
            self.preview.close()
        self.raw_file.flush()
        self.raw_file.close()

        print("[RECORD] 正在保存 episode 并编码五路视频，请勿关闭终端……")
        has_pending = (
            self.dataset.has_pending_frames()
            if hasattr(self.dataset, "has_pending_frames")
            else (
                self.dataset.writer.episode_buffer is not None
                and self.dataset.writer.episode_buffer.get("size", 0) > 0
            )
        )
        if has_pending:
            self.dataset.save_episode()
        self.dataset.finalize()
        self._write_manifest(finalized=True)
        print(f"[RECORD][OK] 已保存 {self.frame_index} 帧：{self.root}")
