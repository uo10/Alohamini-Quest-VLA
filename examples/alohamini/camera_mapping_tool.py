#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""识别 AlohaMini 的五个摄像头，并写入稳定设备映射。"""

from __future__ import annotations

import argparse
import glob
import json
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROLES = ("forward", "backward", "chest", "wrist_left", "wrist_right")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def local_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        value = sock.getsockname()[0]
        sock.close()
        return value
    except OSError:
        return "127.0.0.1"


def discover_candidates() -> list[Path]:
    patterns = (
        "/dev/v4l/by-id/*-video-index0",
        "/dev/v4l/by-path/*-video-index0",
        "/dev/video*",
    )
    selected: dict[str, Path] = {}
    for pattern in patterns:
        for raw in sorted(glob.glob(pattern)):
            path = Path(raw)
            try:
                resolved = str(path.resolve(strict=True))
            except OSError:
                continue
            selected.setdefault(resolved, path)
    return list(selected.values())


class CameraReader:
    def __init__(self, index: int, path: Path, fps: int, width: int, height: int) -> None:
        self.index = index
        self.path = path
        self.fps = fps
        self.width = width
        self.height = height
        self.capture: Optional[cv2.VideoCapture] = None
        self.latest: Optional[np.ndarray] = None
        self.error: Optional[str] = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def start(self) -> None:
        cap = cv2.VideoCapture(str(self.path), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        if not cap.isOpened():
            cap.release()
            self.error = "无法打开"
            return
        self.capture = cap
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        assert self.capture is not None
        consecutive_failures = 0
        while not self.stop_event.is_set():
            ok, frame = self.capture.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 20:
                    self.error = "连续读取失败"
                time.sleep(0.03)
                continue
            consecutive_failures = 0
            with self.lock:
                self.latest = frame

    def get(self) -> Optional[np.ndarray]:
        with self.lock:
            return None if self.latest is None else self.latest.copy()

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.capture is not None:
            self.capture.release()


def make_mosaic(readers: list[CameraReader], tile_w: int = 400, tile_h: int = 300) -> np.ndarray:
    tiles: list[np.ndarray] = []
    for reader in readers:
        frame = reader.get()
        if frame is None:
            frame = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            message = reader.error or "WAITING"
            cv2.putText(frame, message, (20, tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            frame = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        label = f"[{reader.index}] {reader.path}"
        cv2.rectangle(frame, (0, 0), (tile_w, 34), (0, 0, 0), -1)
        cv2.putText(frame, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(frame)

    while len(tiles) < 6:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    return np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:6])))


class PreviewState:
    def __init__(self, readers: list[CameraReader]) -> None:
        self.readers = readers
        self.stopped = False


def make_handler(state: PreviewState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = (
                    "<html><head><meta charset='utf-8'><title>AlohaMini 摄像头映射</title></head>"
                    "<body style='margin:0;background:#111;color:#eee;font-family:sans-serif'>"
                    "<h2 style='padding-left:16px'>AlohaMini 摄像头候选画面</h2>"
                    "<img src='/stream.mjpg' style='width:100%;height:auto'>"
                    "</body></html>"
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path != "/stream.mjpg":
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while not state.stopped:
                mosaic = make_mosaic(state.readers)
                ok, encoded = cv2.imencode(".jpg", mosaic, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    try:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode())
                        self.wfile.write(encoded.tobytes())
                        self.wfile.write(b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        break
                time.sleep(0.10)
    return Handler


def choose_index(role: str, readers: list[CameraReader], used: set[int]) -> int:
    valid = {reader.index for reader in readers if reader.get() is not None}
    while True:
        text = input(f"{role:<12} 对应候选编号：").strip()
        try:
            index = int(text)
        except ValueError:
            print("请输入画面左上角显示的数字编号。")
            continue
        if index not in valid:
            print(f"编号 {index} 不可用，可用编号：{sorted(valid)}")
            continue
        if index in used:
            print(f"编号 {index} 已分配给其他位置。")
            continue
        return index


def main() -> None:
    parser = argparse.ArgumentParser(description="配置 AlohaMini 五摄像头稳定映射")
    parser.add_argument("--preview-port", type=int, default=8090)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--output", type=Path,
                        default=repo_root() / "config" / "alohamini_cameras.json")
    args = parser.parse_args()

    candidates = discover_candidates()
    if len(candidates) < 5:
        raise SystemExit(
            f"只发现 {len(candidates)} 个视频节点，至少需要 5 个。\n"
            "执行：v4l2-ctl --list-devices && ls -l /dev/v4l/by-id /dev/v4l/by-path"
        )

    readers = [CameraReader(i, path, args.fps, args.width, args.height)
               for i, path in enumerate(candidates)]
    for reader in readers:
        reader.start()
    print("正在预热摄像头……")
    time.sleep(2.5)

    usable = [reader for reader in readers if reader.get() is not None]
    if len(usable) < 5:
        for reader in readers:
            status = "OK" if reader.get() is not None else (reader.error or "无画面")
            print(f"[{reader.index}] {reader.path} -> {status}")
        for reader in readers:
            reader.close()
        raise SystemExit("能正常出图的摄像头不足 5 个。检查 USB 带宽、供电和设备连接。")

    state = PreviewState(readers)
    server = ThreadingHTTPServer(("0.0.0.0", args.preview_port), make_handler(state))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    print("=" * 80)
    for reader in readers:
        status = "OK" if reader.get() is not None else (reader.error or "无画面")
        print(f"[{reader.index}] {reader.path} -> {status}")
    print("=" * 80)
    print(f"在同一局域网浏览器打开：http://{local_ip()}:{args.preview_port}")
    print("根据实时画面，依次输入五个安装位置对应的编号。")
    print("=" * 80)

    used: set[int] = set()
    assignment: dict[str, dict] = {}
    try:
        for role in ROLES:
            index = choose_index(role, readers, used)
            used.add(index)
            reader = readers[index]
            assignment[role] = {
                "path": str(reader.path),
                "fps": args.fps,
                "width": args.width,
                "height": args.height,
                "fourcc": "MJPG",
            }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "roles": assignment}
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        print(f"[OK] 摄像头映射已保存：{args.output}")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        state.stopped = True
        server.shutdown()
        server.server_close()
        for reader in readers:
            reader.close()


if __name__ == "__main__":
    main()
