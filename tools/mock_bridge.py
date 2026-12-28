"""本地仿真桥接模拟器（Windows 上无 ROS / Gazebo 时联调「仿真测试」页用）。

它实现了与 `ros2 run roadslam_sim sim_bridge` 完全相同的 HTTP 接口：
    GET  /           简易控制台
    GET  /stream     MJPEG 视频流
    GET  /gt         真值轨迹
    GET  /status     状态
    POST /cmd        速度指令（本模拟器只记录，不改变相机轨迹）
    POST /reset      重置

视频来自一个 AVI 文件（默认 `sessions/synthetic_corridor.avi`），
若同目录存在同名 `.gt.npy` 就作为真值轨迹输出。因此可以：
    python tools/mock_bridge.py --port 8099
然后在程序「仿真测试」页把地址改成 http://127.0.0.1:8099 连接。
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = "roadslamframe"


class MockBridge:
    def __init__(self, video: Path, fps: float = 12.0, port: int = 8099) -> None:
        self.video = video
        self.fps = max(1.0, fps)
        self.port = port
        self.frames: list[bytes] = []
        self.size = (0, 0)
        self.gt: np.ndarray = np.zeros((0, 3))
        self.index = 0
        self.poses: list[list[float]] = []
        self.lock = threading.Lock()
        self.command = (0.0, 0.0)
        self.last_frame_time = 0.0
        self._stop = threading.Event()
        self._load()

    def _load(self) -> None:
        cap = cv2.VideoCapture(str(self.video))
        if not cap.isOpened():
            raise SystemExit(f"无法打开视频：{self.video}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.size = (width, height)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                self.frames.append(buf.tobytes())
        cap.release()
        gt_path = self.video.with_suffix(".gt.npy")
        if gt_path.exists():
            self.gt = np.load(str(gt_path))
        print(f"已载入 {len(self.frames)} 帧 {width}×{height}，真值 {len(self.gt)} 个")

    # ------------------------------------------------------------ 帧循环
    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        interval = 1.0 / self.fps
        while not self._stop.is_set():
            with self.lock:
                if not self.frames:
                    time.sleep(0.2)
                    continue
                frame = self.frames[self.index % len(self.frames)]
                if len(self.gt) > 0:
                    pos = self.gt[min(self.index, len(self.gt) - 1)]
                    self.poses.append([float(pos[0]), float(pos[1]), float(pos[2])])
                self.index += 1
                self.last_frame_time = time.time()
            time.sleep(interval)

    # ------------------------------------------------------------ HTTP
    def handler(self):
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # 静默
                pass

            def _json(self, data: dict) -> None:
                body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self):
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.end_headers()

            def do_GET(self):
                path = self.path.split("?")[0]
                if path in ("/", "/index.html"):
                    html = ("<html><head><meta charset='utf-8'><title>RoadSLAM Mock Bridge</title>"
                            "<style>body{background:#0b1018;color:#dfe;font-family:system-ui;margin:24px}"
                            "img{width:640px;border:1px solid #234;border-radius:8px}</style></head>"
                            "<body><h2>RoadSLAM 本地仿真桥接</h2>"
                            "<p>这是 Windows 端的模拟服务，用于联调「仿真测试」页；"
                            "真实仿真请用 ROS2 + Gazebo。</p>"
                            "<img src='/stream'></body></html>").encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                elif path == "/status":
                    with bridge.lock:
                        age = time.time() - bridge.last_frame_time if bridge.last_frame_time else -1
                        self._json({"ok": True, "fake": True, "frames": len(bridge.frames),
                                    "gt_points": len(bridge.poses),
                                    "image_size": list(bridge.size),
                                    "last_frame_age": round(age, 3)})
                elif path == "/gt":
                    with bridge.lock:
                        self.poses = bridge.poses[-6000:]
                        self._json({"ok": True, "poses": bridge.poses})
                elif path == "/stream":
                    self._stream()
                else:
                    self._json({"ok": False, "error": "not found"})

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type",
                                 f"multipart/x-mixed-replace; boundary={BOUNDARY}")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with bridge.lock:
                            index = bridge.index
                            frame = (bridge.frames[index % len(bridge.frames)]
                                     if bridge.frames else None)
                        if frame is not None and index != last:
                            last = index
                            stamp = time.time()
                            head = (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                    f"Content-Length: {len(frame)}\r\n"
                                    f"X-Timestamp: {stamp:.3f}\r\n\r\n").encode("ascii")
                            self.wfile.write(head + frame + b"\r\n")
                        else:
                            time.sleep(0.01)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_POST(self):
                path = self.path.split("?")[0]
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                if path == "/cmd":
                    try:
                        data = json.loads(raw.decode("utf-8") or "{}")
                        bridge.command = (float(data.get("linear", 0.0)),
                                          float(data.get("angular", 0.0)))
                    except (ValueError, TypeError):
                        pass
                    self._json({"ok": True})
                elif path == "/reset":
                    with bridge.lock:
                        bridge.index = 0
                        bridge.poses.clear()
                        bridge.last_frame_time = 0.0
                    self._json({"ok": True})
                else:
                    self._json({"ok": False, "error": "not found"})

        return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="RoadSLAM 本地仿真桥接模拟器")
    parser.add_argument("--video", default=str(PROJECT_ROOT / "sessions" / "synthetic_corridor.avi"))
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--fps", type=float, default=12.0)
    args = parser.parse_args()

    bridge = MockBridge(Path(args.video), args.fps, args.port)
    bridge.start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), bridge.handler())
    print(f"Mock bridge: http://127.0.0.1:{args.port}/  （Ctrl+C 退出）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge._stop.set()
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
