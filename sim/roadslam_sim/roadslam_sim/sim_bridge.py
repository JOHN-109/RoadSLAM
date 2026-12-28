#!/usr/bin/env python3
"""sim_bridge —— Gazebo / ROS2 与 Windows 端 RoadSLAM 程序之间的桥。

功能：
  1. 订阅 Gazebo 相机图像 ``/camera/image_raw``，编码为 JPEG，
     通过 HTTP ``/stream`` 输出 MJPEG，供 Windows 程序当作普通网络摄像头读取。
  2. 订阅 ``/ground_truth/odom``（gazebo_ros_p3d 插件发布），
     通过 ``GET /gt`` 返回真值轨迹，用于 Sim(3) 对齐后的 ATE 评估。
  3. 接收 ``POST /cmd``（JSON: {"linear": 0.3, "angular": 0.5}），
     发布到 ``/cmd_vel``，实现网页 / 界面遥控。
  4. 提供 ``GET /status``、``POST /reset`` 以及一个简易网页控制台 ``GET /``。
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_srvs.srv import Empty

BOUNDARY = "roadslamframe"
MAX_GT_POINTS = 40000


# ---------------------------------------------------------------------------
# ROS2 节点
# ---------------------------------------------------------------------------
class SimBridge(Node):
    def __init__(self) -> None:
        super().__init__("sim_bridge")
        self.declare_parameter("port", 8080)
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("gt_topic", "/ground_truth/odom")
        self.declare_parameter("cmd_topic", "/cmd_vel")
        self.declare_parameter("jpeg_quality", 70)
        self.declare_parameter("max_linear", 0.6)
        self.declare_parameter("max_angular", 1.5)
        self.declare_parameter("cmd_timeout", 0.6)

        self.port = int(self.get_parameter("port").value)
        self.jpeg_quality = int(self.get_parameter("jpeg_quality").value)
        self.max_linear = float(self.get_parameter("max_linear").value)
        self.max_angular = float(self.get_parameter("max_angular").value)
        self.cmd_timeout = float(self.get_parameter("cmd_timeout").value)

        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._frame_id = 0
        self._frames = 0
        self._image_size = (0, 0)
        self._gt: list[list[float]] = []
        self._cmd = Twist()
        self._cmd_stamp = 0.0
        self._last_jpeg_stamp = 0.0

        image_topic = str(self.get_parameter("image_topic").value)
        gt_topic = str(self.get_parameter("gt_topic").value)
        cmd_topic = str(self.get_parameter("cmd_topic").value)

        self._image_topic = image_topic
        self._image_sub = self.create_subscription(
            Image, image_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, gt_topic, self._on_gt, 20)
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)
        self.reset_client = self.create_client(Empty, "/reset_simulation")
        self._last_discover = 0.0
        self.create_timer(0.05, self._tick)

        self.get_logger().info(
            f"sim_bridge 已启动：图像 {image_topic} → http://0.0.0.0:{self.port}/stream；"
            f"真值 {gt_topic}；遥控 {cmd_topic}")

    # ------------------------------------------------------------------ 回调
    def _on_image(self, msg: Image) -> None:
        try:
            image = self._to_bgr(msg)
            if image is None:
                return
            ok, buffer = cv2.imencode(
                ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if not ok:
                return
            with self._lock:
                self._jpeg = buffer.tobytes()
                self._frame_id += 1
                self._frames += 1
                self._image_size = (image.shape[1], image.shape[0])
                self._last_jpeg_stamp = time.time()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f"图像转换失败：{exc}")

    def _on_gt(self, msg: Odometry) -> None:
        position = msg.pose.pose.position
        point = [round(position.x, 4), round(position.y, 4), round(position.z, 4)]
        with self._lock:
            if self._gt:
                last = self._gt[-1]
                if abs(point[0] - last[0]) < 0.03 and abs(point[1] - last[1]) < 0.03:
                    return
            self._gt.append(point)
            if len(self._gt) > MAX_GT_POINTS:
                self._gt = self._gt[-MAX_GT_POINTS:]

    def _tick(self) -> None:
        age = time.time() - self._cmd_stamp
        if age > self.cmd_timeout:
            self._cmd.linear.x = 0.0
            self._cmd.angular.z = 0.0
        self.cmd_pub.publish(self._cmd)
        if self._frames == 0 and time.time() - self._last_discover > 1.0:
            self._last_discover = time.time()
            self._discover_image_topic()

    def _discover_image_topic(self) -> None:
        """配置的图像话题没有发布者时，自动改订阅任意 *image_raw 话题。

        gazebo_ros_camera 会把 <namespace> 和 <camera_name> 拼进话题名，
        实际话题可能是 /camera/image_raw 或 /camera/camera/image_raw，取决于插件版本。
        """
        try:
            if self.count_publishers(self._image_topic) > 0:
                return
            candidates = [
                name for name, types in self.get_topic_names_and_types()
                if "sensor_msgs/msg/Image" in types
                and name.endswith("image_raw")
                and self.count_publishers(name) > 0
            ]
        except Exception:  # noqa: BLE001
            return
        if not candidates:
            return
        topic = sorted(candidates)[0]
        self.get_logger().info(
            f"图像话题 {self._image_topic} 无发布者，自动改订阅 {topic}")
        try:
            self.destroy_subscription(self._image_sub)
        except Exception:  # noqa: BLE001
            pass
        self._image_topic = topic
        self._image_sub = self.create_subscription(
            Image, topic, self._on_image, qos_profile_sensor_data)

    # ------------------------------------------------------------------ 工具
    @staticmethod
    def _to_bgr(msg: Image) -> np.ndarray | None:
        if not msg.data:
            return None
        height, width = int(msg.height), int(msg.width)
        buffer = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        encoding = (msg.encoding or "rgb8").lower()

        if encoding in ("mono8", "8uc1"):
            row = width
            image = buffer[: height * row].reshape(height, width)
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        channels = 3
        row_bytes = width * channels
        data = buffer[: height * msg.step].reshape(height, msg.step)
        image = data[:, :row_bytes].reshape(height, width, channels)
        if encoding == "rgb8":
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if encoding == "bgr8":
            return image.copy()
        if encoding == "rgba8":
            rgba = data[:, : width * 4].reshape(height, width, 4)
            return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        if encoding == "bgra8":
            bgra = data[:, : width * 4].reshape(height, width, 4)
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        return image.copy()

    def latest_jpeg(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self._jpeg, self._frame_id

    def snapshot_state(self) -> dict:
        with self._lock:
            return {
                "frames": self._frames,
                "gt_points": len(self._gt),
                "image_size": list(self._image_size),
                "last_frame_age": round(time.time() - self._last_jpeg_stamp, 2)
                if self._last_jpeg_stamp else None,
            }

    def ground_truth(self) -> list[list[float]]:
        with self._lock:
            return list(self._gt)

    def set_command(self, linear: float, angular: float) -> None:
        self._cmd.linear.x = max(-self.max_linear, min(self.max_linear, float(linear)))
        self._cmd.angular.z = max(-self.max_angular, min(self.max_angular, float(angular)))
        self._cmd_stamp = time.time()
        self.cmd_pub.publish(self._cmd)

    def clear_gt(self) -> None:
        with self._lock:
            self._gt.clear()

    def reset_simulation(self) -> bool:
        if not self.reset_client.service_is_ready():
            self.reset_client.wait_for_service(timeout_sec=0.5)
        if self.reset_client.service_is_ready():
            self.reset_client.call_async(Empty.Request())
            return True
        return False


# ---------------------------------------------------------------------------
# HTTP 服务
# ---------------------------------------------------------------------------
class BridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    bridge: SimBridge | None = None

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return

    # ------------------------------------------------------------------ 分发
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send_html(_index_page())
        elif path == "/stream":
            self._stream()
        elif path == "/gt":
            self._send_json({"ok": True, "poses": self.bridge.ground_truth()})
        elif path == "/status":
            data = {"ok": True, "ros": True, "topic": "/camera/image_raw"}
            data.update(self.bridge.snapshot_state())
            self._send_json(data)
        else:
            self._send_json({"ok": False, "error": "unknown path"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body.decode("utf-8") or "{}")
        except Exception:  # noqa: BLE001
            payload = {}
        if path == "/cmd":
            linear = float(payload.get("linear", 0.0) or 0.0)
            angular = float(payload.get("angular", 0.0) or 0.0)
            self.bridge.set_command(linear, angular)
            self._send_json({"ok": True, "linear": linear, "angular": angular})
        elif path == "/reset":
            self.bridge.clear_gt()
            reset_ok = self.bridge.reset_simulation()
            self._send_json({"ok": True, "sim_reset": reset_ok})
        else:
            self._send_json({"ok": False, "error": "unknown path"}, status=404)

    # ------------------------------------------------------------------ 输出
    def _send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self, text: str) -> None:
        data = text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _stream(self) -> None:
        bridge = self.bridge
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        last_id = -1
        idle_since = time.time()
        try:
            while True:
                jpeg, frame_id = bridge.latest_jpeg()
                if jpeg is None:
                    if time.time() - idle_since > 30:
                        break
                    time.sleep(0.02)
                    continue
                if frame_id == last_id:
                    time.sleep(0.004)
                    continue
                last_id = frame_id
                header = (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                          f"Content-Length: {len(jpeg)}\r\nX-Timestamp: {time.time():.6f}\r\n\r\n")
                self.wfile.write(header.encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def _index_page() -> str:
    return """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>RoadSLAM 仿真桥</title>
<style>
 body{background:#0b1220;color:#dbeafe;font-family:system-ui;margin:0;padding:18px}
 h1{font-size:18px;color:#22d3ee}
 img{max-width:100%;border:1px solid #1e3a5f;border-radius:8px}
 .row{display:flex;gap:10px;margin-top:12px;flex-wrap:wrap}
 button{background:#10233a;color:#dbeafe;border:1px solid #1e3a5f;border-radius:6px;
        padding:8px 14px;font-size:15px;cursor:pointer}
 button:active{background:#0e7490}
 code{color:#7dd3fc}
</style></head><body>
<h1>RoadSLAM · Gazebo 仿真桥</h1>
<p>视频流：<code>/stream</code> · 真值：<code>/gt</code> · 状态：<code>/status</code></p>
<img src="/stream" alt="camera stream">
<div class="row">
 <button onclick="cmd(0.4,0)">前进 W</button>
 <button onclick="cmd(-0.3,0)">后退 S</button>
 <button onclick="cmd(0,0.8)">左转 A</button>
 <button onclick="cmd(0,-0.8)">右转 D</button>
 <button onclick="cmd(0,0)">停止</button>
</div>
<script>
function cmd(l,a){fetch('/cmd',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({linear:l,angular:a})});}
document.addEventListener('keydown',e=>{
 const m={w:[0.4,0],s:[-0.3,0],a:[0,0.8],d:[0,-0.8],' ':[0,0]};
 if(m[e.key.toLowerCase()]){cmd(...m[e.key.toLowerCase()]);e.preventDefault();}
});
</script></body></html>"""


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main(args=None) -> None:
    rclpy.init(args=args)
    bridge = SimBridge()

    handler = type("Handler", (BridgeHandler,), {"bridge": bridge})
    server = ThreadingHTTPServer(("0.0.0.0", bridge.port), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    bridge.get_logger().info(
        f"HTTP 服务已监听 0.0.0.0:{bridge.port}，在浏览器打开 "
        f"http://<本机IP>:{bridge.port}/ 可查看画面与遥控")

    try:
        rclpy.spin(bridge)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        bridge.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
