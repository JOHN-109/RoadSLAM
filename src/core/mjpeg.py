"""MJPEG 视频流读取器。

ESP32 摄像头（以及 Gazebo 桥接服务）输出 multipart/x-mixed-replace 的 JPEG 流，
但不同固件的分隔符、头部字段并不统一，因此这里直接扫描 JPEG 的 SOI/EOI
标记（0xFFD8 / 0xFFD9）取帧，兼容性最好。
"""
from __future__ import annotations

import socket
import time
import urllib.request
from typing import Optional

SOI = b"\xff\xd8"
EOI = b"\xff\xd9"
MAX_FRAME_BYTES = 6 * 1024 * 1024


class MjpegStreamReader:
    """阻塞式逐帧读取。每个实例对应一次 HTTP 连接。"""

    def __init__(self, url: str, timeout: float = 8.0) -> None:
        self.url = url
        self.timeout = timeout
        self._resp = None
        self._buf = b""
        self._frame_count = 0

    # ------------------------------------------------------------------ 连接
    def open(self) -> None:
        headers = {
            "User-Agent": "RoadSLAM/1.0",
            "Accept": "multipart/x-mixed-replace, image/jpeg, */*",
            "Accept-Encoding": "identity",
            "Connection": "close",
        }
        req = urllib.request.Request(self.url, headers=headers)
        self._resp = urllib.request.urlopen(req, timeout=self.timeout)
        self._buf = b""
        self._frame_count = 0

    def close(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
        self._resp = None

    @property
    def frame_count(self) -> int:
        return self._frame_count

    # ------------------------------------------------------------------ 读取
    def read_frame(self) -> tuple[bytes, float]:
        """返回 (jpeg_bytes, timestamp)。timestamp 为本地接收时间。"""
        if self._resp is None:
            raise RuntimeError("视频流尚未打开")
        while True:
            start = self._buf.find(SOI)
            if start < 0:
                # 保留最后一个字节，避免 SOI 被截断在两次读取之间
                self._buf = self._buf[-1:] if self._buf else b""
                self._buf += self._read_chunk()
                continue

            end = self._buf.find(EOI, start + 2)
            if end < 0:
                self._buf = self._buf[start:]
                if len(self._buf) > MAX_FRAME_BYTES:
                    raise IOError("单帧数据超限，视频流格式异常")
                self._buf += self._read_chunk()
                continue

            frame = self._buf[start:end + 2]
            self._buf = self._buf[end + 2:]
            if len(self._buf) > MAX_FRAME_BYTES:
                # 丢弃过期缓冲，防止长时间卡顿后内存膨胀
                self._buf = self._buf[-MAX_FRAME_BYTES:]
            self._frame_count += 1
            return frame, time.time()

    def _read_chunk(self, size: int = 16384) -> bytes:
        try:
            data = self._resp.read(size)
        except socket.timeout:
            raise IOError("读取超时（摄像头无响应）")
        if not data:
            raise IOError("视频流连接已关闭")
        return data


class SnapshotPoller:
    """轮询 ESP32 的单张抓拍接口，用于 MJPEG 不可靠时的降级模式。"""

    def __init__(self, base_url: str, camera_index: int = 0, interval: float = 0.1) -> None:
        self.base_url = base_url.rstrip("/")
        self.camera_index = camera_index
        self.interval = interval

    def read_frame(self) -> tuple[bytes, float]:
        from .net_utils import capture_snapshot
        data = capture_snapshot(self.base_url, self.camera_index)
        if not data.startswith(SOI):
            raise IOError("抓拍返回的不是 JPEG 图像")
        time.sleep(self.interval)
        return data, time.time()
