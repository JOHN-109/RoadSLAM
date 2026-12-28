"""轻量 HTTP 工具：ESP32 摄像头 API、仿真桥接服务都通过它访问。

ESP32 固件会返回 gzip 压缩的 JSON（即使请求头没有声明），这里统一解压。
"""
from __future__ import annotations

import gzip
import json
import socket
import urllib.error
import urllib.request
from typing import Any, Dict

DEFAULT_HEADERS = {
    "User-Agent": "RoadSLAM/1.0 (+course project)",
    "Accept": "*/*",
    "Accept-Encoding": "identity",
    "Connection": "close",
}


def _read_all(resp) -> bytes:
    data = resp.read()
    encoding = (resp.headers.get("Content-Encoding") or "").lower()
    if encoding == "gzip" or data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except OSError:
            pass
    return data


def http_get_bytes(url: str, timeout: float = 6.0) -> bytes:
    req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return _read_all(resp)


def http_get_text(url: str, timeout: float = 4.0) -> str:
    return http_get_bytes(url, timeout=timeout).decode("utf-8", errors="replace")


def http_get_json(url: str, timeout: float = 4.0) -> Dict[str, Any]:
    try:
        text = http_get_text(url, timeout=timeout)
        return json.loads(text)
    except (urllib.error.URLError, socket.timeout, OSError) as exc:
        return {"ok": False, "error": f"连接失败：{exc}"}
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"返回内容不是 JSON：{exc}"}


def http_post_json(url: str, payload: Dict[str, Any], timeout: float = 4.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    headers = dict(DEFAULT_HEADERS)
    headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = _read_all(resp).decode("utf-8", errors="replace")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"ok": True, "raw": text}
    except (urllib.error.URLError, socket.timeout, OSError) as exc:
        return {"ok": False, "error": f"请求失败：{exc}"}


# ---------------------------------------------------------------- ESP32 API

def get_camera_info(base_url: str, timeout: float = 4.0) -> Dict[str, Any]:
    """读取摄像头能力：分辨率、格式、当前配置。"""
    return http_get_json(f"{base_url.rstrip('/')}/api/get_camera_info", timeout=timeout)


def set_camera_config(base_url: str, image_format: int | None = None,
                      quality: int | None = None, camera_index: int = 0,
                      timeout: float = 5.0) -> Dict[str, Any]:
    """切换 ESP32 摄像头的分辨率/JPEG 质量。"""
    payload: Dict[str, Any] = {"index": camera_index}
    if image_format is not None:
        payload["image_format"] = int(image_format)
    if quality is not None:
        payload["jpeg_quality"] = int(quality)
    return http_post_json(f"{base_url.rstrip('/')}/api/set_camera_config",
                          payload, timeout=timeout)


def capture_snapshot(base_url: str, camera_index: int = 0, timeout: float = 6.0) -> bytes:
    """抓取单张 JPEG（MJPEG 不可用时的降级方案）。"""
    return http_get_bytes(
        f"{base_url.rstrip('/')}/api/capture_image?source={camera_index}",
        timeout=timeout,
    )
