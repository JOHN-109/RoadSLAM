"""与 Gazebo 仿真桥接程序通信的客户端：遥操作指令 + 真值轨迹轮询。"""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QThread, Signal

from .net_utils import http_get_json, http_post_json


class TeleopSender(QThread):
    """把方向控制盘的最新速度指令以固定频率发送给仿真桥。"""

    def __init__(self, base_url: str, hz: float = 8.0, parent=None) -> None:
        super().__init__(parent)
        self.base_url = base_url.rstrip("/")
        self.interval = 1.0 / max(2.0, hz)
        self._linear = 0.0
        self._angular = 0.0
        self._dirty = True
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

    def set_command(self, linear: float, angular: float) -> None:
        with self._lock:
            self._linear = float(linear)
            self._angular = float(angular)
            self._dirty = True

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                linear, angular = self._linear, self._angular
                dirty = self._dirty
                self._dirty = False
            if dirty:
                try:
                    http_post_json(f"{self.base_url}/cmd",
                                   {"linear": linear, "angular": angular}, timeout=1.0)
                except Exception:
                    pass
            self._stop_event.wait(self.interval)
        # 退出前尽量让机器人停下
        try:
            http_post_json(f"{self.base_url}/cmd", {"linear": 0.0, "angular": 0.0}, timeout=1.0)
        except Exception:
            pass


class GroundTruthPoller(QThread):
    """定期拉取仿真真值轨迹（Gazebo 世界坐标）。"""

    updated = Signal(list)
    failed = Signal(str)

    def __init__(self, base_url: str, interval: float = 1.0, parent=None) -> None:
        super().__init__(parent)
        self.base_url = base_url.rstrip("/")
        self.interval = max(0.3, interval)
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                data = http_get_json(f"{self.base_url}/gt", timeout=2.0)
                if isinstance(data, dict) and data.get("ok"):
                    self.updated.emit(data.get("poses", []))
                else:
                    self.failed.emit(str(data.get("error", "真值接口无响应")))
            except Exception as exc:
                self.failed.emit(str(exc))
            self._stop_event.wait(self.interval)


def bridge_status(base_url: str) -> dict:
    return http_get_json(f"{base_url.rstrip('/')}/status", timeout=2.5)


def bridge_reset(base_url: str) -> dict:
    return http_post_json(f"{base_url.rstrip('/')}/reset", {}, timeout=2.5)


__all__ = ["TeleopSender", "GroundTruthPoller", "bridge_status", "bridge_reset", "time"]
