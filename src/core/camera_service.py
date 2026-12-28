"""摄像头 / 视频文件采集服务。

一个 CameraService 实例管理一路视频源：
* ``open_stream(url)`` 打开 ESP32（或仿真桥接）的 MJPEG 流，断线自动重连；
* ``open_file(path)`` 打开本地录像，支持暂停 / 拖动 / 变速播放。

页面只与 CameraService 打交道，不直接创建线程。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from .mjpeg import MjpegStreamReader


class _CaptureThreadBase(QThread):
    frame_ready = Signal(object, float)
    state_changed = Signal(str, str)


class MjpegThread(_CaptureThreadBase):
    """MJPEG 采集线程，带自动重连与帧率统计。"""

    stats_changed = Signal(dict)

    def __init__(self, url: str, reconnect_interval: float = 2.0, parent=None) -> None:
        super().__init__(parent)
        self.url = url
        self.reconnect_interval = max(0.5, float(reconnect_interval))
        self._stop_event = threading.Event()
        self._times: deque[float] = deque(maxlen=240)

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:  # noqa: D401
        while not self._stop_event.is_set():
            reader = MjpegStreamReader(self.url)
            try:
                self.state_changed.emit("connecting", "正在连接视频流…")
                reader.open()
                self.state_changed.emit("connected", "视频流已连接")
                while not self._stop_event.is_set():
                    data, ts = reader.read_frame()
                    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    self._times.append(time.time())
                    self.frame_ready.emit(frame, ts)
                    self._emit_stats()
            except Exception as exc:  # 网络异常、超时、断开
                if self._stop_event.is_set():
                    break
                self.state_changed.emit(
                    "reconnecting", f"视频流中断：{exc}，{self.reconnect_interval:.0f} 秒后重连")
                self._stop_event.wait(self.reconnect_interval)
            finally:
                reader.close()
        self.state_changed.emit("stopped", "视频流已停止")

    def _emit_stats(self) -> None:
        now = time.time()
        recent = [t for t in self._times if now - t <= 2.0]
        fps = len(recent) / 2.0
        self.stats_changed.emit({"fps": fps, "frames": len(self._times), "url": self.url})


class VideoFileThread(_CaptureThreadBase):
    """本地视频文件播放线程。"""

    stats_changed = Signal(dict)
    progress = Signal(int, int)
    playback_finished = Signal()

    def __init__(self, path: str, speed: float = 1.0, parent=None) -> None:
        super().__init__(parent)
        self.path = path
        self.speed = max(0.1, float(speed))
        self._stop_event = threading.Event()
        self._playing = threading.Event()
        self._playing.set()
        self._seek_lock = threading.Lock()
        self._pending_seek: Optional[int] = None
        self._cap = cv2.VideoCapture(path)
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._pos = 0
        self._primed = False

    # ------------------------------------------------------------ 控制接口
    def pause(self) -> None:
        self._playing.clear()

    def resume(self) -> None:
        self._playing.set()

    def set_speed(self, speed: float) -> None:
        self.speed = max(0.1, float(speed))

    def seek(self, frame_index: int) -> None:
        with self._seek_lock:
            self._pending_seek = max(0, int(frame_index))

    def stop(self) -> None:
        self._stop_event.set()

    # ---------------------------------------------------------------- 运行
    def run(self) -> None:
        interval = 1.0 / max(self.fps, 1.0)
        next_time = time.perf_counter()
        while not self._stop_event.is_set():
            with self._seek_lock:
                seek_to = self._pending_seek
                self._pending_seek = None
            if seek_to is not None:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to)
                self._pos = seek_to
                self.progress.emit(self._pos, self.total)
                next_time = time.perf_counter()

            if not self._playing.is_set():
                if not self._primed:
                    # 暂停状态下先读一帧当封面，避免“已加载但画面全黑”
                    ok, frame = self._cap.read()
                    if ok:
                        self._pos = 1
                        self.frame_ready.emit(frame, 0.0)
                    self._primed = True
                self._stop_event.wait(0.02)
                next_time = time.perf_counter()
                continue

            ok, frame = self._cap.read()
            if not ok:
                self.playback_finished.emit()
                break

            self._primed = True
            self._pos += 1
            ts = self._pos / max(self.fps, 1.0)
            self.frame_ready.emit(frame, ts)
            self.progress.emit(self._pos, self.total)
            self.stats_changed.emit({"fps": self.fps, "frames": self.total, "url": self.path})

            next_time += interval / self.speed
            delay = next_time - time.perf_counter()
            if delay > 0:
                self._stop_event.wait(delay)
            else:
                next_time = time.perf_counter()

        self._cap.release()
        self.state_changed.emit("stopped", "播放结束")


class CameraService(QObject):
    """统一视频源服务。"""

    frame_ready = Signal(object, float)
    state_changed = Signal(str, str)
    stats_changed = Signal(dict)
    playback_progress = Signal(int, int)
    playback_finished = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._thread: Optional[_CaptureThreadBase] = None
        self._kind = "idle"
        self.state = "idle"
        self.state_message = "未连接"
        self.last_stats: dict = {}

    # ------------------------------------------------------------------ 打开
    def open_stream(self, url: str, reconnect_interval: float = 2.0) -> None:
        self.stop()
        thread = MjpegThread(url, reconnect_interval)
        thread.frame_ready.connect(self.frame_ready)
        thread.state_changed.connect(self._on_state)
        thread.stats_changed.connect(self._on_stats)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        self._kind = "stream"
        self.state = "connecting"
        thread.start()

    def open_file(self, path: str, speed: float = 1.0) -> dict:
        self.stop()
        thread = VideoFileThread(path, speed)
        if not thread._cap.isOpened():  # noqa: SLF001
            info = {"ok": False, "error": f"无法打开视频文件：{path}"}
            thread.deleteLater()
            return info
        thread.frame_ready.connect(self.frame_ready)
        thread.state_changed.connect(self._on_state)
        thread.stats_changed.connect(self._on_stats)
        thread.progress.connect(self.playback_progress)
        thread.playback_finished.connect(self.playback_finished)
        thread.finished.connect(self._on_thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        self._kind = "file"
        self.state = "playing"
        thread.start()
        self._on_state("playing", "视频已加载")
        return {"ok": True, "fps": thread.fps, "frames": thread.total,
                "width": int(thread._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),  # noqa: SLF001
                "height": int(thread._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),  # noqa: SLF001
                "duration": thread.total / max(thread.fps, 1.0)}

    # ------------------------------------------------------------------ 控制
    def stop(self) -> None:
        thread = self._thread
        self._thread = None
        if thread is not None:
            try:
                thread.stop()
                thread.wait(3000)
            except RuntimeError:
                pass          # 线程已被 Qt 回收（例如视频播完后自动 deleteLater）
        self._kind = "idle"
        self.state = "idle"
        self.state_message = "未连接"

    def _on_thread_finished(self) -> None:
        """线程自然结束（视频播完/主动停止）时断开引用，避免访问已销毁的 C++ 对象。"""
        if self.sender() is self._thread:
            self._thread = None
            self._kind = "idle"

    def pause(self) -> None:
        if isinstance(self._thread, VideoFileThread):
            self._thread.pause()

    def resume(self) -> None:
        if isinstance(self._thread, VideoFileThread):
            self._thread.resume()

    def seek(self, frame_index: int) -> None:
        if isinstance(self._thread, VideoFileThread):
            self._thread.seek(frame_index)

    def seek_seconds(self, seconds: float) -> None:
        if isinstance(self._thread, VideoFileThread):
            self._thread.seek(int(seconds * self._thread.fps))

    def set_speed(self, speed: float) -> None:
        if isinstance(self._thread, VideoFileThread):
            self._thread.set_speed(speed)

    # ------------------------------------------------------------------ 状态
    @property
    def is_stream(self) -> bool:
        return self._kind == "stream" and self._thread is not None

    @property
    def is_file(self) -> bool:
        return self._kind == "file" and self._thread is not None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    @property
    def file_info(self) -> dict:
        if isinstance(self._thread, VideoFileThread):
            return {"fps": self._thread.fps, "frames": self._thread.total,
                    "position": self._thread._pos}  # noqa: SLF001
        return {}

    def _on_state(self, state: str, message: str) -> None:
        self.state = state
        self.state_message = message
        self.state_changed.emit(state, message)

    def _on_stats(self, stats: dict) -> None:
        self.last_stats = dict(stats)
        self.stats_changed.emit(stats)
