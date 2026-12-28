"""SLAM 后台服务：把采集线程送来的帧串行送入 SlamEngine，并节流发布地图快照。"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
import traceback
from typing import Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from .overlay import draw_tracking_overlay
from .slam_engine import FrameResult, SlamEngine, SlamParams


def default_intrinsics(width: int, height: int) -> np.ndarray:
    """没有标定结果时的近似内参（水平视场角约 60°）。"""
    fx = 0.9 * max(width, height)
    fy = fx
    cx = width / 2.0 - 0.5
    cy = height / 2.0 - 0.5
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)


class _SlamWorker(QThread):
    result_ready = Signal(object, object)
    snapshot_ready = Signal(dict)
    failed = Signal(str)

    def __init__(self, engine: SlamEngine, snapshot_interval: float = 0.2,
                 scale: float = 1.0, out_size=None, parent=None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.snapshot_interval = max(0.05, float(snapshot_interval))
        self.scale = float(scale)
        self.out_size = out_size
        self._queue: queue.Queue = queue.Queue(maxsize=8)
        self._stop_event = threading.Event()

    # --------------------------------------------------------------- 外部接口
    def submit(self, image: np.ndarray, timestamp: float) -> None:
        try:
            self._queue.put_nowait(("frame", image, timestamp))
        except queue.Full:
            # 丢弃最旧帧，保证实时性
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(("frame", image, timestamp))
            except queue.Full:
                pass

    def request_reset(self) -> None:
        try:
            self._queue.put_nowait(("reset", None, 0.0))
        except queue.Full:
            pass

    def stop(self) -> None:
        self._stop_event.set()

    # ------------------------------------------------------------------- 运行
    def run(self) -> None:
        last_snapshot = 0.0
        while not self._stop_event.is_set():
            try:
                kind, image, ts = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if kind == "reset":
                with self.engine.lock:
                    self.engine.reset()
                self.snapshot_ready.emit(self.engine.snapshot())
                last_snapshot = time.time()
                continue
            try:
                work = image
                if self.scale < 0.999:
                    # 高分辨率视频先降到 ~960 长边再提特征：处理帧率翻倍，
                    # 相邻处理帧的位移也更小，跟踪更稳（稠密重建仍用原始帧）
                    work = cv2.resize(image, None, fx=self.scale, fy=self.scale,
                                      interpolation=cv2.INTER_AREA)
                result = self.engine.process(work, ts)
                annotated = draw_tracking_overlay(work, result)
                if self.scale < 0.999 and self.out_size is not None:
                    annotated = cv2.resize(annotated, self.out_size,
                                           interpolation=cv2.INTER_LINEAR)
                self.result_ready.emit(result, annotated)
                now = time.time()
                if now - last_snapshot >= self.snapshot_interval:
                    self.snapshot_ready.emit(self.engine.snapshot())
                    last_snapshot = now
            except Exception:
                tb = traceback.format_exc(limit=4)
                try:
                    log_dir = Path(__file__).resolve().parents[2] / "logs"
                    log_dir.mkdir(exist_ok=True)
                    with (log_dir / "slam_error.log").open("a", encoding="utf-8") as fh:
                        fh.write(tb + "\n" + "-" * 60 + "\n")
                except OSError:
                    pass
                self.failed.emit(tb)


class SlamService(QObject):
    """界面侧使用的 SLAM 服务。"""

    frame_processed = Signal(object, object)   # FrameResult, annotated image
    map_updated = Signal(dict)
    state_changed = Signal(str, str)
    error = Signal(str)

    def __init__(self, config, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._worker: Optional[_SlamWorker] = None
        self._engine: Optional[SlamEngine] = None
        self._snapshot: dict = {}
        self._K: Optional[np.ndarray] = None
        self._size: Tuple[int, int] = (640, 480)
        self._fps_times = []

    # ------------------------------------------------------------------ 启动
    def start(self, K: Optional[np.ndarray] = None,
              image_size: Tuple[int, int] = (640, 480),
              dist: Optional[np.ndarray] = None) -> bool:
        if self.running:
            return True
        cfg = self._config.section("slam")
        params = SlamParams.from_config(cfg)
        self._size = image_size
        self._K = np.asarray(K, dtype=np.float64) if K is not None else default_intrinsics(*image_size)
        width, height = image_size
        max_side = int(self._config.get("slam", "process_max_side", default=960))
        scale = 1.0
        if max_side > 0 and max(width, height) > max_side:
            scale = max_side / float(max(width, height))
        K_work = self._K.copy()
        if scale < 0.999:
            K_work[0, :] *= scale
            K_work[1, :] *= scale
        work_size = (int(round(width * scale)), int(round(height * scale)))
        self._engine = SlamEngine(params, K_work, work_size, dist=dist)
        interval = 1.0 / max(0.5, float(self._config.get("ui", "snapshot_hz", default=5.0)))
        worker = _SlamWorker(self._engine, interval, scale=scale, out_size=image_size)
        worker.result_ready.connect(self.frame_processed)
        worker.snapshot_ready.connect(self._on_snapshot)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()
        self.state_changed.emit("running", "SLAM 运行中")
        return True

    def stop(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.stop()
            worker.wait(4000)
        self.state_changed.emit("stopped", "SLAM 已停止")

    @property
    def running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    # ------------------------------------------------------------------ 输入
    def submit(self, image: np.ndarray, timestamp: float) -> None:
        if self._worker is not None:
            self._worker.submit(image, timestamp)

    def reset(self) -> None:
        if self._worker is not None:
            self._worker.request_reset()
            self._snapshot = {}

    # ------------------------------------------------------------------ 输出
    @property
    def snapshot(self) -> dict:
        return self._snapshot

    @property
    def engine(self) -> Optional[SlamEngine]:
        return self._engine

    def export_state(self) -> dict:
        if self._engine is None:
            return {}
        return self._engine.export_state()

    def _on_snapshot(self, snap: dict) -> None:
        self._snapshot = snap
        self.map_updated.emit(snap)

    def _on_failed(self, message: str) -> None:
        self.error.emit(message)
        # worker 捕获单帧异常后仍会继续处理下一帧，只有 worker 已退出才把整体状态置为错误
        if not self.running:
            self.state_changed.emit("error", "SLAM 处理异常，详见日志")
