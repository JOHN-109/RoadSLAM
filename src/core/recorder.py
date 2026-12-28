"""会话录制：后台线程写 AVI + 按帧率抽存原始帧，避免阻塞界面。"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .export import write_ply, write_trajectory_csv, write_tum


class SessionRecorder:
    """把实时视频写成 MJPG AVI；可选按固定帧率抽存清晰帧，供 COLMAP 稠密重建。

    写盘放在独立线程里：相机 30 fps 时主线程只做入队，不会因为存 PNG 卡住画面，
    也就不会把相邻两帧的处理间隔拉大（这是之前视频建图丢跟踪的直接原因）。
    """

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.folder: Optional[Path] = None
        self.video_path: Optional[Path] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._fps = 15.0
        self._frames = 0
        self._saved = 0
        self._started_at = 0.0
        self._size = None
        self._save_frames = False
        self._frame_dir: Optional[Path] = None
        self._frame_hz = 12.0
        self._last_saved_at = 0.0
        self._queue: Optional[queue.Queue] = None
        self._thread: Optional[threading.Thread] = None
        self._closed = threading.Event()

    @property
    def active(self) -> bool:
        return self.folder is not None

    def start(self, fps: float = 15.0, name: Optional[str] = None,
              save_frames: bool = False, frame_hz: float = 12.0) -> Path:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = self.base_dir / (name or f"session_{stamp}")
        suffix = 1
        while folder.exists():
            folder = self.base_dir / f"{(name or f'session_{stamp}')}_{suffix}"
            suffix += 1
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.video_path = folder / "video.avi"
        self._save_frames = bool(save_frames)
        self._frame_dir = (folder / "frames") if save_frames else None
        if self._frame_dir is not None:
            self._frame_dir.mkdir(parents=True, exist_ok=True)
        self._fps = float(max(5.0, min(30.0, fps)))
        self._frame_hz = float(max(1.0, min(30.0, frame_hz)))
        self._frames = 0
        self._saved = 0
        self._started_at = time.time()
        self._last_saved_at = 0.0
        self._size = None
        self._writer = None
        self._closed.clear()
        self._queue = queue.Queue(maxsize=48)
        self._thread = threading.Thread(target=self._run, name="session-writer", daemon=True)
        self._thread.start()
        return folder

    # ------------------------------------------------------------------ 写入
    def write(self, frame: np.ndarray) -> None:
        if self.folder is None or frame is None or self._queue is None:
            return
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            # 写盘慢时丢最旧的一帧，保持录制队列不拖慢采集
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                pass

    def _run(self) -> None:
        while not self._closed.is_set() or (self._queue is not None and not self._queue.empty()):
            try:
                frame = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if frame is None:
                break
            try:
                self._write_one(frame)
            except Exception:
                continue

    def _write_one(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self._writer is None:
            self._writer = cv2.VideoWriter(
                str(self.video_path), cv2.VideoWriter_fourcc(*"MJPG"),
                self._fps, (w, h))
            self._size = (w, h)
        if self._writer.isOpened():
            self._writer.write(frame)
            self._frames += 1
        if self._frame_dir is not None:
            now = time.time()
            if now - self._last_saved_at >= 1.0 / self._frame_hz:
                self._last_saved_at = now
                self._saved += 1
                # JPEG q95：体积约为 PNG 的 1/6，COLMAP 同样能用
                cv2.imwrite(
                    str(self._frame_dir / f"frame_{self._saved:05d}.jpg"),
                    frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

    def stop(self) -> Optional[Path]:
        if self.folder is None:
            return None
        self._closed.set()
        if self._queue is not None:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._queue = None
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        meta = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._started_at)),
            "duration_sec": round(time.time() - self._started_at, 2),
            "frames": self._frames,
            "saved_frames": self._saved,
            "fps": self._fps,
            "frame_hz": self._frame_hz,
            "size": list(self._size) if self._size else None,
            "video": self.video_path.name if self.video_path else None,
            "frames_dir": self._frame_dir.name if self._frame_dir else None,
        }
        (self.folder / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        folder = self.folder
        self.folder = None
        self._writer = None
        self._frame_dir = None
        return folder

    # ------------------------------------------------------------ 保存结果
    def save_slam(self, folder: Path, state: dict, snapshot: dict,
                  extra: Optional[dict] = None) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        points = np.asarray(state.get("points", np.zeros((0, 3))))
        colors = np.asarray(state.get("colors", np.zeros((0, 3))))
        times = np.asarray(state.get("times", np.zeros((0,))))
        poses = np.asarray(state.get("poses", np.zeros((0, 4, 4))))

        np.savez_compressed(folder / "map.npz", points=points, colors=colors,
                            times=times, poses=poses,
                            keyframes=np.asarray(state.get("keyframes", np.zeros((0, 3)))))
        write_ply(folder / "cloud.ply", points, colors)
        write_tum(folder / "trajectory.txt", times, poses)
        write_trajectory_csv(folder / "trajectory.csv", times, poses)

        info = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "points": int(len(points)),
            "keyframes": int(snapshot.get("num_keyframes", 0)),
            "frames": int(len(times)),
            "status": snapshot.get("status", ""),
            "loops": int(snapshot.get("loops", 0)),
            "removed_dynamic": int(snapshot.get("removed_dynamic", 0)),
            "relocations": int(snapshot.get("relocations", 0)),
        }
        if extra:
            info.update(extra)
        grid_image = (snapshot or {}).get("grid_image")
        if grid_image is not None and getattr(grid_image, "size", 0):
            try:
                cv2.imwrite(str(folder / "occupancy.png"), grid_image)
            except Exception:  # noqa: BLE001
                pass
        stats = (snapshot or {}).get("grid_stats")
        if stats:
            info["occupancy"] = stats
        (folder / "slam.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
