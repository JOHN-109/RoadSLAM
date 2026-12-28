"""相机标定：棋盘格角点检测 + 张氏标定。"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class CalibrationResult:
    K: np.ndarray
    dist: np.ndarray
    rms: float
    image_size: Tuple[int, int]
    board: Tuple[int, int]
    square_size: float
    per_view_errors: List[float] = field(default_factory=list)
    created_at: str = ""

    def to_dict(self) -> dict:
        return {
            "camera_matrix": self.K.tolist(),
            "dist_coeffs": self.dist.ravel().tolist(),
            "rms": float(self.rms),
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "board": [int(self.board[0]), int(self.board[1])],
            "square_size": float(self.square_size),
            "per_view_errors": [float(e) for e in self.per_view_errors],
            "created_at": self.created_at or time.strftime("%Y-%m-%d %H:%M:%S"),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationResult":
        size = tuple(int(v) for v in data.get("image_size", [640, 480]))
        board = tuple(int(v) for v in data.get("board", [9, 6]))
        return cls(
            K=np.array(data["camera_matrix"], dtype=np.float64),
            dist=np.array(data["dist_coeffs"], dtype=np.float64),
            rms=float(data.get("rms", 0.0)),
            image_size=(size[0], size[1]),
            board=(board[0], board[1]),
            square_size=float(data.get("square_size", 25.0)),
            per_view_errors=[float(v) for v in data.get("per_view_errors", [])],
            created_at=data.get("created_at", ""),
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> Optional["CalibrationResult"]:
        path = Path(path)
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return cls.from_dict(json.load(f))
        except (OSError, KeyError, json.JSONDecodeError, ValueError):
            return None


class Calibrator:
    """收集棋盘格图像并执行标定。"""

    def __init__(self, cols: int = 9, rows: int = 6, square_size: float = 25.0) -> None:
        self.cols = int(cols)
        self.rows = int(rows)
        self.square_size = float(square_size)
        self.image_points: List[np.ndarray] = []
        self.image_size: Optional[Tuple[int, int]] = None

    def clear(self) -> None:
        self.image_points.clear()

    @property
    def count(self) -> int:
        return len(self.image_points)

    def detect(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """检测棋盘格内角点，返回 (N,1,2)。"""
        pattern = (self.cols, self.rows)
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
        try:
            found, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
        except cv2.error:
            found, corners = False, None
        if not found:
            found, corners = cv2.findChessboardCorners(
                gray, pattern,
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                corners = cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4))
        if not found or corners is None:
            return None
        return corners.astype(np.float32)

    def add(self, gray: np.ndarray, corners: Optional[np.ndarray] = None) -> bool:
        if corners is None:
            corners = self.detect(gray)
        if corners is None:
            return False
        self.image_size = (gray.shape[1], gray.shape[0])
        self.image_points.append(corners.reshape(-1, 2).astype(np.float32))
        return True

    def calibrate(self) -> Tuple[Optional[CalibrationResult], str]:
        if len(self.image_points) < 6:
            return None, f"至少需要 6 张有效棋盘格图像，当前 {len(self.image_points)} 张"
        if self.image_size is None:
            return None, "缺少图像尺寸"

        objp = np.zeros((self.rows * self.cols, 3), np.float32)
        grid = np.mgrid[0:self.cols, 0:self.rows].T.reshape(-1, 2)
        objp[:, :2] = grid * self.square_size
        object_points = [objp.copy() for _ in self.image_points]

        try:
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                object_points, self.image_points, self.image_size, None, None)
        except cv2.error as exc:
            return None, f"标定失败：{exc}"

        per_view = []
        for i, (rvec, tvec) in enumerate(zip(rvecs, tvecs)):
            proj, _ = cv2.projectPoints(object_points[i], rvec, tvec, K, dist)
            err = np.linalg.norm(proj.reshape(-1, 2) - self.image_points[i], axis=1)
            per_view.append(float(err.mean()))

        return CalibrationResult(
            K=K, dist=dist, rms=float(rms), image_size=self.image_size,
            board=(self.cols, self.rows), square_size=self.square_size,
            per_view_errors=per_view,
        ), "标定完成"
