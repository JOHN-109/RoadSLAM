"""在视频画面上绘制跟踪状态叠加层（仅使用 ASCII，避免 OpenCV 中文乱码）。"""
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .slam_engine import FrameResult

_COLORS = {
    "tracking": (80, 220, 120),
    "lost": (60, 60, 230),
    "init": (60, 190, 240),
    "idle": (170, 170, 170),
}


def draw_tracking_overlay(image: np.ndarray, result: "FrameResult",
                          draw_outliers: bool = True) -> np.ndarray:
    out = image.copy()
    color = _COLORS.get(result.status, (200, 200, 200))

    if draw_outliers and len(result.outlier_pts):
        for x, y in result.outlier_pts.astype(int):
            cv2.circle(out, (int(x), int(y)), 2, (60, 120, 220), 1, cv2.LINE_AA)
    if len(result.inlier_pts):
        for x, y in result.inlier_pts.astype(int):
            cv2.circle(out, (int(x), int(y)), 3, color, 1, cv2.LINE_AA)

    h, w = out.shape[:2]
    bar = out.copy()
    cv2.rectangle(bar, (0, 0), (w, 26), (18, 22, 30), -1)
    cv2.addWeighted(bar, 0.55, out, 0.45, 0, out)

    label = {
        "tracking": "TRACKING",
        "lost": "LOST",
        "init": "INITIALIZING",
        "idle": "IDLE",
    }.get(result.status, result.status.upper())
    text = f"{label}  inliers {result.num_inliers}/{result.num_matches}  kf {result.num_keyframes}  pts {result.num_points}"
    cv2.putText(out, text, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.circle(out, (w - 16, 13), 5, color, -1, cv2.LINE_AA)
    return out
