"""视频显示控件：等比缩放绘制 BGR 帧，支持占位提示与角标。"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget


class VideoView(QWidget):
    def __init__(self, placeholder: str = "等待视频信号…", parent=None) -> None:
        super().__init__(parent)
        self._image: Optional[QImage] = None
        self._placeholder = placeholder
        self._badge = ""
        self._badge_color = QColor("#22d3ee")
        self.setMinimumSize(320, 240)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

    # ------------------------------------------------------------------ 数据
    def set_frame(self, frame: Optional[np.ndarray]) -> None:
        if frame is None:
            self._image = None
            self.update()
            return
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self._image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def set_badge(self, text: str, color: str = "#22d3ee") -> None:
        self._badge = text
        self._badge_color = QColor(color)
        self.update()

    def clear(self) -> None:
        self._image = None
        self.update()

    # ------------------------------------------------------------------ 绘制
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#070a0f"))

        if self._image is None:
            painter.setPen(QPen(QColor("#334155")))
            font = QFont()
            font.setPointSize(11)
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter, self._placeholder)
            painter.end()
            return

        target = self._fit_rect(self._image.width(), self._image.height())
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawImage(target, self._image)

        painter.setPen(QPen(QColor(35, 45, 60), 1))
        painter.drawRect(target.adjusted(0, 0, -1, -1))

        if self._badge:
            font = QFont()
            font.setPointSize(9)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            text_w = metrics.horizontalAdvance(self._badge) + 16
            rect = QRect(target.left() + 10, target.top() + 10, text_w, 22)
            painter.setBrush(QColor(10, 14, 20, 190))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(rect, 6, 6)
            painter.setPen(QPen(self._badge_color))
            painter.drawText(rect, Qt.AlignCenter, self._badge)
        painter.end()

    def _fit_rect(self, img_w: int, img_h: int) -> QRect:
        if img_w <= 0 or img_h <= 0:
            return self.rect()
        avail_w, avail_h = self.width(), self.height()
        scale = min(avail_w / img_w, avail_h / img_h)
        w = int(img_w * scale)
        h = int(img_h * scale)
        x = (avail_w - w) // 2
        y = (avail_h - h) // 2
        return QRect(x, y, w, h)
