"""图像格式转换小工具（OpenCV BGR ↔ Qt）。"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()


def bgr_to_pixmap(bgr: np.ndarray, max_size: int = 160) -> QPixmap:
    image = bgr_to_qimage(bgr)
    pixmap = QPixmap.fromImage(image)
    if max(pixmap.width(), pixmap.height()) > max_size:
        pixmap = pixmap.scaled(max_size, max_size, Qt.KeepAspectRatio,
                               Qt.SmoothTransformation)
    return pixmap
