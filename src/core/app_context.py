"""应用上下文：配置、摄像头、SLAM、录制器等全局共享对象。"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from PySide6.QtCore import QObject

from .calibration import CalibrationResult
from .camera_service import CameraService
from .config_manager import ConfigManager
from .recorder import SessionRecorder
from .slam_service import SlamService, default_intrinsics


class AppContext(QObject):
    def __init__(self, config: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.camera = CameraService(self)
        self.slam = SlamService(config, self)
        self.recorder = SessionRecorder(config.sessions_dir)
        self.calibration: Optional[CalibrationResult] = CalibrationResult.load(
            config.calibration_file)

    # ------------------------------------------------------------ 内参
    def intrinsics_for(self, width: int, height: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """优先使用标定结果；分辨率变化时按比例缩放内参。"""
        calib = self.calibration
        if calib is None:
            return default_intrinsics(width, height), None
        cw, ch = calib.image_size
        if cw <= 0 or ch <= 0:
            return default_intrinsics(width, height), None
        sx, sy = width / cw, height / ch
        K = calib.K.copy()
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        return K, calib.dist.copy()

    def reload_calibration(self) -> Optional[CalibrationResult]:
        self.calibration = CalibrationResult.load(self.config.calibration_file)
        return self.calibration
