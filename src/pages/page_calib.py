"""相机标定页：采集棋盘格图像，执行张氏标定并保存内参。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import (QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QMessageBox,
                               QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..core.calibration import CalibrationResult, Calibrator
from ..core.qt_utils import FunctionWorker
from ..widgets.common import PageHeader, StatusBadge
from ..widgets.image_utils import bgr_to_pixmap
from ..widgets.video_view import VideoView


class CalibPage(QWidget):
    def __init__(self, ctx, main_window=None, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.main_window = main_window
        self.calibrator = Calibrator(
            int(ctx.config.get("calibration", "board_cols", default=9)),
            int(ctx.config.get("calibration", "board_rows", default=6)),
            float(ctx.config.get("calibration", "square_size", default=25.0)))
        self._latest: np.ndarray | None = None
        self._result: CalibrationResult | None = None
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(1800)
        self._auto_timer.timeout.connect(self._auto_capture)
        self._build()
        self.ctx.camera.frame_ready.connect(self._on_frame)
        self.ctx.camera.state_changed.connect(self._on_camera_state)
        self._refresh_state()

    # ---------------------------------------------------------------- 界面
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        header = PageHeader("相机标定", "用 9×6 棋盘格标定 ESP32 摄像头；标定后实时建图会使用真实内参")
        self.badge = StatusBadge("未标定", "idle")
        header.add_action(self.badge)
        root.addWidget(header)

        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(self._build_left(), 3)
        body.addWidget(self._build_right(), 2)
        root.addLayout(body, 1)

    def _build_left(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self.video = VideoView("点击“连接相机”开始预览")
        self.video.setMinimumSize(420, 320)
        layout.addWidget(self.video, 1)

        row = QHBoxLayout()
        self.btn_connect = QPushButton("连接相机")
        self.btn_connect.setObjectName("Primary")
        self.btn_connect.clicked.connect(self._toggle_camera)
        self.btn_capture = QPushButton("采集当前帧")
        self.btn_capture.clicked.connect(self._capture)
        self.btn_auto = QPushButton("自动采集")
        self.btn_auto.setCheckable(True)
        self.btn_auto.toggled.connect(self._toggle_auto)
        row.addWidget(self.btn_connect)
        row.addWidget(self.btn_capture)
        row.addWidget(self.btn_auto)
        row.addStretch(1)
        layout.addLayout(row)

        self.status = QLabel("提示：让棋盘格完整出现在画面中，变换角度与距离采集 10~20 张。")
        self.status.setObjectName("Hint")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        return panel

    def _build_right(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(9)

        title = QLabel("标定板与结果")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(3, 20)
        self.spin_cols.setValue(self.calibrator.cols)
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(3, 20)
        self.spin_rows.setValue(self.calibrator.rows)
        self.spin_square = QDoubleSpinBox()
        self.spin_square.setRange(5.0, 200.0)
        self.spin_square.setDecimals(1)
        self.spin_square.setSuffix(" mm")
        self.spin_square.setValue(self.calibrator.square_size)
        grid.addWidget(QLabel("内角点列数"), 0, 0)
        grid.addWidget(self.spin_cols, 0, 1)
        grid.addWidget(QLabel("内角点行数"), 1, 0)
        grid.addWidget(self.spin_rows, 1, 1)
        grid.addWidget(QLabel("方格边长"), 2, 0)
        grid.addWidget(self.spin_square, 2, 1)
        layout.addLayout(grid)

        row = QHBoxLayout()
        self.count_label = QLabel("已采集 0 张（至少 6 张）")
        self.count_label.setObjectName("Muted")
        row.addWidget(self.count_label, 1)
        btn_import = QPushButton("从图片导入")
        btn_import.setObjectName("Ghost")
        btn_import.clicked.connect(self._import_images)
        row.addWidget(btn_import)
        layout.addLayout(row)

        self.thumb_list = QListWidget()
        self.thumb_list.setViewMode(QListWidget.IconMode)
        self.thumb_list.setIconSize(QSize(120, 90))
        self.thumb_list.setResizeMode(QListWidget.Adjust)
        self.thumb_list.setMovement(QListWidget.Static)
        self.thumb_list.setSpacing(4)
        self.thumb_list.setMinimumHeight(150)
        layout.addWidget(self.thumb_list, 1)

        row2 = QHBoxLayout()
        self.btn_calibrate = QPushButton("执行标定")
        self.btn_calibrate.setObjectName("Primary")
        self.btn_calibrate.clicked.connect(self._calibrate)
        self.btn_clear = QPushButton("清空")
        self.btn_clear.clicked.connect(self._clear)
        row2.addWidget(self.btn_calibrate)
        row2.addWidget(self.btn_clear)
        row2.addStretch(1)
        layout.addLayout(row2)

        self.result_view = QPlainTextEdit()
        self.result_view.setReadOnly(True)
        self.result_view.setPlaceholderText("标定结果将显示在这里：内参矩阵、畸变系数、重投影误差…")
        self.result_view.setMinimumHeight(150)
        layout.addWidget(self.result_view, 1)

        self.btn_save = QPushButton("保存并应用内参")
        self.btn_save.setObjectName("Primary")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save)
        layout.addWidget(self.btn_save)
        return panel

    # ---------------------------------------------------------------- 相机
    def _toggle_camera(self) -> None:
        if self.ctx.camera.is_stream:
            self.ctx.camera.stop()
            self.btn_connect.setText("连接相机")
            self.video.set_placeholder("预览已停止")
            return
        url = str(self.ctx.config.get("camera", "url", default=""))
        self.ctx.camera.open_stream(
            url, float(self.ctx.config.get("camera", "reconnect_interval", default=2.0)))
        self.btn_connect.setText("断开相机")

    def _on_camera_state(self, state: str, message: str) -> None:
        if state == "connected":
            self.status.setText("相机已连接。把棋盘格放平或倾斜，点击“采集当前帧”。")
        elif state == "reconnecting":
            self.status.setText(message)
        elif state in ("stopped", "idle"):
            self.btn_connect.setText("连接相机")

    def _on_frame(self, image, timestamp: float) -> None:
        self._latest = image
        self.video.set_frame(image)

    # -------------------------------------------------------------- 采集
    def _read_board(self):
        if self._latest is None:
            return None, None
        gray = cv2.cvtColor(self._latest, cv2.COLOR_BGR2GRAY)
        corners = self.calibrator.detect(gray)
        return gray, corners

    def _capture(self) -> None:
        if self._latest is None:
            QMessageBox.information(self, "提示", "请先连接相机或导入图片。")
            return
        gray, corners = self._read_board()
        if corners is None:
            self.status.setText("未检测到棋盘格。请让整块棋盘格完整、清晰地出现在画面中，避免反光。")
            return
        if self.calibrator.add(gray, corners):
            self._add_thumbnail(cv2.drawChessboardCorners(
                self._latest.copy(), (self.calibrator.cols, self.calibrator.rows),
                corners.reshape(-1, 1, 2), True))
            self._refresh_state()

    def _auto_capture(self) -> None:
        if self._latest is None:
            return
        if self.calibrator.count >= 25:
            self.btn_auto.setChecked(False)
            return
        gray, corners = self._read_board()
        if corners is None:
            return
        if self.calibrator.image_points:
            last = self.calibrator.image_points[-1]
            if last.shape == corners.reshape(-1, 2).shape:
                diff = np.linalg.norm(last - corners.reshape(-1, 2), axis=1).mean()
                if diff < 12.0:
                    return  # 与上一张太相似，跳过
        if self.calibrator.add(gray, corners):
            self._add_thumbnail(cv2.drawChessboardCorners(
                self._latest.copy(), (self.calibrator.cols, self.calibrator.rows),
                corners.reshape(-1, 1, 2), True))
            self._refresh_state()

    def _toggle_auto(self, enabled: bool) -> None:
        if enabled:
            if self._latest is None:
                QMessageBox.information(self, "提示", "请先连接相机。")
                self.btn_auto.setChecked(False)
                return
            self._auto_timer.start()
            self.status.setText("自动采集中：每 1.8 秒尝试采集一次，变换棋盘格角度以获得更好结果。")
        else:
            self._auto_timer.stop()

    def _import_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择棋盘格图片", "", "图片 (*.png *.jpg *.jpeg *.bmp)")
        if not files:
            return
        added = 0
        for path in files:
            image = cv2.imread(path)
            if image is None:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            corners = self.calibrator.detect(gray)
            if corners is None:
                continue
            if self.calibrator.add(gray, corners):
                self._add_thumbnail(cv2.drawChessboardCorners(
                    image, (self.calibrator.cols, self.calibrator.rows),
                    corners.reshape(-1, 1, 2), True))
                added += 1
        self._refresh_state()
        self.status.setText(f"从 {len(files)} 张图片中成功导入 {added} 张。")

    def _add_thumbnail(self, image: np.ndarray) -> None:
        item = QListWidgetItem(f"#{self.calibrator.count}")
        item.setIcon(bgr_to_pixmap(image, 120))
        item.setTextAlignment(Qt.AlignHCenter)
        self.thumb_list.addItem(item)
        self.thumb_list.scrollToBottom()

    def _clear(self) -> None:
        self.calibrator.clear()
        self.thumb_list.clear()
        self._result = None
        self.result_view.clear()
        self.btn_save.setEnabled(False)
        self._refresh_state()

    # -------------------------------------------------------------- 标定
    def _calibrate(self) -> None:
        if self.calibrator.count < 6:
            QMessageBox.information(self, "提示", "至少需要 6 张有效图像，请继续采集。")
            return
        cols = self.spin_cols.value()
        rows = self.spin_rows.value()
        square = self.spin_square.value()
        points = [p.copy() for p in self.calibrator.image_points]
        size = self.calibrator.image_size
        self.status.setText("正在执行标定，请稍候…")
        self.btn_calibrate.setEnabled(False)

        def run():
            cal = Calibrator(cols, rows, square)
            cal.image_points = points
            cal.image_size = size
            return cal.calibrate()

        worker = FunctionWorker(run)
        worker.result_ready.connect(self._on_calibrated)
        worker.failed.connect(self._on_calib_failed)
        worker.finished.connect(lambda: self.btn_calibrate.setEnabled(True))
        self._worker = worker
        worker.start()

    def _on_calibrated(self, payload) -> None:
        result, message = payload
        if result is None:
            self.status.setText(message)
            return
        self._result = result
        self.result_view.setPlainText(self._format_result(result))
        self.btn_save.setEnabled(True)
        self.status.setText("标定完成，点击“保存并应用内参”写入 config/camera_calibration.json")

    def _on_calib_failed(self, message: str) -> None:
        self.status.setText("标定失败：" + message.strip().splitlines()[-1])

    def _format_result(self, result: CalibrationResult) -> str:
        K = result.K
        d = result.dist.ravel()
        lines = [
            f"重投影误差 RMS ：{result.rms:.3f} px",
            f"图像尺寸       ：{result.image_size[0]} × {result.image_size[1]}",
            f"标定板          ：{result.board[0]} × {result.board[1]}（内角点），"
            f"方格 {result.square_size:.1f} mm",
            "",
            "内参矩阵 K：",
            f"  [ {K[0, 0]:10.3f}  {K[0, 1]:8.3f}  {K[0, 2]:9.3f} ]",
            f"  [ {K[1, 0]:10.3f}  {K[1, 1]:8.3f}  {K[1, 2]:9.3f} ]",
            f"  [ {K[2, 0]:10.3f}  {K[2, 1]:8.3f}  {K[2, 2]:9.3f} ]",
            "",
            "畸变系数 [k1 k2 p1 p2 k3]：",
            "  " + "  ".join(f"{v: .5f}" for v in d),
        ]
        if result.per_view_errors:
            errors = "  ".join(f"{e:.2f}" for e in result.per_view_errors)
            lines += ["", f"每张图像平均误差（px）：{errors}"]
        lines += ["", "说明：RMS 小于 1.0 px 表示标定质量良好。"]
        return "\n".join(lines)

    def _save(self) -> None:
        if self._result is None:
            return
        path = Path(self.ctx.config.calibration_file)
        self._result.save(path)
        self.ctx.reload_calibration()
        self.ctx.config.set(self.spin_cols.value(), "calibration", "board_cols")
        self.ctx.config.set(self.spin_rows.value(), "calibration", "board_rows")
        self.ctx.config.set(self.spin_square.value(), "calibration", "square_size")
        self.ctx.config.save()
        self._refresh_state()
        self.status.setText(f"内参已保存：{path}")

    # ---------------------------------------------------------------- 状态
    def _refresh_state(self) -> None:
        count = self.calibrator.count
        self.count_label.setText(f"已采集 {count} 张（至少 6 张）")
        calib = self.ctx.calibration
        if calib is not None:
            self.badge.set_state("ok", f"已标定 · RMS {calib.rms:.2f}px")
        else:
            self.badge.set_state("idle", "未标定")

    def on_leave(self) -> None:
        self._auto_timer.stop()
        self.btn_auto.setChecked(False)
        self.ctx.camera.stop()
