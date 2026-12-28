"""记录回放页：回放录像，并可离线重建稀疏点云与轨迹。"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QSlider, QSplitter, QVBoxLayout,
                               QWidget)

from ..widgets.common import PageHeader, StatCard
from ..widgets.gl_view import PointCloudView
from ..widgets.video_view import VideoView


class ReplayPage(QWidget):
    def __init__(self, ctx, main_window=None, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.main_window = main_window
        self._total = 0
        self._slider_dragging = False
        self._last_snapshot: dict = {}
        self._build()
        self._connect_signals()
        self._timer = QTimer(self)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._update_labels)
        self._timer.start()

    # ---------------------------------------------------------------- 界面
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        header = PageHeader("记录回放", "回放 sessions 中的录像；勾选“播放时建图”可离线重建点云与轨迹")
        self.badge = QLabel("未加载录像")
        self.badge.setObjectName("Hint")
        header.add_action(self.badge)
        root.addWidget(header)

        root.addWidget(self._build_toolbar())

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setSizes([600, 720])
        root.addWidget(splitter, 1)

    def _build_toolbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("PanelSoft")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        self.btn_open = QPushButton("选择录像…")
        self.btn_open.setObjectName("Primary")
        self.btn_open.clicked.connect(self._choose_file)
        layout.addWidget(self.btn_open)

        self.lbl_path = QLabel("未选择文件")
        self.lbl_path.setObjectName("PathValue")
        self.lbl_path.setMinimumWidth(220)
        layout.addWidget(self.lbl_path, 1)

        self.btn_play = QPushButton("播放")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self._toggle_play)
        layout.addWidget(self.btn_play)

        self.combo_speed = QComboBox()
        for text, value in (("0.5×", 0.5), ("1×", 1.0), ("2×", 2.0), ("4×", 4.0)):
            self.combo_speed.addItem(text, value)
        self.combo_speed.setCurrentIndex(1)
        self.combo_speed.currentIndexChanged.connect(self._on_speed)
        layout.addWidget(self.combo_speed)

        self.btn_build = QPushButton("开始重建")
        self.btn_build.setEnabled(False)
        self.btn_build.clicked.connect(self._toggle_slam)
        layout.addWidget(self.btn_build)

        self.btn_export = QPushButton("导出结果")
        self.btn_export.setEnabled(False)
        self.btn_export.setObjectName("Ghost")
        self.btn_export.clicked.connect(self._export)
        layout.addWidget(self.btn_export)
        return bar

    def _build_left(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.video = VideoView("选择录像文件后开始回放")
        self.video.setMinimumSize(420, 300)
        layout.addWidget(self.video, 1)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        layout.addWidget(self.slider)

        row = QHBoxLayout()
        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setObjectName("Hint")
        self.lbl_progress = QLabel("")
        self.lbl_progress.setObjectName("Hint")
        row.addWidget(self.lbl_time)
        row.addStretch(1)
        row.addWidget(self.lbl_progress)
        layout.addLayout(row)

        stats = QHBoxLayout()
        stats.setSpacing(8)
        self.card_fps = StatCard("视频帧率", "0.0", "fps")
        self.card_points = StatCard("地图点", "0", "个", accent="#f472b6")
        self.card_kf = StatCard("关键帧", "0", "帧", accent="#a78bfa")
        for card in (self.card_fps, self.card_points, self.card_kf):
            stats.addWidget(card, 1)
        layout.addLayout(stats)
        return panel

    def _build_right(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        title = QLabel("重建结果")
        title.setObjectName("SectionTitle")
        bar.addWidget(title)
        bar.addStretch(1)
        btn_reset = QPushButton("复位视角")
        btn_reset.setObjectName("Ghost")
        btn_reset.clicked.connect(lambda: self.gl.reset_view())
        bar.addWidget(btn_reset)
        layout.addLayout(bar)

        self.gl = PointCloudView()
        self.gl.setMinimumSize(380, 320)
        layout.addWidget(self.gl, 1)

        tip = QLabel("提示：离线重建不要求实时性，可以适当放慢播放速度，让 ORB 特征匹配更稳定。")
        tip.setObjectName("Hint")
        tip.setWordWrap(True)
        layout.addWidget(tip)
        return panel

    # ---------------------------------------------------------------- 信号
    def _connect_signals(self) -> None:
        camera = self.ctx.camera
        camera.frame_ready.connect(self._on_frame)
        camera.playback_progress.connect(self._on_progress)
        camera.playback_finished.connect(self._on_finished)
        camera.state_changed.connect(self._on_state)
        slam = self.ctx.slam
        slam.frame_processed.connect(self._on_result)
        slam.map_updated.connect(self._on_map)

    # ---------------------------------------------------------------- 文件
    def _choose_file(self) -> None:
        start_dir = str(self.ctx.config.sessions_dir)
        path, _ = QFileDialog.getOpenFileName(
            self, "选择录像文件", start_dir, "视频 (*.avi *.mp4 *.mkv *.mov);;所有文件 (*)")
        if path:
            self.load_file(path)

    def load_file(self, path: str) -> None:
        info = self.ctx.camera.open_file(path)
        if not info.get("ok"):
            QMessageBox.warning(self, "提示", info.get("error", "无法打开视频文件"))
            return
        self.ctx.camera.pause()
        self._total = int(info.get("frames", 0))
        self.card_fps.set_value(f"{float(info.get('fps', 0.0)):.1f}")
        self.lbl_path.setText(Path(path).name)
        self.badge.setText(f"已加载 · {info.get('duration', 0):.0f}s")
        self.btn_play.setEnabled(True)
        self.btn_build.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.btn_play.setText("播放")
        self.slider.setRange(0, max(1, self._total))
        self.slider.setValue(0)
        self.gl.clear()
        self.card_points.set_value("0")
        self.card_kf.set_value("0")
        self._update_labels()

    def _toggle_play(self) -> None:
        if self.ctx.camera.is_file:
            if self.btn_play.text() == "播放":
                self.ctx.camera.resume()
                self.btn_play.setText("暂停")
            else:
                self.ctx.camera.pause()
                self.btn_play.setText("播放")

    def _on_speed(self) -> None:
        self.ctx.camera.set_speed(float(self.combo_speed.currentData() or 1.0))

    def _on_slider_pressed(self) -> None:
        self._slider_dragging = True

    def _on_slider_released(self) -> None:
        self._slider_dragging = False
        if self.ctx.camera.is_file:
            self.ctx.camera.seek(self.slider.value())

    # ---------------------------------------------------------------- 重建
    def _toggle_slam(self) -> None:
        if self.ctx.slam.running:
            self.ctx.slam.stop()
            self.btn_build.setText("开始重建")
            return
        info = self.ctx.camera.file_info
        if not info:
            QMessageBox.information(self, "提示", "请先选择录像文件。")
            return
        frame = getattr(self, "_latest_frame", None)
        if frame is not None:
            width, height = frame.shape[1], frame.shape[0]
        else:
            width, height = 640, 480
        K, dist = self.ctx.intrinsics_for(width, height)
        self.ctx.slam.start(K, (width, height), dist)
        self.gl.clear()
        self.card_points.set_value("0")
        self.card_kf.set_value("0")
        self.btn_build.setText("停止重建")
        self.ctx.camera.seek(0)
        self.ctx.camera.resume()
        self.btn_play.setText("暂停")

    def _on_frame(self, image, timestamp: float) -> None:
        if not self.isVisible() or image is None:
            return
        self._latest_frame = image
        if self.ctx.slam.running:
            self.ctx.slam.submit(image, timestamp)
        else:
            self.video.set_frame(image)

    def _on_result(self, result, annotated) -> None:
        if annotated is not None and self.isVisible():
            self.video.set_frame(annotated)
        self._last_result = result

    def _on_map(self, snapshot: dict) -> None:
        if not snapshot or not self.isVisible():
            return
        self._last_snapshot = snapshot
        self.gl.update_cloud(snapshot.get("points"), snapshot.get("colors"),
                             snapshot.get("trajectory"), snapshot.get("current_pose"))
        self.card_points.set_value(str(snapshot.get("num_points", 0)))
        self.card_kf.set_value(str(snapshot.get("num_keyframes", 0)))

    def _on_progress(self, position: int, total: int) -> None:
        if not self._slider_dragging:
            self.slider.blockSignals(True)
            self.slider.setValue(position)
            self.slider.blockSignals(False)
        self._total = max(total, 1)
        self._update_labels()

    def _on_finished(self) -> None:
        self.btn_play.setText("播放")
        self.lbl_progress.setText("播放结束")
        if self.ctx.slam.running:
            self.ctx.slam.stop()
            self.btn_build.setText("开始重建")

    def _on_state(self, state: str, message: str) -> None:
        if state == "stopped":
            self.btn_play.setText("播放")

    # ---------------------------------------------------------------- 状态
    def _update_labels(self, *_args) -> None:
        info = self.ctx.camera.file_info
        if not info:
            return
        fps = max(1.0, float(info.get("fps", 25.0)))
        pos = int(info.get("position", 0))
        total = self._total or int(info.get("frames", 0))
        self.lbl_time.setText(f"{self._fmt(pos / fps)} / {self._fmt(total / fps)}")
        self.lbl_progress.setText(f"{pos} / {total} 帧")

    @staticmethod
    def _fmt(seconds: float) -> str:
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _export(self) -> None:
        state = self.ctx.slam.export_state()
        if not state or len(state.get("points", [])) == 0:
            QMessageBox.information(self, "提示", "还没有重建结果，先播放并运行“开始重建”。")
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = Path(self.ctx.config.sessions_dir) / f"replay_{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        self.ctx.recorder.save_slam(folder, state, self._last_snapshot,
                                    {"source": "replay", "video": self.lbl_path.text()})
        self.lbl_progress.setText(f"已导出到 {folder.name}")

    def on_leave(self) -> None:
        if self.ctx.slam.running:
            self.ctx.slam.stop()
        self.ctx.camera.stop()
        self.btn_play.setText("播放")
        self.btn_build.setText("开始重建")
