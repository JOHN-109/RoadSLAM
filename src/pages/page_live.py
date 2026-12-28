"""建图与重建页：摄像头实时稀疏点云 + 轨迹，一键生成稠密点云（COLMAP）。

一条流程：连接摄像头 → 开始建图（实时稀疏点云/轨迹）→ 录制（含原始帧）
→ 停止录制 →「生成稠密点云」→ 同一三维视图切换查看稠密点云 → 另存 PLY。
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QSlider, QSplitter, QStackedWidget, QVBoxLayout, QWidget)

from ..core import ply_io
from ..core.net_utils import set_camera_config
from ..core.qt_utils import FunctionWorker
from ..core.reconstruction import find_colmap
from ..widgets.common import AuxChip, PageHeader, StatCard, StatusBadge
from ..widgets.gl_view import PointCloudView, orient_horizontal
from ..widgets.image_utils import bgr_to_pixmap
from ..widgets.video_view import VideoView
from .page_recon import ReconThread

STATUS_TEXT = {
    "init": "初始化中",
    "tracking": "跟踪正常",
    "lost": "跟踪丢失",
    "relocalizing": "重定位中",
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv", ".m4v"}


def _has_frames(folder: Path) -> bool:
    if not folder.is_dir():
        return False
    return any(p.suffix.lower() in IMAGE_SUFFIXES for p in folder.iterdir() if p.is_file())


def _videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)


class LivePage(QWidget):
    def __init__(self, ctx, main_window=None, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.main_window = main_window
        self._frame_times: deque[float] = deque(maxlen=60)
        self._frame_size = (640, 480)
        self._last_snapshot: dict = {}
        self._workers: list[FunctionWorker] = []
        self._connected_at = 0.0
        self._warn_shown = False
        self._video_path = ""
        self._video_loaded = False
        self._video_ended = False

        self._last_session: Path | None = None
        self._dense_pts: np.ndarray | None = None
        self._dense_cols: np.ndarray | None = None
        self._dense_result: dict = {}
        self._recon: ReconThread | None = None
        self._recon_log: list[str] = []
        self._dense_started = 0.0
        self._mode = "sparse"
        self._last_grid_image = None
        self._last_grid_stats: dict = {}

        self._build()
        self._connect_signals()
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._update_fps_label)
        self._timer.start()

    # ---------------------------------------------------------------- 界面
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        header = PageHeader(
            "建图与重建",
            "一条流程：连接摄像头 → 实时稀疏点云与轨迹 → 停止录制后生成稠密点云")
        self.badge_camera = StatusBadge("摄像头未连接", "idle")
        header.add_action(self.badge_camera)
        self.badge_slam = StatusBadge("SLAM 空闲", "idle")
        header.add_action(self.badge_slam)
        root.addWidget(header)

        root.addWidget(self._build_toolbar())

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setSizes([620, 720])
        root.addWidget(splitter, 1)

        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet(
            "background: #2a1f0a; border: 1px solid #7c5a12; border-radius: 8px;"
            " color: #fbbf24; padding: 8px 12px; font-size: 12px;")
        self.warning.hide()
        root.addWidget(self.warning)

    def _build_toolbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("PanelSoft")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        self.combo_source = QComboBox()
        self.combo_source.addItem("ESP32 摄像头", "camera")
        self.combo_source.addItem("本地视频", "video")
        self.combo_source.setToolTip("选择实时建图的数据源：ESP32 网络摄像头，或已有的视频文件")
        self.combo_source.currentIndexChanged.connect(self._on_source_changed)
        layout.addWidget(self.combo_source)

        self.edit_url = QLineEdit(str(self.ctx.config.get("camera", "url", default="")))
        self.edit_url.setMinimumWidth(170)
        self.edit_url.setToolTip("ESP32 MJPEG 流地址，例如 http://192.168.4.1:81/stream")
        layout.addWidget(self.edit_url, 1)

        self.btn_browse = QPushButton("选择视频")
        self.btn_browse.setToolTip("选一个本地视频文件，用它的画面实时建图")
        self.btn_browse.clicked.connect(self._browse_video)
        self.btn_browse.hide()
        layout.addWidget(self.btn_browse)

        self.btn_connect = QPushButton("连接")
        self.btn_connect.setObjectName("Primary")
        self.btn_connect.setMinimumWidth(70)
        self.btn_connect.clicked.connect(self._toggle_stream)
        layout.addWidget(self.btn_connect)

        self.combo_res = QComboBox()
        self.combo_res.addItem("640×480", 1)
        self.combo_res.addItem("320×240", 0)
        current = int(self.ctx.config.get("camera", "width", default=640))
        self.combo_res.setCurrentIndex(0 if current >= 640 else 1)
        self.combo_res.setToolTip("切换 ESP32 输出分辨率（会重新连接视频流）")
        self.combo_res.currentIndexChanged.connect(self._on_resolution_changed)
        layout.addWidget(self.combo_res)

        self.combo_speed = QComboBox()
        for text, value in (("0.5×", 0.5), ("1×", 1.0), ("2×", 2.0), ("4×", 4.0)):
            self.combo_speed.addItem(text, value)
        self.combo_speed.setCurrentIndex(1)
        self.combo_speed.setToolTip("视频播放速度：1× 就是按原速“像实时一样”建图")
        self.combo_speed.currentIndexChanged.connect(self._on_speed_changed)
        self.combo_speed.hide()
        layout.addWidget(self.combo_speed)

        line = QFrame()
        line.setObjectName("Divider")
        line.setFrameShape(QFrame.VLine)
        line.setStyleSheet("background: #22304a; max-width: 1px;")
        layout.addWidget(line)

        self.btn_slam = QPushButton("开始建图")
        self.btn_slam.setObjectName("Primary")
        self.btn_slam.setMinimumWidth(92)
        self.btn_slam.clicked.connect(self._toggle_slam)
        layout.addWidget(self.btn_slam)

        self.btn_record = QPushButton("录制")
        self.btn_record.setCheckable(True)
        self.btn_record.setToolTip("录制视频到 sessions 目录；勾选“存原始帧”可同时保存每帧 PNG 供稠密重建")
        self.btn_record.clicked.connect(self._toggle_record)
        layout.addWidget(self.btn_record)

        self.chk_raw = QCheckBox("存原始帧")
        self.chk_raw.setToolTip("录制时额外把每一帧存成 PNG，稠密重建优先使用这些原始帧")
        self.chk_raw.setChecked(True)
        layout.addWidget(self.chk_raw)

        self.btn_reset = QPushButton("重置")
        self.btn_reset.setToolTip("清空地图并重新初始化")
        self.btn_reset.clicked.connect(self._reset_slam)
        layout.addWidget(self.btn_reset)

        self.btn_save = QPushButton("保存结果")
        self.btn_save.setToolTip("导出稀疏点云 PLY、TUM 轨迹与地图数据")
        self.btn_save.clicked.connect(self._save_result)
        layout.addWidget(self.btn_save)
        return bar

    def _build_left(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.video = VideoView("点击“连接”获取 ESP32 实时画面")
        self.video.setMinimumSize(420, 300)
        layout.addWidget(self.video, 1)

        self.status_line = QLabel("等待连接…")
        self.status_line.setObjectName("Hint")
        self.status_line.setWordWrap(True)
        layout.addWidget(self.status_line)

        stats = QGridLayout()
        stats.setSpacing(8)
        self.card_fps = StatCard("帧率", "0.0", "fps")
        self.card_kps = StatCard("特征点", "0", "个", accent="#38bdf8")
        self.card_inliers = StatCard("PnP 内点", "0", "个", accent="#22c55e")
        self.card_kf = StatCard("关键帧", "0", "帧", accent="#a78bfa")
        self.card_points = StatCard("地图点", "0", "个", accent="#f472b6")
        self.card_reproj = StatCard("重投影误差", "--", "px", accent="#fbbf24")
        for i, card in enumerate((self.card_fps, self.card_kps, self.card_inliers,
                                  self.card_kf, self.card_points, self.card_reproj)):
            stats.addWidget(card, i // 3, i % 3)
        layout.addLayout(stats)
        return panel

    def _build_right(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.lbl_cloud_title = QLabel("稀疏点云地图")
        self.lbl_cloud_title.setObjectName("SectionTitle")
        bar.addWidget(self.lbl_cloud_title)

        self.btn_mode_sparse = QPushButton("稀疏")
        self.btn_mode_sparse.setObjectName("Ghost")
        self.btn_mode_sparse.setCheckable(True)
        self.btn_mode_sparse.setChecked(True)
        self.btn_mode_sparse.setToolTip("实时 SLAM 的稀疏点云与轨迹")
        self.btn_mode_sparse.clicked.connect(lambda: self._set_mode("sparse"))

        self.btn_mode_grid = QPushButton("栅格地图")
        self.btn_mode_grid.setObjectName("Ghost")
        self.btn_mode_grid.setCheckable(True)
        self.btn_mode_grid.setToolTip("二维占用栅格：可通行区域、障碍、轨迹与覆盖率")
        self.btn_mode_grid.clicked.connect(lambda: self._set_mode("grid"))

        self.btn_mode_dense = QPushButton("稠密")
        self.btn_mode_dense.setObjectName("Ghost")
        self.btn_mode_dense.setCheckable(True)
        self.btn_mode_dense.setToolTip("COLMAP 稠密重建的点云")
        self.btn_mode_dense.clicked.connect(lambda: self._set_mode("dense"))
        self.btn_mode_dense.hide()
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.btn_mode_sparse)
        self.mode_group.addButton(self.btn_mode_grid)
        self.mode_group.addButton(self.btn_mode_dense)
        bar.addWidget(self.btn_mode_sparse)
        bar.addWidget(self.btn_mode_grid)
        bar.addWidget(self.btn_mode_dense)

        bar.addStretch(1)
        btn_top = QPushButton("俯视")
        btn_top.setObjectName("Ghost")
        btn_top.clicked.connect(lambda: self.gl.top_view())
        btn_side = QPushButton("侧视")
        btn_side.setObjectName("Ghost")
        btn_side.clicked.connect(lambda: self.gl.side_view())
        btn_reset_view = QPushButton("复位视角")
        btn_reset_view.setObjectName("Ghost")
        btn_reset_view.clicked.connect(lambda: self.gl.reset_view())
        bar.addWidget(btn_top)
        bar.addWidget(btn_side)
        bar.addWidget(btn_reset_view)
        layout.addLayout(bar)

        self.view_stack = QStackedWidget()
        self.gl = PointCloudView()
        self.gl.setMinimumSize(380, 300)
        self.view_stack.addWidget(self.gl)
        self.grid_label = QLabel("开始建图后，这里显示二维占用栅格地图（可通行区域 / 障碍 / 轨迹 / 覆盖率）")
        self.grid_label.setObjectName("Hint")
        self.grid_label.setAlignment(Qt.AlignCenter)
        self.grid_label.setWordWrap(True)
        self.grid_label.setMinimumSize(380, 300)
        self.grid_label.setStyleSheet("background: #070b11; border-radius: 8px;")
        self.view_stack.addWidget(self.grid_label)
        layout.addWidget(self.view_stack, 1)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("点大小"))
        self.slider_size = QSlider(Qt.Horizontal)
        self.slider_size.setRange(1, 10)
        self.slider_size.setValue(int(self.ctx.config.get("ui", "point_size", default=3)))
        self.slider_size.valueChanged.connect(self.gl.set_point_size)
        size_row.addWidget(self.slider_size, 1)
        self.gl.set_point_size(self.slider_size.value())
        layout.addLayout(size_row)

        self.gl.setToolTip("绿色点为地图点，青色折线为相机轨迹，黄色视锥为当前相机位姿。")
        # 视图说明文字保留为隐藏标签，_set_mode 会更新它并同步到提示中
        self.lbl_hint = QLabel("")
        self.lbl_hint.setObjectName("Hint")
        self.lbl_hint.setVisible(False)

        aux_row = QHBoxLayout()
        aux_row.setSpacing(8)
        self.chip_loop = AuxChip("回环 / 重定位", "0 / 0", accent="#a78bfa")
        self.chip_loop.setToolTip("回环检测与重定位：重访旧区域时闭合轨迹（点击查看说明）")
        self.chip_loop.clicked.connect(self._show_aux_tip)
        self.chip_dyn = AuxChip("动态点已剔除", "0 个", accent="#f97316")
        self.chip_dyn.setToolTip("动态物体剔除：被判定为动态的地图点（如走动行人）")
        self.chip_grid = AuxChip("栅格覆盖率", "0.0%", accent="#22c55e")
        self.chip_grid.setToolTip("二维占用栅格地图：可通行区域与障碍（点击切换到栅格地图）")
        self.chip_grid.clicked.connect(lambda: self._set_mode("grid"))
        for chip in (self.chip_loop, self.chip_dyn, self.chip_grid):
            aux_row.addWidget(chip, 1)
        layout.addLayout(aux_row)

        layout.addWidget(self._build_dense_panel())
        return panel

    def _build_dense_panel(self) -> QFrame:
        box = QFrame()
        box.setObjectName("PanelSoft")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.btn_dense = QPushButton("生成稠密点云")
        self.btn_dense.setObjectName("Primary")
        self.btn_dense.setToolTip("用本次录制的帧跑 COLMAP：稀疏定位 → 稠密匹配 → 彩色点云")
        self.btn_dense.clicked.connect(self._generate_dense)
        self.btn_dense.setEnabled(False)

        self.btn_dense_export = QPushButton("另存 PLY")
        self.btn_dense_export.setObjectName("Ghost")
        self.btn_dense_export.setToolTip("把稠密点云另存为 PLY（可用 MeshLab / CloudCompare 打开）")
        self.btn_dense_export.clicked.connect(self._export_dense_ply)
        self.btn_dense_export.setEnabled(False)

        self.btn_dense_dir = QPushButton("打开目录")
        self.btn_dense_dir.setObjectName("Ghost")
        self.btn_dense_dir.clicked.connect(self._open_session_dir)

        row.addWidget(self.btn_dense)
        row.addWidget(self.btn_dense_export)
        row.addWidget(self.btn_dense_dir)

        self.chk_geom = QCheckBox("几何一致性校验")
        self.chk_geom.setChecked(True)
        self.chk_geom.setToolTip("开启后稠密匹配会多跑一遍校验：点云更干净，但耗时约多 60%。"
                                 "赶时间可关掉，先看大致结构。")
        row.addWidget(self.chk_geom)
        row.addStretch(1)
        layout.addLayout(row)

        self.dense_progress = QProgressBar()
        self.dense_progress.setTextVisible(False)
        self.dense_progress.setMaximumHeight(6)
        self.dense_progress.hide()
        layout.addWidget(self.dense_progress)

        self.dense_status = QLabel(self._colmap_hint())
        self.dense_status.setObjectName("Hint")
        self.dense_status.setWordWrap(True)
        layout.addWidget(self.dense_status)

        self.dense_log = QPlainTextEdit()
        self.dense_log.setReadOnly(True)
        self.dense_log.setMaximumBlockCount(4000)
        self.dense_log.setMaximumHeight(96)
        self.dense_log.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        self.dense_log.hide()
        layout.addWidget(self.dense_log)
        return box

    # ---------------------------------------------------------------- 信号
    def _connect_signals(self) -> None:
        camera = self.ctx.camera
        camera.frame_ready.connect(self._on_frame)
        camera.state_changed.connect(self._on_camera_state)
        camera.stats_changed.connect(self._on_camera_stats)
        camera.playback_finished.connect(self._on_playback_finished)
        camera.playback_progress.connect(self._on_playback_progress)
        slam = self.ctx.slam
        slam.frame_processed.connect(self._on_slam_result)
        slam.map_updated.connect(self._on_map)
        slam.state_changed.connect(self._on_slam_state)
        slam.error.connect(self._on_slam_error)

    # ---------------------------------------------------------------- 相机
    def _toggle_stream(self) -> None:
        camera = self.ctx.camera
        if camera.is_stream or camera.is_file:
            camera.stop()
            self.video.set_placeholder("视频已断开")
            self.btn_connect.setText("连接")
            if camera.is_file:
                self._video_loaded = False
            return
        if self._video_mode():
            self._open_video_source()
            return
        url = self.edit_url.text().strip()
        if not url:
            QMessageBox.warning(self, "提示", "请先填写 ESP32 视频流地址。")
            return
        self.ctx.config.set(url, "camera", "url")
        self.ctx.config.save()
        self.ctx.camera.open_stream(
            url, float(self.ctx.config.get("camera", "reconnect_interval", default=2.0)))
        self._connected_at = time.time()
        self._warn_shown = False
        self.btn_connect.setText("断开")

    # ------------------------------------------------------- 本地视频源
    def _video_mode(self) -> bool:
        return self.combo_source.currentData() == "video"

    def _on_source_changed(self, index: int) -> None:
        video = self._video_mode()
        self.btn_browse.setVisible(video)
        self.combo_speed.setVisible(video)
        self.edit_url.setReadOnly(video)
        self.combo_res.setVisible(not video)
        if video:
            self.edit_url.setToolTip("本地视频文件路径（点“选择视频”挑选）")
            if self._video_path and Path(self._video_path).exists():
                self.edit_url.setText(self._video_path)
            else:
                self.edit_url.clear()
            self.edit_url.setPlaceholderText("选择一个视频文件（mp4 / avi / mov / mkv）")
            self.video.set_placeholder("选择视频 → 点“连接”加载 → 点“开始建图”实时建图")
            self.status_line.setText("本地视频模式：先选文件，点“连接”加载，再点“开始建图”")
        else:
            self.edit_url.setToolTip("ESP32 MJPEG 流地址，例如 http://192.168.4.1:81/stream")
            self.edit_url.setPlaceholderText("http://192.168.4.1:81/stream")
            if not self.edit_url.text().startswith("http"):
                self.edit_url.setText(str(self.ctx.config.get("camera", "url", default="")))
            self.video.set_placeholder("点击“连接”获取 ESP32 实时画面")
            self.status_line.setText("摄像头模式：连接后点“开始建图”")
        if self.ctx.camera.is_file:
            self.ctx.camera.stop()
            self.btn_connect.setText("连接")
            self._video_loaded = False

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择用于实时建图的视频", str(Path.home()),
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.m4v);;所有文件 (*)")
        if not path:
            return
        self.edit_url.setText(path)
        self._video_path = path
        self._video_loaded = False
        self.status_line.setText(f"已选择：{Path(path).name}，点“连接”加载")

    def _open_video_source(self) -> None:
        path = self.edit_url.text().strip()
        if not path or not Path(path).exists():
            QMessageBox.warning(self, "提示", "请先选择一个存在的视频文件。")
            return
        info = self.ctx.camera.open_file(path, float(self.combo_speed.currentData() or 1.0))
        if not info.get("ok"):
            QMessageBox.warning(self, "提示", info.get("error", "无法打开该视频。"))
            return
        self._video_path = path
        self._video_loaded = True
        self._video_ended = False
        width = int(info.get("width") or 0)
        height = int(info.get("height") or 0)
        if width > 0 and height > 0:
            self._frame_size = (width, height)
        self._connected_at = time.time()
        self._warn_shown = True          # 视频源不提示低帧率
        self.btn_connect.setText("断开")
        duration = float(info.get("duration", 0.0))
        self.ctx.camera.pause()          # 先暂停，点“开始建图”再按实时节奏播放
        self.video.set_badge(f"{Path(path).name} · {duration:.0f}s")
        self.status_line.setText(
            f"视频已加载（{info.get('frames', 0)} 帧 / {duration:.0f} 秒），"
            f"点“开始建图”后按 {self.combo_speed.currentText()} 实时播放并建图")

    def _on_speed_changed(self, index: int) -> None:
        if self.ctx.camera.is_file:
            self.ctx.camera.set_speed(float(self.combo_speed.currentData() or 1.0))

    def _on_playback_finished(self) -> None:
        self._video_ended = True
        if self.ctx.slam.running:
            self._stop_slam()
        if self.ctx.recorder.active:
            self._toggle_record()
        self.btn_connect.setText("连接")
        self.btn_slam.setText("开始建图")
        self.badge_camera.set_state("idle", "视频已结束")
        self.badge_slam.set_state("idle", "SLAM 空闲")
        self.card_fps.set_value("0.0")
        self.card_inliers.set_value("0")
        self.card_reproj.set_value("--")
        self.video.set_badge("播放结束")
        if self._last_session is not None:
            self.status_line.setText(
                f"视频播放结束，录制已保存；可点“生成稠密点云”或“保存结果”（{self._last_session.name}）")
            self.dense_status.setText(
                f"已就绪：{self._last_session.name}（原始帧 + 视频）。点“生成稠密点云”开始 COLMAP。")
        else:
            self.status_line.setText("视频播放结束；若未录制，可先勾选“存原始帧”再重跑一遍。")
        self._refresh_dense_buttons()

    def _on_resolution_changed(self, index: int) -> None:
        if not self.ctx.camera.is_stream:
            self._apply_resolution_config(index)
            return
        self._apply_resolution_config(index, restart=True)

    def _apply_resolution_config(self, index: int, restart: bool = False) -> None:
        image_format = int(self.combo_res.itemData(index))
        quality = 60 if image_format == 1 else 80
        base_url = str(self.ctx.config.get("camera", "base_url", default=""))
        self.status_line.setText("正在切换摄像头分辨率…")

        def done(result) -> None:
            if isinstance(result, dict) and result.get("ok"):
                width, height = (640, 480) if image_format == 1 else (320, 240)
                self.ctx.config.set(width, "camera", "width")
                self.ctx.config.set(height, "camera", "height")
                self.ctx.config.set(image_format, "camera", "image_format")
                self.ctx.config.set(quality, "camera", "quality")
                self.ctx.config.save()
                self.status_line.setText(f"分辨率已切换为 {width}×{height}")
                if restart:
                    url = self.edit_url.text().strip()
                    self.ctx.camera.open_stream(url)
            else:
                self.status_line.setText("分辨率切换失败（可忽略，继续使用当前画面）")

        worker = FunctionWorker(set_camera_config, base_url, image_format, quality)
        worker.result_ready.connect(done)
        worker.failed.connect(lambda msg: self.status_line.setText(f"切换失败：{msg.splitlines()[-1]}"))
        worker.finished.connect(lambda: self._workers.remove(worker) if worker in self._workers else None)
        self._workers.append(worker)
        worker.start()

    def _on_camera_state(self, state: str, message: str) -> None:
        if self.ctx.camera.is_file:
            if state == "stopped":
                self.badge_camera.set_state("idle", "视频结束")
            else:
                self.badge_camera.set_state("ok", "本地视频")
            return
        if state in ("connected", "playing"):
            self.badge_camera.set_state("ok", "摄像头已连接")
        elif state in ("connecting", "reconnecting"):
            self.badge_camera.set_state("warn", message)
        else:
            self.badge_camera.set_state("idle", "摄像头未连接")
        if state == "reconnecting":
            self.status_line.setText(message)
        elif state == "connected":
            self.status_line.setText("已连接，点击“开始建图”启动 SLAM")

    def _on_playback_progress(self, current: int, total: int) -> None:
        if not self.ctx.camera.is_file or total <= 0:
            return
        name = Path(self._video_path).name if self._video_path else "视频"
        pct = min(100.0, current * 100.0 / total)
        self.video.set_badge(f"{name} · {pct:.0f}%")

    def _on_camera_stats(self, stats: dict) -> None:
        if not (self.ctx.camera.is_stream or self.ctx.camera.is_file):
            return
        fps = float(stats.get("fps", 0.0))
        self.card_fps.set_value(f"{fps:.1f}")
        if fps and fps < 4 and time.time() - self._connected_at > 6 and not self._warn_shown:
            self._warn_shown = True
            self.warning.setText(
                f"当前视频帧率约 {fps:.1f} fps，低于手持 SLAM 的推荐值（≥10 fps）。"
                "建议：① 在光线充足的走廊测试；② 降低分辨率到 320×240；"
                "③ 缓慢平移相机，避免快速转动。程序仍可运行，但位姿可能更容易丢失。")
            self.warning.show()
        elif fps >= 8 and self.warning.isVisible():
            self.warning.hide()

    def _on_frame(self, image, timestamp: float) -> None:
        if not self.isVisible():
            return
        if image is None:
            return
        self._frame_size = (image.shape[1], image.shape[0])
        if self.ctx.slam.running:
            self.ctx.slam.submit(image, timestamp)
        else:
            self.video.set_frame(image)
        if self.ctx.recorder.active:
            self.ctx.recorder.write(image)

    # ------------------------------------------------------------------ SLAM
    def _toggle_slam(self) -> None:
        if self.ctx.slam.running:
            self._stop_slam()
        else:
            self._start_slam()

    def _start_slam(self) -> None:
        if not self.ctx.camera.is_running:
            QMessageBox.information(self, "提示", "请先连接摄像头或仿真视频流。")
            return
        width, height = self._frame_size
        K, dist = self.ctx.intrinsics_for(width, height)
        self.ctx.slam.start(K, (width, height), dist)
        self.gl.clear()
        self.gl.set_point_size(self.slider_size.value())
        self._last_grid_image = None
        self._last_grid_stats = {}
        self._last_snapshot = {}
        self._reset_aux_chips()
        self._set_mode("sparse")
        self._video_ended = False
        self.btn_slam.setText("停止建图")
        self.btn_slam.setObjectName("Danger")
        self._restyle(self.btn_slam)
        if self.ctx.camera.is_file:
            self.ctx.camera.resume()
            self.status_line.setText("SLAM 已启动，视频按实时节奏播放中")
        else:
            self.status_line.setText("SLAM 已启动：先缓慢左右平移，等待初始化成功")

    def start_auto(self) -> None:
        """命令行 --autostart：自动连接视频流，拿到首帧后开始建图。"""
        if not self.ctx.camera.is_stream:
            self._toggle_stream()
        QTimer.singleShot(2500, self._auto_start_slam)

    def _auto_start_slam(self) -> None:
        if self.ctx.camera.is_stream and not self.ctx.slam.running:
            self._start_slam()

    def _stop_slam(self) -> None:
        self.ctx.slam.stop()
        if self.ctx.camera.is_file:
            self.ctx.camera.pause()
        self.btn_slam.setText("开始建图")
        self.btn_slam.setObjectName("Primary")
        self._restyle(self.btn_slam)
        self.badge_slam.set_state("idle", "SLAM 空闲")
        self.card_inliers.set_value("0")
        self.status_line.setText("SLAM 已停止")

    @staticmethod
    def _restyle(widget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _reset_slam(self) -> None:
        self.ctx.slam.reset()
        self.gl.clear()
        self._last_grid_image = None
        self._last_grid_stats = {}
        self._last_snapshot = {}
        self._reset_aux_chips()
        if self._mode == "grid":
            self._render_grid()
        self.card_fps.set_value("0.0")
        self.card_kps.set_value("0")
        self.card_inliers.set_value("0")
        self.card_kf.set_value("0")
        self.card_points.set_value("0")
        self.card_reproj.set_value("--")
        self.status_line.setText("已重置，请重新缓慢平移相机以初始化")

    def _on_slam_result(self, result, annotated) -> None:
        if annotated is not None:
            self.video.set_frame(annotated)
        self.card_kps.set_value(str(result.num_kps))
        self.card_inliers.set_value(str(result.num_inliers))
        self.card_kf.set_value(str(result.num_keyframes))
        self.card_points.set_value(str(result.num_points))
        if result.reproj_err:
            self.card_reproj.set_value(f"{result.reproj_err:.2f}")
        if self._video_ended:
            # 视频已结束，队列里最后几帧的结果不要覆盖“已结束”的提示
            return
        state = STATUS_TEXT.get(result.status, result.status)
        msg = result.message or ""
        if not msg:
            text = state
        elif state in msg:
            text = msg
        else:
            text = f"{state} · {msg}"
        self.status_line.setText(text)
        if result.status == "tracking":
            self.badge_slam.set_state("ok", "跟踪正常")
        elif result.status == "initializing":
            self.badge_slam.set_state("warn", "初始化中")
        elif result.status == "lost":
            self.badge_slam.set_state("error", "跟踪丢失")
        else:
            self.badge_slam.set_state("idle", "SLAM 空闲")

    def _reset_aux_chips(self) -> None:
        self.chip_loop.set_value("0 / 0")
        self.chip_dyn.set_value("0 个")
        self.chip_grid.set_value("0.0%")

    def _show_aux_tip(self) -> None:
        n = int((self._last_snapshot or {}).get("loops", 0) or 0)
        rel = int((self._last_snapshot or {}).get("relocations", 0) or 0)
        QMessageBox.information(
            self, "回环检测与重定位",
            f"当前：回环 {n} 次，重定位 {rel} 次。\n\n"
            "回环检测：当前帧与历史关键帧匹配并用 PnP 确认同一地点后，修正全局位姿与地图。\n"
            "重定位：跟踪丢失后与最近关键帧重新匹配，恢复定位。\n"
            "可在「设置 → SLAM 参数 → 回环检测」开关，或右侧「栅格地图」查看二维栅格。")

    def _on_map(self, snapshot: dict) -> None:
        if not snapshot:
            return
        self._last_snapshot = snapshot
        self._last_grid_image = snapshot.get("grid_image")
        self._last_grid_stats = snapshot.get("grid_stats") or {}
        loops = int(snapshot.get("loops", 0) or 0)
        dyn = int(snapshot.get("removed_dynamic", 0) or 0)
        cov = float(self._last_grid_stats.get("coverage", 0.0) or 0.0) * 100.0
        self.chip_loop.set_value(
            f"{loops} 次 / {int(snapshot.get('relocations', 0) or 0)} 次",
            "#a78bfa" if loops else None)
        self.chip_dyn.set_value(f"{dyn} 个", "#f97316" if dyn else None)
        self.chip_grid.set_value(f"{cov:.1f}%", "#22c55e" if cov > 0 else None)
        self.card_points.set_value(str(snapshot.get("num_points", 0)))
        self.card_kf.set_value(str(snapshot.get("num_keyframes", 0)))
        if self._mode == "grid":
            self._render_grid()
            return
        if self._mode == "dense":
            return
        self.gl.update_cloud(
            snapshot.get("points"), snapshot.get("colors"),
            snapshot.get("trajectory"), snapshot.get("current_pose"))

    def _render_grid(self) -> None:
        image = self._last_grid_image
        if image is None or not getattr(image, "size", 0):
            self.grid_label.setText(
                "开始建图后，这里显示二维占用栅格地图（可通行区域 / 障碍 / 轨迹 / 覆盖率）")
            return
        w = max(240, self.grid_label.width() - 8)
        h = max(180, self.grid_label.height() - 8)
        pix = bgr_to_pixmap(image, max(w, h))
        if pix.width() > w or pix.height() > h:
            pix = pix.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.grid_label.setPixmap(pix)

    def _on_slam_state(self, state: str, message: str) -> None:
        if state == "error":
            self.status_line.setText(message)

    def _on_slam_error(self, message: str) -> None:
        self.status_line.setText("SLAM 异常：" + message.strip().splitlines()[-1])
        if self.main_window is not None:
            self.main_window.set_status("SLAM 处理出现异常，详见 PyCharm 运行窗口")

    def _update_fps_label(self) -> None:
        fps = float((self.ctx.camera.last_stats or {}).get("fps", 0.0))
        if self.ctx.slam.running:
            self.card_fps.set_value(f"{fps:.1f}")

    # ---------------------------------------------------------------- 录制
    def _toggle_record(self) -> None:
        recorder = self.ctx.recorder
        if recorder.active:
            folder = recorder.stop()
            self.btn_record.setChecked(False)
            self.btn_record.setText("录制")
            if folder is not None:
                self._last_session = Path(folder)
                self._refresh_dense_buttons()
                self.status_line.setText(f"录制已保存到 {folder}")
                self.dense_status.setText(
                    f"已保存会话：{folder.name}。点击「生成稠密点云」把它变成彩色稠密点云，"
                    "整个过程约几分钟（取决于帧数）。")
        else:
            if not self.ctx.camera.is_running:
                QMessageBox.information(self, "提示", "请先连接视频源再录制。")
                self.btn_record.setChecked(False)
                return
            info = self.ctx.camera.file_info or {}
            fps = float(info.get("fps") or (self.ctx.camera.last_stats or {}).get("fps", 10.0))
            frame_hz = float(self.ctx.config.get("record", "frame_hz", default=12.0))
            folder = recorder.start(max(6.0, min(30.0, fps)),
                                    save_frames=self.chk_raw.isChecked(),
                                    frame_hz=frame_hz)
            self._last_session = Path(folder)
            self._refresh_dense_buttons()
            self.btn_record.setText("停止录制")
            self.status_line.setText(
                f"正在录制到 {folder}"
                + ("（含原始帧，可用于稠密重建）" if self.chk_raw.isChecked() else ""))

    # ---------------------------------------------------------------- 稠密重建
    @staticmethod
    def _colmap_hint() -> str:
        colmap = find_colmap()
        if colmap:
            return f"COLMAP：{colmap}"
        return ("未找到 COLMAP。请把 colmap.exe 解压到 D:\\SLAM\\.tools\\colmap 后重启程序。")

    def _refresh_dense_buttons(self) -> None:
        session = self._last_session
        has_source = False
        if session is not None and session.exists():
            frames = session / "frames"
            has_source = _has_frames(frames) or bool(_videos(session))
        if not has_source and self._video_mode():
            loaded = self.edit_url.text().strip()
            has_source = bool(loaded) and Path(loaded).exists()
        busy = self._recon is not None and self._recon.isRunning()
        self.btn_dense.setEnabled(bool(has_source) and not busy
                                  and not self.ctx.recorder.active)
        self.btn_dense_export.setEnabled(self._dense_pts is not None)
        self.btn_dense_dir.setEnabled(session is not None and session.exists())

    def _generate_dense(self) -> None:
        if self.ctx.recorder.active:
            QMessageBox.information(self, "提示", "请先停止录制，再生成稠密点云。")
            return
        if self._recon is not None and self._recon.isRunning():
            return
        session = self._last_session
        video_path = None
        if session is None or not session.exists():
            # 本地视频模式没有录制也能直接重建：用当前加载的视频，输出到 recon_<时间戳>
            loaded = Path(self.edit_url.text().strip()) if self._video_mode() else None
            if loaded is None or not loaded.exists():
                QMessageBox.information(
                    self, "提示", "还没有可用的视频或会话。先连接视频（或录制一段）再生成稠密点云。")
                return
            video_path = loaded
            session = (Path(self.ctx.config.sessions_dir)
                       / f"recon_{time.strftime('%Y%m%d_%H%M%S')}")
            session.mkdir(parents=True, exist_ok=True)
            self._last_session = session

        frames_dir = session / "frames"
        if _has_frames(frames_dir):
            source = frames_dir
        elif video_path is not None:
            source = video_path
        else:
            videos = _videos(session)
            if not videos:
                QMessageBox.warning(self, "提示", "该会话里没有可用帧或视频，无法重建。")
                return
            source = videos[0]

        out_dir = session / "dense"
        options = {"fps": 3.0, "max_frames": 600, "sharpness": 30.0,
                   "max_size": 1600, "dense_size": 1000,
                   "geom": bool(self.chk_geom.isChecked())}

        self._recon_log = []
        self._dense_started = time.time()
        self.dense_log.clear()
        self.dense_log.show()
        self.dense_progress.setRange(0, 0)
        self.dense_progress.show()
        self.dense_status.setText(f"正在重建：{session.name}（源：{source.name}）")
        self.btn_dense.setEnabled(False)

        thread = ReconThread(source, out_dir, options, self)
        thread.log.connect(self._on_recon_log)
        thread.finished_ok.connect(self._on_dense_done)
        thread.failed.connect(self._on_dense_failed)
        thread.finished.connect(self._on_recon_finished)
        self._recon = thread
        thread.start()

    def _on_recon_log(self, text: str) -> None:
        line = str(text).rstrip()
        if not line:
            return
        self._recon_log.append(line)
        self.dense_log.appendPlainText(line)
        bar = self.dense_log.verticalScrollBar()
        bar.setValue(bar.maximum())
        self.dense_status.setText(line[-120:])

    def _on_dense_done(self, result: dict) -> None:
        self.dense_progress.setRange(0, 100)
        self.dense_progress.setValue(100)
        self.dense_progress.hide()
        if not result or not result.get("ok"):
            self._on_dense_failed(str((result or {}).get("message", "未知错误")))
            return
        ply_path = result.get("dense_ply")
        if not ply_path or not Path(ply_path).exists():
            self._on_dense_failed("没有生成 fused.ply，请查看日志。")
            return
        try:
            pts, cols = ply_io.read_ply(ply_path)
        except Exception as exc:  # noqa: BLE001
            self._on_dense_failed(f"读取点云失败：{exc}")
            return
        max_points = int(self.ctx.config.get("ui", "max_display_points", default=60000))
        display_pts, display_cols = ply_io.downsample(pts, cols, max_points)
        # 显示时把主轴摆成水平，长走廊横着铺开，避免看起来像一根竖线
        try:
            self._dense_pts = orient_horizontal(display_pts)
        except Exception:  # noqa: BLE001
            self._dense_pts = display_pts
        self._dense_cols = display_cols
        self._dense_result = result
        self.btn_dense_export.setEnabled(True)
        self.btn_mode_sparse.show()
        self.btn_mode_dense.show()
        self._set_mode("dense")
        self.card_points.set_value(str(len(pts)))
        elapsed = time.time() - self._dense_started if self._dense_started else 0.0
        message = (f"稠密点云完成：{len(pts):,} 个点"
                   + (f"，用时 {elapsed:.0f} 秒" if elapsed else "")
                   + f"。文件：{ply_path}")
        if len(pts) < 500:
            message += "（点数偏少，说明重建退化：请放慢移动、保证光照，并重录一段）"
        self.dense_status.setText(message)
        self.status_line.setText("稠密重建完成，可在上方切换“稀疏 / 稠密”查看")
        log_dir = (self._last_session / "dense") if self._last_session else Path(ply_path).parent.parent
        log_file = log_dir / "recon.log"
        try:
            log_file.write_text("\n".join(self._recon_log), encoding="utf-8")
        except OSError:
            pass

    def _on_dense_failed(self, message: str) -> None:
        self.dense_progress.hide()
        cancelled = message.strip() in ("已取消。", "已取消")
        self.dense_status.setText(("已取消稠密重建。" if cancelled
                                   else "稠密重建失败：" + str(message)))
        self.btn_dense.setEnabled(True)
        if cancelled or not self.isVisible():
            return
        QMessageBox.warning(
            self, "稠密重建失败",
            str(message) + "\n\n常见原因：画面移动太快/太糊、光线不足、纹理太少、"
            "相邻帧重叠不足。可重录一段更慢、更亮的视频再试。")

    def _on_recon_finished(self) -> None:
        if self._recon is not None:
            self._recon.deleteLater()
            self._recon = None
        self._refresh_dense_buttons()

    def _set_mode(self, mode: str) -> None:
        if mode == "dense" and self._dense_pts is None:
            mode = "sparse"
        self._mode = mode
        self.btn_mode_sparse.setChecked(mode == "sparse")
        self.btn_mode_grid.setChecked(mode == "grid")
        self.btn_mode_dense.setChecked(mode == "dense")
        self.view_stack.setCurrentWidget(self.grid_label if mode == "grid" else self.gl)
        if mode == "dense":
            self.lbl_cloud_title.setText("稠密点云（COLMAP）")
            self.lbl_hint.setText("稠密点云来自离线多视角重建，坐标系与实时 SLAM 不同，只显示点云本身。")
            self.gl.clear()
            self.gl.update_cloud(self._dense_pts, self._dense_cols)
            self.gl.reset_view()
        elif mode == "grid":
            self.lbl_cloud_title.setText("二维栅格地图")
            self.lbl_hint.setText("深色=未知，蓝灰=可通行，亮色=障碍；青线为轨迹，红点为当前相机。")
            self._render_grid()
        else:
            self.lbl_cloud_title.setText("稀疏点云地图")
            self.lbl_hint.setText("绿色点为地图点，青色折线为相机轨迹，黄色视锥为当前相机位姿。")
            self.gl.clear()
            snap = self._last_snapshot or {}
            self.gl.update_cloud(snap.get("points"), snap.get("colors"),
                                 snap.get("trajectory"), snap.get("current_pose"))

    def _export_dense_ply(self) -> None:
        if self._dense_pts is None:
            return
        src = Path(self._dense_result.get("dense_ply", ""))
        default = str(Path(self.ctx.config.sessions_dir) / "dense_cloud.ply")
        path, _ = QFileDialog.getSaveFileName(self, "另存稠密点云", default, "PLY 点云 (*.ply)")
        if not path:
            return
        try:
            if src.exists():
                Path(path).write_bytes(src.read_bytes())
            else:
                ply_io.write_ply(path, self._dense_pts, self._dense_cols)
        except OSError as exc:
            QMessageBox.warning(self, "保存失败", str(exc))
            return
        self.status_line.setText(f"稠密点云已另存为 {path}")

    def _open_session_dir(self) -> None:
        session = self._last_session
        if session is None or not session.exists():
            QMessageBox.information(self, "提示", "还没有录制会话。")
            return
        target = session / "dense" if (session / "dense").exists() else session
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    # ---------------------------------------------------------------- 保存
    def _save_result(self) -> None:
        state = self.ctx.slam.export_state()
        if not state or len(state.get("points", [])) == 0:
            QMessageBox.information(self, "提示", "当前还没有地图点，先运行一段 SLAM 再保存。")
            return
        if self.ctx.recorder.folder is not None:
            folder = self.ctx.recorder.folder
        else:
            stamp = time.strftime("%Y%m%d_%H%M%S")
            folder = Path(self.ctx.config.sessions_dir) / f"export_{stamp}"
            folder.mkdir(parents=True, exist_ok=True)
        self.ctx.recorder.save_slam(folder, state, self._last_snapshot,
                                    {"source": "live", "url": self.edit_url.text().strip()})
        self.status_line.setText(f"已导出点云与轨迹：{folder}")
        if self.main_window is not None:
            self.main_window.set_status(f"结果已保存到 {folder}")

    # ---------------------------------------------------------------- 生命周期
    def on_enter(self) -> None:
        if self._video_mode():
            if self._video_path:
                self.edit_url.setText(self._video_path)
            else:
                self.edit_url.clear()
        else:
            url = str(self.ctx.config.get("camera", "url", default=""))
            if url and self.edit_url.text().strip() != url:
                self.edit_url.setText(url)
        width = int(self.ctx.config.get("camera", "width", default=640))
        index = 0 if width >= 640 else 1
        if self.combo_res.currentIndex() != index:
            self.combo_res.blockSignals(True)
            self.combo_res.setCurrentIndex(index)
            self.combo_res.blockSignals(False)
        if self.ctx.camera.is_stream:
            self.btn_connect.setText("断开")
        if self.ctx.slam.running:
            self.btn_slam.setText("停止建图")
        self._refresh_dense_buttons()
        if not self.ctx.camera.is_running:
            self.status_line.setText("点击“连接”拉取 ESP32 摄像头画面，再点击“开始建图”")

    def on_leave(self) -> None:
        if self._recon is not None and self._recon.isRunning():
            self._recon.cancel()
            self._recon.wait(3000)
        if self.ctx.recorder.active:
            self._toggle_record()
        self.ctx.slam.stop()
        self.ctx.camera.stop()
        self.btn_connect.setText("连接")
        self.btn_slam.setText("开始建图")

    def toggle_slam(self) -> None:
        self._toggle_slam()
