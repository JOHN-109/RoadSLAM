"""首页：设备状态、项目入口与会话概览。"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QPushButton, QVBoxLayout, QWidget)

from ..widgets.common import PageHeader, StatCard, StatusBadge

STEPS = [
    ("1", "连接相机", "桌面程序连接 ESP32 热点摄像头，或连接 Gazebo 仿真画面"),
    ("2", "开始建图", "缓慢平移、转动手持相机，程序自动初始化并跟踪位姿"),
    ("3", "观察点云", "右侧三维视图中查看走廊轮廓、相机轨迹与关键帧"),
    ("4", "保存结果", "录制视频并导出点云 PLY、TUM 轨迹，用于报告与仿真对比"),
]


class HomePage(QWidget):
    navigate = Signal(str)

    def __init__(self, ctx, main_window=None, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.main_window = main_window
        self._build()
        self._refresh_sessions()
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    # ---------------------------------------------------------------- 界面
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        header = PageHeader("首页", "设备连接、实时建图与仿真测试入口")
        btn_refresh = QPushButton("刷新状态")
        btn_refresh.setObjectName("Ghost")
        btn_refresh.clicked.connect(self._tick)
        header.add_action(btn_refresh)
        root.addWidget(header)

        root.addWidget(self._build_hero())
        root.addLayout(self._build_status_row())
        root.addLayout(self._build_bottom_row(), 1)

    def _build_hero(self) -> QFrame:
        hero = QFrame()
        hero.setObjectName("HeroCard")
        layout = QHBoxLayout(hero)
        layout.setContentsMargins(26, 22, 24, 22)
        layout.setSpacing(26)

        left = QVBoxLayout()
        left.setSpacing(8)
        title = QLabel("把走廊，装进一片稀疏点云里")
        title.setObjectName("HeroTitle")
        left.addWidget(title)

        desc = QLabel("ESP32 单目摄像头 → ORB 特征 → 本质矩阵初始化 → PnP 位姿跟踪 → "
                      "关键帧三角化 → 实时稀疏点云地图")
        desc.setObjectName("HeroSubtitle")
        desc.setWordWrap(True)
        left.addWidget(desc)
        left.addSpacing(6)

        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        btn_live = QPushButton("开始实时建图")
        btn_live.setObjectName("Primary")
        btn_live.setMinimumHeight(38)
        btn_live.setMinimumWidth(150)
        btn_live.clicked.connect(lambda: self.navigate.emit("live"))
        btn_calib = QPushButton("相机标定")
        btn_calib.setMinimumHeight(38)
        btn_calib.clicked.connect(lambda: self.navigate.emit("calib"))
        btn_sim = QPushButton("仿真测试")
        btn_sim.setMinimumHeight(38)
        btn_sim.clicked.connect(lambda: self.navigate.emit("sim"))
        btn_help = QPushButton("使用说明")
        btn_help.setObjectName("Ghost")
        btn_help.setMinimumHeight(38)
        btn_help.clicked.connect(self._open_help)
        for b in (btn_live, btn_calib, btn_sim, btn_help):
            buttons.addWidget(b)
        buttons.addStretch(1)
        left.addLayout(buttons)
        left.addSpacing(4)

        badges = QHBoxLayout()
        badges.setSpacing(10)
        self.badge_camera = StatusBadge("摄像头未连接", "idle")
        self.badge_slam = StatusBadge("SLAM 空闲", "idle")
        badges.addWidget(self.badge_camera)
        badges.addWidget(self.badge_slam)
        badges.addStretch(1)
        left.addLayout(badges)
        layout.addLayout(left, 1)

        right = QHBoxLayout()
        right.setSpacing(10)
        self.card_points = StatCard("地图点", "0", "个")
        self.card_keyframes = StatCard("关键帧", "0", "帧", accent="#38bdf8")
        self.card_fps = StatCard("实时帧率", "0.0", "fps", accent="#a78bfa")
        for card in (self.card_points, self.card_keyframes, self.card_fps):
            card.setMinimumWidth(118)
            right.addWidget(card)
        layout.addLayout(right)
        return hero

    def _build_status_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(14)

        device, device_grid = self._panel("设备状态")
        self.lbl_camera_url = QLabel("--")
        self.lbl_camera_url.setObjectName("PathValue")
        self.lbl_resolution = QLabel("--")
        self.lbl_camera_state = QLabel("未连接")
        self.lbl_camera_fps = QLabel("0.0 fps")
        self._add_row(device_grid, 0, "视频流地址", self.lbl_camera_url)
        self._add_row(device_grid, 1, "画面分辨率", self.lbl_resolution)
        self._add_row(device_grid, 2, "连接状态", self.lbl_camera_state)
        self._add_row(device_grid, 3, "实测帧率", self.lbl_camera_fps)
        device_grid.setRowStretch(4, 1)
        row.addWidget(device, 1)

        slam, slam_grid = self._panel("SLAM 状态")
        self.lbl_slam_state = QLabel("空闲")
        self.lbl_slam_status = QLabel("--")
        self.lbl_slam_kf = QLabel("0")
        self.lbl_slam_points = QLabel("0")
        self._add_row(slam_grid, 0, "运行状态", self.lbl_slam_state)
        self._add_row(slam_grid, 1, "跟踪状态", self.lbl_slam_status)
        self._add_row(slam_grid, 2, "关键帧数量", self.lbl_slam_kf)
        self._add_row(slam_grid, 3, "地图点数量", self.lbl_slam_points)
        slam_grid.setRowStretch(4, 1)
        row.addWidget(slam, 1)

        session, session_grid = self._panel("数据与录制")
        self.lbl_sessions = QLabel("0")
        self.lbl_rec_state = QLabel("未开始")
        self.lbl_calib_state = QLabel("未标定")
        self.lbl_sessions_dir = QLabel(str(self.ctx.config.sessions_dir))
        self.lbl_sessions_dir.setObjectName("PathValue")
        self._add_row(session_grid, 0, "已保存会话", self.lbl_sessions)
        self._add_row(session_grid, 1, "录制状态", self.lbl_rec_state)
        self._add_row(session_grid, 2, "相机内参", self.lbl_calib_state)
        self._add_row(session_grid, 3, "保存目录", self.lbl_sessions_dir)
        session_grid.setRowStretch(4, 1)
        row.addWidget(session, 1)
        return row

    def _build_bottom_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(14)

        steps_panel, steps_grid = self._panel("快速开始")
        for i, (num, title, desc) in enumerate(STEPS):
            num_label = QLabel(num)
            num_label.setFixedSize(24, 24)
            num_label.setAlignment(Qt.AlignCenter)
            num_label.setStyleSheet(
                "background: #0c2734; color: #57e2f5; border: 1px solid #14536a;"
                " border-radius: 12px; font-weight: 600;")
            text_box = QVBoxLayout()
            text_box.setSpacing(0)
            t = QLabel(title)
            t.setObjectName("SectionTitle")
            d = QLabel(desc)
            d.setObjectName("Hint")
            d.setWordWrap(True)
            text_box.addWidget(t)
            text_box.addWidget(d)
            steps_grid.addWidget(num_label, i, 0, Qt.AlignTop)
            steps_grid.addLayout(text_box, i, 1)
        steps_grid.setColumnStretch(1, 1)
        steps_grid.setRowStretch(len(STEPS), 1)
        row.addWidget(steps_panel, 3)

        recent, recent_layout = self._panel_layout("最近会话")
        self.session_list = QListWidget()
        self.session_list.setMinimumHeight(120)
        self.session_list.itemDoubleClicked.connect(self._open_session_item)
        recent_layout.addWidget(self.session_list, 1)
        btn_row = QHBoxLayout()
        btn_open = QPushButton("打开录像回放")
        btn_open.setObjectName("Ghost")
        btn_open.clicked.connect(lambda: self.navigate.emit("replay"))
        btn_dir = QPushButton("打开保存目录")
        btn_dir.setObjectName("Ghost")
        btn_dir.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self.ctx.config.sessions_dir))))
        btn_row.addWidget(btn_open)
        btn_row.addWidget(btn_dir)
        btn_row.addStretch(1)
        recent_layout.addLayout(btn_row)
        row.addWidget(recent, 2)
        return row

    # ---------------------------------------------------------------- 工具
    def _panel(self, title: str):
        frame, layout = self._panel_layout(title)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        return frame, grid

    def _panel_layout(self, title: str):
        frame = QFrame()
        frame.setObjectName("Panel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)
        label = QLabel(title)
        label.setObjectName("SectionTitle")
        layout.addWidget(label)
        return frame, layout

    def _add_row(self, grid: QGridLayout, row: int, key: str, value_widget: QWidget) -> None:
        key_label = QLabel(key)
        key_label.setObjectName("Muted")
        grid.addWidget(key_label, row, 0)
        grid.addWidget(value_widget, row, 1)

    # ---------------------------------------------------------------- 刷新
    def on_enter(self) -> None:
        self._refresh_sessions()
        self._tick()

    def _tick(self) -> None:
        camera = self.ctx.camera
        stats = camera.last_stats or {}
        fps = float(stats.get("fps", 0.0))
        self.card_fps.set_value(f"{fps:.1f}")
        self.lbl_camera_fps.setText(f"{fps:.1f} fps")

        state = camera.state
        if state in ("connected", "playing"):
            self.badge_camera.set_state("ok", "摄像头已连接")
            self.lbl_camera_state.setText(camera.state_message or "已连接")
        elif state in ("connecting", "reconnecting"):
            self.badge_camera.set_state("warn", "正在连接…")
            self.lbl_camera_state.setText(camera.state_message or "连接中")
        else:
            self.badge_camera.set_state("idle", "摄像头未连接")
            self.lbl_camera_state.setText("未连接")

        cfg = self.ctx.config
        self.lbl_camera_url.setText(str(cfg.get("camera", "url", default="--")))
        self.lbl_resolution.setText(
            f"{cfg.get('camera', 'width', default=640)} × "
            f"{cfg.get('camera', 'height', default=480)}")

        running = self.ctx.slam.running
        snap = self.ctx.slam.snapshot or {}
        if running:
            self.badge_slam.set_state("ok", "SLAM 运行中")
            self.lbl_slam_state.setText("运行中")
        else:
            self.badge_slam.set_state("idle", "SLAM 空闲")
            self.lbl_slam_state.setText("空闲")
        status_map = {
            "init": "等待初始化", "tracking": "跟踪正常", "lost": "跟踪丢失",
            "relocalizing": "重定位中", "idle": "--",
        }
        self.lbl_slam_status.setText(status_map.get(snap.get("status", "idle"), "空闲"))
        self.lbl_slam_kf.setText(str(snap.get("num_keyframes", 0)))
        self.lbl_slam_points.setText(str(snap.get("num_points", 0)))
        self.card_points.set_value(str(snap.get("num_points", 0)))
        self.card_keyframes.set_value(str(snap.get("num_keyframes", 0)))

        recorder = self.ctx.recorder
        self.lbl_rec_state.setText("录制中" if recorder.active else "未开始")

        calib = self.ctx.calibration
        if calib is not None:
            self.lbl_calib_state.setText(f"已标定（RMS {calib.rms:.2f}px）")
        else:
            self.lbl_calib_state.setText("未标定（使用近似内参）")

    def _refresh_sessions(self) -> None:
        self.session_list.clear()
        base = Path(self.ctx.config.sessions_dir)
        sessions = []
        if base.exists():
            for folder in sorted(base.iterdir(), reverse=True):
                meta_path = folder / "meta.json"
                if folder.is_dir() and meta_path.exists():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    except Exception:
                        meta = {}
                    sessions.append((folder, meta))
        self.lbl_sessions.setText(str(len(sessions)))
        for folder, meta in sessions[:8]:
            text = (f"{meta.get('created_at', folder.name)}   "
                    f"{meta.get('frames', 0)} 帧 / {meta.get('duration_sec', 0):.0f}s")
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, str(folder))
            item.setToolTip(str(folder))
            self.session_list.addItem(item)
        if not sessions:
            item = QListWidgetItem("暂无录制会话")
            item.setFlags(Qt.NoItemFlags)
            self.session_list.addItem(item)

    def _open_session_item(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.UserRole)
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _open_help(self) -> None:
        if self.main_window is not None and hasattr(self.main_window, "show_help"):
            self.main_window.show_help()
