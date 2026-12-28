"""仿真测试页：连接 Gazebo 桥接程序，遥控巡检并评估轨迹精度。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
                               QSplitter, QVBoxLayout, QWidget)

from ..core.metrics import compute_ate, poses_to_xyz
from ..core.qt_utils import FunctionWorker
from ..core.sim_client import GroundTruthPoller, TeleopSender, bridge_status
from ..widgets.common import DrivePad, PageHeader, StatCard, StatusBadge
from ..widgets.image_utils import bgr_to_pixmap
from ..widgets.video_view import VideoView

LAUNCH_TEXT = """# ① 启动 Gazebo 走廊世界（Ubuntu 终端 A）
ros2 launch roadslam_sim corridor_sim.launch.py

# ② 启动桥接程序：图像流 + 遥控 + 真值（终端 B）
ros2 run roadslam_sim sim_bridge --ros-args -p port:=8080

# ③ 在虚拟机里查看 IP，回到本程序填写桥地址
hostname -I        # 例如 192.168.56.101
# 桥地址填写： http://192.168.56.101:8080
"""


class SimPage(QWidget):
    def __init__(self, ctx, main_window=None, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.main_window = main_window
        self._teleop: TeleopSender | None = None
        self._gt_poller: GroundTruthPoller | None = None
        self._gt: list = []
        self._connected = False
        self._awaiting_frame = False
        self._last_ate: dict = {}
        self._build()
        self.ctx.camera.frame_ready.connect(self._on_frame)
        self.ctx.camera.stats_changed.connect(
            lambda s: self.card_fps.set_value(f"{float(s.get('fps', 0.0)):.1f}"))
        self.ctx.slam.map_updated.connect(self._on_map)

    # ---------------------------------------------------------------- 界面
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        header = PageHeader("仿真测试", "连接 Gazebo 仿真画面，像真实摄像头一样建图，并用真值轨迹评估精度")
        self.badge = StatusBadge("仿真未连接", "idle")
        header.add_action(self.badge)
        root.addWidget(header)

        root.addWidget(self._build_toolbar())

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left())
        splitter.addWidget(self._build_right())
        splitter.setSizes([640, 700])
        root.addWidget(splitter, 1)

        root.addWidget(self._build_instructions())

    def _build_toolbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("PanelSoft")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        layout.addWidget(QLabel("桥接地址"))
        self.edit_bridge = QLineEdit(str(self.ctx.config.get("sim", "bridge_url",
                                                               default="http://127.0.0.1:8080")))
        self.edit_bridge.setMinimumWidth(240)
        self.edit_bridge.setPlaceholderText("http://<Ubuntu 虚拟机 IP>:8080")
        layout.addWidget(self.edit_bridge, 1)
        self.btn_connect = QPushButton("连接仿真")
        self.btn_connect.setObjectName("Primary")
        self.btn_connect.setMinimumWidth(100)
        self.btn_connect.clicked.connect(self._toggle_connect)
        layout.addWidget(self.btn_connect)
        self.chk_auto = QCheckBox("连接后自动开始建图")
        self.chk_auto.setChecked(True)
        layout.addWidget(self.chk_auto)
        self.lbl_ros = QLabel("ROS：--")
        self.lbl_ros.setObjectName("Hint")
        layout.addWidget(self.lbl_ros)
        return bar

    def _build_left(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.video = VideoView("仿真画面：点击“连接仿真”后显示 Gazebo 相机图像")
        self.video.setMinimumSize(420, 300)
        layout.addWidget(self.video, 1)

        self.status_line = QLabel("等待连接仿真桥…")
        self.status_line.setObjectName("Hint")
        self.status_line.setWordWrap(True)
        layout.addWidget(self.status_line)

        self.grid_label = QLabel("建图后这里显示二维栅格地图（可通行 / 障碍 / 轨迹 / 覆盖率）")
        self.grid_label.setObjectName("Hint")
        self.grid_label.setAlignment(Qt.AlignCenter)
        self.grid_label.setMinimumHeight(160)
        self.grid_label.setStyleSheet("background: #070b11; border-radius: 8px;")
        layout.addWidget(self.grid_label)
        self.lbl_aux = QLabel("回环 0 次 · 动态点已剔除 0 个 · 栅格覆盖率 0%")
        self.lbl_aux.setObjectName("Hint")
        self.lbl_aux.setWordWrap(True)
        layout.addWidget(self.lbl_aux)

        stats = QGridLayout()
        stats.setSpacing(8)
        self.card_fps = StatCard("仿真帧率", "0.0", "fps")
        self.card_points = StatCard("地图点", "0", "个", accent="#f472b6")
        self.card_kf = StatCard("关键帧", "0", "帧", accent="#a78bfa")
        self.card_ate = StatCard("轨迹 RMSE", "--", "相对单位", accent="#22c55e")
        for i, card in enumerate((self.card_fps, self.card_points, self.card_kf, self.card_ate)):
            stats.addWidget(card, 0, i)
        layout.addLayout(stats)
        return panel

    def _build_right(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        group = QGroupBox("遥控巡检")
        gl = QVBoxLayout(group)
        gl.setSpacing(6)
        self.pad = DrivePad()
        self.pad.command.connect(self._on_command)
        self.pad.released.connect(self._on_release)
        gl.addWidget(self.pad)
        self.lbl_cmd = QLabel("等待连接…")
        self.lbl_cmd.setObjectName("Hint")
        gl.addWidget(self.lbl_cmd)
        layout.addWidget(group)

        group2 = QGroupBox("轨迹精度（Sim(3) 对齐后 ATE）")
        g2 = QVBoxLayout(group2)
        g2.setSpacing(6)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        self.lbl_rmse = QLabel("--")
        self.lbl_mean = QLabel("--")
        self.lbl_max = QLabel("--")
        self.lbl_scale = QLabel("--")
        self.lbl_length = QLabel("--")
        for i, (name, widget) in enumerate((
                ("RMSE", self.lbl_rmse), ("平均误差", self.lbl_mean),
                ("最大误差", self.lbl_max), ("尺度因子", self.lbl_scale),
                ("轨迹长度（估计 / 真值）", self.lbl_length))):
            key = QLabel(name)
            key.setObjectName("Muted")
            grid.addWidget(key, i, 0)
            widget.setObjectName("PathValue")
            grid.addWidget(widget, i, 1)
        grid.setColumnStretch(1, 1)
        g2.addLayout(grid)

        self.plot = pg.PlotWidget(background="#080f17")
        self.plot.setMinimumHeight(180)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("bottom", "X")
        self.plot.setLabel("left", "Y")
        self.plot.setAspectLocked(True)
        self.curve_est = self.plot.plot([], [], pen=pg.mkPen("#4fe0f2", width=2), name="估计轨迹")
        self.curve_gt = self.plot.plot([], [], pen=pg.mkPen("#22c55e", width=2, style=Qt.DashLine),
                                       name="真值轨迹")
        g2.addWidget(self.plot, 1)

        row = QHBoxLayout()
        btn_calc = QPushButton("计算轨迹误差")
        btn_calc.setObjectName("Primary")
        btn_calc.clicked.connect(self._compute_ate)
        btn_export = QPushButton("导出精度数据")
        btn_export.setObjectName("Ghost")
        btn_export.clicked.connect(self._export_ate)
        row.addWidget(btn_calc)
        row.addWidget(btn_export)
        row.addStretch(1)
        g2.addLayout(row)
        layout.addWidget(group2, 1)
        return panel

    def _build_instructions(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Panel")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(12)
        left = QVBoxLayout()
        title = QLabel("在 Ubuntu 22.04 + ROS2 Humble 中启动仿真")
        title.setObjectName("SectionTitle")
        left.addWidget(title)
        tip = QLabel("仿真画面通过 HTTP 推流给本程序，因此 Windows 端不需要安装 ROS2。")
        tip.setObjectName("Hint")
        left.addWidget(tip)
        layout.addLayout(left, 1)
        self.launch_text = QPlainTextEdit(LAUNCH_TEXT)
        self.launch_text.setReadOnly(True)
        self.launch_text.setFixedHeight(112)
        layout.addWidget(self.launch_text, 2)
        btn_copy = QPushButton("复制命令")
        btn_copy.setObjectName("Ghost")
        btn_copy.clicked.connect(self._copy_launch)
        layout.addWidget(btn_copy)
        return frame

    # ---------------------------------------------------------------- 连接
    def _toggle_connect(self) -> None:
        if self._connected:
            self._disconnect()
            return
        base = self.edit_bridge.text().strip().rstrip("/")
        if not base:
            QMessageBox.warning(self, "提示", "请填写仿真桥地址，例如 http://192.168.56.101:8080")
            return
        self.status_line.setText("正在检查仿真桥…")
        self.btn_connect.setEnabled(False)
        worker = FunctionWorker(bridge_status, base)
        worker.result_ready.connect(lambda data: self._on_bridge_status(base, data))
        worker.failed.connect(self._on_bridge_failed)
        worker.finished.connect(lambda: self.btn_connect.setEnabled(True))
        self._worker = worker
        worker.start()

    def _on_bridge_status(self, base: str, data) -> None:
        if not isinstance(data, dict) or not data.get("ok"):
            self._on_bridge_failed(json.dumps(data, ensure_ascii=False)[:200])
            return
        self.ctx.config.set(base, "sim", "bridge_url")
        self.ctx.config.save()
        self._connected = True
        self.btn_connect.setText("断开仿真")
        self.badge.set_state("ok", "仿真已连接")
        self.lbl_ros.setText(f"ROS：{'在线' if data.get('ros') else '未就绪'} · "
                             f"图像 {data.get('frames', 0)} 帧")
        self.status_line.setText("仿真桥已连接，正在接收 Gazebo 相机画面…")
        self.ctx.camera.open_stream(f"{base}/stream")
        self._gt = []
        self._gt_poller = GroundTruthPoller(base, 1.0)
        self._gt_poller.updated.connect(self._on_gt)
        self._gt_poller.failed.connect(lambda msg: None)
        self._gt_poller.start()
        self._teleop = TeleopSender(base, 8.0)
        self._teleop.start()
        self._awaiting_frame = True
        self.lbl_cmd.setText("遥控已就绪：按住 W/A/S/D 驱动机器人")

    def _on_bridge_failed(self, message: str) -> None:
        self.badge.set_state("error", "仿真连接失败")
        self.status_line.setText(f"无法连接仿真桥：{message[:160]}")
        self._connected = False

    def _disconnect(self) -> None:
        self._connected = False
        self.ctx.slam.stop()
        self.ctx.camera.stop()
        if self._teleop is not None:
            self._teleop.stop()
            self._teleop.wait(1500)
            self._teleop = None
        if self._gt_poller is not None:
            self._gt_poller.stop()
            self._gt_poller.wait(1500)
            self._gt_poller = None
        self.btn_connect.setText("连接仿真")
        self.badge.set_state("idle", "仿真未连接")
        self.lbl_ros.setText("ROS：--")
        self.status_line.setText("已断开仿真")
        self.video.set_placeholder("仿真画面：点击“连接仿真”后显示 Gazebo 相机图像")

    # ---------------------------------------------------------------- 画面
    def _on_frame(self, image, timestamp: float) -> None:
        if not self.isVisible():
            return
        if image is None:
            return
        self.video.set_frame(image)
        if self.ctx.slam.running:
            self.ctx.slam.submit(image, timestamp)
        elif self._awaiting_frame and self.chk_auto.isChecked():
            self._awaiting_frame = False
            self._start_slam(image.shape[1], image.shape[0])

    def _on_map(self, snapshot: dict) -> None:
        if not snapshot or not self.isVisible():
            return
        self.card_points.set_value(str(snapshot.get("num_points", 0)))
        self.card_kf.set_value(str(snapshot.get("num_keyframes", 0)))
        stats = snapshot.get("grid_stats") or {}
        cov = float(stats.get("coverage", 0.0) or 0.0) * 100.0
        self.lbl_aux.setText(
            f"回环 {int(snapshot.get('loops', 0) or 0)} 次"
            f" · 重定位 {int(snapshot.get('relocations', 0) or 0)} 次"
            f" · 动态点已剔除 {int(snapshot.get('removed_dynamic', 0) or 0)} 个"
            f" · 栅格覆盖率 {cov:.1f}%")
        image = snapshot.get("grid_image")
        if image is not None and getattr(image, "size", 0):
            w = max(200, self.grid_label.width() - 6)
            h = max(120, self.grid_label.height() - 6)
            pix = bgr_to_pixmap(image, max(w, h))
            if pix.width() > w or pix.height() > h:
                pix = pix.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.grid_label.setPixmap(pix)

    def _start_slam(self, width: int, height: int) -> None:
        K, dist = self.ctx.intrinsics_for(width, height)
        self.ctx.slam.start(K, (width, height), dist)
        self.status_line.setText("已自动开始建图：用 W/A/S/D 缓慢巡检走廊")

    def _on_command(self, linear: float, angular: float) -> None:
        if self._teleop is not None:
            self._teleop.set_command(linear, angular)
            self.lbl_cmd.setText(f"线速度 {linear:.2f} m/s · 角速度 {angular:.2f} rad/s")

    def _on_release(self) -> None:
        if self._teleop is not None:
            self._teleop.set_command(0.0, 0.0)
            self.lbl_cmd.setText("已停止")

    # ---------------------------------------------------------------- 精度
    def _on_gt(self, poses) -> None:
        self._gt = list(poses or [])
        self.lbl_ros.setText(f"ROS：在线 · 真值 {len(self._gt)} 个位姿")

    def _compute_ate(self) -> None:
        state = self.ctx.slam.export_state()
        poses = state.get("poses") if state else None
        if poses is None or len(poses) < 10:
            QMessageBox.information(self, "提示", "估计轨迹太短，先运行一段 SLAM 再计算。")
            return
        if len(self._gt) < 10:
            QMessageBox.information(self, "提示", "还没有收到足够的真值轨迹，请确认仿真桥的 /gt 接口正常。")
            return
        est = poses_to_xyz(poses)
        gt = np.array([[float(p[0]), float(p[1]), 0.0] for p in self._gt], np.float64)
        result = compute_ate(est, gt, n=200)
        if not result.get("ok"):
            QMessageBox.warning(self, "提示", result.get("error", "计算失败"))
            return
        self._last_ate = result
        self.lbl_rmse.setText(f"{result['rmse']:.4f}")
        self.lbl_mean.setText(f"{result['mean']:.4f}")
        self.lbl_max.setText(f"{result['max']:.4f}")
        self.lbl_scale.setText(f"{result['scale']:.4f}")
        self.lbl_length.setText(f"{result['est_length']:.2f} / {result['gt_length']:.2f}")
        self.card_ate.set_value(f"{result['rmse']:.3f}")
        est_aligned = np.asarray(result["aligned_est"])
        gt_pts = np.asarray(result["gt"])
        self.curve_est.setData(est_aligned[:, 0], est_aligned[:, 1])
        self.curve_gt.setData(gt_pts[:, 0], gt_pts[:, 1])
        self.plot.enableAutoRange()
        self.status_line.setText(
            f"轨迹评估完成：RMSE {result['rmse']:.3f}（相对尺度），尺度因子 {result['scale']:.3f}")

    def _export_ate(self) -> None:
        if not self._last_ate:
            QMessageBox.information(self, "提示", "请先计算轨迹误差。")
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        folder = Path(self.ctx.config.sessions_dir) / f"sim_ate_{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in self._last_ate.items()
                if k in ("rmse", "mean", "max", "median", "scale", "est_length",
                         "gt_length", "relative_error")}
        data["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (folder / "ate.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
        np.savetxt(folder / "compare.csv",
                   np.column_stack([np.asarray(self._last_ate["aligned_est"]),
                                    np.asarray(self._last_ate["gt"])]),
                   delimiter=",", header="est_x,est_y,est_z,gt_x,gt_y,gt_z", comments="")
        self.status_line.setText(f"精度数据已导出：{folder}")

    def _copy_launch(self) -> None:
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText(LAUNCH_TEXT)
        self.status_line.setText("启动命令已复制到剪贴板")

    # ---------------------------------------------------------------- 生命周期
    def on_enter(self) -> None:
        url = str(self.ctx.config.get("sim", "bridge_url", default="") or "")
        if url and self.edit_bridge.text().strip() != url:
            self.edit_bridge.setText(url)
        self.badge.set_state("ok" if self._connected else "idle",
                             "仿真已连接" if self._connected else "未连接")
        self.status_line.setText("提示：先在 Ubuntu 中启动 Gazebo 与 sim_bridge，再填写虚拟机 IP 连接")

    def on_leave(self) -> None:
        if self._connected:
            self._disconnect()
