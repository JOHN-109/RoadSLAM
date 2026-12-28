"""设置页：摄像头 / SLAM / 显示 / 录制 / 仿真 参数配置。"""
from __future__ import annotations

import platform
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QFrame, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSpinBox,
                               QVBoxLayout, QWidget)

from ..core import net_utils
from ..core.qt_utils import FunctionWorker
from ..widgets.common import PageHeader


class SettingsPage(QWidget):
    def __init__(self, ctx, main_window=None, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.main_window = main_window
        self._build()
        self.load_config()

    # ---------------------------------------------------------------- 界面
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        header = PageHeader("设置", "参数保存在 config/app_config.json；SLAM 参数在下次“开始建图”时生效")
        root.addWidget(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 8, 0)
        body_layout.setSpacing(12)
        body_layout.addWidget(self._camera_group())
        body_layout.addWidget(self._slam_group())
        body_layout.addWidget(self._ui_group())
        body_layout.addWidget(self._record_group())
        body_layout.addWidget(self._sim_group())
        body_layout.addWidget(self._about_group())
        body_layout.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        bottom = QHBoxLayout()
        self.lbl_saved = QLabel("")
        self.lbl_saved.setObjectName("Hint")
        bottom.addWidget(self.lbl_saved, 1)
        btn_reload = QPushButton("放弃修改")
        btn_reload.setObjectName("Ghost")
        btn_reload.clicked.connect(self.load_config)
        bottom.addWidget(btn_reload)
        btn_default = QPushButton("恢复默认")
        btn_default.setObjectName("Ghost")
        btn_default.clicked.connect(self._restore_default)
        bottom.addWidget(btn_default)
        btn_save = QPushButton("保存设置")
        btn_save.setObjectName("Primary")
        btn_save.clicked.connect(self.save_config)
        bottom.addWidget(btn_save)
        root.addLayout(bottom)

    def _camera_group(self) -> QGroupBox:
        box = QGroupBox("摄像头连接")
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignRight)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(8)

        self.edit_url = QLineEdit()
        self.edit_url.setPlaceholderText("http://192.168.4.1:81/stream")
        form.addRow("MJPEG 视频流地址", self.edit_url)

        self.edit_base = QLineEdit()
        self.edit_base.setPlaceholderText("http://192.168.4.1")
        form.addRow("设备管理地址", self.edit_base)

        row = QHBoxLayout()
        self.combo_res = QComboBox()
        self.combo_res.addItem("640 × 480（推荐）", (640, 480))
        self.combo_res.addItem("320 × 240（更快）", (320, 240))
        row.addWidget(self.combo_res)
        self.spin_quality = QSpinBox()
        self.spin_quality.setRange(10, 95)
        self.spin_quality.setSuffix(" 质量")
        row.addWidget(self.spin_quality)
        row.addStretch(1)
        form.addRow("画面分辨率", self._wrap(row))

        self.spin_reconnect = QDoubleSpinBox()
        self.spin_reconnect.setRange(0.5, 30.0)
        self.spin_reconnect.setSingleStep(0.5)
        self.spin_reconnect.setSuffix(" 秒")
        form.addRow("断线重连间隔", self.spin_reconnect)

        row = QHBoxLayout()
        self.btn_test = QPushButton("测试连接")
        self.btn_test.setObjectName("Ghost")
        self.btn_test.clicked.connect(self._test_camera)
        row.addWidget(self.btn_test)
        self.lbl_test = QLabel("")
        self.lbl_test.setObjectName("Hint")
        self.lbl_test.setWordWrap(True)
        row.addWidget(self.lbl_test, 1)
        form.addRow("", self._wrap(row))
        return box

    def _slam_group(self) -> QGroupBox:
        box = QGroupBox("SLAM 参数（修改后需重新开始建图）")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)

        self.combo_feature = QComboBox()
        self.combo_feature.addItems(["ORB", "SIFT"])
        self.spin_features = QSpinBox()
        self.spin_features.setRange(400, 8000)
        self.spin_features.setSingleStep(100)
        self.spin_fast = QSpinBox()
        self.spin_fast.setRange(5, 60)
        self.spin_ratio = QDoubleSpinBox()
        self.spin_ratio.setRange(0.5, 0.95)
        self.spin_ratio.setSingleStep(0.01)
        self.spin_ransac = QDoubleSpinBox()
        self.spin_ransac.setRange(1.0, 12.0)
        self.spin_ransac.setSingleStep(0.5)
        self.spin_ransac.setSuffix(" px")
        self.spin_pnp = QSpinBox()
        self.spin_pnp.setRange(6, 200)
        self.spin_init = QSpinBox()
        self.spin_init.setRange(20, 500)
        self.spin_kfgap = QSpinBox()
        self.spin_kfgap.setRange(1, 60)
        self.spin_kftrans = QDoubleSpinBox()
        self.spin_kftrans.setRange(0.01, 1.0)
        self.spin_kftrans.setSingleStep(0.01)
        self.spin_maxpts = QSpinBox()
        self.spin_maxpts.setRange(5000, 500000)
        self.spin_maxpts.setSingleStep(5000)

        items = [
            ("特征类型", self.combo_feature, "每帧最大特征数", self.spin_features),
            ("FAST 阈值", self.spin_fast, "匹配比率阈值", self.spin_ratio),
            ("RANSAC 阈值", self.spin_ransac, "PnP 最少内点", self.spin_pnp),
            ("初始化最少匹配", self.spin_init, "关键帧最小间隔", self.spin_kfgap),
            ("关键帧位移阈值", self.spin_kftrans, "地图点上限", self.spin_maxpts),
        ]
        for row_idx, (l1, w1, l2, w2) in enumerate(items):
            grid.addWidget(QLabel(l1), row_idx, 0)
            grid.addWidget(w1, row_idx, 1)
            grid.addWidget(QLabel(l2), row_idx, 2)
            grid.addWidget(w2, row_idx, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        # 辅助功能开关
        self.chk_loop = QCheckBox("回环检测（重访旧区域时闭合轨迹）")
        self.chk_loop.setChecked(True)
        self.chk_dyn = QCheckBox("动态点剔除（移除行人等移动物体上的地图点）")
        self.chk_dyn.setChecked(True)
        self.chk_grid = QCheckBox("二维占用栅格地图（可通行区域 / 障碍 / 覆盖率）")
        self.chk_grid.setChecked(True)
        self.spin_grid = QDoubleSpinBox()
        self.spin_grid.setRange(0.01, 0.5)
        self.spin_grid.setSingleStep(0.01)
        self.spin_grid.setDecimals(2)
        self.spin_grid.setSuffix(" SLAM 单位/格")
        aux = QGridLayout()
        aux.addWidget(self.chk_loop, 0, 0, 1, 2)
        aux.addWidget(self.chk_dyn, 0, 2, 1, 2)
        aux.addWidget(self.chk_grid, 1, 0, 1, 2)
        aux.addWidget(QLabel("栅格分辨率"), 1, 2)
        aux.addWidget(self.spin_grid, 1, 3)
        grid.addLayout(aux, len(items), 0, 1, 4)
        return box

    def _ui_group(self) -> QGroupBox:
        box = QGroupBox("显示与性能")
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignRight)
        self.spin_pointsize = QDoubleSpinBox()
        self.spin_pointsize.setRange(1.0, 10.0)
        self.spin_pointsize.setSingleStep(0.5)
        self.spin_pointsize.setSuffix(" px")
        form.addRow("点云点大小", self.spin_pointsize)

        self.spin_snap = QDoubleSpinBox()
        self.spin_snap.setRange(1.0, 30.0)
        self.spin_snap.setSingleStep(0.5)
        self.spin_snap.setSuffix(" Hz")
        form.addRow("点云刷新频率", self.spin_snap)

        self.spin_display = QSpinBox()
        self.spin_display.setRange(5000, 500000)
        self.spin_display.setSingleStep(5000)
        form.addRow("界面最多显示点", self.spin_display)
        return box

    def _record_group(self) -> QGroupBox:
        box = QGroupBox("录制与存储")
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignRight)
        self.spin_recordfps = QSpinBox()
        self.spin_recordfps.setRange(5, 60)
        self.spin_recordfps.setSuffix(" fps")
        form.addRow("录像帧率", self.spin_recordfps)

        row = QHBoxLayout()
        self.edit_dir = QLineEdit()
        row.addWidget(self.edit_dir, 1)
        btn_browse = QPushButton("浏览…")
        btn_browse.setObjectName("Ghost")
        btn_browse.clicked.connect(self._browse_dir)
        row.addWidget(btn_browse)
        btn_open = QPushButton("打开目录")
        btn_open.setObjectName("Ghost")
        btn_open.clicked.connect(self._open_sessions)
        row.addWidget(btn_open)
        form.addRow("会话保存目录", self._wrap(row))
        return box

    def _sim_group(self) -> QGroupBox:
        box = QGroupBox("仿真桥接（Gazebo / ROS2）")
        form = QFormLayout(box)
        form.setLabelAlignment(Qt.AlignRight)
        self.edit_bridge = QLineEdit()
        self.edit_bridge.setPlaceholderText("http://127.0.0.1:8080")
        form.addRow("仿真桥接地址", self.edit_bridge)
        self.edit_simstream = QLineEdit()
        self.edit_simstream.setPlaceholderText("http://127.0.0.1:8080/stream")
        form.addRow("仿真视频流地址", self.edit_simstream)
        hint = QLabel("在 Ubuntu 虚拟机中先运行 gazebo 世界，再运行 sim_bridge；"
                      "用 hostname -I 查虚拟机 IP，把这里的 127.0.0.1 换成虚拟机 IP。")
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        form.addRow("", hint)
        return box

    def _about_group(self) -> QGroupBox:
        box = QGroupBox("运行环境")
        layout = QVBoxLayout(box)
        self.txt_env = QPlainTextEdit()
        self.txt_env.setReadOnly(True)
        self.txt_env.setMaximumHeight(120)
        layout.addWidget(self.txt_env)
        return box

    @staticmethod
    def _wrap(layout) -> QWidget:
        widget = QWidget()
        layout.setContentsMargins(0, 0, 0, 0)
        widget.setLayout(layout)
        return widget

    # ---------------------------------------------------------------- 数据
    def load_config(self) -> None:
        cfg = self.ctx.config
        self.edit_url.setText(str(cfg.get("camera", "url", default="")))
        self.edit_base.setText(str(cfg.get("camera", "base_url", default="")))
        width = int(cfg.get("camera", "width", default=640))
        index = 0 if width >= 640 else 1
        self.combo_res.setCurrentIndex(index)
        self.spin_quality.setValue(int(cfg.get("camera", "jpeg_quality", default=60)))
        self.spin_reconnect.setValue(float(cfg.get("camera", "reconnect_interval", default=2.0)))

        feature = str(cfg.get("slam", "feature_type", default="ORB")).upper()
        self.combo_feature.setCurrentText("SIFT" if feature == "SIFT" else "ORB")
        self.spin_features.setValue(int(cfg.get("slam", "n_features", default=1600)))
        self.spin_fast.setValue(int(cfg.get("slam", "fast_threshold", default=15)))
        self.spin_ratio.setValue(float(cfg.get("slam", "match_ratio", default=0.8)))
        self.spin_ransac.setValue(float(cfg.get("slam", "ransac_reproj", default=4.0)))
        self.spin_pnp.setValue(int(cfg.get("slam", "min_pnp_inliers", default=12)))
        self.spin_init.setValue(int(cfg.get("slam", "min_init_matches", default=60)))
        self.spin_kfgap.setValue(int(cfg.get("slam", "kf_min_gap", default=6)))
        self.spin_kftrans.setValue(float(cfg.get("slam", "kf_trans", default=0.1)))
        self.spin_maxpts.setValue(int(cfg.get("slam", "max_points", default=80000)))
        self.chk_loop.setChecked(bool(cfg.get("slam", "loop_closure", default=True)))
        self.chk_dyn.setChecked(bool(cfg.get("slam", "dyn_filter", default=True)))
        self.chk_grid.setChecked(bool(cfg.get("slam", "grid_enabled", default=True)))
        self.spin_grid.setValue(float(cfg.get("slam", "grid_resolution", default=0.05)))

        self.spin_pointsize.setValue(float(cfg.get("ui", "point_size", default=3.0)))
        self.spin_snap.setValue(float(cfg.get("ui", "snapshot_hz", default=5.0)))
        self.spin_display.setValue(int(cfg.get("ui", "max_display_points", default=60000)))

        self.spin_recordfps.setValue(int(cfg.get("record", "fps", default=15)))
        self.edit_dir.setText(str(cfg.get("record", "dir", default="sessions")))

        self.edit_bridge.setText(str(cfg.get("sim", "bridge_url", default="http://127.0.0.1:8080")))
        self.edit_simstream.setText(str(cfg.get("sim", "stream_url", default="")))
        self.lbl_saved.setText("已加载当前配置")
        self._update_env()

    def save_config(self) -> None:
        cfg = self.ctx.config
        width, height = self.combo_res.currentData()
        cfg.set(self.edit_url.text().strip(), "camera", "url")
        cfg.set(self.edit_base.text().strip(), "camera", "base_url")
        cfg.set(int(width), "camera", "width")
        cfg.set(int(height), "camera", "height")
        cfg.set(int(self.spin_quality.value()), "camera", "jpeg_quality")
        cfg.set(float(self.spin_reconnect.value()), "camera", "reconnect_interval")

        cfg.set(self.combo_feature.currentText(), "slam", "feature_type")
        cfg.set(int(self.spin_features.value()), "slam", "n_features")
        cfg.set(int(self.spin_fast.value()), "slam", "fast_threshold")
        cfg.set(float(self.spin_ratio.value()), "slam", "match_ratio")
        cfg.set(float(self.spin_ransac.value()), "slam", "ransac_reproj")
        cfg.set(int(self.spin_pnp.value()), "slam", "min_pnp_inliers")
        cfg.set(int(self.spin_init.value()), "slam", "min_init_matches")
        cfg.set(int(self.spin_kfgap.value()), "slam", "kf_min_gap")
        cfg.set(float(self.spin_kftrans.value()), "slam", "kf_trans")
        cfg.set(int(self.spin_maxpts.value()), "slam", "max_points")
        cfg.set(bool(self.chk_loop.isChecked()), "slam", "loop_closure")
        cfg.set(bool(self.chk_dyn.isChecked()), "slam", "dyn_filter")
        cfg.set(bool(self.chk_grid.isChecked()), "slam", "grid_enabled")
        cfg.set(float(self.spin_grid.value()), "slam", "grid_resolution")

        cfg.set(float(self.spin_pointsize.value()), "ui", "point_size")
        cfg.set(float(self.spin_snap.value()), "ui", "snapshot_hz")
        cfg.set(int(self.spin_display.value()), "ui", "max_display_points")

        cfg.set(int(self.spin_recordfps.value()), "record", "fps")
        cfg.set(self.edit_dir.text().strip() or "sessions", "record", "dir")
        cfg.set(self.edit_bridge.text().strip(), "sim", "bridge_url")
        cfg.set(self.edit_simstream.text().strip(), "sim", "stream_url")
        if cfg.save():
            self.lbl_saved.setText("设置已保存 ✓  SLAM 参数将在下次开始建图时生效")
            if self.main_window is not None:
                self.main_window.refresh_settings()
        else:
            QMessageBox.warning(self, "保存失败", "无法写入配置文件，请检查目录权限。")

    def _restore_default(self) -> None:
        answer = QMessageBox.question(self, "恢复默认", "确定把所有参数恢复为默认值吗？")
        if answer != QMessageBox.Yes:
            return
        self.ctx.config.reset()
        self.load_config()
        self.lbl_saved.setText("已恢复默认值（尚未保存）")

    def _browse_dir(self) -> None:
        current = self.ctx.config.resolve(self.edit_dir.text().strip() or "sessions")
        path = QFileDialog.getExistingDirectory(self, "选择会话保存目录", str(current))
        if path:
            try:
                relative = Path(path).resolve().relative_to(Path.cwd())
                self.edit_dir.setText(str(relative).replace("\\", "/"))
            except ValueError:
                self.edit_dir.setText(path.replace("\\", "/"))

    def _open_sessions(self) -> None:
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.ctx.config.sessions_dir)))

    # ---------------------------------------------------------------- 测试
    def _test_camera(self) -> None:
        base = self.edit_base.text().strip()
        if not base:
            self.lbl_test.setText("请先填写设备管理地址")
            return
        self.lbl_test.setText("正在连接…")
        worker = FunctionWorker(net_utils.get_camera_info, base)
        worker.result_ready.connect(self._on_test_result)
        worker.failed.connect(lambda msg: self.lbl_test.setText(f"连接失败：{msg}"))
        worker.start()
        self._test_worker = worker

    def _on_test_result(self, info: dict) -> None:
        if not info.get("ok"):
            self.lbl_test.setText(f"连接失败：{info.get('error')}")
            return
        models = ", ".join(str(f.get("format", "?")) for f in info.get("formats", []))
        self.lbl_test.setText(
            f"连接成功 · {info.get('model', 'ESP32')} · {info.get('width')}×{info.get('height')} · {models}")

    def _update_env(self) -> None:
        lines = [f"Python {sys.version.split()[0]}  ·  {platform.platform()}"]
        for name in ("PySide6", "cv2", "numpy", "scipy", "pyqtgraph", "OpenGL"):
            try:
                module = __import__(name)
                version = getattr(module, "__version__", "")
                if name == "cv2":
                    version = getattr(module, "__version__", "")
                lines.append(f"{name}: {version}")
            except Exception as exc:  # noqa: BLE001
                lines.append(f"{name}: 未安装（{exc}）")
        lines.append(f"项目目录: {Path.cwd()}")
        self.txt_env.setPlainText("\n".join(lines))
