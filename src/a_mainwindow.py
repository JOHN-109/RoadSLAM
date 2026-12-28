"""主窗口逻辑：页面装配、导航、快捷键、状态栏。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

from .a_ui_mainwindow import APP_TITLE, NAV_ITEMS, VERSION, Ui_MainWindow
from .core.app_context import AppContext
from .core.config_manager import ConfigManager
from .pages.page_calib import CalibPage
from .pages.page_home import HomePage
from .pages.page_live import LivePage
from .pages.page_recon import ReconPage
from .pages.page_replay import ReplayPage
from .pages.page_settings import SettingsPage
from .pages.page_sim import SimPage

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HELP_TEXT = """\
【快速开始（一条流程）】
1. 手机 / 电脑连接 ESP32 热点，打开 http://192.168.4.1/ 确认画面正常。
2. 进入「建图与重建」，数据源选「ESP32 摄像头」后点击“连接”拉取 MJPEG 视频流；
   想用现成视频：数据源切「本地视频」→ 选择视频 → 连接（加载并暂停）→ 开始建图（按实时速度播放）。
3. 勾选“存原始帧”，点击“录制”，再点“开始建图”，手持摄像头在走廊中缓慢平移。
4. 右侧实时显示稀疏点云与相机轨迹；走完一圈点“停止录制”“停止建图”。
5. 点「生成稠密点云」，等 COLMAP 跑完（房间几分钟，走廊十几分钟），
   右侧自动切换成彩色稠密点云，可点“稀疏 / 稠密”来回对照，再“另存 PLY”。

【拍摄建议】
· 光照充足、纹理丰富（白墙 + 纯色地面效果差）。
· 平移为主，少原地旋转；移动速度放慢，避免画面模糊。
· 镜头尽量保持水平，不要频繁上下俯仰。
· 稠密重建要求相邻画面重叠 60% 以上，宁可慢、不要跳。

【标定说明】
本版本已隐藏标定页，程序使用近似内参（fx≈0.9×长边），COLMAP 会自行估计相机参数，
对“看得出结构”的验收足够；需要更高精度时再启用标定模块。

【仿真测试】
在 Ubuntu 22.04 + ROS2 Humble 中：
    ros2 launch roadslam_sim corridor_sim.launch.py
    ros2 run roadslam_sim sim_bridge --ros-args -p port:=8080
用 hostname -I 查看虚拟机 IP，在本程序「仿真测试」中填写
    http://<虚拟机 IP>:8080
即可把 Gazebo 相机画面当作摄像头输入，并显示真值轨迹对比。

【文件说明】
· config/app_config.json  参数配置
· sessions/<会话>/  录像、frames 原始帧、dense/ 稠密重建结果（fused.ply）
· sessions/<会话>/colmap/  COLMAP 工程（sparse/0 可直接喂给 3DGS）
"""


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.config = ConfigManager()
        self.ctx = AppContext(self.config)

        self.ui = Ui_MainWindow()
        self.ui.setup_ui(self)
        self.setWindowIcon(self._make_icon())

        self.pages: dict[str, object] = {}
        self.current_key = ""
        self._build_pages()
        self._wire_shortcuts()
        self._wire_status()

        self.switch_page("home")
        self._fit_to_screen()

        self._status_timer = QTimer(self)
        self._status_timer.setInterval(500)
        self._status_timer.timeout.connect(self._refresh_status)
        self._status_timer.start()

    # ---------------------------------------------------------------- 页面
    def _build_pages(self) -> None:
        page_classes = {
            "home": HomePage,
            "live": LivePage,
            "calib": CalibPage,
            "sim": SimPage,
            "replay": ReplayPage,
            "recon": ReconPage,
            "settings": SettingsPage,
        }
        for key, icon, label, tooltip in NAV_ITEMS:
            page_class = page_classes[key]
            page = page_class(self.ctx, self)
            self.pages[key] = page
            self.ui.add_page(page)
            button = self.ui.add_nav_item(key, icon, label, tooltip)
            button.clicked.connect(lambda _checked=False, k=key: self.switch_page(k))

    def _fit_to_screen(self) -> None:
        """把小屏幕（1366×768、1920×1080 缩放 150%）也放进窗口。"""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        width = max(960, min(1440, avail.width() - 60))
        height = max(660, min(900, avail.height() - 60))
        self.resize(width, height)
        self.move(avail.x() + max(0, (avail.width() - width) // 2),
                  avail.y() + max(0, (avail.height() - height) // 2))

    def switch_page(self, key: str) -> None:
        if key not in self.pages or key == self.current_key:
            return
        old = self.pages.get(self.current_key)
        if old is not None and hasattr(old, "on_leave"):
            old.on_leave()
        self.current_key = key
        page = self.pages[key]
        self.ui.stacked_pages.setCurrentWidget(page)
        self.ui.nav_buttons[key].setChecked(True)
        if hasattr(page, "on_enter"):
            page.on_enter()
        self.ui.status_message.setText(f"当前页面：{self.ui.nav_buttons[key].text().strip()}")

    # ---------------------------------------------------------------- 快捷键
    def _wire_shortcuts(self) -> None:
        for index, (key, *_rest) in enumerate(NAV_ITEMS, start=1):
            shortcut = QShortcut(QKeySequence(f"Ctrl+{index}"), self)
            shortcut.activated.connect(lambda k=key: self.switch_page(k))

        self._space = QShortcut(QKeySequence(Qt.Key_Space), self)
        self._space.activated.connect(self.toggle_live_slam)
        QShortcut(QKeySequence("F1"), self).activated.connect(self.show_help)
        QShortcut(QKeySequence("Ctrl+O"), self).activated.connect(self.open_video)
        QShortcut(QKeySequence("F11"), self).activated.connect(self._toggle_fullscreen)

        self.ui.action_help.triggered.connect(self.show_help)
        self.ui.action_about.triggered.connect(self.show_about)
        self.ui.action_quit.triggered.connect(self.close)
        self.ui.action_open_video.triggered.connect(self.open_video)

    def toggle_live_slam(self) -> None:
        if self.current_key != "live":
            self.switch_page("live")
        page = self.pages.get("live")
        if page is not None:
            page.toggle_slam()

    def open_video(self) -> None:
        self.switch_page("replay")
        page = self.pages.get("replay")
        if page is not None:
            page._choose_file()

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    # ---------------------------------------------------------------- 状态
    def _wire_status(self) -> None:
        self.ctx.camera.state_changed.connect(self._on_camera_state)
        self.ctx.camera.stats_changed.connect(self._on_camera_stats)
        self.ctx.slam.state_changed.connect(self._on_slam_state)

    def _on_camera_state(self, state: str, message: str) -> None:
        names = {"connecting": "连接中", "streaming": "已连接", "stopped": "未连接",
                 "error": "错误", "playing": "视频播放中"}
        if self.ctx.camera.is_file:
            label = "视频：播放中" if state not in ("stopped", "idle") else "视频：已加载"
        else:
            label = f"摄像头：{names.get(state, state)}"
        self.ui.status_camera.setText(label)
        if message and state not in ("streaming", "playing"):
            self.set_status(message)

    def _on_camera_stats(self, stats: dict) -> None:
        self.ui.status_fps.setText(f"{float(stats.get('fps', 0.0)):.1f} fps")

    def _on_slam_state(self, state: str, message: str) -> None:
        names = {"running": "运行中", "tracking": "跟踪中", "initializing": "初始化中",
                 "lost": "跟丢", "stopped": "空闲", "error": "错误"}
        self.ui.status_slam.setText(f"SLAM：{names.get(state, state)}")
        if message and state in ("error", "lost"):
            self.set_status(message)

    def _refresh_status(self) -> None:
        if not self.ctx.camera.is_running:
            self.ui.status_fps.setText("— fps")
        page = self.pages.get(self.current_key)
        if page is not None and hasattr(page, "refresh"):
            page.refresh()

    def set_status(self, text: str) -> None:
        text = str(text).strip()
        if len(text) > 46:
            text = text[:45] + "…"
        self.ui.status_message.setText(text)
        self.ui.status_message.setToolTip(str(text))

    def refresh_settings(self) -> None:
        self.set_status("设置已保存")

    # ---------------------------------------------------------------- 帮助
    def show_help(self) -> None:
        doc = PROJECT_ROOT / "使用说明.md"
        box = QMessageBox(self)
        box.setWindowTitle("使用说明")
        box.setTextFormat(Qt.MarkdownText)
        box.setText(HELP_TEXT)
        if doc.exists():
            box.setInformativeText(f"详细文档：{doc}")
        box.exec()

    def show_about(self) -> None:
        QMessageBox.about(
            self, "关于 RoadSLAM",
            f"<b>RoadSLAM</b> v{VERSION}<br><br>"
            "基于单目相机的道路 / 走廊实时稀疏点云与视觉 SLAM 课程设计。<br>"
            "特征提取：ORB / SIFT · 位姿估计：本质矩阵 + PnP RANSAC · "
            "建图：关键帧三角化 + 全局稀疏点云<br><br>"
            "运行环境：Python 3.13 + PySide6 + OpenCV + pyqtgraph / OpenGL")

    @staticmethod
    def _make_icon() -> QIcon:
        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setBrush(QColor("#0e7490"))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(4, 4, 56, 56, 14, 14)
        painter.setPen(QColor("#e0f7ff"))
        font = painter.font()
        font.setPixelSize(30)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(pixmap.rect(), Qt.AlignCenter, "R")
        painter.end()
        return QIcon(pixmap)

    # ---------------------------------------------------------------- 关闭
    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            if getattr(self.ctx.recorder, "active", False):
                self.ctx.recorder.stop()
            self.ctx.slam.stop()
            self.ctx.camera.stop()
            for page in self.pages.values():
                teleop = getattr(page, "teleop", None)
                if teleop is not None:
                    teleop.stop()
            self.config.save()
        finally:
            event.accept()
            QApplication.processEvents()
