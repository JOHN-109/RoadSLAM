"""主窗口界面（Designer 风格：只负责控件创建与布局）。

对应参考工程 ``src/a_ui_mainwindow.py``：真正的业务逻辑放在
``src/a_mainwindow.py`` 中，这里保持纯 UI。
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QMainWindow,
                               QPushButton, QSizePolicy, QStackedWidget, QStatusBar,
                               QVBoxLayout, QWidget)

APP_TITLE = "RoadSLAM · 道路 / 走廊实时稀疏点云与视觉 SLAM"
VERSION = "1.0.0"

# (key, 图标字符, 名称, 提示)
NAV_ITEMS = [
    ("home", "⌂", "首页", "设备状态与项目概览"),
    ("live", "◉", "建图与重建", "实时稀疏点云 → 稠密点云（一条流程）"),
    ("sim", "◇", "仿真测试", "Gazebo 仿真与轨迹精度评估"),
    ("replay", "▷", "记录回放", "回放录像并离线重建"),
    ("settings", "⚙", "设置", "摄像头、SLAM、显示与录制参数"),
]


class Ui_MainWindow:
    def setup_ui(self, window: QMainWindow) -> None:
        window.setWindowTitle(APP_TITLE)
        window.resize(1440, 900)
        window.setMinimumSize(1180, 760)

        central = QWidget(window)
        central.setObjectName("Central")
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ------------------------------------------------------------ 侧边栏
        self.sidebar = QFrame()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(218)
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(14, 22, 14, 16)
        side.setSpacing(6)

        brand = QLabel("◈ RoadSLAM")
        brand.setObjectName("SidebarBrand")
        side.addWidget(brand)
        sub = QLabel("稀疏点云 · 视觉 SLAM")
        sub.setObjectName("SidebarSubtitle")
        side.addWidget(sub)
        side.addSpacing(18)

        section = QLabel("功能导航")
        section.setObjectName("SidebarSection")
        side.addWidget(section)

        self.nav_group = QButtonGroup(window)
        self.nav_group.setExclusive(True)
        self.nav_buttons: dict[str, QPushButton] = {}
        self.nav_layout = QVBoxLayout()
        self.nav_layout.setContentsMargins(0, 4, 0, 0)
        self.nav_layout.setSpacing(4)
        side.addLayout(self.nav_layout)

        side.addStretch(1)

        hint = QLabel("空格：开始 / 停止建图\nCtrl+1…5：切换页面")
        hint.setObjectName("SidebarHint")
        side.addWidget(hint)
        side.addSpacing(6)
        ver = QLabel(f"v{VERSION} · 课设版")
        ver.setObjectName("SidebarVersion")
        side.addWidget(ver)

        root.addWidget(self.sidebar)

        # ------------------------------------------------------------ 内容区
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(22, 18, 22, 12)
        content_layout.setSpacing(12)
        self.stacked_pages = QStackedWidget()
        self.stacked_pages.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        content_layout.addWidget(self.stacked_pages, 1)
        root.addWidget(content, 1)

        window.setCentralWidget(central)

        # ------------------------------------------------------------ 状态栏
        status = QStatusBar()
        status.setSizeGripEnabled(False)
        window.setStatusBar(status)
        self.status_message = QLabel("就绪")
        self.status_message.setObjectName("Muted")
        self.status_message.setMinimumWidth(0)
        self.status_message.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        status.addWidget(self.status_message, 1)
        self.status_fps = QLabel("0.0 fps")
        self.status_slam = QLabel("SLAM：空闲")
        self.status_camera = QLabel("摄像头：未连接")
        for label in (self.status_fps, self.status_slam, self.status_camera):
            label.setObjectName("Muted")
            status.addPermanentWidget(label)

        # ------------------------------------------------------------ 菜单
        menubar = window.menuBar()
        file_menu = menubar.addMenu("文件(&F)")
        self.action_open_video = QAction("打开录像…", window)
        self.action_open_video.setShortcut(QKeySequence("Ctrl+O"))
        file_menu.addAction(self.action_open_video)
        file_menu.addSeparator()
        self.action_quit = QAction("退出", window)
        self.action_quit.setShortcut(QKeySequence("Ctrl+Q"))
        file_menu.addAction(self.action_quit)

        self.menu_view = menubar.addMenu("视图(&V)")

        help_menu = menubar.addMenu("帮助(&H)")
        self.action_help = QAction("使用说明", window)
        self.action_help.setShortcut(QKeySequence("F1"))
        help_menu.addAction(self.action_help)
        self.action_about = QAction("关于 RoadSLAM", window)
        help_menu.addAction(self.action_about)

    # ------------------------------------------------------------------ 导航
    def add_nav_item(self, key: str, icon: str, label: str, tooltip: str) -> QPushButton:
        button = QPushButton(f"{icon}   {label}")
        button.setObjectName("NavButton")
        button.setCheckable(True)
        button.setCursor(Qt.PointingHandCursor)
        button.setToolTip(tooltip)
        button.setMinimumHeight(38)
        button.setProperty("page_key", key)
        self.nav_group.addButton(button)
        self.nav_buttons[key] = button
        self.nav_layout.addWidget(button)
        return button

    def add_page(self, page: QWidget) -> int:
        return self.stacked_pages.addWidget(page)
