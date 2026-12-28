"""程序入口：RoadSLAM 道路 / 走廊实时稀疏点云与视觉 SLAM。

运行方式：
    python AppMain.py
或在 PyCharm 中直接运行本文件（工作目录 = 项目根目录）。
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor, QPalette  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from src.a_mainwindow import MainWindow  # noqa: E402

APP_NAME = "RoadSLAM"


def _dark_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#070b11"))
    palette.setColor(QPalette.WindowText, QColor("#e6f1f8"))
    palette.setColor(QPalette.Base, QColor("#0c131d"))
    palette.setColor(QPalette.AlternateBase, QColor("#101a26"))
    palette.setColor(QPalette.ToolTipBase, QColor("#0c131d"))
    palette.setColor(QPalette.ToolTipText, QColor("#e6f1f8"))
    palette.setColor(QPalette.Text, QColor("#e6f1f8"))
    palette.setColor(QPalette.Button, QColor("#101a26"))
    palette.setColor(QPalette.ButtonText, QColor("#e6f1f8"))
    palette.setColor(QPalette.BrightText, QColor("#ff5f6d"))
    palette.setColor(QPalette.Link, QColor("#22d3ee"))
    palette.setColor(QPalette.Highlight, QColor("#0e7490"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.PlaceholderText, QColor("#5b7185"))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor("#4a5a6a"))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#4a5a6a"))
    return palette


def _load_stylesheet(app: QApplication) -> None:
    qss_path = PROJECT_ROOT / "assets" / "style.qss"
    if not qss_path.exists():
        return
    try:
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass


def _install_excepthook() -> None:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "error.log"

    def hook(exc_type, exc_value, exc_tb):
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        try:
            with log_file.open("a", encoding="utf-8") as handle:
                handle.write(text + "\n" + "-" * 60 + "\n")
        except Exception:  # noqa: BLE001
            pass
        try:
            QMessageBox.critical(None, "程序出错",
                                 f"发生未处理的异常：\n\n{exc_value}\n\n详细信息已写入 logs/error.log")
        except Exception:  # noqa: BLE001
            pass

    sys.excepthook = hook


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RoadSLAM 桌面程序")
    parser.add_argument("--page", default="", help="启动后直接进入的页面：home/live/calib/sim/replay/settings")
    parser.add_argument("--stream", default="", help="覆盖视频流地址，例如 http://192.168.4.1:81/stream")
    parser.add_argument("--autostart", action="store_true", help="启动后自动连接摄像头并开始建图")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName("")
    app.setOrganizationName("CourseDesign")
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())
    _load_stylesheet(app)
    _install_excepthook()

    window = MainWindow()
    if args.stream:
        window.config.set(args.stream, "camera", "url")
    if args.page and args.page in window.pages:
        window.switch_page(args.page)
    window.show()
    if args.autostart and "live" in window.pages:
        window.switch_page("live")
        page = window.pages["live"]
        if hasattr(page, "start_auto"):
            page.start_auto()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
