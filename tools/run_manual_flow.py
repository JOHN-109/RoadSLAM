"""在真实桌面上跑一遍「本地视频 → 实时建图 → 生成稠密点云」，逐步截图并画红框。"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, r"D:\SLAM")

from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from src.a_mainwindow import MainWindow

FAST = os.environ.get("SLAM_MANUAL_FAST") == "1"
OUT = Path(r"D:\SLAM\docs\操作手册\img")
OUT.mkdir(parents=True, exist_ok=True)
VIDEO = r"D:\SLAM\.tmp\real_test1\VID_20261209_170954.mp4"

app = QApplication(sys.argv)
w = MainWindow()
w.resize(1400, 860)
w.move(150, 90)
w.show()
w.switch_page("home")
p = w.pages["live"]
app.processEvents()


def shot(name: str, boxes=None) -> str:
    """只抓本程序窗口，红框标出要点的位置，编号标签放框右侧。"""
    screen = app.primaryScreen()
    pix = screen.grabWindow(int(w.winId()))
    s = pix.width() / w.width()
    origin = w.mapToGlobal(QPoint(0, 0))
    img = pix.copy()
    img.setDevicePixelRatio(1.0)
    W, H = img.width(), img.height()

    painter = QPainter(img)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setFont(QFont("Microsoft YaHei", 12, QFont.Bold))
    metrics = painter.fontMetrics()
    for i, (target, label) in enumerate(boxes or []):
        if hasattr(target, "mapToGlobal"):
            tl = target.mapToGlobal(QPoint(0, 0))
            rx = (tl.x() - 6 - origin.x()) * s
            ry = (tl.y() - 6 - origin.y()) * s
            rw = (target.width() + 12) * s
            rh = (target.height() + 12) * s
        else:
            r = target
            rx = (r.x() - 6 - origin.x()) * s
            ry = (r.y() - 6 - origin.y()) * s
            rw = (r.width() + 12) * s
            rh = (r.height() + 12) * s
        rect = QRectF(rx, ry, rw, rh)
        painter.setPen(QPen(QColor(235, 40, 70), 4))
        painter.drawRoundedRect(rect, 8, 8)

        tag = f"{i + 1} {label}" if label else f"{i + 1}"
        tw = metrics.horizontalAdvance(tag) + 18
        th = metrics.height() + 10
        if tw + 14 <= rect.width():
            # 标签放得进红框：贴在框内底部
            tx = rect.left() + 7
            ty = rect.bottom() - th - 5
        else:
            tx = min(rect.left(), W - tw - 6)
            tx = max(6.0, tx)
            ty = rect.bottom() + 8
            if ty + th > H - 6:
                ty = rect.top() - th - 8
            if ty < 6:
                ty = rect.top() + 6
        tag_rect = QRectF(tx, ty, tw, th)
        painter.fillRect(tag_rect, QColor(235, 40, 70))
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(tag_rect.adjusted(9, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, tag)
    painter.end()

    path = OUT / f"{name}.png"
    img.save(str(path), "PNG")
    print(f"[shot] {name} -> {path}", flush=True)
    return str(path)


def pause(ms: int) -> None:
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.03)


def click(widget) -> None:
    QTest.mouseClick(widget, Qt.LeftButton)
    app.processEvents()


shot("01_首页", [(w.ui.nav_buttons["live"], "点击进入建图与重建")])

click(w.ui.nav_buttons["live"])
pause(900)
shot("02_建图页面", [(p.combo_source, "数据源切换为本地视频")])

idx = p.combo_source.findData("video")
p.combo_source.setCurrentIndex(idx if idx >= 0 else 1)
pause(600)
shot("03_切到本地视频", [(p.combo_source, "已切换为本地视频")])

shot("04_选择视频", [(p.btn_browse, "点击选择视频文件")])

p.edit_url.setText(VIDEO)
p._video_path = VIDEO
p._video_loaded = False
p.status_line.setText(f"已选择：{Path(VIDEO).name}，点“连接”加载")
pause(500)
shot("05_已选择视频", [(p.btn_connect, "点击连接，加载视频")])

click(p.btn_connect)
pause(2000)
shot("06_已加载", [(p.btn_slam, "点击开始建图")])

click(p.btn_slam)
pause(15000)
shot("07_建图中", [(p.btn_slam, "建图结束后点这里停止")])

deadline = time.time() + 150
while time.time() < deadline and not getattr(p, "_video_ended", False):
    app.processEvents()
    time.sleep(0.1)
pause(2000)
shot("08_建图结束", [(p.btn_dense, "点击生成稠密点云")])

if FAST:
    print("FAST MODE DONE", flush=True)
    app.quit()
    raise SystemExit(0)

click(p.btn_dense)
pause(75000)
shot("09_稠密进行中", [(p.btn_dense, "需要时可点这里取消"), (p.dense_progress, "进度条")])

deadline = time.time() + 3600
last = time.time()
while time.time() < deadline:
    app.processEvents()
    time.sleep(0.5)
    if p.btn_dense_export.isEnabled():
        break
    if time.time() - last > 900:
        last = time.time()
        shot("09b_稠密进度", [(p.dense_progress, "进度条")])

pause(2000)
shot("10_稠密完成", [(p.btn_dense_export, "另存为 PLY"), (p.btn_dense_dir, "打开结果目录")])

print("FLOW DONE", time.strftime("%H:%M:%S"), flush=True)
app.quit()
