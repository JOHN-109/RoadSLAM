"""离线三维重建页：抽帧 → COLMAP 稀疏/稠密重建 → 彩色稠密点云。"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QSpinBox,
                               QDoubleSpinBox, QGroupBox, QVBoxLayout, QWidget)

from ..core import ply_io
from ..core.reconstruction import (ReconstructionPipeline, extract_frames,
                                   find_colmap, list_images)
from ..widgets.common import PageHeader, StatCard
from ..widgets.gl_view import PointCloudView


class ReconThread(QThread):
    log = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, source: Path, out_dir: Path, options: dict, parent=None):
        super().__init__(parent)
        self.source = source
        self.out_dir = out_dir
        self.options = options
        import threading
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # noqa: D401
        try:
            opts = self.options
            frames_dir = self.out_dir / "images"
            if self.source.is_dir():
                self.log.emit(f"使用现有图片目录：{self.source}")
                frames_dir.mkdir(parents=True, exist_ok=True)
                for old in frames_dir.iterdir():
                    if old.is_file():
                        old.unlink()
                for i, img in enumerate(list_images(self.source)[: opts["max_frames"]]):
                    frames_dir.joinpath(f"frame_{i:05d}{img.suffix.lower()}").write_bytes(
                        img.read_bytes())
                n_frames = len(list(frames_dir.iterdir()))
                self.log.emit(f"复制 {n_frames} 张图片到工作目录")
            else:
                self.log.emit(f"从视频抽帧：{self.source.name}")
                res = extract_frames(
                    self.source, frames_dir,
                    target_fps=opts["fps"], max_frames=opts["max_frames"],
                    min_sharpness=opts["sharpness"], min_brightness=18.0,
                    max_width=opts["max_size"],
                    log=lambda m: self.log.emit(m), cancel=self._cancel)
                if not res.get("ok"):
                    self.failed.emit(res.get("message", "抽帧失败"))
                    return
                n_frames = res["frames"]

            pipeline = ReconstructionPipeline(
                self.out_dir / "colmap", log=lambda m: self.log.emit(m),
                cancel=self._cancel, max_image_size=opts["max_size"],
                dense_max_size=opts.get("dense_size", 1000),
                geom_consistency=opts.get("geom", True))
            self.log.emit("\n===== 开始 COLMAP 重建（首次运行会慢一些）=====")
            result = pipeline.run(frames_dir)
            result["frames"] = n_frames
            result["out_dir"] = str(self.out_dir)
            if result.get("ok"):
                self.finished_ok.emit(result)
            elif self._cancel.is_set():
                self.failed.emit("已取消。")
            else:
                self.failed.emit(result.get("message", "重建失败"))
        except Exception as exc:  # pragma: no cover - GUI 兜底
            import traceback
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class ReconPage(QWidget):
    def __init__(self, ctx, main_window):
        super().__init__()
        self.ctx = ctx
        self.main = main_window
        self._thread: ReconThread | None = None
        self._last_ply: Path | None = None
        self._build_ui()
        self.refresh()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 20, 26, 18)
        root.setSpacing(14)

        header = PageHeader(
            "三维重建",
            "离线稠密重建：视频抽帧 → COLMAP 稀疏定位 → 稠密立体匹配 → 彩色点云（分钟级，不追求实时）")
        self.btn_open_out = QPushButton("打开结果目录")
        self.btn_open_out.setObjectName("Ghost")
        self.btn_open_out.clicked.connect(self._open_out_dir)
        header.add_action(self.btn_open_out)
        root.addWidget(header)

        # 源与参数
        source_row = QHBoxLayout()
        source_row.setSpacing(8)
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("选择一段重建用视频，或一整个图片文件夹")
        source_row.addWidget(self.path_edit, 1)

        btn_video = QPushButton("选择视频")
        btn_video.clicked.connect(self._pick_video)
        btn_dir = QPushButton("选择帧目录")
        btn_dir.clicked.connect(self._pick_dir)
        for b in (btn_video, btn_dir):
            b.setObjectName("Ghost")
            source_row.addWidget(b)
        root.addLayout(source_row)

        param_box = QGroupBox("重建参数")
        grid = QGridLayout(param_box)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)

        self.sp_fps = QDoubleSpinBox()
        self.sp_fps.setRange(0.5, 10.0)
        self.sp_fps.setSingleStep(0.5)
        self.sp_fps.setValue(2.0)
        self.sp_fps.setSuffix(" 帧/秒")

        self.sp_frames = QSpinBox()
        self.sp_frames.setRange(20, 1500)
        self.sp_frames.setValue(300)

        self.sp_sharp = QDoubleSpinBox()
        self.sp_sharp.setRange(2.0, 300.0)
        self.sp_sharp.setValue(30.0)
        self.sp_sharp.setSuffix(" 清晰度")

        self.sp_size = QSpinBox()
        self.sp_size.setRange(800, 2400)
        self.sp_size.setValue(1600)
        self.sp_size.setSingleStep(100)
        self.sp_size.setSuffix(" px")

        labels = [("抽帧频率", self.sp_fps, "视频每秒取几帧，走动慢可以降到 1–2"),
                  ("最大帧数", self.sp_frames, "帧数越多越慢，房间 120–300 够用"),
                  ("清晰度阈值", self.sp_sharp, "过低会混入模糊帧，过高会删掉可用帧"),
                  ("处理边长", self.sp_size, "越大越清晰也越吃显存，8 GB 建议 1600")]
        for col, (text, widget, tip) in enumerate(labels):
            cell = QVBoxLayout()
            lab = QLabel(text)
            lab.setObjectName("FieldLabel")
            cell.addWidget(lab)
            cell.addWidget(widget)
            widget.setToolTip(tip)
            grid.addLayout(cell, 0, col)

        btn_box = QHBoxLayout()
        btn_box.setSpacing(8)
        self.btn_start = QPushButton("开始重建")
        self.btn_start.setObjectName("Primary")
        self.btn_start.clicked.connect(self._start)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("Danger")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        btn_box.addStretch(1)
        btn_box.addWidget(self.btn_cancel)
        btn_box.addWidget(self.btn_start)
        grid.addLayout(btn_box, 1, 0, 1, 4)
        root.addWidget(param_box)

        self.env_label = QLabel()
        self.env_label.setObjectName("HintLabel")
        root.addWidget(self.env_label)

        # 主体：左侧日志，右侧点云
        body = QHBoxLayout()
        body.setSpacing(14)

        left = QWidget()
        left.setObjectName("Panel")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(14, 12, 14, 12)
        title = QLabel("重建日志")
        title.setObjectName("SectionTitle")
        left_layout.addWidget(title)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        left_layout.addWidget(self.log_view, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        left_layout.addWidget(self.progress)
        body.addWidget(left, 5)

        right = QWidget()
        right.setObjectName("Panel")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(14, 12, 14, 12)
        head = QHBoxLayout()
        title2 = QLabel("稠密点云")
        title2.setObjectName("SectionTitle")
        head.addWidget(title2)
        head.addStretch(1)
        self.btn_export = QPushButton("另存为 PLY")
        self.btn_export.setObjectName("Ghost")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export)
        head.addWidget(self.btn_export)
        right_layout.addLayout(head)

        self.view = PointCloudView(self)
        self.view.setMinimumHeight(360)
        right_layout.addWidget(self.view, 1)

        cards = QGridLayout()
        cards.setHorizontalSpacing(10)
        self.card_frames = StatCard("使用图片", "0", "张")
        self.card_sparse = StatCard("稀疏点", "0", "个", accent="#a78bfa")
        self.card_dense = StatCard("稠密点", "0", "个", accent="#22c55e")
        self.card_time = StatCard("耗时", "—", "", accent="#f59e0b")
        for i, c in enumerate((self.card_frames, self.card_sparse, self.card_dense, self.card_time)):
            cards.addWidget(c, 0, i)
        right_layout.addLayout(cards)
        body.addWidget(right, 6)

        root.addLayout(body, 1)

        hint = QLabel("提示：相机要缓慢平移并左右环视，画面之间保持 60% 以上重叠；"
                      "门窗、家具、海报角点越多越容易重建成功。")
        hint.setObjectName("HintLabel")
        hint.setWordWrap(True)
        root.addWidget(hint)

    # ------------------------------------------------------------------ 状态
    def refresh(self) -> None:
        exe = find_colmap()
        if exe:
            self.env_label.setText(f"COLMAP：{exe}")
            self.env_label.setStyleSheet("color: #6ee7b7;")
        else:
            self.env_label.setText("COLMAP：未安装（下载 Windows CUDA 版解压到 D:\\SLAM\\.tools\\colmap 即可）")
            self.env_label.setStyleSheet("color: #fca5a5;")

    def _pick_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择重建用视频", str(self.ctx.config.sessions_dir),
            "视频 (*.avi *.mp4 *.mov *.mkv);;所有文件 (*)")
        if path:
            self.path_edit.setText(path)

    def _pick_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "选择图片文件夹", str(self.ctx.config.sessions_dir))
        if path:
            self.path_edit.setText(path)

    def _append(self, text: str) -> None:
        self.log_view.appendPlainText(text)
        bar = self.log_view.verticalScrollBar()
        bar.setValue(bar.maximum())

    # ------------------------------------------------------------------ 运行
    def _start(self) -> None:
        source_text = self.path_edit.text().strip()
        if not source_text:
            QMessageBox.information(self, "还没有素材", "先选择一段视频或一个图片文件夹。")
            return
        source = Path(source_text)
        if not source.exists():
            QMessageBox.warning(self, "路径不存在", source_text)
            return
        if self._thread is not None and self._thread.isRunning():
            return
        if not find_colmap():
            QMessageBox.warning(
                self, "缺少 COLMAP",
                "离线重建需要 COLMAP。\n\n"
                "下载 colmap-x64-windows-cuda.zip，解压到 D:\\SLAM\\.tools\\colmap，"
                "使 bin\\colmap.exe 存在即可。")
            return

        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = self.ctx.config.sessions_dir / f"recon_{stamp}"
        out_dir.mkdir(parents=True, exist_ok=True)
        self._out_dir = out_dir

        options = {
            "fps": self.sp_fps.value(),
            "max_frames": self.sp_frames.value(),
            "sharpness": self.sp_sharp.value(),
            "max_size": self.sp_size.value(),
        }
        self.log_view.clear()
        self._append(f"工作目录：{out_dir}")
        self.progress.setVisible(True)
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.view.clear()

        self._thread = ReconThread(source, out_dir, options, self)
        self._thread.log.connect(self._append)
        self._thread.finished_ok.connect(self._on_done)
        self._thread.failed.connect(self._on_failed)
        self._thread.start()

    def _cancel(self) -> None:
        if self._thread is not None:
            self._thread.cancel()
            self._append("正在取消…")

    def _on_failed(self, message: str) -> None:
        self._append(f"失败：{message}")
        self._finish_ui()
        QMessageBox.warning(self, "重建失败", message)

    def _finish_ui(self) -> None:
        self.progress.setVisible(False)
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)

    def _on_done(self, result: dict) -> None:
        self._finish_ui()
        ply_path = Path(result.get("dense_ply", ""))
        self._append(result.get("message", "完成"))
        if not ply_path.exists():
            QMessageBox.warning(self, "没有点云", "重建结束但没有找到 fused.ply。")
            return
        self._last_ply = ply_path
        try:
            points, colors = ply_io.read_ply(ply_path)
        except Exception as exc:
            QMessageBox.warning(self, "读取点云失败", f"{type(exc).__name__}: {exc}")
            return
        display_pts, display_cols = ply_io.downsample(
            points, colors, max_points=int(self.ctx.config.get("ui", "max_display_points",
                                                              default=400000) or 400000))
        self.view.update_cloud(display_pts, display_cols if display_cols is not None
                               else None)
        self.view.reset_view()
        b = ply_io.bounds(points)
        self._append(f"点云范围：X {b['extent'][0]:.2f}  Y {b['extent'][1]:.2f}  "
                     f"Z {b['extent'][2]:.2f}（相对尺度）")
        self.card_frames.set_value(str(result.get("frames", 0)))
        self.card_sparse.set_value(f"{result.get('sparse_points', 0):,}")
        self.card_dense.set_value(f"{result.get('dense_points', 0):,}")
        elapsed = result.get("message", "")
        self.card_time.set_value(elapsed.split("总用时")[-1].strip() if "总用时" in elapsed else "—")
        self.btn_export.setEnabled(True)

    def _export(self) -> None:
        if self._last_ply is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "另存稠密点云", str(Path(self._last_ply).with_name("dense_cloud.ply")),
            "PLY 点云 (*.ply)")
        if not path:
            return
        try:
            Path(path).write_bytes(Path(self._last_ply).read_bytes())
            QMessageBox.information(self, "已保存", path)
        except Exception as exc:
            QMessageBox.warning(self, "保存失败", str(exc))

    def _open_out_dir(self) -> None:
        folder = getattr(self, "_out_dir", None)
        if folder is None:
            folder = self.ctx.config.sessions_dir
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ------------------------------------------------------------------ 生命周期
    def on_leave(self) -> None:
        pass
