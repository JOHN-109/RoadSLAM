"""离线三维重建管线（COLMAP）：抽帧 → SfM → 稠密 MVS → 彩色点云。

设计目标：不追求实时，追求"看得出结构"的稠密重建。
调用外部 COLMAP 可执行文件，本模块只负责组织流程、进度回调与结果解析。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .ply_io import read_ply

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

_CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# COLMAP 各版本的选项名会变（例如 4.x 把 SiftExtraction.use_gpu 改成
# FeatureExtraction.use_gpu），所以先读一份 -h 里支持的选项，再过滤参数。
_OPTION_CACHE: dict[tuple[str, str], set[str]] = {}


def _supported_options(exe: str, command: str) -> set[str]:
    key = (exe, command)
    cached = _OPTION_CACHE.get(key)
    if cached is not None:
        return cached
    options: set[str] = set()
    try:
        proc = subprocess.run([exe, command, "-h"], capture_output=True, text=True,
                              timeout=30, creationflags=_CREATE_NO_WINDOW,
                              encoding="utf-8", errors="replace")
        text = (proc.stdout or "") + (proc.stderr or "")
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("--"):
                options.add(line.split("=", 1)[0].split()[0])
    except Exception:
        options = set()
    _OPTION_CACHE[key] = options
    return options


def _filter_args(exe: str, args: list[str]) -> list[str]:
    """丢掉当前 COLMAP 版本不认识的 --选项（连同它的值）。"""
    if not args:
        return args
    supported = _supported_options(exe, args[0])
    if not supported:
        return args
    out = [args[0]]
    i = 1
    while i < len(args):
        tok = args[i]
        if tok.startswith("--"):
            name = tok.split("=", 1)[0]
            has_value = "=" not in tok and i + 1 < len(args) and not args[i + 1].startswith("--")
            if name in supported:
                out.append(tok)
                if has_value:
                    out.append(args[i + 1])
                    i += 2
                else:
                    i += 1
            else:
                i += 2 if has_value else 1
            continue
        out.append(tok)
        i += 1
    return out


def find_colmap() -> str | None:
    """按常见位置查找 COLMAP 可执行文件。"""
    env = os.environ.get("COLMAP_EXE")
    if env and Path(env).exists():
        return str(Path(env))
    candidates = [
        Path(r"D:\SLAM\.tools\colmap\bin\colmap.exe"),
        Path(r"D:\SLAM\.tools\colmap\COLMAP.bat"),
        Path(r"C:\COLMAP\bin\colmap.exe"),
        Path(r"C:\Program Files\COLMAP\bin\colmap.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    found = shutil.which("colmap")
    return found


def colmap_version(exe: str | None = None) -> str:
    exe = exe or find_colmap()
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "--help"], capture_output=True, text=True,
                             timeout=30, creationflags=_CREATE_NO_WINDOW,
                             encoding="utf-8", errors="replace")
        first = (out.stdout or out.stderr or "").strip().splitlines()
        return first[0] if first else ""
    except Exception:
        return ""


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in _IMAGE_EXTS)


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_frames(source: str | Path, out_dir: str | Path, *,
                   target_fps: float = 3.0, max_frames: int = 600,
                   min_sharpness: float = 30.0, min_brightness: float = 22.0,
                   max_width: int = 1600, log=None, cancel=None) -> dict:
    """从视频或图片目录抽取重建用帧，过滤模糊/过暗画面。

    ``max_width`` 指**最长边**：手机竖屏 1080x1920 会按高度缩放到 1600，避免白白占显存。

    返回 {"ok", "frames", "dir", "total", "dropped", "message"}。
    """
    log = log or (lambda *_: None)
    source = Path(source)
    out_dir = Path(out_dir)
    if out_dir.exists():
        for old in out_dir.iterdir():
            if old.is_file():
                old.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    total = 0
    dropped = 0
    t0 = time.time()

    def _save(frame: np.ndarray) -> None:
        nonlocal saved
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest > max_width:
            scale = max_width / float(longest)
            frame = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))),
                               interpolation=cv2.INTER_AREA)
        path = out_dir / f"frame_{saved:05d}.jpg"
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if ok:
            path.write_bytes(buf.tobytes())
            saved += 1

    if source.is_dir():
        images = list_images(source)
        total = len(images)
        step = max(1, int(round(len(images) / max_frames))) if max_frames else 1
        for i, path in enumerate(images):
            if cancel is not None and cancel.is_set():
                break
            if i % step:
                continue
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if sharpness(gray) < min_sharpness or float(gray.mean()) < min_brightness:
                dropped += 1
                continue
            _save(img)
            if saved >= max_frames:
                break
            if saved % 20 == 0:
                log(f"  已保存 {saved} 帧…")
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            return {"ok": False, "frames": 0, "dir": str(out_dir), "total": 0,
                    "dropped": 0, "message": f"无法打开视频: {source}"}
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        frame_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        total = frame_total
        step = max(1, int(round(fps / max(0.2, target_fps))))
        idx = -1
        while True:
            if cancel is not None and cancel.is_set():
                break
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % step:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if sharpness(gray) < min_sharpness or float(gray.mean()) < min_brightness:
                dropped += 1
                continue
            _save(frame)
            if saved >= max_frames:
                break
            if saved % 20 == 0:
                log(f"  已保存 {saved} 帧…（视频第 {idx}/{frame_total} 帧）")
        cap.release()

    elapsed = time.time() - t0
    message = f"抽取 {saved} 帧（总计 {total}，过滤 {dropped}，用时 {elapsed:.1f}s）"
    log(message)
    return {"ok": saved > 0, "frames": saved, "dir": str(out_dir),
            "total": total, "dropped": dropped, "message": message}


class ReconstructionPipeline:
    """在指定工作目录里依次跑 COLMAP 各阶段。"""

    def __init__(self, work_dir: str | Path, *, colmap: str | None = None,
                 log=None, cancel=None, max_image_size: int = 1600,
                 dense_max_size: int | None = None, geom_consistency: bool = True):
        self.work_dir = Path(work_dir)
        self.colmap = colmap or find_colmap()
        self.log = log or (lambda *_: None)
        self.cancel = cancel
        self.max_image_size = max_image_size
        # 稠密匹配按这个边长跑：手机/高清视频上 1600 太慢，1000–1200 已经足够看清结构
        self.dense_max_size = int(dense_max_size or min(1000, max_image_size))
        # 几何一致性校验会让点云更干净，但要再跑一遍（约 1.6× 时间）
        self.geom_consistency = bool(geom_consistency)
        self._proc: subprocess.Popen | None = None

    # ------------------------------------------------------------------ 工具
    def _cancelled(self) -> bool:
        return self.cancel is not None and self.cancel.is_set()

    def _run(self, stage: str, args: list[str], timeout: float = 3 * 3600) -> bool:
        if not self.colmap:
            self.log("找不到 COLMAP 可执行文件，请先安装或在设置里指定路径。")
            return False
        if self._cancelled():
            return False
        args = _filter_args(self.colmap, args)
        cmd = [self.colmap, *args]
        self.log(f"$ {stage}: {' '.join(args[:6])}{' …' if len(args) > 6 else ''}")
        t0 = time.time()
        try:
            self._proc = subprocess.Popen(
                cmd, cwd=str(self.work_dir), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", creationflags=_CREATE_NO_WINDOW)
        except FileNotFoundError:
            self.log(f"  无法启动 COLMAP：{self.colmap}")
            return False

        assert self._proc.stdout is not None
        last = 0.0
        for line in self._proc.stdout:
            line = line.rstrip()
            if line:
                now = time.time()
                if now - last > 0.6 or line.lstrip().startswith(("Processed", "Registering", "===")):
                    self.log(f"  {line[:200]}")
                    last = now
            if self._cancelled():
                self._proc.terminate()
                break
        code = self._proc.wait()
        self._proc = None
        self.log(f"  {stage} 结束，退出码 {code}，用时 {time.time() - t0:.1f}s")
        return code == 0

    # ------------------------------------------------------------------ 主流程
    def run(self, images_dir: str | Path) -> dict:
        images = Path(images_dir).resolve()
        n_images = len(list_images(images))
        result: dict = {"ok": False, "stage": "init", "message": "",
                        "images": n_images, "sparse_points": 0, "dense_points": 0,
                        "dense_ply": "", "work_dir": str(self.work_dir)}
        if not self.colmap:
            result["message"] = "未找到 COLMAP，可执行文件路径见使用说明。"
            return result
        if n_images < 8:
            result["message"] = f"图片太少（{n_images} 张），至少需要 8 张有重叠的画面。"
            return result

        self.work_dir.mkdir(parents=True, exist_ok=True)
        db = self.work_dir / "database.db"
        if db.exists():
            db.unlink()
        sparse = self.work_dir / "sparse"
        dense = self.work_dir / "dense"
        for folder in (sparse, dense):
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)

        t_start = time.time()
        # 1) 特征提取
        result["stage"] = "features"
        if not self._run("特征提取", [
            "feature_extractor", "--database_path", "database.db",
            "--image_path", str(images), "--ImageReader.single_camera", "1",
            "--ImageReader.camera_model", "OPENCV",
            "--SiftExtraction.use_gpu", "1",
            "--FeatureExtraction.use_gpu", "1",
            "--SiftExtraction.max_image_size", str(self.max_image_size),
            "--FeatureExtraction.max_image_size", str(self.max_image_size),
        ]):
            result["message"] = "特征提取失败（检查 COLMAP 与 CUDA 环境）。"
            return result

        # 2) 匹配：视频抽帧按顺序匹配，图片集合用穷举匹配
        self.log(f"共 {n_images} 张图片，开始匹配…")
        result["stage"] = "match"
        if n_images <= 120:
            match_args = ["exhaustive_matcher", "--database_path", "database.db",
                          "--SiftMatching.use_gpu", "1",
                          "--FeatureMatching.use_gpu", "1"]
        else:
            match_args = ["sequential_matcher", "--database_path", "database.db",
                          "--SiftMatching.use_gpu", "1",
                          "--FeatureMatching.use_gpu", "1",
                          "--SequentialMatching.overlap", "12"]
        if not self._run("特征匹配", match_args):
            result["message"] = "特征匹配失败。"
            return result

        # 3) 增量式 SfM
        result["stage"] = "mapping"
        sparse.mkdir(parents=True, exist_ok=True)
        if not self._run("稀疏重建", [
            "mapper", "--database_path", "database.db", "--image_path", str(images),
            "--output_path", "sparse",
            "--Mapper.ba_global_function_tolerance", "0.000001",
        ]):
            result["message"] = "稀疏重建失败。"
            return result
        model_dir = self._best_model(sparse)
        if model_dir is None:
            result["message"] = "稀疏重建没有注册成功（画面纹理太少或运动太小）。"
            return result
        if model_dir.name != "0":
            self.log(f"  COLMAP 生成了多个子模型，选用 {model_dir.name}"
                     f"（{self._count_model_images(model_dir)} 张图）继续稠密重建")
        result["sparse_points"] = self._count_model_points(model_dir)
        self.log(f"稀疏重建完成：{result['sparse_points']} 个三维点，"
                 f"用时 {time.time() - t_start:.1f}s")

        # 4) 去畸变 + 图像金字塔
        result["stage"] = "undistort"
        if not self._run("去畸变", [
            "image_undistorter", "--image_path", str(images),
            "--input_path", str(model_dir), "--output_path", "dense",
            "--output_type", "COLMAP", "--max_image_size", str(self.dense_max_size),
        ]):
            result["message"] = "去畸变失败。"
            return result

        # 5) 稠密立体匹配
        result["stage"] = "dense"
        geom = self.geom_consistency
        if not self._run("稠密匹配", [
            "patch_match_stereo", "--workspace_path", "dense",
            "--workspace_format", "COLMAP", "--input_type", "geometric",
            "--PatchMatchStereo.geom_consistency", "true" if geom else "false",
            "--PatchMatchStereo.max_image_size", str(self.dense_max_size),
        ], timeout=6 * 3600):
            result["message"] = "稠密匹配失败（显存不足时可调小 max_image_size）。"
            return result

        # 6) 融合成点云
        result["stage"] = "fusion"
        fused_rel = "dense/fused.ply"
        if not self._run("点云融合", [
            "stereo_fusion", "--workspace_path", "dense",
            "--workspace_format", "COLMAP",
            "--input_type", "geometric" if geom else "photometric",
            "--output_path", fused_rel,
        ]):
            result["message"] = "点云融合失败。"
            return result

        fused = self.work_dir / fused_rel
        if not fused.exists():
            result["message"] = "没有生成 fused.ply。"
            return result
        points, colors = read_ply(fused)
        result["dense_points"] = int(points.shape[0])
        result["dense_ply"] = str(fused)
        result["ok"] = True
        result["message"] = (f"{n_images} 张图 → 稀疏 {result['sparse_points']} 点 → "
                             f"稠密 {result['dense_points']} 点，"
                             f"总用时 {(time.time() - t_start) / 60:.1f} 分钟")
        self.log(result["message"])
        return result

    def _best_model(self, sparse: Path) -> Path | None:
        """COLMAP 会把互不连通的子图各写一个模型目录，选注册图像最多的那个。"""
        candidates = [d for d in sorted(sparse.iterdir())
                      if d.is_dir() and ((d / "images.bin").exists()
                                         or (d / "images.txt").exists())]
        best, best_count = None, -1
        for cand in candidates:
            count = self._count_model_images(cand)
            if count > best_count:
                best, best_count = cand, count
        return best

    def _count_model_images(self, model_dir: Path) -> int:
        if self.colmap:
            try:
                proc = subprocess.run(
                    [self.colmap, "model_analyzer", "--path", str(model_dir)],
                    capture_output=True, text=True, timeout=120,
                    creationflags=_CREATE_NO_WINDOW,
                    encoding="utf-8", errors="replace")
                match = re.search(r"Registered images:\s*(\d+)",
                                  (proc.stdout or "") + (proc.stderr or ""))
                if match:
                    return int(match.group(1))
            except Exception:
                pass
        images = model_dir / "images.bin"
        if images.exists():
            try:
                with images.open("rb") as fh:
                    return int.from_bytes(fh.read(8), "little")
            except Exception:
                return 0
        return 0

    def _count_model_points(self, model_dir: Path) -> int:
        """优先问 COLMAP 自己（points3D.bin 的布局在不同大版本间变过）。"""
        if self.colmap:
            try:
                proc = subprocess.run(
                    [self.colmap, "model_analyzer", "--path", str(model_dir)],
                    capture_output=True, text=True, timeout=120,
                    creationflags=_CREATE_NO_WINDOW,
                    encoding="utf-8", errors="replace")
                match = re.search(r"Points:\s*(\d+)",
                                  (proc.stdout or "") + (proc.stderr or ""))
                if match:
                    return int(match.group(1))
            except Exception:
                pass
        pts = model_dir / "points3D.bin"
        if not pts.exists():
            return 0
        try:
            # 每个点记录：id(8) + xyz(24) + rgb(3) + error(8) + track_len(8) + track(8/点)
            size = pts.stat().st_size
            count = 0
            with pts.open("rb") as fh:
                while fh.tell() < size:
                    fh.read(8 + 24 + 3 + 8)
                    track_len = int.from_bytes(fh.read(8), "little")
                    fh.seek(track_len * 8, 1)
                    count += 1
            return count
        except Exception:
            return 0

    def cancel(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
