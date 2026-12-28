"""离线评测辅助：对采集到的一组帧跑稀疏 SLAM 并做多种开关对照。

不依赖 ROS2，因此既被 ``virtual_test`` 复用，也可以在 Windows 上直接对
仿真采集的 ``frames/`` 目录做离线验证。

用法（Windows 或 Ubuntu）::

    python -m roadslam_sim.offline_eval <frames_dir> [--gt gt.csv] [--out out_dir]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .metrics import compute_ate, poses_to_xyz
from .ply_io import write_ply
from .slam_engine import SlamEngine, SlamParams

CAMERA_HFOV = 1.047


def intrinsics(width: int, height: int, hfov: float = CAMERA_HFOV) -> np.ndarray:
    fx = (width / 2.0) / math.tan(hfov / 2.0)
    return np.array([[fx, 0.0, width / 2.0 - 0.5],
                     [0.0, fx, height / 2.0 - 0.5],
                     [0.0, 0.0, 1.0]], np.float64)


def make_params(*, loop: bool = True, dyn: bool = True, grid: bool = True,
                init_min_parallax: float = 2.0, n_features: int = 1600,
                max_points: int = 60000) -> SlamParams:
    params = SlamParams()
    params.n_features = int(n_features)
    params.max_points = int(max_points)
    params.init_min_parallax = float(init_min_parallax)
    params.loop_closure = bool(loop)
    params.dyn_filter = bool(dyn)
    params.grid_enabled = bool(grid)
    return params


def run_slam(frames, times, K: np.ndarray, image_size: tuple[int, int],
             params: SlamParams, gt_poses: Optional[np.ndarray] = None,
             log=None) -> dict:
    """对帧序列跑一遍 SLAM。

    frames: 图像路径列表或 BGR 图像列表
    times : 与 frames 等长的时间戳（秒）
    gt_poses: 可选，与 times 对应的 ``(x, y, 0)`` 真值位置，用于实时记录 ATE
    """
    engine = SlamEngine(params, K, image_size)
    status = {"init": 0, "tracking": 0, "lost": 0}
    reproj: list[float] = []
    t0 = float(times[0]) if len(times) else 0.0
    n = len(frames)
    for i, (t, item) in enumerate(zip(times, frames)):
        img = cv2.imread(str(item), cv2.IMREAD_COLOR) if isinstance(item, (str, Path)) else item
        if img is None:
            continue
        res = engine.process(img, float(t) - t0)
        if res.status in status:
            status[res.status] += 1
        if res.reproj_err and res.status == "tracking":
            reproj.append(float(res.reproj_err))
        if log is not None and (i % 30 == 0 or i == n - 1):
            log(f"SLAM 进度 {i + 1}/{n}：{res.status} 内点={res.num_inliers} "
                f"关键帧={res.num_keyframes} 地图点={res.num_points} "
                f"回环={getattr(res, 'loops', 0)}")
    snap = engine.snapshot()
    state = engine.export_state()
    poses = state.get("poses")
    est_xyz = poses_to_xyz(poses) if poses is not None and len(poses) else np.zeros((0, 3))
    est_times = np.asarray(state.get("times", []), np.float64)
    kf = state.get("keyframes")
    cloud_pts = state.get("points")
    cloud_cols = state.get("colors")
    return {
        "poses": poses,
        "est_xyz": est_xyz,
        "times": est_times,
        "status": status,
        "keyframes": int(len(kf)) if kf is not None else int(len(engine.kfs)),
        "points": int(len(cloud_pts)) if cloud_pts is not None else 0,
        "cloud_pts": cloud_pts,
        "cloud_cols": cloud_cols,
        "reproj": float(np.mean(reproj)) if reproj else 0.0,
        "loops": int(getattr(engine, "loop_count", 0)),
        "loop_events": list(getattr(engine, "loop_events", [])),
        "removed_dynamic": int(getattr(engine, "removed_dynamic", 0)),
        "relocations": int(getattr(engine, "reloc_count", 0)),
        "grid_stats": snap.get("grid_stats") or {},
        "grid_image": snap.get("grid_image"),
        "t0": t0,
        "engine_version": str(getattr(sys.modules.get("roadslam_sim.slam_engine"), "ENGINE_VERSION", "unknown")),
    }


def eval_ate(est_xyz: np.ndarray, est_times: np.ndarray, t0: float,
             gt_arr: np.ndarray, n: int = 200) -> dict:
    """对齐真值并计算 ATE；gt_arr 列为 [t, x, y, yaw]。"""
    if est_xyz is None or len(est_xyz) < 4 or gt_arr is None or len(gt_arr) < 4:
        return {}
    gt_t = gt_arr[:, 0]
    gt_xy = np.stack([gt_arr[:, 1], gt_arr[:, 2], np.zeros(len(gt_arr))], axis=1)
    est_abs = np.asarray(est_times, np.float64) + float(t0)
    matched = np.stack([
        np.interp(est_abs, gt_t, gt_xy[:, 0]),
        np.interp(est_abs, gt_t, gt_xy[:, 1]),
        np.zeros_like(est_abs)], axis=1)
    try:
        r = compute_ate(np.asarray(est_xyz, np.float64), matched, n=n)
    except Exception:  # noqa: BLE001
        return {}
    if not r.get("ok"):
        return {}
    out = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
           for k, v in r.items() if k not in ("aligned_est", "gt", "errors")}
    out["aligned_est"] = np.asarray(r.get("aligned_est", est_xyz), np.float64)
    out["gt"] = np.asarray(r.get("gt", matched), np.float64)
    return out


def compare_configs(frames, times, K, image_size, gt_arr: np.ndarray,
                    log=None) -> dict:
    """在同一批帧上做开关对照：全部开启 / 关回环 / 关动态剔除。"""
    configs = [
        ("full", dict(loop=True, dyn=True, grid=True)),
        ("no_loop", dict(loop=False, dyn=True, grid=False)),
        ("no_dyn", dict(loop=True, dyn=False, grid=False)),
    ]
    results: dict = {}
    for name, kw in configs:
        t0 = time.time()
        res = run_slam(frames, times, K, image_size, make_params(**kw), log=None)
        ate = eval_ate(res["est_xyz"], res["times"], res["t0"], gt_arr)
        results[name] = {
            "label": {"full": "全部开启", "no_loop": "关闭回环", "no_dyn": "关闭动态剔除"}[name],
            "elapsed_s": round(time.time() - t0, 2),
            "status": res["status"],
            "keyframes": res["keyframes"],
            "points": res["points"],
            "loops": res["loops"],
            "removed_dynamic": res["removed_dynamic"],
            "relocations": res["relocations"],
            "mean_reproj_px": round(res["reproj"], 3),
            "ate": {k: v for k, v in ate.items() if k not in ("aligned_est", "gt")},
            "_raw": res,
            "_ate": ate,
        }
        if log is not None:
            rel = results[name]["ate"].get("relative_error")
            log(f"对照 {results[name]['label']}：ATE 相对误差={rel}，回环={res['loops']}，"
                f"剔除动态点={res['removed_dynamic']}，用时 {results[name]['elapsed_s']}s")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="离线跑 SLAM 并对照辅助功能")
    ap.add_argument("frames_dir")
    ap.add_argument("--gt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--fps", type=float, default=6.0)
    args = ap.parse_args()

    src = Path(args.frames_dir)
    files = sorted(list(src.glob("*.jpg")) + list(src.glob("*.png")))
    if not files:
        print("no frames in", src)
        return 1
    img0 = cv2.imread(str(files[0]), cv2.IMREAD_COLOR)
    h, w = img0.shape[:2]
    K = intrinsics(w, h)
    gt_arr = np.zeros((0, 4))
    if args.gt and Path(args.gt).exists():
        lines = Path(args.gt).read_text(encoding="utf-8").splitlines()[1:]
        gt_arr = np.array([[float(v) for v in ln.split(",")] for ln in lines if ln.strip()],
                          np.float64)
    # 离线重放的帧没有真实时刻，用“首帧真值时刻 + i/fps”对齐 gt.csv
    base_t = float(gt_arr[0, 0]) if len(gt_arr) else 0.0
    times = [base_t + i / args.fps for i in range(len(files))]
    out_dir = Path(args.out) if args.out else src.parent / "offline_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"frames={len(files)} size={w}x{h} gt={len(gt_arr)}")
    results = compare_configs(files, times, K, (w, h), gt_arr,
                              log=lambda s: print(s))
    full = results["full"]["_raw"]
    if full["grid_image"] is not None:
        cv2.imwrite(str(out_dir / "occupancy.png"), full["grid_image"])
    if full["cloud_pts"] is not None and len(full["cloud_pts"]):
        write_ply(out_dir / "cloud.ply", full["cloud_pts"], full["cloud_cols"])
    summary = {
        "frames": len(files),
        "image_size": [w, h],
        "grid_stats": full["grid_stats"],
        "compare": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in results.items()},
    }
    (out_dir / "offline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("grid_stats:", full["grid_stats"])
    print("saved:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
