"""辅助功能离线自测：回环检测（循环轨迹）与动态点剔除（移动纹理块）。

不需要 Gazebo：用 tools/synthetic_corridor.py 的渲染器生成走廊画面。
用法：
    python tools/aux_selftest.py            # 跑全部对照，输出到 sessions/aux_selftest
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import synthetic_corridor as sc  # noqa: E402
from src.core.metrics import compute_ate, poses_to_xyz  # noqa: E402
from src.core.slam_engine import SlamEngine, SlamParams  # noqa: E402


# ------------------------------------------------------------------ 场景增强
# 走廊砖墙纹理重复度太高，描述子匹配容易错配；自测时在墙上加一批带唯一噪声纹理的海报，
# 让回环匹配有可靠的对应点（真实 Gazebo 场景中有门、海报、行人等唯一物体）。
_UNIQUE_PATCHES = [
    # (cz, cy, hz, hy, seed, rgb)
    (1.30, 0.10, 0.30, 0.42, 11, (150, 80, 40)),
    (2.05, 0.15, 0.28, 0.38, 12, (40, 120, 180)),
    (2.85, 0.05, 0.32, 0.40, 13, (180, 60, 60)),
    (3.65, 0.12, 0.28, 0.38, 14, (60, 160, 90)),
    (4.40, 0.08, 0.30, 0.42, 15, (170, 140, 40)),
    (5.30, 0.10, 0.30, 0.40, 16, (120, 70, 160)),
]


def install_unique_textures() -> None:
    def _apply(c, pz, py, right_side):
        for cz, cy, hz, hy, seed, rgb in _UNIQUE_PATCHES:
            mask = (np.abs(pz - cz) < hz) & (np.abs(py - cy) < hy)
            if not mask.any():
                continue
            lu = (pz[mask] - cz) / hz
            lv = (py[mask] - cy) / hy
            iu = np.floor((lu + 1.0) * 4.0)
            iv = np.floor((lv + 1.0) * 3.0)
            n = np.sin(iu * 12.9898 + iv * 78.233 + seed * 37.719) * 43758.5453
            n = n - np.floor(n)
            base = np.array(rgb, np.float32)
            sub = base[None, :] * (0.30 + 0.85 * n[:, None])
            stripe = (np.abs(lv - 0.35) < 0.09) | (np.abs(lu + 0.30) < 0.07)
            sub[stripe] = (245, 245, 240)
            c[mask] = sub
    sc._apply_posters = _apply


# ------------------------------------------------------------------ 轨迹
def loop_trajectory(fps: float = 6.0) -> list[np.ndarray]:
    """沿走廊走到 3.6 m 处后倒退回到起点附近（保持朝向，视角与去程一致）。

    说明：在走廊里原地掉头时，相机转过 90° 后面对的是从未建图的侧墙，任何
    单目稀疏 SLAM 都会丢跟踪；为了单独验证“回环检测与闭合”这一段逻辑，
    回程采用倒退的方式重访同一条走廊。
    """
    dt = 1.0 / fps
    v = 0.30                      # m/s
    z0, z1 = 0.60, 3.60
    poses: list[np.ndarray] = []
    # 去程
    t = 0.0
    while z0 + v * t < z1 - 1e-6:
        z = z0 + v * t
        x = 0.10 * math.sin(2.0 * math.pi * z / 3.0)
        poses.append(sc.pose_matrix(x, 0.02 * math.sin(3.0 * z), z, 0.04 * math.sin(2.0 * z)))
        t += dt
    # 回程（倒退，朝向不变，横向相位相反，保留少量视差）
    t = 0.0
    while z1 - v * t > z0 + 1e-6:
        z = z1 - v * t
        x = -0.12 * math.sin(2.0 * math.pi * z / 3.0)
        poses.append(sc.pose_matrix(x, -0.02 * math.sin(3.0 * z), z, -0.04 * math.sin(2.0 * z)))
        t += dt
    return poses


def straight_trajectory(frames: int = 50, fps: float = 6.0) -> list[np.ndarray]:
    dt = 1.0 / fps
    out: list[np.ndarray] = []
    for i in range(frames):
        z = 0.60 + 0.30 * dt * i
        out.append(sc.pose_matrix(0.08 * math.sin(2.0 * z), 0.02 * math.sin(3.0 * z),
                                  z, 0.04 * math.sin(2.0 * z)))
    return out


# ------------------------------------------------------------------ 移动物体
def _patch() -> np.ndarray:
    rng = np.random.default_rng(7)
    base = (rng.random((170, 70, 3)) * 255).astype(np.uint8)
    base = cv2.resize(base, (70, 170), interpolation=cv2.INTER_NEAREST)
    base[:8, :] = (40, 200, 240)
    base[-8:, :] = (40, 200, 240)
    return base


def paste_patch(image: np.ndarray, k: int) -> np.ndarray:
    """把固定纹理的“行人”贴到画面里，逐帧横向移动（模拟移动物体）。"""
    out = image.copy()
    patch = _patch()
    h, w = patch.shape[:2]
    x = int(90 + (k % 28) * 4.0)
    y = 150
    x = min(max(0, x), image.shape[1] - w)
    out[y:y + h, x:x + w] = patch
    return out


# ------------------------------------------------------------------ 引擎
def make_engine(loop: bool, dyn: bool, grid: bool = True) -> SlamEngine:
    p = SlamParams(
        feature_type="ORB", n_features=1400, match_ratio=0.80,
        ransac_reproj=4.0, min_pnp_inliers=12, min_init_matches=60,
        init_min_parallax=2.0, triang_min_parallax=1.2, max_reproj=3.0,
        kf_min_gap=5, kf_trans=0.08, kf_inlier_ratio=0.75,
        local_kf_window=6, max_points=60000,
        grid_enabled=grid, grid_resolution=0.05,
        loop_closure=loop, dyn_filter=dyn,
    )
    return SlamEngine(p, sc.intrinsics(), (sc.IMAGE_W, sc.IMAGE_H))


def run(engine: SlamEngine, frames, gt_poses, overlay_moving: bool = False,
        log=None) -> dict:
    ts = 0.0
    dt = 1.0 / 6.0
    status_counts = {"init": 0, "tracking": 0, "lost": 0}
    for k, frame in enumerate(frames):
        if overlay_moving:
            frame = paste_patch(frame, k)
        res = engine.process(frame, ts)
        status_counts[res.status] = status_counts.get(res.status, 0) + 1
        ts += dt
    state = engine.export_state()
    poses = state.get("poses")
    gt = np.array([T[:3, 3] for T in gt_poses], np.float64)
    if poses is not None and len(poses):
        est = poses_to_xyz(np.asarray(poses, np.float64))
        ate = compute_ate(est, gt, n=200)
    else:
        ate = {"ok": 0}
    snap = engine.snapshot()
    return {
        "status": status_counts,
        "points": len(engine.map_pts),
        "keyframes": len(engine.kfs),
        "loops": int(getattr(engine, "loop_count", 0)),
        "loop_events": list(getattr(engine, "loop_events", [])),
        "removed_dynamic": int(getattr(engine, "removed_dynamic", 0)),
        "grid": snap.get("grid_stats") if isinstance(snap, dict) else None,
        "ate": ate,
    }


def main() -> int:
    out = ROOT / "sessions" / "aux_selftest"
    out.mkdir(parents=True, exist_ok=True)
    K = sc.intrinsics()
    install_unique_textures()

    # ---------------- 回环：循环轨迹 ----------------
    loop_gt = loop_trajectory(6.0)
    print(f"[loop] frames={len(loop_gt)}")
    t0 = time.time()
    frames_loop = [sc.render_view(T) for T in loop_gt]
    print(f"[loop] rendered in {time.time()-t0:.1f}s")

    for name, flag in (("loop_on", True), ("loop_off", False)):
        eng = make_engine(loop=flag, dyn=True)
        t0 = time.time()
        r = run(eng, frames_loop, loop_gt)
        ate = r["ate"]
        print(f"[loop] {name}: ate_rmse={ate.get('rmse')} rel={ate.get('relative_error')} "
              f"loops={r['loops']} points={r['points']} kf={r['keyframes']} "
              f"status={r['status']} t={time.time()-t0:.1f}s")
        print(f"        loop_events={r['loop_events'][:3]}")
        if name == "loop_on":
            img = eng.snapshot().get("grid_image")
            if img is not None:
                cv2.imwrite(str(out / "occupancy_loop.png"), img)
        globals()[f"ate_{name}"] = ate

    # ---------------- 动态剔除：直线 + 移动纹理块 ----------------
    straight_gt = straight_trajectory(54, 6.0)
    frames_s = [sc.render_view(T) for T in straight_gt]
    for name, flag in (("dyn_on", True), ("dyn_off", False)):
        eng = make_engine(loop=False, dyn=flag)
        t0 = time.time()
        r = run(eng, frames_s, straight_gt, overlay_moving=True)
        ate = r["ate"]
        print(f"[dyn ] {name}: ate_rmse={ate.get('rmse')} rel={ate.get('relative_error')} "
              f"removed={r['removed_dynamic']} points={r['points']} kf={r['keyframes']} "
              f"status={r['status']} t={time.time()-t0:.1f}s")
        globals()[f"removed_{name}"] = r["removed_dynamic"]

    # ---------------- 保存对比图 ----------------
    try:
        sample = paste_patch(frames_s[10], 10)
        cv2.imwrite(str(out / "dynamic_frame.png"), sample)
    except Exception as exc:  # pragma: no cover
        print("save frame failed:", exc)

    print(f"[out ] {out}")
    ok = bool(ate_loop_on.get("ok")) and removed_dyn_on >= removed_dyn_off
    print("RESULT:", "OK" if ok else "CHECK")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
