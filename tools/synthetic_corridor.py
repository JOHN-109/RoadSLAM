"""合成走廊渲染器：不依赖 Gazebo，直接生成一段带真值位姿的走廊视频。

用途：
1. 没有相机 / 没有 Ubuntu 虚拟机时，用 `python tools/synthetic_corridor.py` 生成
   `sessions/synthetic_corridor.avi`，可在程序的「记录回放」页里当录像加载、重建；
2. `--selftest` 模式会直接跑一遍 SLAM 引擎，用真值轨迹算 ATE，验证算法链路。

渲染方式：逐像素光线与 4 个平面（左墙 / 右墙 / 地面 / 天花板）求交，
按世界坐标采样程序化纹理（砖缝、瓷砖、海报），因此帧间存在真实视差。
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_W, IMAGE_H = 640, 480
FOCAL = 520.0

WALL_X = 1.6          # 墙在 x = ±1.6
FLOOR_Y = 1.15        # 地面在 y = +1.15（y 轴向下）
CEIL_Y = -1.45        # 天花板


# --------------------------------------------------------------------- 位姿
def pose_matrix(x: float, y: float, z: float,
                yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """返回 4×4 位姿 T_wc（世界 ← 相机），相机坐标 x 右、y 下、z 前。"""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = ry @ rx @ rz
    T[:3, 3] = [x, y, z]
    return T


def sample_trajectory(n: int) -> list[np.ndarray]:
    """沿走廊前进的轻微摆动轨迹（模拟手持）。"""
    poses = []
    for i in range(n):
        s = i / max(1, n - 1)
        x = 0.12 * math.sin(2.2 * math.pi * s)
        y = 0.02 * math.sin(5.0 * math.pi * s)
        z = 4.2 * s
        yaw = 0.05 * math.sin(3.0 * math.pi * s) - 0.006 * x
        pitch = 0.02 * math.sin(4.0 * math.pi * s)
        poses.append(pose_matrix(x, y, z, yaw, pitch))
    return poses


# --------------------------------------------------------------------- 纹理
def _hash_noise(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = np.sin(a * 127.1 + b * 311.7) * 43758.5453
    return v - np.floor(v)


def _wall_color(py: np.ndarray, pz: np.ndarray, seed: int) -> np.ndarray:
    """墙砖：0.75 × 0.35 的砖块 + 灰缝 + 污渍。"""
    u = pz / 0.75
    v = py / 0.35
    row = np.floor(v)
    uu = u + 0.5 * (row % 2)
    fu = np.abs(uu - np.round(uu))
    fv = np.abs(v - np.round(v))
    mortar = (fu < 0.035) | (fv < 0.06)

    base = np.empty(pz.shape + (3,), dtype=np.float32)
    base[..., 0] = 178
    base[..., 1] = 170
    base[..., 2] = 152
    tint = _hash_noise(np.floor(uu) + seed, row) * 36.0 - 18.0
    base += tint[..., None]
    dirt = _hash_noise(np.floor(uu * 1.7) + seed, np.floor(v * 1.3)) * 22.0
    base -= dirt[..., None]
    base[mortar] = (118, 112, 104)
    return base


def _floor_color(px: np.ndarray, pz: np.ndarray) -> np.ndarray:
    """地面瓷砖：0.6 × 0.6，深灰 + 高光噪点。"""
    u = px / 0.6
    v = pz / 0.6
    fu = np.abs(u - np.round(u))
    fv = np.abs(v - np.round(v))
    joint = (fu < 0.025) | (fv < 0.025)
    base = np.full(pz.shape + (3,), 92.0, dtype=np.float32)
    checker = ((np.floor(u) + np.floor(v)) % 2).astype(np.float32)
    base += checker[..., None] * 16.0
    base += (_hash_noise(px * 6.0, pz * 6.0) * 26.0 - 13.0)[..., None]
    base[joint] = (58, 58, 60)
    return base


def _ceiling_color(px: np.ndarray, pz: np.ndarray) -> np.ndarray:
    base = np.full(pz.shape + (3,), 205.0, dtype=np.float32)
    panel_u = np.abs((px / 0.9) - np.round(px / 0.9))
    panel_v = np.abs((pz / 1.2) - np.round(pz / 1.2))
    grid = (panel_u < 0.02) | (panel_v < 0.02)
    lamp = (np.abs(px) < 0.18) & (np.abs((pz % 3.0) - 1.5) < 0.55)
    base[grid] = (168, 168, 170)
    base[lamp] = (250, 250, 246)
    return base


POSTERS = [
    (3.0, 0.10, 0.55, 0.38, (32, 92, 210)),
    (7.4, 0.18, 0.50, 0.35, (200, 62, 48)),
    (11.2, 0.05, 0.60, 0.40, (36, 150, 96)),
    (15.6, 0.15, 0.50, 0.35, (226, 168, 40)),
]


def _apply_posters(color: np.ndarray, pz: np.ndarray, py: np.ndarray,
                   right_side: bool) -> None:
    """在墙面上贴海报（同时判断是否在墙面范围内）。"""
    for cz, cy, hz, hy, rgb in POSTERS:
        mask = (np.abs(pz - cz) < hz) & (np.abs(py - cy) < hy)
        if not mask.any():
            continue
        color[mask] = rgb
        # 海报内部的白色条块，提供角点
        lu = (pz[mask] - cz) / hz
        lv = (py[mask] - cy) / hy
        stripe = (np.abs(lv - 0.45) < 0.10) | (np.abs(lu + 0.25) < 0.08)
        sub = color[mask]
        sub[stripe] = (245, 245, 240)
        color[mask] = sub


# --------------------------------------------------------------------- 渲染
def _rays(K_inv: np.ndarray) -> np.ndarray:
    ys, xs = np.mgrid[0:IMAGE_H, 0:IMAGE_W]
    pix = np.stack([xs, ys, np.ones_like(xs)], axis=-1).astype(np.float64)
    return pix @ K_inv.T          # (H, W, 3)，z 分量为 1


def intrinsics() -> np.ndarray:
    return np.array([[FOCAL, 0, IMAGE_W / 2 - 0.5],
                     [0, FOCAL, IMAGE_H / 2 - 0.5],
                     [0, 0, 1]], dtype=np.float64)


def render_view(T_wc: np.ndarray) -> np.ndarray:
    K = intrinsics()
    K_inv = np.linalg.inv(K)
    dirs_c = _rays(K_inv)                       # (H, W, 3)
    R = T_wc[:3, :3]
    t = T_wc[:3, 3]
    dirs_w = dirs_c @ R.T                       # (H, W, 3)

    best_t = np.full((IMAGE_H, IMAGE_W), np.inf)
    plane_id = np.full((IMAGE_H, IMAGE_W), -1, dtype=np.int8)

    planes = [
        (np.array([1.0, 0, 0]), -WALL_X, 0),     # 左墙 x=-1.6
        (np.array([1.0, 0, 0]), WALL_X, 1),      # 右墙 x=+1.6
        (np.array([0, 1.0, 0]), FLOOR_Y, 2),     # 地面
        (np.array([0, 1.0, 0]), CEIL_Y, 3),      # 天花板
        (np.array([0, 0, 1.0]), 26.0, 4),        # 走廊尽头
        (np.array([0, 0, 1.0]), -3.0, 5),        # 起点后方
    ]
    for normal, d, pid in planes:
        denom = dirs_w @ normal
        with np.errstate(divide="ignore", invalid="ignore"):
            th = (d - float(normal @ t)) / denom
        valid = np.isfinite(th) & (th > 1e-3) & (th < best_t)
        # 限制在走廊范围内，避免平面无限延伸
        if pid in (0, 1):
            X = t[None, None, :] + th[..., None] * dirs_w
            valid &= (X[..., 2] > -3.0) & (X[..., 2] < 26.0)
            valid &= (X[..., 1] > CEIL_Y) & (X[..., 1] < FLOOR_Y)
        elif pid in (2, 3):
            X = t[None, None, :] + th[..., None] * dirs_w
            valid &= (np.abs(X[..., 0]) < WALL_X) & (X[..., 2] > -3.0) & (X[..., 2] < 26.0)
        best_t[valid] = th[valid]
        plane_id[valid] = pid

    X = t[None, None, :] + best_t[..., None] * dirs_w
    color = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.float32)
    color[:] = (20, 20, 24)

    for pid in (0, 1):
        mask = plane_id == pid
        if mask.any():
            c = _wall_color(X[..., 1][mask], X[..., 2][mask], seed=7 if pid == 0 else 21)
            _apply_posters(c, X[..., 2][mask], X[..., 1][mask], right_side=pid == 1)
            color[mask] = c
    mask = plane_id == 2
    if mask.any():
        color[mask] = _floor_color(X[..., 0][mask], X[..., 2][mask])
    mask = plane_id == 3
    if mask.any():
        color[mask] = _ceiling_color(X[..., 0][mask], X[..., 2][mask])
    mask = plane_id == 4
    if mask.any():
        color[mask] = (128, 126, 120)
    mask = plane_id == 5
    if mask.any():
        color[mask] = (70, 70, 74)

    # 距离衰减 + 顶灯照明 + 传感器噪声
    dist = np.where(np.isfinite(best_t), best_t, 8.0)
    shade = 1.0 / (1.0 + 0.06 * dist)
    light = 0.75 + 0.35 * np.exp(-((X[..., 2] % 3.0) - 1.5) ** 2 / 2.0)
    color *= (shade * light)[..., None]
    color += np.random.default_rng(1).normal(0, 3.0, color.shape)
    return np.clip(color, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------- 输出
def write_video(path: Path, frames: int = 120, fps: float = 15.0,
                ground_truth: bool = True) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    poses = sample_trajectory(frames)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (IMAGE_W, IMAGE_H))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频文件：{path}")
    for i, pose in enumerate(poses):
        image = render_view(pose)
        writer.write(image)
        if i % 20 == 0:
            print(f"  渲染 {i + 1}/{frames}")
    writer.release()

    info = {"path": str(path), "frames": frames, "fps": fps,
            "width": IMAGE_W, "height": IMAGE_H,
            "ground_truth": poses if ground_truth else []}
    if ground_truth:
        np.save(str(path.with_suffix(".gt.npy")),
                np.array([p[:3, 3] for p in poses], dtype=np.float64))
    return info


def selftest(frames: int = 110) -> None:
    """渲染一段视频并直接跑 SLAM，用真值轨迹算 ATE。"""
    from src.core.config_manager import ConfigManager
    from src.core.metrics import compute_ate, poses_to_xyz
    from src.core.slam_engine import SlamEngine, SlamParams

    cfg = ConfigManager()
    params = SlamParams.from_config(cfg.section("slam"))
    K = intrinsics()
    engine = SlamEngine(params, K, (IMAGE_W, IMAGE_H))
    poses = sample_trajectory(frames)

    print(f"自检：渲染 {frames} 帧并运行 SLAM")
    for i, pose in enumerate(poses):
        image = render_view(pose)
        result = engine.process(image, i / 15.0)
        if i % 10 == 0 or result.status != "tracking":
            print(f"  {i:03d} {result.status:10s} in={result.num_inliers:3d} "
                  f"kf={result.num_keyframes:2d} pts={result.num_points:4d} {result.message}")

    snap = engine.snapshot()
    state = engine.export_state()
    est_poses = state.get("poses")
    if est_poses is None or len(est_poses) == 0:
        est = np.zeros((0, 3))
    else:
        est = poses_to_xyz(est_poses)
    gt = np.array([p[:3, 3] for p in poses])
    print(f"地图点 {len(snap.get('points', []))}，关键帧 {snap.get('num_keyframes', 0)}")
    if len(est) >= 3:
        ate = compute_ate(est, gt, n=200)
        if ate.get("ok"):
            print(f"ATE RMSE = {ate['rmse']:.4f}（相对轨迹长度 "
                  f"{ate['rmse'] / max(ate['gt_length'], 1e-6) * 100:.2f}%）"
                  f"  平均 {ate['mean']:.4f}  最大 {ate['max']:.4f}")
        else:
            print("ATE 计算失败：", ate.get("error"))
    else:
        print("估计轨迹过短，未计算 ATE")


def main() -> int:
    parser = argparse.ArgumentParser(description="合成走廊视频 / SLAM 自检")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "sessions" / "synthetic_corridor.avi"))
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--selftest", action="store_true", help="渲染后直接跑 SLAM 并计算 ATE")
    args = parser.parse_args()

    if args.selftest:
        selftest(args.frames)
        return 0

    info = write_video(Path(args.out), args.frames, args.fps)
    print(f"已生成 {info['path']}（{info['frames']} 帧，{info['width']}×{info['height']}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
