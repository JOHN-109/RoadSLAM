"""沿主轴渲染点云：走廊这类细长场景，输出“走廊内视角 / 斜俯视 / 顶视”三张图。

用法: python tools/render_corridor.py <fused.ply> [输出目录]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core.ply_io import read_ply  # noqa: E402


def render(points, colors, eye, target, up, size, fov, out, splat: int = 2):
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f) + 1e-9
    r = np.cross(f, np.asarray(up, float))
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, np.array([0.0, 0.0, 1.0]))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    rel = points - np.asarray(eye, float)
    z = rel @ f
    keep = z > 0.05
    if not keep.any():
        raise SystemExit("没有可见点")
    z = z[keep]
    x = (rel @ r)[keep]
    y = (rel @ u)[keep]
    c = colors[keep]
    W, H = size
    focal = 1.0 / np.tan(np.radians(fov) / 2)
    uu = x / z * focal * (W / 2) + W / 2
    vv = -(y / z * focal * (H / 2)) + H / 2
    ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    order = np.argsort(-z[ok])
    img = np.zeros((H, W, 3), np.uint8)
    uu, vv, cc = uu[ok][order].astype(int), vv[ok][order].astype(int), c[ok][order]
    for dy in range(splat):
        for dx in range(splat):
            yy = np.clip(vv + dy, 0, H - 1)
            xx = np.clip(uu + dx, 0, W - 1)
            img[yy, xx] = cc
    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"saved {out}")


def main() -> int:
    if len(sys.argv) < 2:
        print("用法: python tools/render_corridor.py <fused.ply> [输出目录]")
        return 2
    ply = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ply.parent
    points, colors = read_ply(ply)
    if len(points) == 0:
        print("点云为空")
        return 1
    rng = np.random.default_rng(7)
    if len(points) > 600_000:
        idx = rng.choice(len(points), 600_000, replace=False)
        points, colors = points[idx], colors[idx]
    print("points", len(points))

    center = (points.min(0) + points.max(0)) / 2
    centred = points - center
    _, _, vt = np.linalg.svd(centred[:: max(1, len(points) // 3000)], full_matrices=False)
    axis, up = vt[0], vt[2]
    extent = points.max(0) - points.min(0)
    span = float(max(extent))
    print("extent", np.round(extent, 2), "long axis", np.round(axis, 2))

    size = (1500, 950)
    # 1) 走廊内视角：站在起点附近往里看，能看出墙面 / 地面 / 纵深
    render(points, colors, center - axis * span * 0.30, center + axis * span * 0.35,
           up, size, 72, out_dir / "corridor_inside.png")
    # 2) 斜俯视：看整体形状与覆盖范围
    render(points, colors, center - axis * span * 0.55 - up * span * 0.30,
           center, up, size, 62, out_dir / "corridor_oblique.png")
    # 3) 顶视：适合展示走过的路径与点云范围
    render(points, colors, center - up * span * 0.65, center, axis,
           size, 62, out_dir / "corridor_top.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
