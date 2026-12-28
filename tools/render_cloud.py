"""把 PLY 点云渲染成图片（简易 z-buffer 透视投影），用来肉眼判断重建质量。"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"D:\SLAM")
from src.core.ply_io import read_ply  # noqa: E402


def render(pts, cols, yaw=35.0, pitch=18.0, size=1400, fov=60.0, bg=(8, 10, 14)):
    center = (pts.min(0) + pts.max(0)) / 2.0
    p = pts - center
    radius = float(np.linalg.norm(p, axis=1).max()) or 1.0

    ry = np.deg2rad(yaw)
    rx = np.deg2rad(pitch)
    cy, sy = np.cos(ry), np.sin(ry)
    cx, sx = np.cos(rx), np.sin(rx)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    p = p @ (rot_y @ rot_x).T

    # 相机放在 +z 方向，看向原点
    p[:, 2] += radius * 2.6
    f = (size / 2.0) / np.tan(np.deg2rad(fov) / 2.0)
    z = p[:, 2]
    ok = z > 1e-6
    p, z = p[ok], z[ok]
    col = cols[ok]
    u = (p[:, 0] * f / z + size / 2.0).astype(np.int32)
    v = (-p[:, 1] * f / z + size / 2.0).astype(np.int32)
    inside = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    u, v, z, col = u[inside], v[inside], z[inside], col[inside]

    img = np.zeros((size, size, 3), np.uint8)
    img[:] = bg
    order = np.argsort(-z)  # 远的先画，近的覆盖
    u, v, col = u[order], v[order], col[order]
    img[v, u] = col
    return img


def main():
    ply = Path(sys.argv[1])
    pts, cols = read_ply(ply)
    if cols is None:
        cols = np.full((len(pts), 3), 200, np.uint8)
    sub = np.random.default_rng(3).choice(len(pts), size=min(len(pts), 260000), replace=False)
    pts, cols = pts[sub], cols[sub]
    print("points", len(pts), "bounds", pts.min(0).round(2), pts.max(0).round(2))

    out = Path(ply).with_suffix("")
    for name, yaw, pitch in (("persp1", 35.0, 18.0), ("persp2", 125.0, 22.0), ("persp3", 215.0, 12.0)):
        img = render(pts, cols, yaw=yaw, pitch=pitch)
        cv2.imwrite(f"{out}_{name}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print("saved", f"{out}_{name}.png")


if __name__ == "__main__":
    main()
