"""二维占用栅格地图：把稀疏点云沿高度投影到地面平面 (x, z)。

约定
----
* SLAM 世界坐标系中 x 向右、y 向下、z 向前，所以俯视平面取 ``(x, z)``；
* 栅格用 int8 对数几率累计：``log_odds < 0`` 为可通行，``>= 3`` 为占用，
  其余为未知；射线经过的格子标记为可通行，射线终点标记为占用；
* 尺度为 SLAM 相对尺度（初始化基线 = 1），面积单位是“SLAM 单位²”。
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

OCC_THRESHOLD = 3
FREE_THRESHOLD = -1
FREE_MIN = -12
OCC_MAX = 20


class OccupancyGrid:
    """固定范围的二维占用栅格，支持增量射线更新与渲染。"""

    def __init__(self, resolution: float = 0.05, half_extent: float = 64.0) -> None:
        self.res = max(0.01, float(resolution))
        self.half = max(4.0, float(half_extent))
        self.size = int(round(2.0 * self.half / self.res))
        self.origin = np.array([-self.half, -self.half], dtype=np.float64)
        self.log_odds = np.zeros((self.size, self.size), dtype=np.int8)

    def clear(self) -> None:
        self.log_odds.fill(0)

    # ----------------------------------------------------------------- 更新
    def _to_cells(self, xy: np.ndarray) -> np.ndarray:
        return np.round((xy - self.origin) / self.res).astype(np.int64)

    def _mark_free(self, cells: np.ndarray) -> None:
        ok = ((cells[:, 0] >= 0) & (cells[:, 0] < self.size) &
              (cells[:, 1] >= 0) & (cells[:, 1] < self.size))
        cells = cells[ok]
        if len(cells) == 0:
            return
        # 先随机抽样避免同一栅格被重复计数导致射线本身变成高置信度空闲
        uniq = np.unique(cells[:, 1] * self.size + cells[:, 0])
        r = uniq // self.size
        c = uniq % self.size
        vals = self.log_odds[r, c].astype(np.int16) - 1
        self.log_odds[r, c] = np.clip(vals, FREE_MIN, OCC_MAX).astype(np.int8)

    def _mark_occupied(self, cells: np.ndarray) -> None:
        ok = ((cells[:, 0] >= 0) & (cells[:, 0] < self.size) &
              (cells[:, 1] >= 0) & (cells[:, 1] < self.size))
        cells = cells[ok]
        if len(cells) == 0:
            return
        r, c = cells[:, 1], cells[:, 0]
        vals = self.log_odds[r, c].astype(np.int16) + 3
        self.log_odds[r, c] = np.clip(vals, FREE_MIN, OCC_MAX).astype(np.int8)

    def add_points(self, cam_xz, pts_xz: np.ndarray, max_points: int = 350,
                   max_range: float = 60.0) -> None:
        """从相机位置向每个地图点发射射线：沿途标记可通行，终点标记占用。"""
        if pts_xz is None or len(pts_xz) == 0:
            return
        cam = np.asarray(cam_xz, dtype=np.float64).reshape(2)
        pts = np.asarray(pts_xz, dtype=np.float64).reshape(-1, 2)
        if len(pts) > max_points:
            idx = np.linspace(0, len(pts) - 1, max_points).astype(np.int64)
            pts = pts[idx]
        d = pts - cam
        rng = np.linalg.norm(d, axis=1)
        keep = (rng > self.res) & (rng < max_range) & np.all(np.isfinite(pts), axis=1)
        pts, d, rng = pts[keep], d[keep], rng[keep]
        if len(pts) == 0:
            return
        cam_cell = np.round((cam - self.origin) / self.res).astype(np.int64)
        # 每条射线按栅格分辨率步进，一次向量化处理所有点
        steps = np.maximum(1, np.ceil(rng / self.res).astype(np.int64))
        max_steps = int(min(max(steps.max(), 1), 400))
        keep = steps <= max_steps
        pts, d, rng, steps = pts[keep], d[keep], rng[keep], steps[keep]
        if len(pts) == 0:
            return
        # 统一采样数：按每条射线比例取点，避免长射线拖慢
        s = np.linspace(0.0, 1.0, max_steps)[None, :]  # (1, K)
        frac = np.clip(s / (steps[:, None] / max_steps), 0.0, 1.0)
        frac = np.where(steps[:, None] <= max_steps, np.minimum(s, 0.95), 0.0)
        ray = cam[None, None, :] + frac[:, :, None] * d[:, None, :]  # (N, K, 2)
        cells = np.round((ray - self.origin) / self.res).astype(np.int64)
        valid = steps[:, None] >= (s * max_steps)
        cells = cells[valid]
        self._mark_free(cells)
        # 终点占用
        end_cells = np.round((pts - self.origin) / self.res).astype(np.int64)
        self._mark_occupied(end_cells)
        del cam_cell

    # ----------------------------------------------------------------- 统计
    def stats(self) -> dict:
        occ = self.log_odds >= OCC_THRESHOLD
        free = self.log_odds <= FREE_THRESHOLD
        known = occ | free
        cell_area = self.res * self.res
        known_count = int(known.sum())
        free_count = int(free.sum())
        occ_count = int(occ.sum())
        if known_count == 0:
            return {"free_cells": 0, "occupied_cells": 0, "coverage": 0.0,
                    "free_area": 0.0, "extent": [0.0, 0.0], "resolution": self.res}
        rows, cols = np.where(known)
        h = int(rows.max() - rows.min() + 1)
        w = int(cols.max() - cols.min() + 1)
        coverage = known_count / float(max(1, h * w))
        return {
            "free_cells": free_count,
            "occupied_cells": occ_count,
            "known_cells": known_count,
            "coverage": float(coverage),
            "free_area": float(free_count * cell_area),
            "occupied_area": float(occ_count * cell_area),
            "extent": [float(w * self.res), float(h * self.res)],
            "resolution": self.res,
        }

    # ----------------------------------------------------------------- 渲染
    def render(self, max_size: int = 900, trajectory: Optional[np.ndarray] = None,
               current: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """渲染俯视栅格图（BGR）。未知=深色，可通行=蓝灰，占用=亮色。"""
        occ = self.log_odds >= OCC_THRESHOLD
        free = self.log_odds <= FREE_THRESHOLD
        known = occ | free
        if not known.any():
            return None
        rows, cols = np.where(known)
        r0, r1 = int(rows.min()), int(rows.max())
        c0, c1 = int(cols.min()), int(cols.max())
        margin = 4
        r0, c0 = max(0, r0 - margin), max(0, c0 - margin)
        r1, c1 = min(self.size - 1, r1 + margin), min(self.size - 1, c1 + margin)
        sub_occ = occ[r0:r1 + 1, c0:c1 + 1]
        sub_free = free[r0:r1 + 1, c0:c1 + 1]
        hh, ww = sub_occ.shape

        canvas = np.empty((hh, ww, 3), dtype=np.uint8)
        canvas[:] = (32, 24, 16)              # 未知：深蓝黑
        canvas[sub_free] = (112, 94, 74)      # 可通行：蓝灰
        canvas[sub_occ] = (240, 244, 248)     # 占用：亮白

        # 翻转成“z 向前为上方”
        canvas = canvas[::-1].copy()
        res = self.res

        def to_px(xz: np.ndarray) -> np.ndarray:
            out = np.empty_like(xz, dtype=np.float64)
            out[:, 0] = (xz[:, 0] - self.origin[0]) / res - c0
            out[:, 1] = hh - 1 - ((xz[:, 1] - self.origin[1]) / res - r0)
            return out

        # 缩放到最大边长
        scale = float(max_size) / float(max(hh, ww))
        scale = min(scale, 1.0) if max(hh, ww) <= max_size else scale
        if max(hh, ww) > max_size:
            new_w = max(1, int(round(ww * scale)))
            new_h = max(1, int(round(hh * scale)))
            canvas = cv2.resize(canvas, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        if trajectory is not None and len(trajectory) >= 2:
            tr = np.asarray(trajectory, dtype=np.float64)[:, [0, 2]]
            px = to_px(tr) * scale
            pts = np.round(px).astype(np.int32)
            cv2.polylines(canvas, [pts], False, (242, 224, 79), 2, cv2.LINE_AA)
        if current is not None:
            cur = np.asarray(current, dtype=np.float64).reshape(-1)[[0, 2]]
            p = np.round(to_px(cur.reshape(1, 2))[0] * scale).astype(int)
            cv2.circle(canvas, (int(p[0]), int(p[1])), 5, (60, 60, 240), -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(p[0]), int(p[1])), 5, (255, 255, 255), 1, cv2.LINE_AA)

        # 文字与比例尺（避免中文，用 OpenCV 默认字体）
        st = self.stats()
        cov = int(round(st.get("coverage", 0.0) * 100))
        text = f"2D occupancy grid  res={res:g}  coverage={cov}%"
        cv2.putText(canvas, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (200, 220, 240), 1, cv2.LINE_AA)
        bar_cells = 10
        bar_px = int(round(bar_cells * scale))
        x0, y0 = 8, canvas.shape[0] - 12
        if bar_px > 4:
            cv2.line(canvas, (x0, y0), (x0 + bar_px, y0), (242, 224, 79), 2)
            cv2.putText(canvas, f"{bar_cells * res:.1f} SLAM units", (x0, y0 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 220, 240), 1, cv2.LINE_AA)
        return canvas
