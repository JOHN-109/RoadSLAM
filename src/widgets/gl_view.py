"""三维稀疏点云 / 轨迹显示控件（基于 pyqtgraph.opengl）。"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets


def _to_display(points: np.ndarray) -> np.ndarray:
    """世界系 (x 右, y 下, z 前) -> 显示系 (x 右, y 上, z 前)。"""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(pts) == 0:
        return pts
    out = pts.copy()
    out[:, 1] = -out[:, 1]
    return out


def orient_horizontal(points: np.ndarray) -> np.ndarray:
    """把点云的主轴转到水平方向，长走廊在视图里就是横向铺开，而不是一根竖线。

    只用于显示：返回旋转后的副本，不改动原始点云。
    """
    pts = np.asarray(points, np.float32).reshape(-1, 3)
    if len(pts) < 10:
        return pts
    sample = pts[:: max(1, len(pts) // 8000)]
    center = sample.mean(axis=0)
    try:
        _, _, vt = np.linalg.svd(sample - center, full_matrices=False)
    except np.linalg.LinAlgError:
        return pts
    long_axis, mid_axis, up_axis = vt[0], vt[1], vt[2]
    # 右手系：x=长轴, z=第三轴(近似地面法线), y=z×x
    x_axis = long_axis
    z_axis = up_axis
    y_axis = np.cross(z_axis, x_axis)
    if np.linalg.norm(y_axis) < 1e-6:
        return pts
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    rot = np.stack([x_axis, y_axis, z_axis]).astype(np.float32)
    return ((pts - center.astype(np.float32)) @ rot.T).astype(np.float32)


class PointCloudView(gl.GLViewWidget):
    """点云 + 相机轨迹 + 当前相机视锥。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setBackgroundColor(QtGui.QColor(9, 12, 18))
        self.setMinimumHeight(240)
        self.opts["distance"] = 14.0
        self.setCameraPosition(elevation=20, azimuth=28)

        self.grid = gl.GLGridItem()
        self.grid.setSize(24, 24)
        self.grid.setSpacing(1.0, 1.0)
        self.grid.rotate(90, 1, 0, 0)
        self.grid.setColor((70, 92, 112, 80))
        self.addItem(self.grid)

        self.scatter = gl.GLScatterPlotItem(
            pos=np.zeros((0, 3), np.float32),
            color=np.zeros((0, 4), np.float32),
            size=3.0, pxMode=True, glOptions="opaque")
        self.addItem(self.scatter)

        self.trajectory = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), np.float32),
            color=(0.20, 0.85, 1.0, 1.0), width=2, antialias=True, mode="line_strip")
        self.addItem(self.trajectory)

        self.keyframes = gl.GLScatterPlotItem(
            pos=np.zeros((0, 3), np.float32),
            color=(1.0, 0.75, 0.25, 1.0), size=9, pxMode=True)
        self.addItem(self.keyframes)

        self.camera_frustum = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), np.float32),
            color=(1.0, 0.45, 0.35, 1.0), width=2, antialias=True, mode="lines")
        self.addItem(self.camera_frustum)

        self.gt_trajectory = gl.GLLinePlotItem(
            pos=np.zeros((0, 3), np.float32),
            color=(0.30, 1.0, 0.55, 0.9), width=2, antialias=True, mode="line_strip")
        self.gt_trajectory.setVisible(False)
        self.addItem(self.gt_trajectory)

        self._last_points = np.zeros((0, 3), np.float32)
        self._auto_fit = True
        self._fitted = False

    # ------------------------------------------------------------------ 数据
    def update_cloud(self, points: np.ndarray, colors: np.ndarray,
                     trajectory: Optional[np.ndarray] = None,
                     current_pose: Optional[np.ndarray] = None) -> None:
        if points is None:
            points = np.zeros((0, 3), np.float32)
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        self._last_points = pts
        if len(pts):
            cls = np.asarray(colors, dtype=np.float32).reshape(-1, 3)
            if cls.size and float(cls.max()) > 1.5:
                cls = cls / 255.0
            cls = np.clip(cls, 0.0, 1.0)
            if len(cls) < len(pts):
                cls = np.resize(cls, (len(pts), 3))
            rgba = np.ones((len(pts), 4), np.float32)
            rgba[:, :3] = cls
            self.scatter.setData(pos=_to_display(pts), color=rgba)
        else:
            self.scatter.setData(pos=np.zeros((0, 3), np.float32),
                                 color=np.zeros((0, 4), np.float32))

        if trajectory is not None and len(trajectory):
            traj = _to_display(np.asarray(trajectory, np.float32))
            self.trajectory.setData(pos=traj)
            self.keyframes.setData(pos=traj)
        else:
            self.trajectory.setData(pos=np.zeros((0, 3), np.float32))
            self.keyframes.setData(pos=np.zeros((0, 3), np.float32))

        if current_pose is not None:
            self.camera_frustum.setData(pos=self._frustum_segments(current_pose))
        else:
            self.camera_frustum.setData(pos=np.zeros((0, 3), np.float32))

        if self._auto_fit and len(pts) > 20 and not self._fitted:
            self.reset_view()

    def update_gt(self, points: np.ndarray) -> None:
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        if len(pts) < 2:
            self.gt_trajectory.setVisible(False)
            return
        self.gt_trajectory.setData(pos=_to_display(pts))
        self.gt_trajectory.setVisible(True)

    def clear(self) -> None:
        self.scatter.setData(pos=np.zeros((0, 3), np.float32),
                             color=np.zeros((0, 4), np.float32))
        self.trajectory.setData(pos=np.zeros((0, 3), np.float32))
        self.keyframes.setData(pos=np.zeros((0, 3), np.float32))
        self.camera_frustum.setData(pos=np.zeros((0, 3), np.float32))
        self.gt_trajectory.setVisible(False)
        self._fitted = False

    # ------------------------------------------------------------------ 视图
    def set_point_size(self, size: float) -> None:
        self.scatter.setData(size=float(size))

    def set_auto_fit(self, enabled: bool) -> None:
        self._auto_fit = bool(enabled)

    def reset_view(self) -> None:
        pts = self._last_points
        if len(pts) < 2:
            self.opts["center"] = pg.Vector(0, 0, 0)
            self.setCameraPosition(distance=18, elevation=25, azimuth=35)
            return
        lo = np.min(pts, axis=0)
        hi = np.max(pts, axis=0)
        center = (lo + hi) * 0.5
        radius = float(np.linalg.norm(hi - lo)) * 0.5
        radius = max(radius, 1.5)
        disp_center = _to_display(center.reshape(1, 3))[0]
        self.opts["center"] = pg.Vector(float(disp_center[0]), float(disp_center[1]), float(disp_center[2]))
        self.setCameraPosition(distance=radius * 2.0, elevation=22, azimuth=35)
        self._fitted = True

    def top_view(self) -> None:
        self.setCameraPosition(elevation=90, azimuth=-90)
        self._fitted = True

    def side_view(self) -> None:
        self.setCameraPosition(elevation=0, azimuth=0)
        self._fitted = True

    # ---------------------------------------------------------------- 内部
    @staticmethod
    def _frustum_segments(T_wc: np.ndarray, scale: float = 0.18) -> np.ndarray:
        T = np.asarray(T_wc, dtype=np.float64)
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            return np.zeros((0, 3), np.float32)
        corners = np.array([
            [-1.0, -0.75, 2.0], [1.0, -0.75, 2.0],
            [1.0, 0.75, 2.0], [-1.0, 0.75, 2.0],
        ], dtype=np.float64) * scale
        apex = np.zeros((1, 3))
        segs = []
        for c in corners:
            segs.extend([apex[0], c])
        for i in range(4):
            segs.extend([corners[i], corners[(i + 1) % 4]])
        segs = np.array(segs)
        world = (T[:3, :3] @ segs.T).T + T[:3, 3]
        return _to_display(world)
