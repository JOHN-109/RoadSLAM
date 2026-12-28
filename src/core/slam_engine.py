"""单目视觉 SLAM 核心引擎（与界面无关，可单独测试）。

坐标系约定
----------
* 世界坐标系 = 初始化时第一帧相机坐标系；
* ``T_wc`` 表示相机系 -> 世界系的 4x4 变换：X_world = R_wc * X_cam + t_wc；
* 投影：x = K * (R_wc^T * (X_world - t_wc))；
* 尺度：初始化基线长度归一化为 1.0，因此地图与轨迹为“相对尺度”。

算法流程
--------
1. 初始化：首帧与当前帧 ORB 匹配 -> 本质矩阵 RANSAC -> recoverPose -> 三角化；
2. 跟踪：当前帧特征与局部地图（最近若干关键帧观察到的小地图点）匹配 -> PnP RANSAC -> LM 精化；
3. 关键帧：位姿变化足够大或内点率下降时插入关键帧，并与上一关键帧三角化新增地图点；
4. 重定位：跟踪丢失后与最近关键帧重新匹配 PnP；
5. 地图：稀疏三维点 + 颜色 + 描述子，供三维视图与导出使用。
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

ENGINE_VERSION = "2026-12-27-r4"  # 位姿合理性门控 + 回环帧位姿按序插值

from .occupancy_grid import OccupancyGrid

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------


def _skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]], dtype=np.float64)


def _se3_exp(omega: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """SE(3) 指数映射：omega 为旋转向量，rho 为平移参数（t = V * rho）。"""
    omega = np.asarray(omega, dtype=np.float64).reshape(3)
    rho = np.asarray(rho, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(omega))
    Om = _skew(omega)
    Om2 = Om @ Om
    T = np.eye(4, dtype=np.float64)
    if theta < 1e-8:
        R = np.eye(3) + Om + 0.5 * Om2
        V = np.eye(3) + 0.5 * Om + Om2 / 6.0
    else:
        R = np.eye(3) + math.sin(theta) / theta * Om + \
            (1.0 - math.cos(theta)) / (theta * theta) * Om2
        V = np.eye(3) + (1.0 - math.cos(theta)) / (theta * theta) * Om + \
            (theta - math.sin(theta)) / (theta ** 3) * Om2
    T[:3, :3] = R
    T[:3, 3] = V @ rho
    return T


def _se3_scale(T: np.ndarray, w: float) -> np.ndarray:
    """刚体变换按比例 w 在“对数空间”缩放（w=0 恒等，w=1 原变换）。"""
    w = float(w)
    if w <= 1e-12:
        return np.eye(4, dtype=np.float64)
    if w >= 1.0 - 1e-12:
        return T.copy()
    R = T[:3, :3]
    t = T[:3, 3]
    rvec, _ = cv2.Rodrigues(R)
    omega = rvec.ravel()
    theta = float(np.linalg.norm(omega))
    Om = _skew(omega)
    Om2 = Om @ Om
    if theta < 1e-8:
        V = np.eye(3) + 0.5 * Om + Om2 / 6.0
        V_inv = np.eye(3) - 0.5 * Om + Om2 / 12.0
    else:
        V = np.eye(3) + (1.0 - math.cos(theta)) / (theta * theta) * Om + \
            (theta - math.sin(theta)) / (theta ** 3) * Om2
        s = math.sin(theta)
        c = math.cos(theta)
        if abs(s) < 1e-6:
            V_inv = np.linalg.inv(V)
        else:
            A = (1.0 - c) / (theta * s)
            V_inv = np.eye(3) - 0.5 * Om + A * Om2
    rho = V_inv @ t
    return _se3_exp(omega * w, rho * w)

def invert_pose(T: np.ndarray) -> np.ndarray:
    """求 4x4 刚体变换的逆。"""
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def pose_to_rvec_tvec(T_wc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """T_wc -> solvePnP 使用的 (rvec, tvec)，对应 T_cw。"""
    R_cw = T_wc[:3, :3].T
    t_cw = -R_cw @ T_wc[:3, 3]
    rvec, _ = cv2.Rodrigues(R_cw)
    return rvec, t_cw.reshape(3, 1)


def rvec_tvec_to_pose(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """solvePnP 的 (rvec, tvec)（T_cw）-> T_wc。"""
    R_cw, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_cw.T
    T[:3, 3] = -R_cw.T @ np.asarray(tvec, dtype=np.float64).reshape(3)
    return T


def _homogeneous(pts: np.ndarray) -> np.ndarray:
    return np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])


def project_points(T_wc: np.ndarray, K: np.ndarray, X_w: np.ndarray) -> np.ndarray:
    """世界点投影到像素坐标。"""
    R_cw = T_wc[:3, :3].T
    t_cw = -R_cw @ T_wc[:3, 3]
    Xc = X_w @ R_cw.T + t_cw
    z = Xc[:, 2:3]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)
    uv = Xc @ K.T
    return uv[:, :2] / uv[:, 2:3]


# ---------------------------------------------------------------------------
# 参数与数据结构
# ---------------------------------------------------------------------------

@dataclass
class SlamParams:
    """SLAM 可调参数（与 config_manager 中 slam 段一一对应）。"""
    feature_type: str = "ORB"
    n_features: int = 1600
    scale_factor: float = 1.2
    n_levels: int = 8
    fast_threshold: int = 15
    match_ratio: float = 0.80
    ransac_reproj: float = 4.0
    min_pnp_inliers: int = 12
    min_init_matches: int = 60
    init_min_parallax: float = 1.0
    triang_min_parallax: float = 1.2
    max_reproj: float = 3.0
    kf_min_gap: int = 6
    kf_trans: float = 0.10
    kf_inlier_ratio: float = 0.75
    local_kf_window: int = 5
    max_points: int = 80000
    # 辅助功能：二维栅格 / 回环与重定位 / 动态点剔除
    grid_enabled: bool = True
    grid_resolution: float = 0.05
    loop_closure: bool = True
    loop_min_gap: int = 12
    loop_min_matches: int = 40
    loop_min_inliers: int = 25
    loop_max_candidates: int = 20
    loop_max_dist: float = 2.0
    loop_cooldown: int = 8
    dyn_filter: bool = True
    dyn_max_outliers: int = 6
    dyn_min_obs: int = 3
    kf_max_reproj: float = 6.0

    @classmethod
    def from_config(cls, cfg: dict) -> "SlamParams":
        params = cls()
        for key, value in (cfg or {}).items():
            if hasattr(params, key):
                setattr(params, key, value)
        return params


@dataclass
class Keyframe:
    idx: int
    T_wc: np.ndarray
    kps: np.ndarray            # (N,2) float32
    desc: np.ndarray           # (N,D)
    point_ids: np.ndarray      # (N,) int32，-1 表示未关联地图点
    timestamp: float = 0.0


@dataclass
class FrameResult:
    """单帧处理结果，供界面绘制与统计。"""
    frame_idx: int = 0
    status: str = "idle"       # init / tracking / lost / idle
    message: str = ""
    num_kps: int = 0
    num_map_pts: int = 0
    num_matches: int = 0
    num_inliers: int = 0
    reproj_err: float = 0.0
    num_points: int = 0
    num_keyframes: int = 0
    T_wc: np.ndarray = field(default_factory=lambda: np.eye(4))
    inlier_pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))
    outlier_pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float32))

    @property
    def inlier_ratio(self) -> float:
        return (self.num_inliers / self.num_matches) if self.num_matches else 0.0


# ---------------------------------------------------------------------------
# 特征提取
# ---------------------------------------------------------------------------

class FeatureExtractor:
    """ORB / SIFT 封装。"""

    def __init__(self, params: SlamParams) -> None:
        self.params = params
        kind = (params.feature_type or "ORB").upper()
        self.kind = "SIFT" if kind == "SIFT" else "ORB"
        if self.kind == "SIFT":
            self.detector = cv2.SIFT_create(
                nfeatures=params.n_features,
                contrastThreshold=0.008,
                edgeThreshold=12,
                sigma=1.2,
            )
            self.norm = cv2.NORM_L2
        else:
            self.detector = cv2.ORB_create(
                nfeatures=params.n_features,
                scaleFactor=params.scale_factor,
                nlevels=params.n_levels,
                edgeThreshold=19,
                firstLevel=0,
                WTA_K=2,
                scoreType=cv2.ORB_HARRIS_SCORE,
                patchSize=31,
                fastThreshold=params.fast_threshold,
            )
            self.norm = cv2.NORM_HAMMING
        self.matcher = cv2.BFMatcher(self.norm, crossCheck=False)

    def detect(self, gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        kps, desc = self.detector.detectAndCompute(gray, None)
        if not kps or desc is None:
            return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
        pts = np.array([k.pt for k in kps], dtype=np.float32)
        if self.kind == "ORB":
            desc = np.asarray(desc, dtype=np.uint8)
        else:
            desc = np.asarray(desc, dtype=np.float32)
        return pts, desc

    def match(self, desc_a: np.ndarray, desc_b: np.ndarray,
              ratio: float) -> Tuple[np.ndarray, np.ndarray]:
        """knn + Lowe ratio + 一对一唯一化，返回 (idx_a, idx_b)。"""
        empty = (np.zeros((0,), np.int32), np.zeros((0,), np.int32))
        if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
            return empty
        try:
            knn = self.matcher.knnMatch(desc_a, desc_b, k=2)
        except cv2.error:
            return empty
        best = {}
        for item in knn:
            if len(item) < 2:
                continue
            m, n = item[0], item[1]
            if m.distance < ratio * n.distance:
                prev = best.get(m.trainIdx)
                if prev is None or m.distance < prev[0]:
                    best[m.trainIdx] = (m.distance, m.queryIdx)
        if not best:
            return empty
        ia = np.array([v[1] for v in best.values()], dtype=np.int32)
        ib = np.array([k for k in best.keys()], dtype=np.int32)
        return ia, ib


# ---------------------------------------------------------------------------
# SLAM 引擎
# ---------------------------------------------------------------------------

class SlamEngine:
    """单目稀疏 SLAM。非线程安全，外部需保证串行调用。"""

    def __init__(self, params: SlamParams, K: np.ndarray, image_size: Tuple[int, int] = (640, 480),
                 dist: Optional[np.ndarray] = None) -> None:
        self.params = params
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.dist = np.zeros(5, dtype=np.float64)
        # 有标定畸变时先做去畸变，后续一律按理想针孔模型计算
        self._undistort_dist: Optional[np.ndarray] = None
        if dist is not None:
            d = np.asarray(dist, dtype=np.float64).reshape(-1)
            if d.size and np.any(np.abs(d) > 1e-8):
                self._undistort_dist = np.pad(d[:5], (0, max(0, 5 - d.size)))[:5]
        self.image_size = image_size
        self.extractor = FeatureExtractor(params)
        self.lock = threading.RLock()
        self.reset()

    # ------------------------------------------------------------------ 状态
    def reset(self) -> None:
        self.frame_idx = 0
        self.kfs: List[Keyframe] = []
        self.map_pts = np.zeros((0, 3), np.float32)
        self.map_colors = np.zeros((0, 3), np.uint8)
        self.map_desc = None
        self.map_obs = np.zeros((0,), np.int32)
        self.map_kf = np.zeros((0,), np.int32)     # 每个地图点的创建关键帧编号
        self.map_dyn = np.zeros((0,), np.int16)    # 连续 PnP 离群次数（动态点剔除用）
        self.map_full = False
        self.status = "init"
        self.message = "把相机对准有纹理的场景，缓慢移动以初始化"
        self.lost_frames = 0
        self._T_prev: Optional[np.ndarray] = None
        self._T_prevprev: Optional[np.ndarray] = None
        self._recent_steps: List[float] = []
        self.T_wc = np.eye(4, dtype=np.float64)
        self.init_pts: Optional[np.ndarray] = None
        self.init_desc: Optional[np.ndarray] = None
        self.init_attempts = 0
        self.frames_since_kf = 0
        self.frame_poses: List[Tuple[float, np.ndarray]] = []
        self.last_result = FrameResult()
        self.total_frames = 0
        # 辅助功能状态
        self.grid: Optional[OccupancyGrid] = (
            OccupancyGrid(resolution=self.params.grid_resolution)
            if self.params.grid_enabled else None)
        self.loop_count = 0
        self.loop_events: List[dict] = []
        self._last_loop_kf = -1000
        self.removed_dynamic = 0
        self.reloc_count = 0

    # ------------------------------------------------------------ 主处理入口
    def process(self, image: np.ndarray, timestamp: float) -> FrameResult:
        """输入 BGR 图像，返回本帧跟踪结果。"""
        with self.lock:
            if image is None or image.size == 0:
                return self.last_result
            if self._undistort_dist is not None:
                image = cv2.undistort(image, self.K, self._undistort_dist)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            self.image_size = (gray.shape[1], gray.shape[0])
            self.frame_idx += 1
            self.total_frames += 1
            pts, desc = self.extractor.detect(gray)

            if self.status == "init":
                result = self._initialize(image, pts, desc, timestamp)
            else:
                result = self._track(image, pts, desc, timestamp)
            self.last_result = result
            return result

    # ---------------------------------------------------------------- 初始化
    def _set_init_ref(self, pts: np.ndarray, desc: np.ndarray) -> None:
        self.init_pts = pts
        self.init_desc = desc
        self.init_attempts = 0

    def _initialize(self, image: np.ndarray, pts: np.ndarray, desc: np.ndarray,
                    timestamp: float) -> FrameResult:
        p = self.params
        result = FrameResult(frame_idx=self.frame_idx, status="init",
                             message="等待相机移动以初始化…", num_kps=len(pts),
                             num_points=len(self.map_pts), num_keyframes=len(self.kfs),
                             T_wc=self.T_wc.copy())
        if self.init_desc is None or len(self.init_desc) < 30:
            self._set_init_ref(pts, desc)
            result.message = "已记录初始帧，请缓慢平移相机"
            return result

        ia, ib = self.extractor.match(self.init_desc, desc, p.match_ratio)
        result.num_matches = len(ia)
        if len(ia) < p.min_init_matches:
            self.init_attempts += 1
            if self.init_attempts >= 30:
                self._set_init_ref(pts, desc)
                result.message = "重新选择初始帧（视野变化过大）"
            else:
                result.message = f"匹配点不足（{len(ia)}），请缓慢平移相机"
            return result

        p1 = self.init_pts[ia].astype(np.float64)
        p2 = pts[ib].astype(np.float64)
        E, mask = cv2.findEssentialMat(p1, p2, self.K, method=cv2.RANSAC,
                                       prob=0.999, threshold=1.5)
        if E is None or E.shape != (3, 3):
            result.message = "本质矩阵估计失败，请增加纹理"
            return result
        _, R, t, mask_pose = cv2.recoverPose(E, p1, p2, self.K)
        inl = mask_pose.ravel() > 0
        if int(inl.sum()) < 30:
            result.message = "运动视差不足，请平移一小段距离"
            return result

        T1 = np.eye(4, dtype=np.float64)
        T2 = np.eye(4, dtype=np.float64)
        T2[:3, :3] = R.T
        T2[:3, 3] = -R.T @ t.ravel()

        parallax = self._median_parallax(T1, T2, p1[inl], p2[inl])
        if parallax < p.init_min_parallax:
            self.init_attempts += 1
            result.message = f"视差 {parallax:.1f}°，请继续缓慢平移"
            if self.init_attempts >= 90:
                self._set_init_ref(pts, desc)
            return result

        X, valid = self._triangulate(T1, T2, p1[inl], p2[inl])
        good = valid & (self._reproj_errors(T1, T2, X, p1[inl], p2[inl]) < p.max_reproj)
        min_init_pts = 60
        if int(inl.sum()) < 60 or int(good.sum()) < min_init_pts:
            # 旋转为主或纹理贫弱的帧对会得到几十个点，接受它会让后续 PnP 立刻失败
            self.init_attempts += 1
            result.message = f"初始帧对质量不足（{int(good.sum())} 点），请再平移一段"
            if self.init_attempts >= 8:
                self._set_init_ref(pts, desc)
            return result

        inl_idx = np.where(inl)[0]
        sel = inl_idx[good]
        X_good = X[good]
        colors = self._sample_colors(image, pts[ib][sel])
        start = len(self.map_pts)
        self._append_points(X_good, colors, desc[ib][sel], owner=1)

        pids = np.full(len(self.map_pts), -1, dtype=np.int32)
        pids[start:] = np.arange(start, len(self.map_pts), dtype=np.int32)

        kf0 = Keyframe(0, T1, self.init_pts.copy(), self.init_desc.copy(),
                       np.full(len(self.init_pts), -1, np.int32), timestamp)
        kf1 = Keyframe(1, T2, pts.copy(), desc.copy(),
                       np.full(len(pts), -1, np.int32), timestamp)
        for k, feat_idx in enumerate(ia[sel]):
            kf0.point_ids[feat_idx] = start + k
        for k, feat_idx in enumerate(ib[sel]):
            kf1.point_ids[feat_idx] = start + k

        self.kfs = [kf0, kf1]
        self._T_prevprev = None
        self._T_prev = T1.copy()
        self.T_wc = T2
        self.status = "tracking"
        self.message = f"初始化成功：{len(X_good)} 个地图点"
        self.frames_since_kf = 0
        self.init_pts = self.init_desc = None
        self._record_pose(timestamp, T2)
        self._update_grid(kf1)
        self._update_grid(kf0)

        result.status = "tracking"
        result.message = self.message
        result.num_inliers = int(good.sum())
        result.num_points = len(self.map_pts)
        result.num_keyframes = 2
        result.T_wc = T2.copy()
        return result

    # ------------------------------------------------------------------ 跟踪
    def _track(self, image: np.ndarray, pts: np.ndarray, desc: np.ndarray,
               timestamp: float) -> FrameResult:
        p = self.params
        result = FrameResult(frame_idx=self.frame_idx, status=self.status,
                             num_kps=len(pts), num_points=len(self.map_pts),
                             num_keyframes=len(self.kfs), T_wc=self.T_wc.copy())

        pids = self._local_point_ids()
        if len(pids) == 0:
            return self._lost(result, "局部地图为空", desc, pts)

        ia, ib = self.extractor.match(desc, self.map_desc[pids], p.match_ratio)
        result.num_matches = len(ia)
        result.num_map_pts = len(pids)
        if len(ia) < 6:
            return self._lost(result, "匹配点不足", desc, pts)

        obj = self.map_pts[pids[ib]].astype(np.float64)
        img_pts = pts[ia].astype(np.float64)

        candidates = []
        if self._T_prev is not None and self._T_prevprev is not None:
            # 匀速假设：用上一帧的增量预测当前位姿，快速运动时 PnP 更不容易跑偏
            try:
                delta = np.linalg.inv(self._T_prevprev) @ self._T_prev  # 上上帧 → 上一帧的增量
                T_pred = self._T_prev @ delta
                candidates.append(pose_to_rvec_tvec(T_pred))
            except np.linalg.LinAlgError:
                pass
        candidates.append(None)

        ok, rvec, tvec, inliers = False, None, None, None
        for guess in candidates:
            if guess is None:
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    obj, img_pts, self.K, self.dist,
                    iterationsCount=200,
                    reprojectionError=p.ransac_reproj,
                    confidence=0.995,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
            else:
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    obj, img_pts, self.K, self.dist,
                    iterationsCount=200,
                    reprojectionError=p.ransac_reproj,
                    confidence=0.995,
                    useExtrinsicGuess=True,
                    rvec=guess[0].reshape(3, 1).copy(),
                    tvec=guess[1].reshape(3, 1).copy(),
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
            if ok and inliers is not None and len(inliers) >= p.min_pnp_inliers:
                break
        if not ok or inliers is None or len(inliers) < p.min_pnp_inliers:
            # 兜底：放宽比值检验再匹配一次，画面局部被行人遮挡时经常能救回来
            ia2, ib2 = self.extractor.match(desc, self.map_desc[pids], 0.92)
            if len(ia2) > len(ia):
                obj2 = self.map_pts[pids[ib2]].astype(np.float64)
                img2 = pts[ia2].astype(np.float64)
                ok2, r2, t2, in2 = cv2.solvePnPRansac(
                    obj2, img2, self.K, self.dist, iterationsCount=300,
                    reprojectionError=p.ransac_reproj, confidence=0.995,
                    flags=cv2.SOLVEPNP_ITERATIVE)
                if ok2 and in2 is not None and len(in2) >= p.min_pnp_inliers:
                    ok, rvec, tvec, inliers = ok2, r2, t2, in2
                    obj, img_pts = obj2, img2
        if not ok or inliers is None or len(inliers) < p.min_pnp_inliers:
            return self._lost(result, "PnP 内点不足", desc, pts)

        inliers = inliers.ravel()
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj[inliers], img_pts[inliers],
                                              self.K, self.dist, rvec, tvec)
        except cv2.error:
            pass
        T_wc = rvec_tvec_to_pose(rvec, tvec)
        if not np.all(np.isfinite(T_wc)):
            return self._lost(result, "位姿数值异常", desc, pts)

        # 合理性检查：重投影误差 + 单帧位移（位移上限按近期步长中位数自适应）
        proj = project_points(T_wc, self.K, self.map_pts[pids[ib[inliers]]])
        err = float(np.mean(np.linalg.norm(proj - img_pts[inliers], axis=1))) if len(inliers) else 0.0
        if not np.isfinite(err) or err > max(4.0, 2.0 * p.ransac_reproj):
            return self._lost(result, f"重投影误差过大（{err:.1f} px）", desc, pts)
        step = float(np.linalg.norm(T_wc[:3, 3] - self.T_wc[:3, 3]))
        if len(self._recent_steps) >= 5:
            med = float(np.median(self._recent_steps[-15:]))
            limit = max(0.30, 8.0 * med)
        else:
            limit = 5.0
        if step > limit:
            return self._lost(result, "位姿跳变过大", desc, pts)
        self._recent_steps.append(step)
        if len(self._recent_steps) > 30:
            self._recent_steps = self._recent_steps[-30:]

        self._T_prevprev = self._T_prev
        self._T_prev = self.T_wc.copy()
        self.T_wc = T_wc
        self.status = "tracking"
        self.lost_frames = 0
        self.frames_since_kf += 1
        self._record_pose(timestamp, T_wc)

        cur_pids = np.full(len(pts), -1, dtype=np.int32)
        matched_pids = pids[ib]
        cur_pids[ia[inliers]] = matched_pids[inliers]

        np.add.at(self.map_obs, matched_pids[inliers], 1)

        inlier_mask = np.zeros(len(ia), dtype=bool)
        inlier_mask[inliers] = True

        ratio = len(inliers) / max(len(ia), 1)
        # 动态点剔除：匹配上却被 PnP 判为离群的静态点连续多次出现时说明它
        # 很可能位于行人等移动物体上；累计到阈值后从地图中删除。
        # 仅在当前帧跟踪健康时才累计离群次数，避免漂移帧把正确的地图点误删。
        if p.dyn_filter and len(matched_pids):
            inl_pids = matched_pids[inliers]
            if len(inl_pids):
                self.map_dyn[inl_pids] = 0
            healthy = len(inliers) >= max(p.min_pnp_inliers + 8, 25) and ratio >= 0.35
            out_pids = matched_pids[~inlier_mask]
            if len(out_pids) and healthy:
                observed = out_pids[self.map_obs[out_pids] >= p.dyn_min_obs]
                if len(observed):
                    np.add.at(self.map_dyn, observed, 1)
                    kill = (self.map_dyn >= p.dyn_max_outliers) & (self.map_obs >= p.dyn_min_obs)
                    if kill.any():
                        new_index = self._purge_points(kill)
                        m = cur_pids >= 0
                        cur_pids[m] = new_index[cur_pids[m]]
        result.status = "tracking"
        result.message = f"跟踪正常（内点 {len(inliers)}）"
        result.num_inliers = int(len(inliers))
        result.reproj_err = err
        result.T_wc = T_wc.copy()
        result.inlier_pts = pts[ia[inliers]]
        result.outlier_pts = pts[ia[~inlier_mask]]

        # 关键帧判定
        last_kf = self.kfs[-1]
        trans = float(np.linalg.norm(T_wc[:3, 3] - last_kf.T_wc[:3, 3]))
        # 重投影误差过大的帧不新增关键帧：位姿不准时三角化的点会污染地图
        kf_quality_ok = err <= p.kf_max_reproj and len(inliers) >= max(p.min_pnp_inliers + 5, 20)
        if (kf_quality_ok and self.frames_since_kf >= p.kf_min_gap and
                (trans > p.kf_trans or ratio < p.kf_inlier_ratio)):
            self._add_keyframe(image, T_wc, pts, desc, cur_pids, timestamp)

        result.num_points = len(self.map_pts)
        result.num_keyframes = len(self.kfs)
        return result

    def _lost(self, result: FrameResult, reason: str, desc: np.ndarray,
              pts: np.ndarray) -> FrameResult:
        self.lost_frames += 1
        # 尝试重定位
        T_reloc = self._relocalize(desc, pts)
        if T_reloc is not None:
            self.T_wc = T_reloc
            self.status = "tracking"
            self.lost_frames = 0
            self.frames_since_kf += 1
            self.reloc_count += 1
            self._T_prev = None
            self._T_prevprev = None
            self._record_pose(result.frame_idx, T_reloc)
            result.status = "tracking"
            result.message = "重定位成功"
            result.T_wc = T_reloc.copy()
            return result
        if self.lost_frames >= 40 and len(self.map_pts) < 500:
            # 地图几乎是空的才重置（初始化失败那种）；已经建起来的图不要因为
            # 一段遮挡就清空——保持地图、继续逐帧尝试重定位更有价值。
            self.reset()
            self.status = "initializing"
            result.status = "init"
            result.message = "丢失过久，已重置地图；请缓慢平移重新初始化"
            return result
        self.status = "lost"
        result.status = "lost"
        result.message = f"跟踪丢失：{reason}（请回到已建图区域）"
        return result

    def _relocalize(self, desc: np.ndarray, pts: np.ndarray) -> Optional[np.ndarray]:
        """在当前帧与最近关键帧之间做 PnP 重定位。"""
        if len(self.kfs) < 2 or self.lost_frames < 2 or desc is None or len(desc) < 6:
            return None
        p = self.params
        recent = list(reversed(self.kfs[-6:]))
        cands = recent
        if self.lost_frames >= 4 and self.lost_frames % 2 == 0:
            # 丢失时间稍长：扩大到全部历史关键帧（间隔尝试，控制耗时）
            seen = {id(k) for k in recent}
            older = [k for k in reversed(self.kfs) if id(k) not in seen][:40]
            cands = recent + older
        for kf in cands:
            valid = kf.point_ids >= 0
            if int(valid.sum()) < 20:
                continue
            ia, ib = self.extractor.match(desc, kf.desc[valid], 0.85)
            if len(ia) < 8:
                continue
            obj = self.map_pts[kf.point_ids[valid][ib]].astype(np.float64)
            img_pts = pts[ia].astype(np.float64)
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj, img_pts, self.K, self.dist,
                iterationsCount=200, reprojectionError=p.ransac_reproj,
                confidence=0.995, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or inliers is None or len(inliers) < p.min_pnp_inliers:
                continue
            inliers = inliers.ravel()
            try:
                rvec, tvec = cv2.solvePnPRefineLM(obj[inliers], img_pts[inliers],
                                                  self.K, self.dist, rvec, tvec)
            except cv2.error:
                pass
            T_wc = rvec_tvec_to_pose(rvec, tvec)
            if np.all(np.isfinite(T_wc)):
                return T_wc
        return None

    # -------------------------------------------------------------- 关键帧
    def _add_keyframe(self, image: np.ndarray, T_wc: np.ndarray, pts: np.ndarray,
                      desc: np.ndarray, cur_pids: np.ndarray, timestamp: float) -> None:
        p = self.params
        kf = Keyframe(len(self.kfs), T_wc.copy(), pts.copy(), desc.copy(),
                      cur_pids.copy(), timestamp)
        self.kfs.append(kf)
        self.frames_since_kf = 0
        self._triangulate_with_previous(image, kf)
        self._update_grid(kf)
        if p.loop_closure:
            self._detect_loop(kf)

    # ---------------------------------------------------------- 栅格地图
    def _update_grid(self, kf: Keyframe) -> None:
        """把关键帧观察到的地图点投到俯视平面，增量更新占用栅格。"""
        if self.grid is None:
            return
        valid = kf.point_ids >= 0
        if int(valid.sum()) < 5:
            # 特征尚未关联到点的新关键帧，借用上一关键帧的点
            if len(self.kfs) >= 2:
                valid = self.kfs[-2].point_ids >= 0
                pids = self.kfs[-2].point_ids[valid]
            else:
                return
        else:
            pids = kf.point_ids[valid]
        pts = self.map_pts[pids]
        cam = kf.T_wc[:3, 3]
        self.grid.add_points((cam[0], cam[2]), pts[:, [0, 2]], max_points=300)

    def _rebuild_grid(self) -> None:
        if self.grid is None:
            return
        self.grid.clear()
        for kf in self.kfs:
            self._update_grid(kf)

    # ---------------------------------------------------------- 回环检测
    def _detect_loop(self, kf: Keyframe) -> None:
        """当前关键帧与较早关键帧做描述子匹配 + PnP，若成功则闭合回环。"""
        p = self.params
        n = len(self.kfs)
        gap = p.loop_min_gap
        if n <= gap + 2:
            return
        if kf.idx - self._last_loop_kf < p.loop_cooldown:
            return
        lo = max(0, n - 1 - p.loop_max_candidates)
        hi = n - 1 - gap + 1
        cands = self.kfs[lo:hi]
        if not cands:
            return
        for old in reversed(cands):
            valid = old.point_ids >= 0
            if int(valid.sum()) < 25:
                continue
            ia, ib = self.extractor.match(kf.desc, old.desc[valid], 0.85)
            if len(ia) < p.loop_min_matches:
                continue
            # 与跟踪不同：这里不做唯一化，描述子匹配已在 match() 里完成
            obj = self.map_pts[old.point_ids[valid][ib]].astype(np.float64)
            img = kf.kps[ia].astype(np.float64)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                obj, img, self.K, self.dist, iterationsCount=300,
                reprojectionError=p.ransac_reproj, confidence=0.995,
                flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or inl is None or len(inl) < p.loop_min_inliers:
                continue
            inl = inl.ravel()
            try:
                rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], self.K,
                                                  self.dist, rvec, tvec)
            except cv2.error:
                pass
            T_loop = rvec_tvec_to_pose(rvec, tvec)
            if not np.all(np.isfinite(T_loop)):
                continue
            # 只接受“真的回到了候选关键帧附近”的回环：否则走廊远处共视的特征
            # 也会让 PnP 成功，但那种回环的位姿约束很弱，强行闭合反而引入误差。
            if float(np.linalg.norm(T_loop[:3, 3] - old.T_wc[:3, 3])) > p.loop_max_dist:
                continue
            C = T_loop @ invert_pose(kf.T_wc)
            self._close_loop(old, kf, T_loop, C)
            return

    def _close_loop(self, old: Keyframe, cur: Keyframe, T_loop: np.ndarray,
                    C: np.ndarray) -> None:
        """把回环修正 C 沿 old→cur 的关键帧链按比例分配。"""
        i0, i1 = old.idx, cur.idx
        span = max(1, i1 - i0)
        drift = float(np.linalg.norm(C[:3, 3]))
        # 修正关键帧位姿
        for k in self.kfs:
            if i0 < k.idx <= i1:
                k.T_wc = _se3_scale(C, (k.idx - i0) / span) @ k.T_wc
        # 修正帧位姿（按区间内帧序号均匀插值，避免帧时刻不均匀时权重失真）
        t0, t1 = old.timestamp, cur.timestamp
        if t1 > t0 + 1e-9:
            idxs = [i for i, (ts, _) in enumerate(self.frame_poses) if t0 < ts <= t1]
            if idxs:
                lo, hi = idxs[0], idxs[-1]
                n = max(1, hi - lo)
                for i in idxs:
                    w = float(np.clip((i - lo) / n, 0.0, 1.0))
                    ts, T = self.frame_poses[i]
                    self.frame_poses[i] = (ts, _se3_scale(C, w) @ T)
        # 修正地图点（按其创建关键帧的修正比例）
        if len(self.map_pts) and len(self.map_kf):
            sel = np.where((self.map_kf > i0) & (self.map_kf <= i1))[0]
            if len(sel):
                cache: dict = {}
                for kfi in np.unique(self.map_kf[sel]):
                    cache[int(kfi)] = _se3_scale(C, (int(kfi) - i0) / span)
                for i in sel:
                    Ck = cache[int(self.map_kf[i])]
                    self.map_pts[i] = (Ck[:3, :3] @ self.map_pts[i] + Ck[:3, 3]).astype(np.float32)
        self.loop_count += 1
        self._last_loop_kf = int(cur.idx)
        self.loop_events.append({
            "frame": int(self.frame_idx), "kf": int(i1), "candidate": int(i0),
            "drift": round(drift, 4),
        })
        self.T_wc = cur.T_wc.copy()
        self._T_prev = None
        self._T_prevprev = None
        self._rebuild_grid()

    def _triangulate_with_previous(self, image: np.ndarray, kf: Keyframe) -> None:
        p = self.params
        if len(self.kfs) < 2 or self.map_full:
            return
        prev = self.kfs[-2]
        ia, ib = self.extractor.match(prev.desc, kf.desc, p.match_ratio)
        if len(ia) < 8:
            return
        cand = (prev.point_ids[ia] < 0) & (kf.point_ids[ib] < 0)
        ia, ib = ia[cand], ib[cand]
        if len(ia) < 8:
            return
        p1 = prev.kps[ia].astype(np.float64)
        p2 = kf.kps[ib].astype(np.float64)
        X, valid = self._triangulate(prev.T_wc, kf.T_wc, p1, p2)
        if int(valid.sum()) < 5:
            return
        err = self._reproj_errors(prev.T_wc, kf.T_wc, X, p1, p2)
        good = valid & (err < p.max_reproj)
        if int(good.sum()) < 5:
            return
        start = len(self.map_pts)
        if start + int(good.sum()) > p.max_points:
            self.map_full = True
            return
        colors = self._sample_colors(image, kf.kps[ib][good])
        self._append_points(X[good], colors, kf.desc[ib][good], owner=kf.idx)
        new_ids = np.arange(start, len(self.map_pts), dtype=np.int32)
        kf.point_ids[ib[good]] = new_ids

    # ------------------------------------------------------------ 地图维护
    def _append_points(self, X: np.ndarray, colors: np.ndarray, desc: np.ndarray,
                       owner: int = 0) -> None:
        if len(X) == 0:
            return
        self.map_pts = np.vstack([self.map_pts, X.astype(np.float32)]) if len(self.map_pts) else X.astype(np.float32)
        self.map_colors = (np.vstack([self.map_colors, colors.astype(np.uint8)])
                           if len(self.map_colors) else colors.astype(np.uint8))
        if self.map_desc is None:
            self.map_desc = np.asarray(desc).copy()
        else:
            self.map_desc = np.vstack([self.map_desc, np.asarray(desc)])
        self.map_obs = np.concatenate([self.map_obs, np.ones(len(X), dtype=np.int32)])
        self.map_kf = np.concatenate([self.map_kf, np.full(len(X), int(owner), dtype=np.int32)])
        self.map_dyn = np.concatenate([self.map_dyn, np.zeros(len(X), dtype=np.int16)])

    def _purge_points(self, kill: np.ndarray) -> np.ndarray:
        """从地图中删除指定点，并重映射所有关键帧的 point_ids。返回旧→新索引表。"""
        keep = ~kill
        new_index = np.full(len(self.map_pts), -1, dtype=np.int32)
        new_index[keep] = np.arange(int(keep.sum()), dtype=np.int32)
        self.map_pts = self.map_pts[keep]
        self.map_colors = self.map_colors[keep]
        if self.map_desc is not None:
            self.map_desc = self.map_desc[keep]
        self.map_obs = self.map_obs[keep]
        self.map_kf = self.map_kf[keep]
        self.map_dyn = self.map_dyn[keep]
        for kf in self.kfs:
            pid = kf.point_ids
            m = pid >= 0
            pid[m] = new_index[pid[m]]
        self.removed_dynamic += int(kill.sum())
        if self.map_full:
            self.map_full = False
        return new_index

    def _local_point_ids(self) -> np.ndarray:
        p = self.params
        if not self.kfs:
            return np.zeros((0,), np.int32)
        ids = set()
        for kf in self.kfs[-p.local_kf_window:]:
            for pid in kf.point_ids:
                if pid >= 0:
                    ids.add(int(pid))
        return np.array(sorted(ids), dtype=np.int32)

    # ---------------------------------------------------------------- 几何
    def _triangulate(self, T1: np.ndarray, T2: np.ndarray,
                     p1: np.ndarray, p2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        T_cw1 = invert_pose(T1)
        T_cw2 = invert_pose(T2)
        P1 = self.K @ T_cw1[:3, :4]
        P2 = self.K @ T_cw2[:3, :4]
        Xh = cv2.triangulatePoints(P1, P2, p1.T, p2.T)
        w = Xh[3]
        valid = np.abs(w) > 1e-9
        X = np.zeros((Xh.shape[1], 3), dtype=np.float64)
        X[valid] = (Xh[:3, valid] / w[valid]).T
        depth1 = (X @ invert_pose(T1)[:3, :3].T + invert_pose(T1)[:3, 3])[:, 2]
        depth2 = (X @ invert_pose(T2)[:3, :3].T + invert_pose(T2)[:3, 3])[:, 2]
        valid &= (depth1 > 0.02) & (depth2 > 0.02)
        valid &= (depth1 < 500.0) & (depth2 < 500.0)
        valid &= np.all(np.isfinite(X), axis=1)
        return X, valid

    def _reproj_errors(self, T1: np.ndarray, T2: np.ndarray, X: np.ndarray,
                       p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        e1 = np.linalg.norm(project_points(T1, self.K, X) - p1, axis=1)
        e2 = np.linalg.norm(project_points(T2, self.K, X) - p2, axis=1)
        err = np.maximum(e1, e2)
        err[~np.isfinite(err)] = 1e9
        return err

    def _median_parallax(self, T1: np.ndarray, T2: np.ndarray,
                         p1: np.ndarray, p2: np.ndarray) -> float:
        Kinv = np.linalg.inv(self.K)
        r1 = _homogeneous(p1) @ Kinv.T
        r2 = _homogeneous(p2) @ Kinv.T
        d1 = r1 @ T1[:3, :3].T
        d2 = r2 @ T2[:3, :3].T
        d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
        d2 /= np.linalg.norm(d2, axis=1, keepdims=True)
        cos = np.clip(np.sum(d1 * d2, axis=1), -1.0, 1.0)
        angles = np.degrees(np.arccos(cos))
        return float(np.median(angles)) if len(angles) else 0.0

    def _sample_colors(self, image: np.ndarray, pts: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        xs = np.clip(pts[:, 0].astype(int), 0, w - 1)
        ys = np.clip(pts[:, 1].astype(int), 0, h - 1)
        return image[ys, xs][:, ::-1]  # BGR -> RGB

    # ---------------------------------------------------------------- 输出
    def _record_pose(self, timestamp: float, T_wc: np.ndarray) -> None:
        self.frame_poses.append((float(timestamp), T_wc.copy()))
        if len(self.frame_poses) > 200000:
            self.frame_poses.pop(0)

    def snapshot(self, max_points: int = 60000) -> dict:
        with self.lock:
            n = len(self.map_pts)
            if n > max_points:
                # 均匀抽样，保证轮廓仍然可见
                idx = np.linspace(0, n - 1, max_points).astype(np.int64)
                pts = self.map_pts[idx]
                colors = self.map_colors[idx]
            else:
                pts = self.map_pts
                colors = self.map_colors
            traj = np.array([kf.T_wc[:3, 3] for kf in self.kfs], dtype=np.float32) \
                if self.kfs else np.zeros((0, 3), np.float32)
            cur = self.T_wc[:3, 3].astype(np.float32)
            grid_image = None
            grid_stats: dict = {}
            if self.grid is not None:
                try:
                    grid_stats = self.grid.stats()
                    grid_image = self.grid.render(max_size=900, trajectory=traj, current=cur)
                except Exception:
                    grid_image = None
            return {
                "points": pts.copy(),
                "colors": colors.copy(),
                "trajectory": traj.copy(),
                "current": cur.copy(),
                "current_pose": self.T_wc.copy(),
                "status": self.status,
                "num_points": n,
                "num_keyframes": len(self.kfs),
                "grid_image": grid_image,
                "grid_stats": grid_stats,
                "loops": int(self.loop_count),
                "loop_events": list(self.loop_events),
                "removed_dynamic": int(self.removed_dynamic),
                "relocations": int(self.reloc_count),
            }

    def export_state(self) -> dict:
        with self.lock:
            times = np.array([t for t, _ in self.frame_poses], dtype=np.float64)
            poses = np.array([T for _, T in self.frame_poses], dtype=np.float64) \
                if self.frame_poses else np.zeros((0, 4, 4), np.float64)
            return {
                "points": self.map_pts.copy(),
                "colors": self.map_colors.copy(),
                "times": times,
                "poses": poses,
                "keyframes": np.array([kf.T_wc[:3, 3] for kf in self.kfs], np.float32),
                "loops": int(self.loop_count),
                "removed_dynamic": int(self.removed_dynamic),
                "relocations": int(self.reloc_count),
            }
