"""轨迹评价：Sim(3) 对齐与 ATE（绝对轨迹误差）。

单目 SLAM 没有真实尺度，因此与真值比较前先做带尺度的 Umeyama 对齐，
这也是 TUM / evo 工具评估单目系统的标准做法。
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def resample_path(points: np.ndarray, n: int = 200) -> np.ndarray:
    """按累计弧长把轨迹重采样为 n 个点（避免依赖时间同步）。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 3))
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, i]) for i in range(3)], axis=1)


def umeyama_alignment(src: np.ndarray, dst: np.ndarray,
                      with_scale: bool = True) -> Dict[str, np.ndarray | float]:
    """求 s, R, t 使 s*R*src + t 最接近 dst。"""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < 3:
        return {"scale": 1.0, "R": np.eye(3), "t": np.zeros(3), "rmse": float("inf")}

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    var_src = float(np.mean(np.sum(src_c ** 2, axis=1)))
    cov = (dst_c.T @ src_c) / n

    u, d, vt = np.linalg.svd(cov)
    s_mat = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_mat[2, 2] = -1.0
    R = u @ s_mat @ vt
    scale = float(np.trace(np.diag(d) @ s_mat) / var_src) if (with_scale and var_src > 1e-12) else 1.0
    t = mu_dst - scale * (R @ mu_src)
    aligned = scale * (src @ R.T) + t
    rmse = float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1))))
    return {"scale": scale, "R": R, "t": t, "rmse": rmse, "aligned": aligned}


def compute_ate(estimated: np.ndarray, ground_truth: np.ndarray,
                n: int = 200) -> Dict[str, object]:
    """计算 Sim(3) 对齐后的 ATE。输入为 (N,3) 相机/机器人位置序列。"""
    est = resample_path(estimated, n)
    gt = resample_path(ground_truth, n)
    if len(est) < 3 or len(gt) < 3:
        return {"ok": False, "error": "轨迹点太少，无法评估"}

    fit = umeyama_alignment(est, gt, with_scale=True)
    aligned = np.asarray(fit["aligned"])
    errors = np.linalg.norm(aligned - gt, axis=1)
    est_len = float(np.sum(np.linalg.norm(np.diff(est, axis=0), axis=1)) * float(fit["scale"]))
    gt_len = float(np.sum(np.linalg.norm(np.diff(gt, axis=0), axis=1)))
    return {
        "ok": True,
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mean": float(np.mean(errors)),
        "max": float(np.max(errors)),
        "median": float(np.median(errors)),
        "scale": float(fit["scale"]),
        "est_length": est_len,
        "gt_length": gt_len,
        "relative_error": (float(np.sqrt(np.mean(errors ** 2)) / gt_len) if gt_len > 1e-9 else float("inf")),
        "aligned_est": aligned,
        "gt": gt,
        "errors": errors,
        "n": int(len(errors)),
    }


def poses_to_xyz(poses: np.ndarray) -> np.ndarray:
    """(N,4,4) 位姿 -> (N,3) 位置。"""
    arr = np.asarray(poses)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        return np.zeros((0, 3))
    return arr[:, :3, 3]
