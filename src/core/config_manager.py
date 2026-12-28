"""配置管理：读取 / 保存 JSON 配置，并提供项目根目录等路径工具。"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

# ---------------------------------------------------------------- 路径定义
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
SESSIONS_DIR = PROJECT_ROOT / "sessions"
ASSETS_DIR = PROJECT_ROOT / "assets"
CONFIG_FILE = CONFIG_DIR / "app_config.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "app": {
        "name": "RoadSLAM",
        "subtitle": "道路 / 走廊实时稀疏点云与视觉 SLAM",
        "version": "1.0.0",
    },
    "camera": {
        # ESP32 摄像头（MJPEG 流）
        "url": "http://192.168.4.1:81/stream",
        "base_url": "http://192.168.4.1",
        "width": 640,
        "height": 480,
        "jpeg_quality": 60,
        "reconnect_interval": 2.0,
    },
    "slam": {
        "feature_type": "ORB",
        "n_features": 1600,
        "scale_factor": 1.2,
        "n_levels": 8,
        "fast_threshold": 15,
        "match_ratio": 0.80,
        "ransac_reproj": 4.0,
        "min_pnp_inliers": 12,
        "min_init_matches": 60,
        "init_min_parallax": 2.0,
        "triang_min_parallax": 1.2,
        "max_reproj": 3.0,
        "kf_min_gap": 6,
        "kf_trans": 0.10,
        "kf_inlier_ratio": 0.75,
        "local_kf_window": 5,
        "max_points": 80000,
        "process_max_side": 960,
        "grid_enabled": True,
        "grid_resolution": 0.05,
        "loop_closure": True,
        "dyn_filter": True,
        "dyn_max_outliers": 6,
        "dyn_min_obs": 3,
        "kf_max_reproj": 6.0,
    },
    "ui": {
        "point_size": 3.0,
        "snapshot_hz": 5.0,
        "theme": "dark",
        "max_display_points": 120000,
    },
    "record": {
        "dir": "sessions",
        "fps": 15,
        "frame_hz": 12,
        "frame_format": "jpg",
    },
    "sim": {
        "bridge_url": "http://127.0.0.1:8080",
        "stream_url": "http://127.0.0.1:8080/stream",
    },
    "calibration": {
        "file": "config/calibration.json",
        "board_cols": 9,
        "board_rows": 6,
        "square_size": 25.0,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并配置，override 优先。"""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class ConfigManager:
    """配置读写。所有页面共享同一个实例。"""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else CONFIG_FILE
        self.data: Dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        self.load()

    # ------------------------------------------------------------------ IO
    def load(self) -> None:
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.data = _deep_merge(DEFAULT_CONFIG, raw)
            except (OSError, json.JSONDecodeError):
                self.data = copy.deepcopy(DEFAULT_CONFIG)
        else:
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    # -------------------------------------------------------------- access
    def get(self, *keys: str, default: Any = None) -> Any:
        node: Any = self.data
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def set(self, value: Any, *keys: str) -> None:
        if not keys:
            return
        node = self.data
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value

    def section(self, name: str) -> Dict[str, Any]:
        return copy.deepcopy(self.data.get(name, {}))

    def reset(self) -> None:
        """恢复默认配置（不自动保存，由调用方决定）。"""
        self.data = copy.deepcopy(DEFAULT_CONFIG)

    # -------------------------------------------------------------- paths
    def resolve(self, relative: str) -> Path:
        p = Path(relative)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def sessions_dir(self) -> Path:
        d = self.resolve(self.get("record", "dir", default="sessions"))
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def calibration_file(self) -> Path:
        return self.resolve(self.get("calibration", "file", default="config/calibration.json"))
