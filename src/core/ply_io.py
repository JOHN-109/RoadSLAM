"""PLY 读写（供稠密点云显示与导出使用）。

只实现项目里会用到的子集：ASCII / binary_little_endian 顶点属性，
支持 x y z / nx ny nz / red green blue / intensity 等常见字段。
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

_TYPES = {
    "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
    "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
    "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """读取 PLY，返回 (points Nx3 float32, colors Nx3 uint8 或 None)。"""
    path = Path(path)
    with path.open("rb") as fh:
        header_lines: list[str] = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"PLY 头部不完整: {path}")
            text = line.decode("ascii", "replace").strip()
            header_lines.append(text)
            if text == "end_header":
                break

        if header_lines[0] != "ply":
            raise ValueError(f"不是 PLY 文件: {path}")

        fmt = "ascii"
        elements: list[tuple[str, int, list[tuple[str, str]]]] = []
        current: tuple[str, int, list[tuple[str, str]]] | None = None
        for line in header_lines[1:]:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                current = (parts[1], int(parts[2]), [])
                elements.append(current)
            elif parts[0] == "property" and current is not None:
                if parts[1] == "list":
                    # 只支持顶点；遇到面片等其它元素时忽略其 list 属性
                    current[2].append(("list", parts[-1]))
                else:
                    current[2].append((parts[1], parts[2]))

        vertex = next((e for e in elements if e[0] == "vertex"), None)
        if vertex is None:
            raise ValueError(f"PLY 缺少 vertex 元素: {path}")
        _, count, props = vertex
        if any(t == "list" for t, _ in props):
            raise ValueError(f"暂不支持带 list 属性的顶点: {path}")
        names = [name for _, name in props]

        if fmt == "ascii":
            data = np.loadtxt(fh, dtype=np.float64, max_rows=count, ndmin=2)
            xyz = data[:, [names.index(a) for a in ("x", "y", "z")]].astype(np.float32)
            colors = _extract_colors(data, names)
            return xyz, colors

        if fmt not in ("binary_little_endian", "binary_big_endian"):
            raise ValueError(f"不支持的 PLY 格式: {fmt}")

        endian = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([
            (name, endian + _TYPES[typ]) for typ, name in props
        ])
        raw = fh.read(dtype.itemsize * count)
        arr = np.frombuffer(raw, dtype=dtype, count=count)
        xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
        colors = None
        if {"red", "green", "blue"} <= set(names):
            colors = np.stack([arr["red"], arr["green"], arr["blue"]], axis=1)
            colors = np.clip(colors, 0, 255).astype(np.uint8)
        return xyz, colors


def _extract_colors(data: np.ndarray, names: list[str]) -> np.ndarray | None:
    if not {"red", "green", "blue"} <= set(names):
        return None
    idx = [names.index(c) for c in ("red", "green", "blue")]
    rgb = data[:, idx]
    if np.nanmax(rgb) <= 1.001:
        rgb = rgb * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None) -> Path:
    """写二进制小端 PLY（带 rgb），返回写入路径。"""
    path = Path(path)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    n = pts.shape[0]
    has_color = colors is not None and len(colors) == n
    if has_color:
        rgb = np.asarray(colors)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        rgb = rgb.reshape(-1, 3)

    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
              "property float x", "property float y", "property float z"]
    if has_color:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    header.append("end_header")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        if has_color:
            packed = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("red", "u1"), ("green", "u1"), ("blue", "u1")])
            packed["x"], packed["y"], packed["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
            packed["red"], packed["green"], packed["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
            fh.write(packed.tobytes())
        else:
            packed = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
            packed["x"], packed["y"], packed["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
            fh.write(packed.tobytes())
    return path


def downsample(points: np.ndarray, colors: np.ndarray | None,
               max_points: int = 400_000, seed: int = 7
               ) -> tuple[np.ndarray, np.ndarray | None]:
    """随机降采样，只用于显示，不改动磁盘结果。"""
    n = points.shape[0]
    if n <= max_points:
        return points, colors
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_points, replace=False)
    idx.sort()
    return points[idx], (colors[idx] if colors is not None else None)


def bounds(points: np.ndarray) -> dict:
    if points.size == 0:
        return {"min": [0, 0, 0], "max": [0, 0, 0], "extent": [0, 0, 0]}
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    return {"min": lo.tolist(), "max": hi.tolist(),
            "extent": (hi - lo).tolist()}
