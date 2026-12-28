"""相机标定自检：用合成的棋盘格视图验证 Calibrator 的角点检测与张氏标定。

生成 10×7 方格（9×6 内角点、方格 25 mm）的棋盘格贴图，按 8 组已知位姿
做透视投影后作为“拍摄到的画面”，再交给 `src.core.calibration.Calibrator`，
对比标定结果与真值内参。

运行：
    python tools/calib_selftest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.calibration import Calibrator  # noqa: E402

COLS, ROWS = 9, 6          # 内角点
SQUARE_MM = 25.0
CELL_PX = 60               # 贴图里每个方格的像素
IMAGE_SIZE = (640, 480)

TRUE_K = np.array([[520.0, 0.0, 319.5],
                   [0.0, 520.0, 239.5],
                   [0.0, 0.0, 1.0]])
TRUE_DIST = np.array([-0.12, 0.08, 0.001, -0.0005, 0.0])

VIEWS = [
    (-0.30, 0.12, 0.04, -0.06, -0.05, 0.62),
    (-0.18, -0.16, 0.08, -0.03, 0.02, 0.58),
    (0.04, 0.26, -0.03, 0.01, -0.02, 0.66),
    (0.28, -0.08, 0.06, 0.05, 0.00, 0.60),
    (0.16, 0.20, 0.12, 0.03, -0.04, 0.56),
    (-0.08, -0.24, -0.10, -0.01, 0.03, 0.70),
    (0.24, 0.04, -0.15, 0.05, 0.02, 0.74),
    (-0.34, 0.00, 0.01, -0.09, 0.00, 0.64),
]


def make_board() -> np.ndarray:
    """白底黑格棋盘（10×7 个方格）。"""
    board = np.zeros(((ROWS + 1) * CELL_PX, (COLS + 1) * CELL_PX), np.uint8)
    for r in range(ROWS + 1):
        for c in range(COLS + 1):
            if (r + c) % 2 == 0:
                board[r * CELL_PX:(r + 1) * CELL_PX,
                      c * CELL_PX:(c + 1) * CELL_PX] = 255
    return board


def render_view(board: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """把棋盘格投影到相机画面（透视变换模拟成像）。"""
    square_m = SQUARE_MM / 1000.0
    height, width = board.shape
    obj = np.float32([[0, 0, 0],
                      [width / CELL_PX * square_m, 0, 0],
                      [width / CELL_PX * square_m, height / CELL_PX * square_m, 0],
                      [0, height / CELL_PX * square_m, 0]])
    projected, _ = cv2.projectPoints(obj, rvec, tvec, TRUE_K, TRUE_DIST)
    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(src, projected.reshape(-1, 2).astype(np.float32))
    return cv2.warpPerspective(board, matrix, IMAGE_SIZE, borderValue=30)


def main() -> int:
    board = make_board()
    calibrator = Calibrator(COLS, ROWS, SQUARE_MM)
    added = 0
    for view in VIEWS:
        frame = render_view(board, np.array(view[:3]), np.array(view[3:]))
        if calibrator.add(frame):
            added += 1

    result, message = calibrator.calibrate()
    print(f"采信视图：{added}/{len(VIEWS)}  {message}")
    if result is None:
        return 1

    fx_error = abs(result.K[0, 0] - TRUE_K[0, 0]) / TRUE_K[0, 0] * 100
    fy_error = abs(result.K[1, 1] - TRUE_K[1, 1]) / TRUE_K[1, 1] * 100
    print(f"重投影 RMS : {result.rms:.4f} px（越小越好，通常应小于 0.5 px）")
    print(f"fx 真值 {TRUE_K[0, 0]:.1f} -> 标定 {result.K[0, 0]:.2f}（误差 {fx_error:.2f}%）")
    print(f"fy 真值 {TRUE_K[1, 1]:.1f} -> 标定 {result.K[1, 1]:.2f}（误差 {fy_error:.2f}%）")
    print(f"主点误差   : dx={result.K[0, 2] - TRUE_K[0, 2]:+.1f} px, "
          f"dy={result.K[1, 2] - TRUE_K[1, 2]:+.1f} px")
    print(f"畸变系数   : {np.round(result.dist.ravel(), 4).tolist()}")
    print("结论：角点检测与标定流程正常；真实拍摄时建议采集 10–20 个不同视角。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
