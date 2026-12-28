"""端到端验证 COLMAP 管线：合成走廊视频 -> 抽帧 -> SfM -> MVS -> fused.ply"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.reconstruction import (  # noqa: E402
    ReconstructionPipeline,
    extract_frames,
    find_colmap,
    colmap_version,
)

VIDEO = r"D:\SLAM\sessions\synthetic_corridor.avi"
WORK = Path(r"D:\SLAM\.tmp\recon_run1")


def main() -> int:
    exe = find_colmap()
    print("colmap:", exe)
    if not exe:
        print("未找到 COLMAP")
        return 1
    print("version:", colmap_version(exe))

    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    frames = extract_frames(
        VIDEO, WORK / "images", target_fps=3.0, max_frames=120, log=print
    )
    print("extract:", json.dumps(frames, ensure_ascii=False))
    if not frames.get("ok"):
        return 2

    pipe = ReconstructionPipeline(WORK / "colmap", colmap=exe, log=print)
    res = pipe.run(frames["dir"])
    print("result:", json.dumps(res, ensure_ascii=False, default=str))
    print("elapsed: %.1f s" % (time.time() - t0))
    return 0 if res.get("ok") else 3


if __name__ == "__main__":
    raise SystemExit(main())
