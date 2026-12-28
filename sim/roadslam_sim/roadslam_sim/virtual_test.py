"""虚拟机内一次性虚拟测试（不需要 Windows 程序、不需要实时视频）。

流程：仿真启动 → 小车沿走廊自动巡检并录像（/camera/image_raw）→
用与 Windows 程序同一套稀疏 SLAM 引擎处理录像 → 与 Gazebo 真值 /ground_truth/odom
做 Sim(3) 对齐算 ATE → 输出报告、点云 PLY、轨迹文件。

用法（仿真已启动、小车已生成时）：
    ros2 run roadslam_sim virtual_test
或一键（含启动 Gazebo）：
    ros2 launch roadslam_sim virtual_test.launch.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from . import offline_eval
from .metrics import compute_ate, poses_to_xyz
from .ply_io import write_ply
from .slam_engine import SlamEngine, SlamParams

CAMERA_HFOV = 1.047  # 与 urdf 一致


def _to_bgr(msg: Image) -> Optional[np.ndarray]:
    """把 sensor_msgs/Image 转成 BGR uint8，不依赖 cv_bridge。"""
    enc = (msg.encoding or "").lower()
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    channels = 1 if enc in ("mono8", "8uc1") else (4 if enc in ("rgba8", "bgra8", "8uc4") else 3)
    dtype = np.uint8
    if enc in ("mono16", "16uc1"):
        dtype, channels = np.uint16, 1
    buf = np.frombuffer(msg.data, dtype=dtype)
    step = int(msg.step) if msg.step else w * channels * buf.itemsize
    row = step // buf.itemsize
    if row < w * channels:
        return None
    buf = buf[: row * h].reshape(h, row)[:, : w * channels].reshape(h, w, channels)
    img = buf.astype(np.uint8) if dtype != np.uint8 else buf.copy()
    if enc in ("rgb8", "8uc3"):
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif enc in ("rgba8", "8uc4"):
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif enc in ("bgra8",):
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif channels == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _quat_from_pose(T: np.ndarray):
    R = T[:3, :3]
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return x, y, z, w


class VirtualTest(Node):
    def __init__(self) -> None:
        super().__init__("virtual_test")

        def param(name: str, default):
            return self.declare_parameter(name, default).value

        out_param = str(param("out_dir", ""))
        self.duration = float(param("duration", 60.0))
        self.speed = float(param("speed", 0.20))
        self.capture_hz = float(param("capture_hz", 10.0))
        self.x_target = float(param("x_target", 12.0))
        self.wait_timeout = float(param("wait_timeout", 120.0))
        self.route = str(param("route", "straight")).strip().lower()

        base = Path(out_param) if out_param else Path.home() / "roadslam_virtual_test"
        self.out_dir = base / time.strftime("%Y%m%d_%H%M%S")
        self.frames_dir = self.out_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)

        self.image_topic = str(param("image_topic", "/camera/image_raw"))
        self._last_discover = 0.0
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self._image_sub = self.create_subscription(
            Image, self.image_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/ground_truth/odom", self._on_odom, 20)
        self.create_timer(0.05, self._on_timer)

        self.latest_odom: Optional[tuple[float, float, float]] = None
        self.gt: list[list[float]] = []            # [t, x, y, yaw]
        self.frame_times: list[float] = []
        self.frame_files: list[Path] = []
        self.image_size: Optional[tuple[int, int]] = None
        self.last_capture = -1e9
        self.last_gt = -1e9
        self.got_image = False
        self.logged_wait = 0.0
        self.born = time.time()
        self.phase = "wait"                       # wait → still → driving → done
        self.phase_time = self.born
        self.started = False
        self.reversing = False
        self._lin_cmd = 0.0
        self._last_tick = None
        self.slam_result: dict = {}
        self.compare: dict = {}

        self.finished = False
        self.report: dict = {}
        self.get_logger().info(f"虚拟测试输出目录：{self.out_dir}")

    # ------------------------------------------------------------ 回调
    def _on_image(self, msg: Image) -> None:
        self.got_image = True
        if self.phase != "driving":
            return
        now = time.time()
        if now - self.last_capture < 1.0 / max(1.0, self.capture_hz):
            return
        bgr = _to_bgr(msg)
        if bgr is None:
            return
        if self.image_size is None:
            self.image_size = (bgr.shape[1], bgr.shape[0])
        idx = len(self.frame_times)
        path = self.frames_dir / f"frame_{idx:05d}.jpg"
        if cv2.imwrite(str(path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
            self.frame_times.append(now)
            self.frame_files.append(path)
            self.last_capture = now

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        yaw = _yaw_from_quat(msg.pose.pose.orientation)
        self.latest_odom = (float(p.x), float(p.y), yaw)
        now = time.time()
        if now - self.last_gt >= 0.1:
            self.last_gt = now
            self.gt.append([now, float(p.x), float(p.y), yaw])

    # ------------------------------------------------------------ 控制
    def _publish(self, linear: float, angular: float = 0.0) -> None:
        # 线速度坡度限制（加速度上限 0.35 m/s²）：突然正反转会让轻质小车
        # 前倾翘头，相机朝下看不到走廊，跟踪随即丢失。
        import time as _time
        now = _time.time()
        dt = 0.05 if self._last_tick is None else min(0.2, max(0.0, now - self._last_tick))
        self._last_tick = now
        delta = max(-0.22 * dt, min(0.22 * dt, float(linear) - self._lin_cmd))
        self._lin_cmd = self._lin_cmd + delta
        twist = Twist()
        twist.linear.x = float(self._lin_cmd)
        twist.angular.z = float(angular)
        self.pub.publish(twist)

    def _on_timer(self) -> None:
        if self.finished:
            return
        now = time.time()

        if self.phase == "wait":
            if now - self.born > self.wait_timeout:
                if self.latest_odom is None and not self.got_image:
                    reason = "等待相机图像和真值话题超时（检查 Gazebo 是否正常启动）"
                elif self.latest_odom is None:
                    reason = "有相机图像但等不到真值话题 /ground_truth/odom（检查 libgazebo_ros_p3d 插件）"
                else:
                    reason = ("真值话题正常但等不到相机图像 /camera/image_raw"
                              "（相机 sensor 是否被 URDF→SDF 合并掉，或 libgazebo_ros_camera 加载失败）")
                self._finish(reason)
                return
            if self.latest_odom is None or not self.got_image:
                self._publish(0.0, 0.0)
                if not self.got_image and now - self._last_discover > 1.0:
                    self._last_discover = now
                    self._discover_image_topic()
                if now - self.logged_wait >= 10.0:
                    self.logged_wait = now
                    pubs = self.count_publishers(self.image_topic)
                    self.get_logger().info(
                        f"等待中 {now - self.born:4.0f}s：真值={'就绪' if self.latest_odom is not None else '未收到'}"
                        f"，相机图像={'已收到' if self.got_image else '未收到'}"
                        f"（{self.image_topic} 发布者 {pubs} 个）")
                return
            self.phase = "still"
            self.phase_time = now
            self.get_logger().info("相机与真值话题就绪，1 秒后开始巡检")
            return

        if self.phase == "still":
            self._publish(0.0, 0.0)
            if now - self.phase_time >= 1.0:
                self.phase = "driving"
                self.phase_time = now
                self.get_logger().info(
                    f"开始自动巡检：目标 x={self.x_target:.1f} m，最长 {self.duration:.0f} s，速度 {self.speed:.2f} m/s")
            return

        if self.phase == "driving":
            x, y, yaw = self.latest_odom or (0.0, 0.0, 0.0)
            t = now - self.phase_time
            loop_route = self.route == "loop"
            if loop_route and not self.reversing and x >= self.x_target:
                self.reversing = True
                self.get_logger().info(
                    f"到达终点 x={x:.2f} m，开始倒退返回起点（制造重复观测，触发回环）")
            if loop_route:
                done = t >= self.duration or (self.reversing and x <= 0.9)
            else:
                done = t >= self.duration or x >= self.x_target
            if done:
                self._publish(0.0, 0.0)
                self.get_logger().info(f"巡检结束：t={t:.1f}s x={x:.2f}m，采集 {len(self.frame_times)} 帧")
                self._finish()
                return
            if loop_route and self.reversing:
                # 倒车返回：车头朝向保持与前进时一致（相机继续朝前看，
                # 便于重新观测去程场景触发回环）；角速度上限收紧，避免
                # 低速渲染下帧间转角过大导致跟踪丢失。
                desired = 0.12 * math.sin(2.0 * math.pi * t / 9.0)
                err = math.atan2(math.sin(desired - yaw), math.cos(desired - yaw))
                # 倒车时横向误差的符号与前进相反（y_dot = v * yaw，v<0）
                ang = max(-0.45, min(0.45, 1.1 * err + 0.55 * y))
                lin = -self.speed * max(0.25, math.cos(err))
            else:
                desired = 0.18 * math.sin(2.0 * math.pi * t / 9.0)
                err = math.atan2(math.sin(desired - yaw), math.cos(desired - yaw))
                ang = max(-0.45, min(0.45, 1.1 * err - 0.55 * y))
                lin = self.speed * max(0.25, math.cos(err))
            self._publish(lin, ang)
            if int(t) % 5 == 0 and int(t * 20) % 20 == 0:
                self.get_logger().info(
                    f"t={t:5.1f}s  x={x:5.2f} m  y={y:5.2f} m  yaw={yaw:5.2f} rad  帧数={len(self.frame_times)}")

    # ------------------------------------------------------------ 收尾
    def _finish(self, fail_reason: str = "") -> None:
        if self.finished:
            return
        if not fail_reason and len(self.frame_files) < 8:
            fail_reason = (f"采集帧数过少（{len(self.frame_files)} 帧），请检查 /camera/image_raw "
                           f"是否在出图，或适当增大 duration")
        self.finished = True
        self.phase = "done"
        for _ in range(5):
            self._publish(0.0, 0.0)
        try:
            self._render_report(fail_reason)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"写报告失败：{exc}")
            (self.out_dir / "report.md").write_text(
                f"# 虚拟测试报告\n\n写报告时出错：{exc}\n", encoding="utf-8")
        self.get_logger().info(f"报告目录：{self.out_dir}")

    def _render_report(self, fail_reason: str = "") -> None:
        frames = self.frame_files
        gt_arr = np.asarray(self.gt, dtype=np.float64) if self.gt else np.zeros((0, 4), np.float64)
        if gt_arr.shape[0]:
            lines = ["t,x,y,yaw"] + [f"{r[0]:.6f},{r[1]:.4f},{r[2]:.4f},{r[3]:.4f}" for r in gt_arr]
            (self.out_dir / "gt.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

        full: dict = {}
        compare_summary: dict = {}
        ate: dict = {}
        ate_plain: dict = {}
        status_count: dict[str, int] = {"init": 0, "tracking": 0, "lost": 0}
        reproj = 0.0
        keyframes = 0
        points = 0
        t0 = self.frame_times[0] if self.frame_times else 0.0

        if not fail_reason and len(frames) >= 8:
            w, h = self.image_size or (640, 480)
            K = offline_eval.intrinsics(w, h, CAMERA_HFOV)
            times = list(self.frame_times)
            self.get_logger().info(
                f"开始处理 {len(frames)} 帧（稀疏 SLAM + 回环检测 + 动态剔除 + 占用栅格）……")
            full = offline_eval.run_slam(
                frames, times, K, (w, h), offline_eval.make_params(),
                gt_poses=gt_arr, log=lambda msg: self.get_logger().info(str(msg)))
            self.get_logger().info(
                f"SLAM 引擎版本：{full.get('engine_version', 'unknown')}（若不是最新版本，说明拷贝/重新 colcon build 未生效）")
            self.slam_result = full
            status_count = full.get("status") or status_count
            reproj = float(full.get("reproj", 0.0))
            keyframes = int(full.get("keyframes", 0))
            points = int(full.get("points", 0))
            if full.get("cloud_pts") is not None and len(full.get("cloud_pts")):
                write_ply(self.out_dir / "cloud.ply", full["cloud_pts"], full.get("cloud_cols"))
            if full.get("grid_image") is not None:
                cv2.imwrite(str(self.out_dir / "occupancy.png"), full["grid_image"])
            est_poses = np.asarray(full.get("est_xyz"), np.float64)
            est_times = np.asarray(full.get("times"), np.float64)
            poses = full.get("poses")
            if poses is not None and len(poses):
                tlines = []
                for tt, T in zip(est_times, poses):
                    Tm = np.asarray(T, dtype=np.float64)
                    xq, yq, zq, wq = _quat_from_pose(Tm)
                    tlines.append(f"{tt:.6f} {Tm[0, 3]:.6f} {Tm[1, 3]:.6f} {Tm[2, 3]:.6f} "
                                  f"{xq:.6f} {yq:.6f} {zq:.6f} {wq:.6f}")
                (self.out_dir / "trajectory_tum.txt").write_text(
                    "\n".join(tlines) + "\n", encoding="utf-8")
            if len(est_poses) >= 4 and gt_arr.shape[0] >= 4:
                ate = offline_eval.eval_ate(est_poses, est_times, t0, gt_arr)
                ate_plain = {k: v for k, v in ate.items() if k not in ("aligned_est", "gt")}
                if ate:
                    self._draw_topview(
                        np.asarray(ate.get("aligned_est", est_poses), np.float64),
                        np.asarray(ate.get("gt", np.zeros((0, 3))), np.float64),
                        self.out_dir / "topview.png")
            if len(frames) >= 8:
                self.get_logger().info("开始对照评估（全部开启 / 关闭回环 / 关闭动态剔除）……")
                comp = offline_eval.compare_configs(
                    frames, times, K, (w, h), gt_arr,
                    log=lambda msg: self.get_logger().info(str(msg)))
                compare_summary = {
                    k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                    for k, v in comp.items()}
                self.compare = compare_summary
                (self.out_dir / "compare.json").write_text(
                    json.dumps(compare_summary, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")

        grid_stats = full.get("grid_stats") or {}
        self.report = {
            "ok": not fail_reason,
            "fail_reason": fail_reason,
            "out_dir": str(self.out_dir),
            "route": self.route,
            "frames": len(frames),
            "image_size": list(self.image_size or []),
            "duration_drive_s": self.duration,
            "speed": self.speed,
            "slam_status": status_count,
            "keyframes": keyframes,
            "map_points": points,
            "mean_reproj_px": reproj,
            "loops": int(full.get("loops", 0)),
            "engine_version": str(full.get("engine_version", "unknown")),
            "loop_events": full.get("loop_events", []),
            "removed_dynamic": int(full.get("removed_dynamic", 0)),
            "relocations": int(full.get("relocations", 0)),
            "grid": grid_stats,
            "ate": ate_plain,
            "compare": compare_summary,
            "gt_points": int(gt_arr.shape[0]),
            "diagnostics": self._diagnostics(),
        }
        (self.out_dir / "report.json").write_text(
            json.dumps(self.report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

        lines = ["# 虚拟测试报告", "",
                 f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
                 f"- 仿真场景：`corridor.world`（Gazebo Classic 11）",
                 f"- 巡检路线：{'往返（触发回环）' if self.route == 'loop' else '单程直线'}",
                 f"- 采集帧数：{len(frames)}（{self.capture_hz:.0f} 帧/秒）",
                 f"- 控制：至多 {self.duration:.0f} 秒 / {self.x_target:.1f} 米，速度 {self.speed:.2f} m/s",
                 f"- SLAM：初始化 {status_count.get('init', 0)} 帧，跟踪 {status_count.get('tracking', 0)} 帧，丢失 {status_count.get('lost', 0)} 帧",
                 f"- 关键帧：{keyframes}，地图点：{points}，平均重投影误差：{reproj:.2f} px",
                 f"- 回环：{int(full.get('loops', 0))} 次，重定位：{int(full.get('relocations', 0))} 次，"
                 f"剔除动态点：{int(full.get('removed_dynamic', 0))} 个"]
        if grid_stats:
            res = float(grid_stats.get("resolution", 0.05) or 0.05)
            extent = grid_stats.get("extent") or [0, 0]
            lines += [f"- 占用栅格：已知 {int(grid_stats.get('known_cells', 0))} 格"
                      f"（自由 {int(grid_stats.get('free_cells', 0))} / 占用 {int(grid_stats.get('occupied_cells', 0))}），"
                      f"覆盖率 {float(grid_stats.get('coverage', 0.0)) * 100:.1f}%，"
                      f"范围 {float(extent[0]):.1f} × {float(extent[1]):.1f}（SLAM 单位）"]
        if fail_reason:
            lines += ["", f"**失败原因**：{fail_reason}"]
            diag = self.report.get("diagnostics", {})
            if diag:
                lines += ["", "## 诊断", "",
                          f"- 真值已收到：{diag.get('got_odom')}，相机图像已收到：{diag.get('got_image')}",
                          f"- 当前 ROS 话题：{', '.join(diag.get('topics', [])) or '（无）'}"]
        if ate_plain:
            lines += ["", "## 轨迹精度（Sim(3) 对齐后）", "",
                      f"- ATE RMSE：{ate_plain.get('rmse', 0):.4f}（相对轨迹长度 {float(ate_plain.get('relative_error', 0)) * 100:.2f}%）",
                      f"- 平均：{ate_plain.get('mean', 0):.4f}，最大：{ate_plain.get('max', 0):.4f}",
                      f"- 估计轨迹长度：{ate_plain.get('est_length', 0):.2f}，真值轨迹长度：{ate_plain.get('gt_length', 0):.2f}",
                      f"- 尺度修正因子：{ate_plain.get('scale', 0):.4f}"]
        if compare_summary:
            lines += ["", "## 三项辅助功能对照（同一批帧）", "",
                      "| 配置 | ATE 相对误差 | 回环次数 | 剔除动态点 | 地图点 | 重投影(px) | 用时(s) |",
                      "| --- | --- | --- | --- | --- | --- | --- |"]
            for key in ("full", "no_loop", "no_dyn"):
                item = compare_summary.get(key)
                if not item:
                    continue
                rel = item.get("ate", {}).get("relative_error", 0.0) or 0.0
                lines.append(
                    f"| {item.get('label', key)} | {float(rel) * 100:.2f}% | {item.get('loops', 0)} | "
                    f"{item.get('removed_dynamic', 0)} | {item.get('points', 0)} | "
                    f"{float(item.get('mean_reproj_px', 0.0)):.2f} | {item.get('elapsed_s', 0)} |")
        lines += ["", "## 文件", "",
                  "- `cloud.ply` 稀疏点云",
                  "- `occupancy.png` 二维占用栅格地图（可通行 / 障碍 / 轨迹 / 覆盖率）",
                  "- `trajectory_tum.txt` 估计轨迹（TUM 格式）",
                  "- `gt.csv` 真值轨迹",
                  "- `topview.png` 俯视对比图（青色估计 / 绿色真值）",
                  "- `compare.json` 三项辅助功能开关对照数据",
                  "- `frames/` 采集的原始帧",
                  "- `report.json` 本报告数据"]
        (self.out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _discover_image_topic(self) -> None:
        """配置的图像话题没有发布者时，自动改订阅任意 *image_raw 话题。"""
        try:
            if self.count_publishers(self.image_topic) > 0:
                return
            candidates = [
                name for name, types in self.get_topic_names_and_types()
                if "sensor_msgs/msg/Image" in types
                and name.endswith("image_raw")
                and self.count_publishers(name) > 0
            ]
        except Exception:  # noqa: BLE001
            return
        if not candidates:
            return
        topic = sorted(candidates)[0]
        self.get_logger().info(
            f"图像话题 {self.image_topic} 无发布者，自动改订阅 {topic}")
        try:
            self.destroy_subscription(self._image_sub)
        except Exception:  # noqa: BLE001
            pass
        self.image_topic = topic
        self._image_sub = self.create_subscription(
            Image, topic, self._on_image, qos_profile_sensor_data)

    def _diagnostics(self) -> dict:
        try:
            topics = sorted({name for name, _ in self.get_topic_names_and_types()})
        except Exception:  # noqa: BLE001
            topics = []
        return {
            "got_odom": self.latest_odom is not None,
            "got_image": bool(self.got_image),
            "image_topic": self.image_topic,
            "camera_publishers": int(self.count_publishers(self.image_topic)),
            "topics": topics,
        }

    @staticmethod
    def _draw_topview(est: np.ndarray, gt: np.ndarray, path: Path) -> None:
        canvas = np.full((700, 1000, 3), 255, np.uint8)
        all_pts = np.vstack([est[:, :2], gt[:, :2]])
        lo = all_pts.min(axis=0)
        hi = all_pts.max(axis=0)
        span = np.maximum(hi - lo, 1e-3)
        scale = min((canvas.shape[1] - 80) / span[0], (canvas.shape[0] - 80) / span[1])
        offset = np.array([40.0, 40.0]) + ((canvas.shape[1] - 80, canvas.shape[0] - 80) - span * scale) / 2.0

        def to_px(p):
            q = (p[:, :2] - lo) * scale + offset
            return np.stack([q[:, 0], canvas.shape[0] - q[:, 1]], axis=1).astype(np.int32)

        cv2.polylines(canvas, [to_px(gt)], False, (60, 180, 60), 3, cv2.LINE_AA)
        cv2.polylines(canvas, [to_px(est)], False, (200, 190, 20), 3, cv2.LINE_AA)
        cv2.putText(canvas, "green = ground truth, cyan = SLAM estimate", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
        cv2.imwrite(str(path), canvas)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VirtualTest()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node._publish(0.0, 0.0)
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
