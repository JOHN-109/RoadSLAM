# RoadSLAM

**低成本单目视觉 SLAM 与稠密三维重建系统** —— 课程设计

> 单目相机 / 本地视频 / Gazebo 仿真输入 → ORB 特征与本质矩阵初始化 → PnP 位姿跟踪 → 关键帧三角化 → 实时稀疏点云与轨迹；同一次录制接着走 COLMAP 离线管线，输出**稠密彩色点云 PLY**。配套 PySide6 五页界面，以及 ROS2 Humble + Gazebo Classic 11 走廊仿真包；并提供二维占用栅格地图、回环检测与重定位、动态点剔除三项辅助功能。

- **GitHub 仓库**：<https://github.com/JOHN-109/RoadSLAM>
- **实测数据与视频**：[results/](results/) · [videos/](videos/)

---

## 实测结果（均为真实运行，仓库 `results/` 可核对）

### 稠密重建（Windows 11 + RTX 4060 Laptop 8 GB，COLMAP 4.2.1 CUDA）

| 数据 | 输入 | 抽帧 | 稀疏点云 | 稠密点云 `fused.ply` | 耗时 | 模式 |
| --- | --- | --- | --- | --- | --- | --- |
| 视频 1 | 1080×1920 竖屏 71.4 s / 2139 帧 | 214 帧 | 37,912 点 | **1,273,488 点**（32.8 MB） | ≈20 min | photometric |
| 视频 2 | 1080×1920 竖屏 74.4 s / 2230 帧 | 205 帧 | 31,263 点 | **896,104 点**（23.1 MB） | 54.3 min（含几何一致性校验） | geometric |
| 同一段 74 s 视频复测 | 本地视频 1× | 300 帧 | 29,294 点 | **1,411,393 点**（37.8 MB） | 33.5 min | photometric |
| 合成走廊 | 30 帧 | 30 帧 | 3,378 点 | **111,701 点** | 5.4 min | — |

两段真实走廊视频同时作为仓库 `videos/` 中的 720p 视频提供（由原始 1080×1920 录像转码）；`results/dense_video1_photometric/` 与 `results/dense_video2_geometric/` 保留了真实稠密点云与多视角预览图、`recon.log`。

### 实时建图与三项辅助功能

- 实时引擎约 1008 行纯 Python（ORB 1600 特征、PnP RANSAC、匀速模型、关键帧三角化、局部地图）：74 s 走廊视频在 960 长边下 **30.0 fps**、**9,708 点 / 52 关键帧**（界面截图时刻）、重投影误差 **1.78 px**；全天候回归 2,217 帧跟踪 / 0 丢失。
- **占用栅格地图**（负责人：赵晴晴）：0.05 m 分辨率、log-odds 增量更新（int8 −12…20），射线清除 + 关键帧触发 + 回环后重建；实时界面覆盖率 18.4%（10,168 点），虚拟机单程 114113 覆盖率 11.0%（4,910 已知格）。
- **回环检测与重定位**（负责人：赵晴晴）：检测间隔 ≥12、PnP ≥25 内点、SE(3) 约束修正；合成走廊 4 趟（480 帧）ATE **1.08% vs 关闭 1.74%**，单趟 1.58% vs 2.19%；虚拟机 121740 往返触发回环 1 次。
- **动态点剔除**（负责人：赵晴晴）：健康度门控 + 连续离群计数（`dyn_max_outliers=6`、`dyn_min_obs=3`）后物理删除；同一批虚拟机 114113 帧：全开 **ATE 0.30%**，关闭动态剔除 **27.61%**（重投影 8.74 → 1.58 px），剔除 317 个动态地图点。

### 仿真与真值评估（Ubuntu 22.04 + ROS2 Humble + Gazebo Classic 11，VirtualBox）

| 测试目录 | 路线 / 帧数 | SLAM 状态 | ATE RMSE | 相对误差 | 备注 |
| --- | --- | --- | --- | --- | --- |
| 20261219_123446 | 单程 / 85 帧 | init 23 · track 59 · lost 3，11 KF，2,325 点 | 0.0300 | **0.37%** | 旧参数，重投影 1.61 px |
| 20261227_114113 | 单程 / 114 帧 | init 21 · track 93 · lost 0，17 KF，3,704 点 | 0.0277 | **0.30%** | 动态剔除 317；关闭后 27.61% |
| 20261227_121740 | 往返 / 150 帧 | r3 结果 → 本机 r4 同帧重放 | — | r3 14.19% → **r4 0.57%** | 单帧跳变 + 回环插值修复 |
| 20261227_120543 | 往返 / 136 帧 | r3 | — | VM 10.83% → 本机同帧 **0.35%** | VM 内引擎副本未更新 |

虚拟机三次测试的 `report.md/json`、`compare.json`、`gt.csv`、`trajectory_tum.txt`、`topview.png`、`occupancy.png`、`cloud.ply` 与全部抽帧 JPEG 保存在 `results/virtual_box/`；另有一份本地合成虚拟测试 `results/virtual_test_20261219/`。

> 所有结果均由本机或虚拟机真实运行产生，`fused.ply` 的顶点数为 1,273,488 / 896,104，可在 `results/` 中直接核对。

---

## 界面截图

| 实时建图（30 fps） | 占用栅格地图 |
| --- | --- |
| ![实时建图](results/screenshots/fig03_live_tracking.png) | ![占用栅格](results/screenshots/fig04_live_grid.png) |

| 稠密点云视图 | 记录回放 |
| --- | --- |
| ![稠密视图](results/screenshots/fig05_live_dense.png) | ![记录回放](results/screenshots/fig07_replay.png) |

更多截图见 `results/screenshots/`。

## 视频

- [video1_corridor_raw_720p.mp4](videos/video1_corridor_raw_720p.mp4) —— 视频 1 原始走廊录像（1080×1920 → 720×1280，H.264）
- [video2_corridor_raw_720p.mp4](videos/video2_corridor_raw_720p.mp4) —— 视频 2 原始走廊录像（1080×1920 → 720×1280，H.264）
- [session_live_720p.mp4](videos/session_live_720p.mp4) —— 程序「录制」实际生成的会话视频（`sessions/session_20261227_124231/video.avi` 转码）

原始 1080p 录像与完整录制帧体积较大（单文件 150 MB 以上），未直接入仓；已作为 [Release v1.0](https://github.com/JOHN-109/RoadSLAM/releases/tag/v1.0) 附件提供，包含 `VID_20261209_111543_video1_1080p.mp4`、`VID_20261209_170954_video2_1080p.mp4` 与 `session_20261227_124231_video.avi`。仓库中的 720p 版本为同一段真实视频的直接转码。

## 快速开始

> 本仓库**不含** `.venv`（Python 虚拟环境）和 `.tools`（COLMAP），首次使用需自行安装一次。

1. 安装 Python 3.10–3.13，在仓库目录创建虚拟环境并安装依赖：

   ```powershell
   cd <仓库目录>
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt `
       -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60
   ```

2. 启动：

   ```powershell
   .\.venv\Scripts\python.exe AppMain.py
   ```

   或直接进入建图页并自动连接摄像头：

   ```powershell
   .\.venv\Scripts\python.exe AppMain.py --page live --autostart
   ```

3. `config/app_config.json` 中的 `camera.url` 默认是示例地址 `http://192.168.4.1:81/stream`。没有 ESP32 相机时，可在「设置 → 摄像头连接」填自己的地址，或在「建图与重建」页把数据源切换为**本地视频**。
4. 要做**稠密重建**再安装 COLMAP：把 `colmap-x64-windows-cuda.zip` 解压到 `<仓库目录>\.tools\colmap`，并在设置页或 `config/app_config.json` 中填写 `colmap.exe` 的实际路径。只做稀疏建图可以不装。
5. 首次启动异常写入 `logs/error.log`；`sessions/` 会自动创建。

### 一条流程：稀疏 → 稠密

1. 「建图与重建」页数据源选 **ESP32 摄像头** 或 **本地视频**（选视频后点“连接”加载、点“开始建图”按实时速度播放）；勾选 **存原始帧**，点 **录制**，再点 **开始建图**；
2. 右侧实时显示稀疏点云与轨迹；走完点 **停止录制**、**停止建图**；
3. 点 **生成稠密点云**，等 COLMAP 跑完（房间几分钟，走廊 20–50 分钟），右侧切换成稠密点云，点 **另存 PLY** 导出。

### 没有 Ubuntu / 没有摄像头时

```powershell
# 1) SLAM 精度自检（4.2 m 合成走廊，ATE RMSE 0.0303 ≈ 0.71%）
.\.venv\Scripts\python.exe tools\synthetic_corridor.py --selftest --frames 110

# 2) 渲染演示视频，之后在「记录回放」页加载重建
.\.venv\Scripts\python.exe tools\synthetic_corridor.py --frames 150 --out sessions/synthetic_corridor.avi

# 3) COLMAP 端到端自检（只跑合成视频）
.\.venv\Scripts\python.exe tools\recon_selftest.py

# 4) 没有 ROS2 时，用本地模拟桥接联调「仿真测试」页
.\.venv\Scripts\python.exe tools\mock_bridge.py --port 8099
```

## 功能

- **建图与重建**：实时画面 + 三维稀疏点云 / 轨迹 / 关键帧 / 视锥；停止录制后一键跑 COLMAP；稀疏 / 栅格 / 稠密视图切换与 PLY 导出。
- **三项辅助功能**：占用栅格地图、回环检测与重定位、动态点剔除；设置页可开关，界面状态条实时展示回环 / 重定位 / 动态剔除计数与栅格覆盖率。
- **仿真测试**：连接 Gazebo 桥接、遥控巡检、真值对比与 ATE 导出（`sim/roadslam_sim`）。
- **记录回放**：AVI 回放离线重建、多次调参。
- **数据导出**：`cloud.ply`、`fused.ply`、TUM `trajectory.txt`、`trajectory.csv`、`map.npz`。
- **设置**：摄像头、SLAM 参数、显示、录制、仿真地址。
- 相机标定模块保留在 `src/pages/page_calib.py`，界面默认隐藏（用近似内参即可）。

## 快捷键

`空格` 开始/停止建图 · `Ctrl+1…5` 切换页面 · `Ctrl+O` 打开录像 · `F1` 帮助 · `F11` 全屏

## 目录结构

```
AppMain.py                   程序入口
src/core/                    算法与服务（SLAM 引擎、占用栅格、COLMAP 管线、MJPEG、标定、指标、导出）
src/pages/                   页面（建图与重建、仿真、回放、设置；标定/独立重建页保留未挂载）
src/widgets/                 三维点云、视频视图、通用控件
sim/roadslam_sim/            ROS2 + Gazebo 仿真包（worlds / urdf / launch / virtual_test / offline_eval）
tools/                       合成走廊、COLMAP 自检、标定自检、模拟桥接、点云渲染
assets/                      界面主题 style.qss
config/                      app_config.json（示例配置）
results/                     实测结果（稠密点云、虚拟机测试数据、截图）
videos/                      走廊视频（720p H.264）
```
