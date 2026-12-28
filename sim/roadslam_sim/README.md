# roadslam_sim —— RoadSLAM 课设仿真包

Gazebo Classic 11 + ROS 2 Humble 的走廊仿真环境，配合 Windows 端
`RoadSLAM` 桌面程序使用。仿真包本身做三件事：

1. 生成一条 24 m 长、带门 / 海报 / 长椅 / 顶灯的室内走廊（有纹理，ORB 能提特征）；
2. 生成一辆带 640×480 单目相机的两轮差速小车，可用键盘/网页/Windows 界面遥控；
3. 运行 `sim_bridge`，把相机画面转成 **MJPEG HTTP 流**，把遥控指令转成 `/cmd_vel`，
   并把 Gazebo 真值位姿通过 `/gt` 暴露出来，供 Windows 程序做轨迹精度（ATE）对比。

---

## 一、环境要求

| 项目 | 版本 |
| --- | --- |
| 操作系统 | Ubuntu 22.04（虚拟机或双系统） |
| ROS 2 | Humble Hawksbill |
| 仿真器 | Gazebo Classic 11（`gazebo` 命令） |
| Python | 3.10（系统自带） |

安装依赖（一次即可）：

```bash
sudo apt update
sudo apt install -y ros-humble-desktop ros-humble-gazebo-ros-pkgs \
                    ros-humble-xacro python3-opencv python3-numpy
```

> 如果已经装过 `ros-humble-desktop`，只需补装 `ros-humble-gazebo-ros-pkgs` 和 `python3-opencv`。

---

## 二、编译

把整个 `roadslam_sim` 文件夹拷进虚拟机的 ROS 2 工作空间：

```bash
mkdir -p ~/ros2_ws/src
cp -r /path/to/roadslam_sim ~/ros2_ws/src/
cd ~/ros2_ws
colcon build --packages-select roadslam_sim --symlink-install
source install/setup.bash
```

`--symlink-install` 的好处是：之后修改 world / urdf / 贴图，不用重新编译。

---

## 三、运行

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch roadslam_sim corridor_sim.launch.py
```

几秒后应当看到：

- 终端打印 `sim_bridge 已启动：图像 /camera/image_raw → http://0.0.0.0:8080/stream`、
  `spawn_entity: Successfully spawned corridor_bot`；
- 浏览器打开 `http://localhost:8080/` 能看到小车第一视角画面，并可用 W/A/S/D 遥控；
- **默认不打开 Gazebo 图形窗口（`gui:=false`）**：虚拟机里的 gzclient 很容易崩在
  `boost::shared_ptr<Camera>::operator-> ... "px != 0"`，而画面通过 MJPEG 已经能在浏览器 /
  Windows 程序里看到，不需要 gzclient。本机有 3D 加速时想看着 Gazebo 跑，加 `gui:=true`。

常用参数：

```bash
# 打开 Gazebo 图形窗口（本机有 3D 加速时）
ros2 launch roadslam_sim corridor_sim.launch.py gui:=true

# 关闭强制软件渲染（有真显卡时更快；虚拟机保持默认 true 即可）
ros2 launch roadslam_sim corridor_sim.launch.py software_gl:=false

# 只启动仿真，不启动桥接（想手动运行 sim_bridge 时）
ros2 launch roadslam_sim corridor_sim.launch.py bridge:=false

# 改 HTTP 端口
ros2 launch roadslam_sim corridor_sim.launch.py port:=9090

# 单独运行桥接（仿真已启动的情况下）
ros2 run roadslam_sim sim_bridge --ros-args -p port:=8080
```

> **对比旧包**：本版修正了两处虚拟机实测暴露的问题——① `libgazebo_ros_p3d.so` 的
> `body_name` 由 `base_link` 改为 `base_footprint`（URDF→SDF 合并 fixed 关节后
> `base_link` 不再是独立 link，原写法报 `body_name: base_link does not exist` 且不发真值）；
> ② 默认 `gui:=false` + `LIBGL_ALWAYS_SOFTWARE=1`，不再出现 Gazebo 窗口“意外关闭”的渲染崩溃。

### 手动遥控（不依赖网页）

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard   # 需 ros-humble-teleop-twist-keyboard
```

或者直接发指令：

```bash
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.3}, angular: {z: 0.0}}"
```

---

## 三·五、虚拟机内一键虚拟测试（不需要 Windows 程序）

如果只是想“在虚拟机里跑一次虚拟场景测试，用来佐证项目功能”，不需要连实时视频，也不需要
Windows 端程序。包内自带一条命令：

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch roadslam_sim virtual_test.launch.py
```

它会依次自动完成：

1. 无窗口启动 Gazebo 走廊（`gui:=false`、软件渲染），生成小车；
2. 自动遥控小车沿走廊巡检（默认单程直线 12 m / 70 秒，可用 `route:=loop` 切换为往返路线），
   同时按 10 帧/秒保存相机画面；
3. 用**与 Windows 程序同一套稀疏 SLAM 引擎**（`roadslam_sim/slam_engine.py`，从桌面程序
   `src/core` 原样复制）处理这些画面，得到稀疏点云、关键帧与估计轨迹，并启用三项辅助功能：
   **回环检测与重定位、二维占用栅格地图、动态物体剔除**；
4. 订阅 Gazebo 真值 `/ground_truth/odom`，做 Sim(3) 对齐后计算 ATE；
5. 自动在同一批帧上跑三组对照（全部开启 / 关闭回环 / 关闭动态剔除），把结果写进报告；
6. 输出报告后自动关闭整个 launch（不需要手动 Ctrl+C）。

结果默认在 `~/roadslam_virtual_test/<时间戳>/`：

| 文件 | 内容 |
| --- | --- |
| `report.md` / `report.json` | 测试报告：帧数、SLAM 状态计数、关键帧、地图点、重投影误差、回环次数、剔除动态点数、栅格覆盖率、ATE 与三组对照表 |
| `cloud.ply` | 稀疏彩色点云（可用 Windows 程序「记录回放」或 MeshLab 打开） |
| `occupancy.png` | 二维占用栅格地图（可通行区域 / 障碍 / 轨迹 / 覆盖率） |
| `trajectory_tum.txt` | 估计轨迹（TUM 格式：`t x y z qx qy qz qw`） |
| `gt.csv` | Gazebo 真值轨迹 |
| `topview.png` | 俯视对比图（绿色真值 / 青色估计） |
| `compare.json` | 三项辅助功能开关对照的原始数据 |
| `frames/` | 采集的相机原始帧（JPEG） |

常用参数：

```bash
ros2 launch roadslam_sim virtual_test.launch.py duration:=60.0 speed:=0.25
ros2 launch roadslam_sim virtual_test.launch.py out_dir:=/home/ros2/roadslam_tests
ros2 launch roadslam_sim virtual_test.launch.py gui:=true          # 同时看 Gazebo 窗口
ros2 launch roadslam_sim virtual_test.launch.py route:=loop x_target:=7.0 duration:=100.0  # 往返路线，触发回环
```

也可以在 Windows 上直接对仿真帧做离线对照（不需要 ROS2）：

```bash
python -m roadslam_sim.offline_eval <frames目录> --gt <gt.csv> --out <输出目录>
```

查看结果：

```bash
cat ~/roadslam_virtual_test/*/report.md
```

几个注意点：

- 需要 `python3-opencv`、`python3-numpy`（环境要求里已列）；SLAM 部分只依赖这两个，不需要 scipy。
- 虚拟机里软件渲染较慢，相机帧率可能低于 15 Hz，属正常；录不到 8 帧以上会在报告里写明失败原因。
- 小车依赖 `/ground_truth/odom` 做居中控制与 ATE，若旧包出现 `body_name: base_link does not exist`，
  说明真值插件没起来，请用修正后的 URDF（`body_name=base_footprint`）。

---

### 版本校验（确保 VM 用的是最新引擎）

本程序给 SLAM 引擎加了版本标记 `ENGINE_VERSION = "2026-12-27-r4"`。因为 Windows 端的 `src\core\slam_engine.py` 和仿真包里的 `roadslam_sim\slam_engine.py` 是两份独立拷贝，只拷 `virtual_test.py` 不拷引擎会出现“同一批帧、精度差很多”的假象。重跑前请确认：

```bash
# 1) 把整个 sim/roadslam_sim 覆盖到 ~/ros/sim/roadslam_sim（不是只拷单个文件）
# 2) 重新编译
cd ~/ros/sim
colcon build --packages-select roadslam_sim --symlink-install
source install/setup.bash
# 3) 核对 VM 里引擎的版本号（应输出 2026-12-27-r4）
grep -n "ENGINE_VERSION" src/roadslam_sim/roadslam_sim/slam_engine.py
```

运行虚拟测试时日志会打印：

```
[virtual_test-4] [INFO] SLAM 引擎版本：2026-12-27-r4（若不是最新版本，说明拷贝/重新 colcon build 未生效）
```

`report.md` 的标题下也会写 `- SLAM 引擎版本：...`；`report.json` 里有 `engine_version` 和 `loop_events` 字段。版本不是最新就重拷贝，不要直接对比结果。

## 四、话题一览

| 话题 | 类型 | 说明 |
| --- | --- | --- |
| `/camera/image_raw` | `sensor_msgs/Image` | 相机彩色图像，640×480 @ 15 Hz |
| `/camera/camera_info` | `sensor_msgs/CameraInfo` | 相机内参（fov 60°，fx≈554） |
| `/cmd_vel` | `geometry_msgs/Twist` | 差速底盘速度指令 |
| `/odom` | `nav_msgs/Odometry` | 轮式里程计（有累积误差） |
| `/ground_truth/odom` | `nav_msgs/Odometry` | Gazebo 世界坐标真值位姿 |
| `/tf` | `tf2_msgs/TFMessage` | `odom → base_footprint → …` |

HTTP 接口（`sim_bridge`）：

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/` | GET | 网页控制台（画面 + WASD 按键） |
| `/stream` | GET | MJPEG 视频流 |
| `/gt` | GET | `{"ok":true,"poses":[[x,y,z],…]}` 真值轨迹 |
| `/status` | GET | 帧数、真值点数、图像尺寸、最后一帧延迟 |
| `/cmd` | POST | `{"linear":0.3,"angular":0.5}` → `/cmd_vel` |
| `/reset` | POST | 清空真值轨迹，并尝试重置 Gazebo 仿真 |

---

## 五、与 Windows 端 RoadSLAM 联调

1. 虚拟机网络设为 **桥接模式**（VMware：虚拟机设置 → 网络适配器 → 桥接；
   VirtualBox：网络 → 连接方式 → 桥接网卡）。这样 Windows 才能直接访问虚拟机。
2. 在虚拟机里查 IP：

   ```bash
   hostname -I
   ```

   例如 `192.168.1.23`。
3. 确认仿真已启动、`sim_bridge` 在运行，然后在 **Windows 浏览器** 打开
   `http://192.168.1.23:8080/`，能看到画面即连通。
4. 打开 Windows 端 RoadSLAM → 「仿真测试」页 → 把桥接地址改成
   `http://192.168.1.23:8080` → 点击「连接仿真」。
5. 页面左侧出现 Gazebo 画面后，勾选「连接后自动开始建图」或手动点「开始建图」，
   用界面上的方向盘遥控小车沿走廊行驶；右侧会显示稀疏点云、估计轨迹与真值轨迹。
6. 走完一段后点「计算轨迹误差」，得到 Sim(3) 对齐后的 ATE（RMSE / 平均 / 最大误差）。

> 如果虚拟机是 NAT 模式，需要做端口转发：把宿主机的 8080 转发到虚拟机的 8080，
> 然后在 Windows 程序里填 `http://127.0.0.1:8080`。

---

## 六、常见问题

**1. Gazebo 打开黑屏 / 一闪而过 / 弹出“应用程序 Gazebo 已意外关闭”**

日志里看到 `gzclient ... boost::shared_ptr<Camera>::operator-> ... "px != 0" 失败` 属于渲染初始化失败，
在 VirtualBox / VMware 里很常见。本包默认已经 **不启动 gzclient**（`gui:=false`）并强制
`LIBGL_ALWAYS_SOFTWARE=1`，只要能出 MJPEG 画面就不需要 gzclient。若确实想打开窗口：

- VirtualBox：设置 → 显示 → 勾选「启用 3D 加速」、显存 128 MB 以上；仍崩就用默认的 `gui:=false`。
- VMware：勾选「加速 3D 图形」。
- 仍失败时 `sudo apt install -y libgl1-mesa-dri`，或保持默认软件渲染。

**1b. 终端报 `[ground_truth] body_name: base_link does not exist`**

旧版包的问题，新版已把 `body_name` 改为 `base_footprint`。确认 `urdf/corridor_bot.urdf` 里
`<body_name>base_footprint</body_name>`，改完记得 `colcon build` 或直接重启 launch
（`--symlink-install` 时 launch 文件会实时生效）。

**2. 提示 `libgazebo_ros_camera.so` 找不到**

没有安装 `ros-humble-gazebo-ros-pkgs`，或没有 `source /opt/ros/humble/setup.bash`。

**3. 墙面是纯色、没有贴图**

确认 launch 里设置了 `GAZEBO_RESOURCE_PATH`（本包已自动设置）。
仍不显示时，手动指定：

```bash
export GAZEBO_RESOURCE_PATH=$HOME/ros2_ws/install/roadslam_sim/share/roadslam_sim/materials/scripts:\
$HOME/ros2_ws/install/roadslam_sim/share/roadslam_sim/materials/textures:$GAZEBO_RESOURCE_PATH
```

贴图可以用 `python3 tools/make_textures.py` 重新生成。

**4. 画面很卡**

把 `urdf/corridor_bot.urdf` 里相机的 `<update_rate>` 从 15 降到 10，
或在 Gazebo 里关闭阴影（左侧 World → Physics/Scene）。

**5. Windows 程序连不上虚拟机**

先在 Windows 命令行 `ping <虚拟机IP>`、浏览器打开 `http://<IP>:8080/status` 验证网络；
Windows 防火墙一般不影响「访问别人」，但虚拟机如果开了 ufw 需要放行 8080：

```bash
sudo ufw allow 8080/tcp
```

---

## 七、目录结构

```
roadslam_sim/
├── launch/corridor_sim.launch.py   # 一键启动 Gazebo + 小车 + 桥接
├── launch/virtual_test.launch.py   # 一键虚拟测试（自动巡检 + SLAM + 报告）
├── worlds/corridor.world           # 走廊世界（含门、海报、家具、灯光）
├── urdf/corridor_bot.urdf          # 差速小车 + 相机 + 真值插件
├── materials/                      # OGRE 材质脚本与贴图
├── tools/make_textures.py          # 重新生成贴图
├── roadslam_sim/sim_bridge.py      # HTTP ↔ ROS2 桥
├── roadslam_sim/virtual_test.py    # 虚拟测试节点（自动巡检 + 调 SLAM + 写报告）
├── roadslam_sim/slam_engine.py     # 与桌面程序相同的稀疏 SLAM 引擎
├── roadslam_sim/metrics.py         # Sim(3) 对齐与 ATE
├── roadslam_sim/ply_io.py          # PLY 读写
├── package.xml
└── setup.py
```
