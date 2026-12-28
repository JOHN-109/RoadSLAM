"""启动 Gazebo 走廊、巡检小车、相机与 sim_bridge 桥接服务。

用法：
    ros2 launch roadslam_sim corridor_sim.launch.py
    ros2 launch roadslam_sim corridor_sim.launch.py gui:=true        # 打开 Gazebo 窗口（本机有 3D 加速时）
    ros2 launch roadslam_sim corridor_sim.launch.py bridge:=false    # 只开仿真
    ros2 launch roadslam_sim corridor_sim.launch.py port:=9090       # 改 HTTP 端口
    ros2 launch roadslam_sim corridor_sim.launch.py software_gl:=false  # 有真显卡时关闭软件渲染
"""
from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _prepend_env(name: str, paths: list[str]) -> str:
    current = os.environ.get(name, "")
    return os.pathsep.join([p for p in paths if p] + ([current] if current else []))


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("roadslam_sim")
    world_file = os.path.join(pkg_share, "worlds", "corridor.world")
    urdf_file = os.path.join(pkg_share, "urdf", "corridor_bot.urdf")
    materials_dir = os.path.join(pkg_share, "materials")

    with open(urdf_file, "r", encoding="utf-8") as handle:
        robot_description = handle.read()

    # 我们的材质目录 + Gazebo 自带的资源目录。
    # 系统自带的 /usr/share/gazebo-11 里放着 OGRE shader 库和默认媒体；
    # 如果 GAZEBO_RESOURCE_PATH 只剩我们的目录，gzserver 会报
    # "Unable to find shader lib" → "Failed to initialize scene" → 相机传感器创建失败、不出图。
    resource_path = _prepend_env("GAZEBO_RESOURCE_PATH", [
        os.path.join(materials_dir, "scripts"),
        os.path.join(materials_dir, "textures"),
        "/usr/share/gazebo-11",
        "/usr/share/gazebo-11/media",
        "/usr/share/gazebo",
    ])
    model_path = _prepend_env("GAZEBO_MODEL_PATH", [
        pkg_share,
        "/usr/share/gazebo-11/models",
        "/usr/share/gazebo/models",
    ])

    bridge = LaunchConfiguration("bridge")
    port = LaunchConfiguration("port")
    gui = LaunchConfiguration("gui")
    software_gl = LaunchConfiguration("software_gl")

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("gazebo_ros"), "launch", "gazebo.launch.py")),
        launch_arguments={"world": world_file, "verbose": "false",
                          "gui": gui}.items(),
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_description, "use_sim_time": True}],
    )

    spawn_robot = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        arguments=["-topic", "robot_description", "-entity", "corridor_bot",
                   "-x", "0.4", "-y", "0.0", "-z", "0.02", "-Y", "0.0"],
        output="screen",
    )

    bridge_node = Node(
        package="roadslam_sim",
        executable="sim_bridge",
        name="sim_bridge",
        output="screen",
        parameters=[{
            "port": port,
            "image_topic": "/camera/image_raw",
            "gt_topic": "/ground_truth/odom",
            "cmd_topic": "/cmd_vel",
        }],
        condition=IfCondition(bridge),
    )

    return LaunchDescription([
        SetEnvironmentVariable("GAZEBO_RESOURCE_PATH", resource_path),
        SetEnvironmentVariable("GAZEBO_MODEL_PATH", model_path),
        # 虚拟机里没有 3D 加速时，Gazebo 渲染（含 gzclient 和 gzserver 的相机）会崩在
        # boost::shared_ptr<rendering::Camera>::operator-> 断言 px != 0。
        # 默认强制 Mesa 软件渲染（llvmpipe），稳定但慢；有真显卡时加 software_gl:=false。
        SetEnvironmentVariable(
            "LIBGL_ALWAYS_SOFTWARE", "1",
            condition=IfCondition(software_gl),
        ),
        DeclareLaunchArgument("bridge", default_value="true", description="是否启动 HTTP 桥接服务"),
        DeclareLaunchArgument("port", default_value="8080", description="sim_bridge HTTP 端口"),
        DeclareLaunchArgument("gui", default_value="false",
                              description="是否打开 Gazebo 图形窗口；虚拟机默认关闭（用 Windows 程序的「仿真测试」或浏览器看画面）"),
        DeclareLaunchArgument("software_gl", default_value="true",
                              description="是否强制软件渲染（虚拟机推荐 true；有 3D 加速可设 false）"),
        gazebo_launch,
        robot_state_publisher,
        TimerAction(period=3.0, actions=[spawn_robot]),
        TimerAction(period=2.0, actions=[bridge_node]),
    ])
