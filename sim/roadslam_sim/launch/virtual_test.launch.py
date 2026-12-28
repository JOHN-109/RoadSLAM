"""一键虚拟测试：启动无窗口 Gazebo 走廊 → 自动巡检 → 跑稀疏 SLAM → 输出报告后自动退出。

用法：
    ros2 launch roadslam_sim virtual_test.launch.py
    ros2 launch roadslam_sim virtual_test.launch.py duration:=60.0 speed:=0.25
    ros2 launch roadslam_sim virtual_test.launch.py route:=loop x_target:=7.0 duration:=100.0
    ros2 launch roadslam_sim virtual_test.launch.py out_dir:=/home/ros2/roadslam_tests
"""
from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            RegisterEventHandler, Shutdown, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory("roadslam_sim")
    out_dir = LaunchConfiguration("out_dir")
    duration = LaunchConfiguration("duration")
    speed = LaunchConfiguration("speed")
    capture_hz = LaunchConfiguration("capture_hz")
    x_target = LaunchConfiguration("x_target")
    route = LaunchConfiguration("route")
    gui = LaunchConfiguration("gui")

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_share, "launch", "corridor_sim.launch.py")),
        launch_arguments={"gui": gui, "bridge": "false", "software_gl": "true"}.items(),
    )

    test_node = Node(
        package="roadslam_sim",
        executable="virtual_test",
        name="virtual_test",
        output="screen",
        parameters=[{
            "out_dir": out_dir,
            "duration": duration,
            "speed": speed,
            "capture_hz": capture_hz,
            "x_target": x_target,
            "route": route,
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument("out_dir", default_value="",
                              description="报告输出根目录；留空 = ~/roadslam_virtual_test/<时间戳>/"),
        DeclareLaunchArgument("duration", default_value="70.0", description="最长巡检秒数"),
        DeclareLaunchArgument("speed", default_value="0.20", description="巡检线速度 m/s"),
        DeclareLaunchArgument("capture_hz", default_value="10.0", description="录像采样帧率"),
        DeclareLaunchArgument("x_target", default_value="12.0",
                              description="单程路线：前进到此 x 坐标停止；往返路线：到达此坐标后倒退返回"),
        DeclareLaunchArgument("route", default_value="straight",
                              description="巡检路线：straight=单程直线，loop=往返（制造重访触发回环）"),
        DeclareLaunchArgument("gui", default_value="false", description="是否同时打开 Gazebo 窗口"),
        sim_launch,
        TimerAction(period=10.0, actions=[test_node]),
        RegisterEventHandler(OnProcessExit(target_action=test_node,
                                           on_exit=[Shutdown(reason="虚拟测试完成，关闭仿真")])),
    ])
