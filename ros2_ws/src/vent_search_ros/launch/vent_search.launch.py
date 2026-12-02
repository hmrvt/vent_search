"""
Launch the whole vent search: simulator, navigation, search, controller, and
optionally RViz.

  ros2 launch vent_search_ros vent_search.launch.py
  ros2 launch vent_search_ros vent_search.launch.py seed:=205 budget_m:=3000 time_scale:=40 rviz:=false
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("vent_search_ros")
    params = os.path.join(share, "config", "params.yaml")
    rviz_cfg = os.path.join(share, "rviz", "vent_search.rviz")

    args = [
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("seed", default_value="200"),
        DeclareLaunchArgument("time_scale", default_value="20.0"),
        DeclareLaunchArgument("budget_m", default_value="15000.0"),
        DeclareLaunchArgument("gps_every_m", default_value="1000.0"),
        DeclareLaunchArgument("closeup", default_value="true"),
    ]
    sim_time = {"use_sim_time": True}

    nodes = [
        Node(package="vent_search_ros", executable="sim_node", name="sim_node", output="screen",
             parameters=[params, {"seed": LaunchConfiguration("seed"),
                                  "time_scale": LaunchConfiguration("time_scale")}]),
        Node(package="vent_search_ros", executable="nav_node", name="nav_node", output="screen",
             parameters=[params, sim_time, {"gps_every_m": LaunchConfiguration("gps_every_m")}]),
        Node(package="vent_search_ros", executable="search_node", name="search_node", output="screen",
             parameters=[params, sim_time, {"budget_m": LaunchConfiguration("budget_m"),
                                            "closeup": LaunchConfiguration("closeup")}]),
        Node(package="vent_search_ros", executable="controller_node", name="controller_node",
             output="screen", parameters=[params, sim_time]),
        Node(package="rviz2", executable="rviz2", name="rviz2", arguments=["-d", rviz_cfg],
             parameters=[sim_time], condition=IfCondition(LaunchConfiguration("rviz"))),
    ]
    return LaunchDescription(args + nodes)
