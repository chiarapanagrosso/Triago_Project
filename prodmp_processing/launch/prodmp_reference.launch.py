"""
prodmp_reference.launch.py
=========================

Starts the online ProDMP reference generator and (optionally) RViz preloaded
with the live-reference visualisation.

The generator anchors to the current end-effector pose (``/qp_debug/ee_real``),
integrates the learned ProDMP and publishes:
  * ``/qp/target_state/<arm>``            (QpTarget)          -> QP controller
  * ``/rviz/prodmp_reference_<arm>``      (MarkerArray)       -> RViz live view
        planned mean path, +/-2 sigma uncertainty tube, start/goal, the live
        moving target and the travelled path.

Arguments:
    arm:=left|right     which arm to drive (default: left)
    rviz:=true|false    also open RViz with the bundled config (default: true)
    both_arms:=true     launch a second generator for the right arm too
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("prodmp_processing")
    params = os.path.join(pkg_share, "config", "prodmp_params.yaml")
    rviz_cfg = os.path.join(pkg_share, "rviz", "prodmp_reference.rviz")

    arm = LaunchConfiguration("arm")
    use_rviz = LaunchConfiguration("rviz")
    both_arms = LaunchConfiguration("both_arms")

    return LaunchDescription([
        DeclareLaunchArgument("arm", default_value="left",
                              description="Arm to drive: left or right."),
        DeclareLaunchArgument("rviz", default_value="true",
                              description="Open RViz with the live-reference config."),
        DeclareLaunchArgument("both_arms", default_value="false",
                              description="Also start a generator for the right arm."),

        Node(
            package="prodmp_processing",
            executable="prodmp_reference_generator",
            name="prodmp_reference_generator",
            output="screen",
            parameters=[params, {"arm": arm}],
        ),

        Node(
            package="prodmp_processing",
            executable="prodmp_reference_generator",
            name="prodmp_reference_generator_right",
            output="screen",
            parameters=[params, {"arm": "right"}],
            condition=IfCondition(both_arms),
        ),

        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_cfg],
            output="screen",
            condition=IfCondition(use_rviz),
        ),
    ])
