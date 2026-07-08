"""Launch the shared-autonomy arbitration node with its default parameters."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    package_share = get_package_share_directory("shared_autonomy_arbitrator")
    default_params = os.path.join(package_share, "config", "arbitrator_params.yaml")

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params,
        description="Full path to the arbitrator parameter YAML file.",
    )
    rviz_markers_arg = DeclareLaunchArgument(
        "enable_rviz_markers",
        default_value="true",
        description="Start the learned-trajectory/current-phase RViz marker publisher.",
    )

    arbitrator_node = Node(
        package="shared_autonomy_arbitrator",
        executable="arbitrator_node",
        name="shared_autonomy_arbitrator",
        output="screen",
        parameters=[LaunchConfiguration("params_file")],
    )

    rviz_visualizer_node = Node(
        package="shared_autonomy_arbitrator",
        executable="arbitrator_rviz_visualizer",
        name="arbitrator_rviz_visualizer",
        output="screen",
        parameters=[{"params_file": LaunchConfiguration("params_file")}],
        condition=IfCondition(LaunchConfiguration("enable_rviz_markers")),
    )

    return LaunchDescription([
        params_file_arg,
        rviz_markers_arg,
        arbitrator_node,
        rviz_visualizer_node,
    ])
