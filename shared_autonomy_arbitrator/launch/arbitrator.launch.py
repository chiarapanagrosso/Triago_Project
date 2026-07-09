"""Launch the shared-autonomy arbitration node with its default parameters."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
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

    guidance_mode_arg = DeclareLaunchArgument(
        "guidance_mode",
        default_value="haptic_only",
        description="Arbitrator guidance mode: 'haptic_only' (QP follows human, "
                    "blend only felt on handle) or 'haptic_and_blending' (blend "
                    "forwarded to QP + felt on handle).",
    )

    arbitrator_node = Node(
        package="shared_autonomy_arbitrator",
        executable="arbitrator_node",
        name="shared_autonomy_arbitrator",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {"guidance_mode": LaunchConfiguration("guidance_mode")},
        ],
    )

    return LaunchDescription([params_file_arg, guidance_mode_arg, arbitrator_node])
