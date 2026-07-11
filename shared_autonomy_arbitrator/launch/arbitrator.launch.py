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
        default_value="blending_only",
        description=(
            "How the architecture runs. One of: "
            "'blending_only' (QP follows the blended reference, no haptic "
            "feedback -- the mode this refactor targets); "
            "'haptic_only' (x_ref integrates the operator's twist only, QP "
            "follows pure teleop; reserved for the haptic layer, not wired "
            "yet); "
            "'haptic_and_blending' (QP follows the blend AND the operator feels "
            "the guidance; haptic layer TBD)."
        ),
    )

    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description=(
            "Use simulation time (/clock). Must match the QP controller and "
            "target_manager so the arbitrator's 200 Hz timer, header stamps, "
            "and human-input timeout are on the same clock."
        ),
    )

    arbitrator_node = Node(
        package="shared_autonomy_arbitrator",
        executable="arbitrator_node",
        name="shared_autonomy_arbitrator",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {"guidance_mode": LaunchConfiguration("guidance_mode"),
             "use_sim_time": LaunchConfiguration("use_sim_time")},
        ],
    )

    return LaunchDescription([
        params_file_arg, guidance_mode_arg, use_sim_time_arg, arbitrator_node])
