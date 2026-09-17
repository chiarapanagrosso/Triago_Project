"""Launch the simulation-only case-6 QP command replay diagnostic."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    arguments = [
        DeclareLaunchArgument(
            "mode",
            default_value="constant",
            description="Replay mode: constant or alternating.",
        ),
        DeclareLaunchArgument("duration", default_value="10.0"),
        DeclareLaunchArgument("start_delay", default_value="2.0"),
        DeclareLaunchArgument("publish_rate_hz", default_value="100.0"),
    ]

    replay = Node(
        package="triago_qp_controller",
        executable="qp_command_replay.py",
        name="qp_command_replay",
        output="screen",
        parameters=[
            {
                "use_sim_time": True,
                "mode": LaunchConfiguration("mode"),
                "duration": ParameterValue(
                    LaunchConfiguration("duration"), value_type=float
                ),
                "start_delay": ParameterValue(
                    LaunchConfiguration("start_delay"), value_type=float
                ),
                "publish_rate_hz": ParameterValue(
                    LaunchConfiguration("publish_rate_hz"), value_type=float
                ),
            }
        ],
    )

    return LaunchDescription([*arguments, replay])
