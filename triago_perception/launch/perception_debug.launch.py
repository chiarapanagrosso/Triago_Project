"""Launch the optional live perception debugging dashboards."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    start_pipeline_health = DeclareLaunchArgument(
        "start_pipeline_health",
        default_value="false",
        choices=["true", "false"],
        description=(
            "Also open the existing throughput/latency pipeline-health plotter."
        ),
    )

    shape_plotter = Node(
        package="triago_perception",
        executable="perception_shape_debug_plotter.py",
        name="perception_shape_debug_plotter",
        output="screen",
    )

    health_plotter = Node(
        package="triago_perception",
        executable="perception_diagnostics_plotter.py",
        name="perception_diagnostics_plotter",
        output="screen",
        condition=IfCondition(LaunchConfiguration("start_pipeline_health")),
    )

    return LaunchDescription(
        [
            start_pipeline_health,
            shape_plotter,
            health_plotter,
        ]
    )
