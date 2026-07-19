"""Launch the two optional perception debugging dashboards."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "shape",
                default_value="true",
                choices=["true", "false"],
            ),
            DeclareLaunchArgument(
                "exploration",
                default_value="true",
                choices=["true", "false"],
            ),
            Node(
                package="triago_perception",
                executable="perception_shape_debug_plotter.py",
                name="perception_shape_debug_plotter",
                output="screen",
                condition=IfCondition(LaunchConfiguration("shape")),
            ),
            Node(
                package="triago_perception",
                executable="world_exploration_debug_plotter.py",
                name="world_exploration_debug_plotter",
                output="screen",
                condition=IfCondition(LaunchConfiguration("exploration")),
            ),
        ]
    )
