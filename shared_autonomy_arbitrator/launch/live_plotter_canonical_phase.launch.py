"""Launch the canonical-phase / Eq. 13-14 adaptive-tau diagnostic live plotter.

Kept as its own launch file for the same reason as
live_plotter_confidence_stiffness.launch.py: this is a standalone diagnostic
tool normally run ad hoc on a developer's machine while arbitrator_node runs
elsewhere, not something co-launched with the arbitrator in the typical
workflow.

  ros2 launch shared_autonomy_arbitrator live_plotter_canonical_phase.launch.py \\
      max_points:=800
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    max_points_arg = DeclareLaunchArgument(
        "max_points",
        default_value="600",
        description="Number of recent samples kept in every history buffer "
                    "(error, tau-vs-error, and canonical phase panels).",
    )

    plotter_node = Node(
        package="shared_autonomy_arbitrator",
        executable="live_plotter_canonical_phase",
        name="canonical_phase_plotter_node",
        output="screen",
        parameters=[{
            "max_points": ParameterValue(
                LaunchConfiguration("max_points"), value_type=int),
        }],
    )

    return LaunchDescription([max_points_arg, plotter_node])
