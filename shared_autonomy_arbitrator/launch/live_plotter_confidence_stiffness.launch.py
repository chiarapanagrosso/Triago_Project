"""Launch the confidence/stiffness functional-map live plotter node.

Kept as a SEPARATE launch file from arbitrator.launch.py (rather than an
optional Node action bolted onto it) because this plotter is a standalone
diagnostic tool that is normally run ad hoc, on a developer's own machine,
while the arbitrator itself runs elsewhere (often on the robot) - the two
are not co-located or co-launched in the typical workflow. Mirrors
arbitrator.launch.py's own DeclareLaunchArgument-per-parameter style so the
values can be overridden from the command line, e.g.:

  ros2 launch shared_autonomy_arbitrator live_plotter_confidence_stiffness.launch.py \\
      linear_stiffness:=60.0 angular_stiffness:=0.3
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    linear_stiffness_arg = DeclareLaunchArgument(
        "linear_stiffness",
        default_value="1.0",
        description="Max linear stiffness [N/m] used to convert the [0,1] "
                    "delivered-stiffness scale into physical units "
                    "(1.0 = show the raw [0,1] scale).",
    )
    angular_stiffness_arg = DeclareLaunchArgument(
        "angular_stiffness",
        default_value="1.0",
        description="Max angular stiffness [Nm/rad] used to convert the "
                    "[0,1] delivered-stiffness scale into physical units "
                    "(1.0 = show the raw [0,1] scale).",
    )
    max_points_arg = DeclareLaunchArgument(
        "max_points",
        default_value="600",
        description="Number of recent samples kept in the phase/stiffness trail.",
    )

    # LaunchConfiguration substitutions resolve to plain strings; wrap them in
    # ParameterValue with an explicit value_type so rclpy declares/reads them
    # as double/int (matching the declare_parameter(...) defaults in
    # live_plotter_confidence_stiffness.py) instead of accidentally being
    # passed through as string parameters.
    plotter_node = Node(
        package="shared_autonomy_arbitrator",
        executable="live_plotter_confidence_stiffness",
        name="phase_stiffness_plotter_node",
        output="screen",
        parameters=[{
            "linear_stiffness": ParameterValue(
                LaunchConfiguration("linear_stiffness"), value_type=float),
            "angular_stiffness": ParameterValue(
                LaunchConfiguration("angular_stiffness"), value_type=float),
            "max_points": ParameterValue(
                LaunchConfiguration("max_points"), value_type=int),
        }],
    )

    return LaunchDescription([
        linear_stiffness_arg,
        angular_stiffness_arg,
        max_points_arg,
        plotter_node,
    ])
