"""Launch the trajectory-guidance TORQUE diagnostic live plotter.

Standalone diagnostic (run ad hoc on a developer machine while the arbitrator /
haption stack runs elsewhere), mirroring live_plotter_confidence_stiffness.
launch.py's DeclareLaunchArgument-per-parameter style so values can be
overridden from the command line, e.g.:

  ros2 launch shared_autonomy_arbitrator live_plotter_torque_diagnostic.launch.py \\
      arm:=right angular_stiffness:=0.3 angular_damping:=0.3

IMPORTANT: angular_stiffness / angular_damping / max_orientation_error_rad /
force_sign MUST be set to the SAME values as feedback.trajectory_guidance.* in
haption_force_manager/config/haption_feedback.yaml, or the reconstructed torque
will not match what the strategy actually computes. The defaults below match
the current YAML.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument(
            'arm', default_value='right',
            description="Which arm to diagnose ('left' or 'right'); selects the "
                        "guidance/teleop target topics."),
        DeclareLaunchArgument(
            'angular_stiffness', default_value='0.3',
            description='K [Nm/rad] - MUST match '
                        'feedback.trajectory_guidance.angular_stiffness_nm_per_rad.'),
        DeclareLaunchArgument(
            'angular_damping', default_value='0.3',
            description='B [Nms/rad] - MUST match '
                        'feedback.trajectory_guidance.angular_damping_nms_per_rad.'),
        DeclareLaunchArgument(
            'max_orientation_error_rad', default_value='0.2',
            description='Angle saturation - MUST match '
                        'feedback.trajectory_guidance.max_orientation_error_rad.'),
        DeclareLaunchArgument(
            'force_sign', default_value='1.0',
            description='MUST match feedback.trajectory_guidance.force_sign.'),
        DeclareLaunchArgument(
            'max_points', default_value='1500',
            description='Samples kept in the sliding window (also the PSD length).'),
    ]

    plotter_node = Node(
        package='shared_autonomy_arbitrator',
        executable='live_plotter_torque_diagnostic',
        name='torque_diagnostic_plotter_node',
        output='screen',
        parameters=[{
            'arm': ParameterValue(LaunchConfiguration('arm'), value_type=str),
            'angular_stiffness': ParameterValue(
                LaunchConfiguration('angular_stiffness'), value_type=float),
            'angular_damping': ParameterValue(
                LaunchConfiguration('angular_damping'), value_type=float),
            'max_orientation_error_rad': ParameterValue(
                LaunchConfiguration('max_orientation_error_rad'), value_type=float),
            'force_sign': ParameterValue(
                LaunchConfiguration('force_sign'), value_type=float),
            'max_points': ParameterValue(
                LaunchConfiguration('max_points'), value_type=int),
        }],
    )

    return LaunchDescription(args + [plotter_node])
