from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('window_seconds', default_value='30.0'),
        DeclareLaunchArgument('plot_rate_hz', default_value='10.0'),
        Node(
            package='triago_qp_controller',
            executable='qp_cost_share_plotter.py',
            name='qp_cost_share_plotter',
            output='screen',
            parameters=[{
                'window_seconds': LaunchConfiguration('window_seconds'),
                'plot_rate_hz': LaunchConfiguration('plot_rate_hz'),
            }],
        ),
    ])
