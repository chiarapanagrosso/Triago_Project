"""Run one configured Haption feedback strategy."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('haption_force_manager')
    return LaunchDescription([
        DeclareLaunchArgument(
            'strategy', default_value='clutch_shared_autonomy',
            description='clutch_shared_autonomy (the only feedback strategy)'),
        DeclareLaunchArgument(
            'config',
            default_value=os.path.join(
                share, 'config', 'haption_feedback_desktop.yaml'),
            description='Haption feedback parameter file. Defaults to the '
                        'conservative Virtuose Desktop profile.'),
        Node(
            package='haption_force_manager',
            executable='haption_manager_node',
            name='haption_force_manager', output='screen',
            parameters=[
                LaunchConfiguration('config'),
                {'feedback.strategy': LaunchConfiguration('strategy')},
            ]),
        Node(
            package='haption_force_manager',
            executable='haption_force_router',
            name='haption_force_router', output='screen',
            parameters=[LaunchConfiguration('config')]),
    ])
