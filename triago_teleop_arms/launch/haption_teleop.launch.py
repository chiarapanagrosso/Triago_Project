"""
ROS 2 Launch configuration for TRIAGo teleoperation with Haption device.

This launch file starts:
1. Haption interface server (IMPEDANCE mode for master control)
2. TRIAGo TargetManager with Haption strategy

Usage:
    ros2 launch triago_teleop_arms haption_teleop.launch.py mode:=direct
    ros2 launch triago_teleop_arms haption_teleop.launch.py mode:=clutch
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Generate launch description for Haption teleoperation system."""
    
    # Declare launch arguments
    mode_arg = DeclareLaunchArgument(
        'mode',
        default_value='direct',
        choices=['direct', 'clutch','joystick'],
        description='Haption teleoperation mode'
    )
    
    namespace_arg = DeclareLaunchArgument(
        'namespace',
        default_value='teleop',
        description='Namespace for teleoperation nodes'
    )
    
    # Get launch configurations
    mode = LaunchConfiguration('mode')
    namespace = LaunchConfiguration('namespace')
    
    # Launch description
    ld = LaunchDescription()
    
    # Add arguments
    ld.add_action(mode_arg)
    ld.add_action(namespace_arg)
    
    # Log selected configuration
    ld.add_action(
        LogInfo(
            msg=['Starting Haption Teleoperation in mode: ', mode],
            condition=None
        )
    )
    
    # 1. Start Haption Interface Server (IMPEDANCE mode)
    #    This publishes virtuose/pose and virtuose/velocity topics
    haption_server = Node(
        package='haption_interface',
        executable='virtuose_server_node',
        namespace=namespace,
        name='virtuose_server',
        output='screen',
        emulate_tty=True,
        parameters=[
            {'debug_mode': True},
        ]
    )
    ld.add_action(haption_server)
    
    # 2. Start TRIAGo TargetManager with Haption Strategy
    #    This integrates Haption velocity/pose into QP controller commands
    target_manager = Node(
        package='triago_teleop_arms',
        executable='target_manager',
        namespace=namespace,
        name='target_manager',
        output='screen',
        emulate_tty=True,
        parameters=[
            {'haption_mode': mode},
        ]
    )
    ld.add_action(target_manager)
    
    return ld
