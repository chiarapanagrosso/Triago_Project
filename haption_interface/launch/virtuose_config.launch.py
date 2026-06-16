from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    # 1. Define Launch Configurations
    config_file = LaunchConfiguration('config_file')
    debug = LaunchConfiguration('debug')

    # 2. Declare Launch Arguments
    declare_config_file_cmd = DeclareLaunchArgument(
        'config_file',
        default_value=PathJoinSubstitution([
            FindPackageShare('haption_interface'),
            'config',
            'virtuose_config.yaml'
        ]),
        description='Path to the Virtuose server YAML configuration file'
    )

    declare_debug_cmd = DeclareLaunchArgument(
        'debug',
        default_value='false',
        description='Enable debug output (prints to screen if true, log if false)'
    )

    # 3. Define Nodes
    # Node to run when debug is true (output='screen')
    virtuose_node_debug = Node(
        package='haption_interface',
        executable='virtuose_server_node_config',
        name='virtuose_server_node_config',
        output='screen',
        parameters=[config_file],
        condition=IfCondition(debug)
    )

    # Node to run when debug is false (output='log')
    virtuose_node_log = Node(
        package='haption_interface',
        executable='virtuose_server_node_config',
        name='virtuose_server_node_config',
        output='log',
        parameters=[config_file],
        condition=UnlessCondition(debug)
    )

    # 4. Create and populate the Launch Description
    ld = LaunchDescription()

    # Add arguments
    ld.add_action(declare_config_file_cmd)
    ld.add_action(declare_debug_cmd)
    
    # Add nodes
    ld.add_action(virtuose_node_debug)
    ld.add_action(virtuose_node_log)

    return ld