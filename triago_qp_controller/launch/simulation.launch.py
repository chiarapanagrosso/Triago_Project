import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import TimerAction, LogInfo 
from launch_ros.actions import Node

def generate_launch_description():
    # use_vel = False


    # config_pkg_path = get_package_share_directory('triago_controller_configuration')
    # config_file_path = os.path.join(config_pkg_path, 'config', 'tsid' , 'joint_space_controller.yaml')
    
    # with open(config_file_path, 'r') as file:
    #     config = yaml.safe_load(file)
    #     command_interfaces = config.get('interface_name', [])
        
    #     if 'velocity' in command_interfaces:
    #         use_vel = True


    cbf_node = Node(
        package='triago_cbf_constructor',
        executable='test1_cbf', 
        name='cbf_constructor_node',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    qp_node = Node(
        package='triago_qp_controller',
        executable='test_interactive', 
        # name='qp_controller_node',
        output='screen',
        parameters=[{'right_pos': [0.5,-0.5,1.0], 'right_rpy': [0.0,1.57,0.0], 'left_pos': [0.5,0.5,1.0], 'left_rpy': [0.0,1.57,0.0]}]
    )

    start_custom_nodes = TimerAction(
        period=2.0,
        actions=[
            LogInfo(msg="Starting QP controller node..."),
            qp_node
        ]
    )

    return LaunchDescription([
        cbf_node,
        start_custom_nodes
    ])