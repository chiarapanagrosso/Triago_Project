import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    # 1. Path to the controller configuration file
    config_path = os.path.join(
        get_package_share_directory('triago_bringup'), # Or your specific package
        'config',
        'tiago_controllers.yaml'
    )

    # 2. Logic to parse YAML and extract the interface type
    use_vel = False
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            # Drill down into the YAML structure
            # Adjust the keys based on your actual YAML hierarchy
            params = config['arm_left_joint_space_controller_vel']['ros__parameters']
            if 'velocity' in params.get('command_interfaces', []):
                use_vel = True
    except Exception as e:
        print(f"Could not parse controller config: {e}. Defaulting to False.")

    return LaunchDescription([
        Node(
            package='triago_qp_controller',
            executable='qp_controller_node',
            parameters=[{
                'use_velocity_interface': use_vel,
                'use_sim_time': True
            }]
        )
    ])