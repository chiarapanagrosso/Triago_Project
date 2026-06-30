"""
Launch file for the YOLACT-based perception pipeline.

This launches the YOLACT perception node which replaces/complements the
existing PCL-based tabletop_perception_node with a learning-based approach
inspired by: "Target-Referred DMPs for Learning Bimanual Tasks from
Shared-Autonomy Telemanipulation" (Amadio et al., Humanoids 2022).

Pipeline:
  1. Static TF bridge (camera optical frame alignment)
  2. YOLACT perception node (RGB segmentation + depth-based 3D pose)

Usage:
  ros2 launch triago_perception yolact_perception.launch.py
  ros2 launch triago_perception yolact_perception.launch.py use_sim_time:=false
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    # Package share directory
    pkg_share = get_package_share_directory('triago_perception')

    # Launch arguments
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation (Gazebo) clock'
    )

    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value='',
        description='Path to YOLACT ONNX model. Empty = color fallback.'
    )

    backend_arg = DeclareLaunchArgument(
        'detector_backend',
        default_value='yoloe',
        description="Detector backend: 'auto' | 'yoloe' | 'yolact' | 'color'"
    )

    use_gpu_arg = DeclareLaunchArgument(
        'use_gpu',
        default_value='true',
        description='Use GPU for inference (requires CUDA)'
    )

    # Config file path
    config_file = os.path.join(pkg_share, 'config', 'yolact_perception.yaml')

    # ------------------------------------------------------------------
    # Static TF bridge: camera frame alignment for simulation
    # (Same as in the original perception.launch.py)
    # ------------------------------------------------------------------
    tf_bridge_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='sim_camera_tf_bridge',
        parameters=[{'use_sim_time': LaunchConfiguration('use_sim_time')}],
        arguments=[
            '0', '0', '0', '-1.5708', '0', '-1.5708',
            'camera_head_camera_rgbd_link',
            'camera_head_camera_rgbd_depth_optical_frame'
        ]
    )

    # ------------------------------------------------------------------
    # YOLACT Perception Node
    # ------------------------------------------------------------------
    yolact_node = Node(
        package='triago_perception',
        executable='yolact_perception_node.py',
        name='yolact_perception_node',
        output='screen',
        parameters=[
            config_file,
            {
                'use_sim_time': LaunchConfiguration('use_sim_time'),
                'model_path': LaunchConfiguration('model_path'),
                'detector_backend': LaunchConfiguration('detector_backend'),
                'use_gpu': LaunchConfiguration('use_gpu'),
            }
        ]
    )

    return LaunchDescription([
        use_sim_time_arg,
        model_path_arg,
        backend_arg,
        use_gpu_arg,
        tf_bridge_node,
        yolact_node,
    ])
