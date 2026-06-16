import os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():

    sim_time_param = {'use_sim_time': True}
    
    
    tf_bridge_node = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='sim_camera_tf_bridge',
        parameters=[sim_time_param],
        arguments=[
            '0', '0', '0', '-1.5708', '0', '-1.5708', 
            'camera_head_camera_rgbd_link', # Parent Frame 
            'camera_head_camera_rgbd_depth_optical_frame' # Child Frame (Da Gazebo)
        ]
    )

    throttle_node = Node(
        package='topic_tools',
        executable='throttle',
        name='pointcloud_throttler_for_moveit',
        parameters=[sim_time_param],
        arguments=[
            'messages', 
            '/camera_head_camera_rgbd/depth/color/points', 
            '10.0', 
            '/throttle_filtering_points/filtered_points'
        ]
    )

    octomap_node = Node(
        package='octomap_server',
        executable='octomap_server_node',
        name='octomap_server',
        output='screen',
        parameters=[
            {'resolution': 0.005},  # Dimensione del singolo voxel (5 cm). Bilanciamento perfetto tra precisione e carico CPU.
            {'frame_id': 'base_footprint'},  # Il frame di riferimento globale (fondamentale per la CBF)
            {'base_frame_id': 'base_footprint'}, # Il frame base del robot
            {'sensor_model/max_range': 2.5},  # Ignora i punti più lontani di 2.5 metri (risparmia CPU)
            {'latch': False},
            {'filter_ground': False} # Mettilo a True se vuoi che l'OctoMap cancelli automaticamente il pavimento
        ],
        remappings=[
            ('cloud_in', '/filtered_cloud') 
        ]
    )

    pcl_perception_node = Node(
        package='triago_perception',
        executable='tabletop_perception_node',
        name='tabletop_perception_node',
        output='screen'
    )

    return LaunchDescription([
        tf_bridge_node,
        throttle_node,
        pcl_perception_node
        # octomap_node
    ])