import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _load_qp_params(environment):
    pkg_share = get_package_share_directory('triago_qp_controller')
    config_name = 'qp_controller_sim.yaml' if environment == 'simulation' else 'qp_controller_real.yaml'
    config_path = os.path.join(pkg_share, 'config', config_name)
    with open(config_path, 'r') as config_file:
        return yaml.safe_load(config_file)['qp_controller_node']['ros__parameters']


def _setup_launch(context, *args, **kwargs):
    environment = LaunchConfiguration('environment').perform(context)
    if environment not in ('simulation', 'real'):
        raise RuntimeError("environment must be either 'simulation' or 'real'")

    qp_controller_params = _load_qp_params(environment)
    camera_name = qp_controller_params['camera_name_prefix'].strip('/')
    use_sim_time = environment == 'simulation'
    sim_time_param = {'use_sim_time': use_sim_time}
    publish_camera_tf = LaunchConfiguration('publish_camera_tf').perform(context).lower() in ('true', '1', 'yes')

    actions = []

    if use_sim_time:
        actions.append(Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='sim_camera_tf_bridge',
            parameters=[sim_time_param],
            arguments=[
                '0', '0', '0', '-1.5708', '0', '-1.5708',
                qp_controller_params['camera_link_name'],
                f'{camera_name}_depth_optical_frame'
            ]
        ))
    elif publish_camera_tf:
        camera_mount_translation = [str(value) for value in qp_controller_params['camera_mount_translation']]
        camera_mount_quaternion = [str(value) for value in qp_controller_params['camera_mount_quaternion_xyzw']]
        optical_translation = [str(value) for value in qp_controller_params['optical_translation']]
        optical_rpy = [str(value) for value in qp_controller_params['optical_rpy']]

        actions.extend([
            Node(
                package='tf2_ros',
                executable='static_transform_publisher',
                name='real_camera_mount_tf',
                parameters=[sim_time_param],
                arguments=[
                    *camera_mount_translation,
                    *camera_mount_quaternion,
                    qp_controller_params['camera_mount_parent_frame'],
                    qp_controller_params['camera_link_name']
                ]
            ),
        ])

    actions.append(Node(
        package='topic_tools',
        executable='throttle',
        name='pointcloud_throttler_for_moveit',
        parameters=[sim_time_param],
        arguments=[
            'messages',
            f'/{camera_name}/depth/color/points',
            LaunchConfiguration('throttle_rate'),
            '/throttle_filtering_points/filtered_points'
        ]
    ))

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

    actions.append(Node(
        package='triago_perception',
        executable='tabletop_perception_node',
        name='tabletop_perception_node',
        output='screen',
        parameters=[sim_time_param],
    ))

    # Keep the OctoMap node defined but disabled, matching the previous launch behaviour.
    if LaunchConfiguration('start_octomap').perform(context).lower() in ('true', '1', 'yes'):
        actions.append(octomap_node)

    return actions


def generate_launch_description():
    environment_arg = DeclareLaunchArgument(
        'environment',
        default_value='simulation',
        choices=['simulation', 'real'],
        description='Selects the QP controller camera profile used by perception.'
    )

    throttle_rate_arg = DeclareLaunchArgument(
        'throttle_rate',
        default_value='10.0',
        description='Maximum point cloud rate published on /filtered_cloud.'
    )

    start_octomap_arg = DeclareLaunchArgument(
        'start_octomap',
        default_value='false',
        description='Start the optional OctoMap server consuming /filtered_cloud.'
    )

    publish_camera_tf_arg = DeclareLaunchArgument(
        'publish_camera_tf',
        default_value='false',
        description='Publish the real camera mount and optical static TFs required by tabletop perception.'
    )

    return LaunchDescription([
        environment_arg,
        throttle_rate_arg,
        start_octomap_arg,
        publish_camera_tf_arg,
        OpaqueFunction(function=_setup_launch),
    ])
