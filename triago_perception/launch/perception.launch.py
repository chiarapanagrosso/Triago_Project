import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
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

    # --- Single-source guard (engineering brief, Section 1.4). -------------
    # Exactly one node may be the authoritative publisher on
    # /perception/bounding_boxes at a time: either this package's real
    # point-cloud pipeline ('rgbd'), the Gazebo ground-truth stand-in
    # ('gazebo_groundtruth', started separately by
    # triago_qp_controller/launch/simulation.launch.py), or neither ('none').
    # This launch file only ever controls the 'rgbd' nodes; it is documented
    # here so the same enum/convention is used on both sides.
    perception_source = LaunchConfiguration('perception_source').perform(context)
    if perception_source not in ('rgbd', 'gazebo_groundtruth', 'none'):
        raise RuntimeError("perception_source must be one of: rgbd, gazebo_groundtruth, none")

    qp_controller_params = _load_qp_params(environment)
    camera_name = qp_controller_params['camera_name_prefix'].strip('/')
    use_sim_time = environment == 'simulation'
    sim_time_param = {'use_sim_time': use_sim_time}
    publish_camera_tf = LaunchConfiguration('publish_camera_tf').perform(context).lower() in ('true', '1', 'yes')

    actions = []

    if perception_source != 'rgbd':
        actions.append(LogInfo(msg=(
            f"perception_source='{perception_source}': tabletop_perception_node, "
            "table_footprint_adapter, object_shape_adapter and "
            "scene_contract_adapter will NOT be started by this launch file. "
            "Ensure the intended source (e.g. gazebo_groundtruth_obstacles.py) "
            "is the only node publishing on /perception/bounding_boxes."
        )))
        return actions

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

    perception_share = get_package_share_directory('triago_perception')
    tabletop_perception_config_path = os.path.join(
        perception_share, 'config', 'tabletop_perception.yaml')

    # The existing C++ node keeps ownership of point-cloud preprocessing,
    # support-plane selection, object extraction and persistent tracking. Its
    # raw table geometry is corrected first, graspable OBBs are then classified,
    # and the final adapter applies stable IDs and canonical convergence.
    # /filtered_cloud and all upstream processing remain exactly unchanged.
    actions.append(Node(
        package='triago_perception',
        executable='tabletop_perception_node',
        name='tabletop_perception_node',
        output='screen',
        parameters=[tabletop_perception_config_path, sim_time_param],
        remappings=[
            ('perception/bounding_boxes', '/perception/internal/raw_bounding_boxes'),
            ('perception/table_pose', '/perception/internal/table_pose'),
            ('perception/tracked_scene', '/perception/internal/tracked_scene'),
            ('perception/world_snapshot', '/perception/internal/world_snapshot'),
        ],
    ))

    # Select one connected physical tabletop, fit its edge-aligned rectangle and
    # filter graspable markers to that support surface. Output is still an
    # internal conservative geometry stream; it is not yet canonical.
    actions.append(Node(
        package='triago_perception',
        executable='table_footprint_adapter.py',
        name='table_footprint_adapter',
        output='screen',
        parameters=[tabletop_perception_config_path, sim_time_param],
    ))

    # Fit upright box/cylinder hypotheses using /perception/objects_cloud and
    # the corrected per-track OBBs. Ambiguous targets remain UNKNOWN CUBEs;
    # under-table obstacles are intentionally passed through unchanged.
    actions.append(Node(
        package='triago_perception',
        executable='object_shape_adapter.py',
        name='object_shape_adapter',
        output='screen',
        parameters=[tabletop_perception_config_path, sim_time_param],
    ))

    # Apply the canonical downstream contract after table and object geometry
    # refinement. This node rewrites object IDs, completes SupportSurface
    # metadata and owns /perception/{bounding_boxes,tracked_scene,world_snapshot}.
    actions.append(Node(
        package='triago_perception',
        executable='scene_contract_adapter.py',
        name='scene_contract_adapter',
        output='screen',
        parameters=[tabletop_perception_config_path, sim_time_param],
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

    perception_source_arg = DeclareLaunchArgument(
        'perception_source',
        default_value='rgbd',
        choices=['rgbd', 'gazebo_groundtruth', 'none'],
        description=(
            'Selects which node is authoritative on /perception/bounding_boxes. '
            "'rgbd' starts tabletop_perception_node plus the table, shape and "
            "scene-contract adapters. 'gazebo_groundtruth' and 'none' both SKIP "
            "the RGB-D pipeline -- 'gazebo_groundtruth' assumes "
            'triago_qp_controller/launch/simulation.launch.py (or another launch '
            'file) is running gazebo_groundtruth_obstacles.py instead. Only one '
            'source should ever be active at a time; running two nodes that '
            'publish on /perception/bounding_boxes simultaneously produces '
            'interleaved/conflicting obstacles in the CBF.'
        )
    )

    return LaunchDescription([
        environment_arg,
        throttle_rate_arg,
        start_octomap_arg,
        publish_camera_tf_arg,
        perception_source_arg,
        OpaqueFunction(function=_setup_launch),
    ])
