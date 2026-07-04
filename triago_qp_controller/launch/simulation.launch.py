import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription, 
    ExecuteProcess, 
    LogInfo, 
    RegisterEventHandler, 
    SetEnvironmentVariable,
    TimerAction,
    DeclareLaunchArgument,
    OpaqueFunction
)
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution
from launch.event_handlers import OnProcessExit


# Static world obstacles for the CBF (tables, platforms).
# Format per entry: "name,shape,x,y,z,half_dim0,half_dim1,half_dim2"
# shape: "box" or "cylinder"
STATIC_OBSTACLES_BY_WORLD = {
    'tutorial': [
        'work_table,box,1.0,0.0,0.35,0.3,0.25,0.35',
    ],
    'handover': [
        'picking_table,box,1.0,0.0,0.35,0.3,0.25,0.35',
        'placement_platform,box,0.80,0.55,0.30,0.15,0.15,0.30',
    ],
}


def _create_controller_nodes(context, *args, **kwargs):
    """OpaqueFunction: resolves world_name at runtime and creates CBF + QP nodes
    with the correct static_obstacles parameter for the chosen world."""

    world_name = context.perform_substitution(LaunchConfiguration('world_name'))

    static_obstacles = STATIC_OBSTACLES_BY_WORLD.get(world_name, [])

    cbf_node = Node(
        package='triago_cbf_constructor',
        executable='test1_cbf',
        name='cbf_constructor_node',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'cbf_alpha': 0.5,
            'cbf_safety_margin': 0.03,
            'cbf_detection_horizon': 0.20,
            'cbf_k_brake': 0.5,
            'static_obstacles': static_obstacles,
        }]
    )

    pkg_share = get_package_share_directory('triago_qp_controller')
    qp_controller_config_path = os.path.join(pkg_share, 'config', 'qp_controller_sim.yaml')
    use_vision = context.perform_substitution(LaunchConfiguration('use_vision'))

    qp_node = Node(
        package='triago_qp_controller',
        executable='qp_controller_node',
        name='qp_controller_node',
        output='screen',
        parameters=[
            qp_controller_config_path,
            {
                'use_sim_time': True,
                'use_vision': use_vision == 'true',
            }
        ]
    )

    start_qp_action = TimerAction(
        period=2.0,
        actions=[
            LogInfo(msg="Starting QP controller node..."),
            qp_node
        ]
    )

    # Also start the teleop target_manager with the matching grasp config
    teleop_share = get_package_share_directory('triago_teleop_arms')
    grasp_config_map = {
        'tutorial': os.path.join(teleop_share, 'config', 'grasp_sim.yaml'),
        'handover': os.path.join(teleop_share, 'config', 'grasp_handover.yaml'),
    }
    grasp_config = grasp_config_map.get(world_name, grasp_config_map['tutorial'])

    strategy = context.perform_substitution(LaunchConfiguration('strategy'))

    teleop_node = Node(
        package='triago_teleop_arms',
        executable='target_manager',
        name='target_manager',
        output='screen',
        emulate_tty=True,
        parameters=[grasp_config, {'strategy': strategy}],
    )

    return [
        LogInfo(msg=f"Controllers switched. Starting CBF, QP, and Teleop for world '{world_name}'..."),
        cbf_node,
        start_qp_action,
        teleop_node,
    ]


def generate_launch_description():
    pkg_share = get_package_share_directory('triago_qp_controller')
    custom_models_path = os.path.join(pkg_share, 'models')
    custom_worlds_path = os.path.join(pkg_share, 'worlds')
    qp_controller_config_path = os.path.join(pkg_share, 'config', 'qp_controller_sim.yaml')
    with open(qp_controller_config_path, 'r') as config_file:
        qp_controller_params = yaml.safe_load(config_file)['qp_controller_node']['ros__parameters']

    set_gazebo_model_path = SetEnvironmentVariable(
        name='GAZEBO_MODEL_PATH', 
        value=custom_models_path
    )

    use_vision_arg = DeclareLaunchArgument(
        'use_vision',
        default_value='false',
    )
    
    use_vision = LaunchConfiguration('use_vision')

    world_name_arg = DeclareLaunchArgument(
        'world_name',
        default_value='tutorial',
        description='World to load: tutorial, handover. '
                    'Also selects the matching grasp config and CBF obstacles.'
    )

    world_name = LaunchConfiguration('world_name')
    start_base_stabilizer = LaunchConfiguration('start_base_stabilizer')

    # 1. Start Gazebo Sim (This includes the PAL tuck_arm node)
    gazebo_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('triago_gazebo'), 'launch', 'triago_gazebo.launch.py'
            ])
        ]),
        launch_arguments=[
            ('end_effector_left', 'pal-pro-gripper'),
            ('end_effector_right', 'pal-pro-gripper'),
            ('world_name', PathJoinSubstitution([custom_worlds_path, world_name])),
        ]
    )

    # 2. Load TSID Controllers (loads them into memory in an inactive state)
    load_tsid_controllers = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('triago_controller_configuration'), 'launch', 'tsid_default_controllers.launch.py'
            ])
        ])
    )

    # 3. Actions to execute ONLY AFTER tuck_arm has finished
    switch_right_arm = ExecuteProcess(
        cmd=[
            'ros2', 'control', 'switch_controllers',
            '--activate', 'arm_right_joint_space_controller_vel',
            '--deactivate', 'arm_right_controller'
        ],
        output='screen'
    )

    switch_left_arm = ExecuteProcess(
        cmd=[
            'ros2', 'control', 'switch_controllers',
            '--activate', 'arm_left_joint_space_controller_vel',
            '--deactivate', 'arm_left_controller'
        ],
        output='screen'
    )

    switch_head_arm = ExecuteProcess(
        cmd=[
            'ros2', 'control', 'switch_controllers',
            '--activate', 'arm_head_joint_space_controller_vel',
            '--deactivate', 'arm_head_controller'
        ],
        output='screen'
    )

    rviz_config_path = PathJoinSubstitution([
        FindPackageShare('triago_qp_controller'), 
        'rviz',                                  
        'rviz2.conf.rviz'                             
    ])

    rviz_visual = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_path]
    )

    image_visualizer_node = Node(
        package='triago_qp_controller',
        executable='visualizer_node.py',
        name='vision_visualizer_node',
        output='screen',
        parameters=[{
            'camera_link_name': qp_controller_params['camera_link_name'],
            'camera_name_prefix': qp_controller_params['camera_name_prefix'],
            'camera_optical_frame_name': qp_controller_params['camera_optical_frame_name'],
            'optical_translation': qp_controller_params['optical_translation'],
            'optical_rpy': qp_controller_params['optical_rpy'],
            'left_ee_frame_name': qp_controller_params['left_ee_frame_name'],
            'right_ee_frame_name': qp_controller_params['right_ee_frame_name']
        }]
    )

    base_stabilizer = Node(
        package='triago_qp_controller',
        executable='base_stabilizer_node.py',
        name='base_stabilizer',
        output='screen',
        parameters=[os.path.join(pkg_share, 'config', 'base_sim.yaml')],
        condition=IfCondition(start_base_stabilizer),
    )

    # 4. Event Handlers for sequential logic

    # After controller switch completes, start CBF + QP + Teleop via OpaqueFunction
    # (resolves world_name to select correct static obstacles and grasp config)
    start_simulation_controllers = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=switch_head_arm,
            on_exit=[OpaqueFunction(function=_create_controller_nodes)]
        )
    )

    # This listens for any process exiting. If the exited process contains 'tuck_arm', it triggers the switch.
    handle_tuck_arm_exit = RegisterEventHandler(
        event_handler=OnProcessExit(
            on_exit=lambda event, context: (
                [
                    LogInfo(msg="tuck_arm finished! Safely switching controllers..."),
                    switch_right_arm,
                    switch_left_arm,
                    switch_head_arm,
                    rviz_visual,
                    image_visualizer_node
                ]
                if 'tuck_arm.py' in event.action.cmd[0] or 'tuck_arm' in event.action.name
                else []
            )
        )
    )

    return LaunchDescription([
        set_gazebo_model_path,
        use_vision_arg,
        world_name_arg,
        DeclareLaunchArgument(
            'start_base_stabilizer', default_value='true',
            description='Run the Gazebo-only base stabilizer.'),
        DeclareLaunchArgument(
            'strategy', default_value='rviz',
            description='Teleop strategy: rviz, keyboard, joypad, haption_direct, haption_clutch, haption_joystick'),
        gazebo_sim,
        load_tsid_controllers,
        handle_tuck_arm_exit,
        base_stabilizer,
        start_simulation_controllers
    ])
