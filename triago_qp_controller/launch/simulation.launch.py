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
    TimerAction
)
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution
from launch.event_handlers import OnProcessExit

def generate_launch_description():
    pkg_share = get_package_share_directory('triago_qp_controller')
    custom_models_path = os.path.join(pkg_share, 'models')
    custom_worlds_path = os.path.join(pkg_share, 'worlds')
    # Allow the tuning framework (triago_tuning) to inject a per-run QP config by
    # setting TRIAGO_QP_CONFIG. Falls back to the normal config when unset, so
    # nothing changes for a regular launch.
    qp_controller_config_path = os.environ.get(
        'TRIAGO_QP_CONFIG',
        os.path.join(pkg_share, 'config', 'qp_controller_sim.yaml'))
    with open(qp_controller_config_path, 'r') as config_file:
        qp_controller_params = yaml.safe_load(config_file)['qp_controller_node']['ros__parameters']

    # For unattended batch tuning, skip RViz/visualizer unless TRIAGO_RUN_RVIZ=1.
    run_rviz = os.environ.get('TRIAGO_RUN_RVIZ', '1') not in ('0', 'false', 'False', '')

    # Allow the tuning framework to inject per-run CBF-node parameter overrides by
    # setting TRIAGO_CBF_PARAMS to a YAML params file path. Falls back to the
    # inline defaults below when unset.
    cbf_params_file = os.environ.get('TRIAGO_CBF_PARAMS', '')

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
        default_value = 'tutorial'
    )

    camera_model_arg = DeclareLaunchArgument(
        'camera_model',
        default_value='orbbec-astra-pro',
        description="Camera model to load; set to 'no-camera' to disable the RealSense plugin."
    )

    world_name = LaunchConfiguration('world_name')
    camera_model = LaunchConfiguration('camera_model')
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
            ('camera_model', camera_model),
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

    # 4. Define custom controller nodes (previously in simulation.launch.py)
    cbf_node_parameters = [{
        'use_sim_time': True,
        # --- CBF safety knobs (raised for safety; tune & re-validate on the obstacle test) ---
        'cbf_alpha': 0.5,              # class-K gain (lower = more conservative approach)
        'cbf_safety_margin': 0.03,     # hard standoff from contact [m]
        'cbf_detection_horizon': 0.20, # start braking this far out [m] (was 0.10)
        'cbf_k_brake': 0.5,            # predictive braking lookahead [s]
    }]
    if cbf_params_file:
        # A per-run YAML overrides/augments the inline defaults above (used by
        # the triago_tuning framework to sweep the CBF-node knobs).
        cbf_node_parameters.append(cbf_params_file)

    cbf_node = Node(
        package='triago_cbf_constructor',
        executable='test1_cbf', 
        name='cbf_constructor_node',
        output='screen',
        parameters=cbf_node_parameters
    )

    qp_node = Node(
        package='triago_qp_controller',
        executable='qp_controller_node', 
        name='qp_controller_node',
        output='screen',
        # Target positions omitted to remain null by default
        parameters=[
            qp_controller_config_path,
            {
                'use_sim_time': True,
                'use_vision': use_vision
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

    # 5. Event Handlers for sequential logic
    
    # Trigger sequence for simulation controllers:
    # Listens to the exit of switch_head_arm to ensure the switching phase is complete.
    start_simulation_controllers = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=switch_head_arm,
            on_exit=[
                LogInfo(msg="Controllers switched successfully. Launching CBF and QP nodes..."),
                cbf_node,
                start_qp_action
            ]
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
                ]
                + ([rviz_visual, image_visualizer_node] if run_rviz else [])
                if 'tuck_arm.py' in event.action.cmd[0] or 'tuck_arm' in event.action.name
                else []
            )
        )
    )

    return LaunchDescription([
        set_gazebo_model_path,
        use_vision_arg,
        world_name_arg,
        camera_model_arg,
        gazebo_sim,
        load_tsid_controllers,
        handle_tuck_arm_exit,
        DeclareLaunchArgument(
            'start_base_stabilizer', default_value='true',
            description='Run the Gazebo-only base stabilizer.'),
        base_stabilizer,
        start_simulation_controllers
    ])
