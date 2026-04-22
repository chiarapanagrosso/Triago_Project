import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, ExecuteProcess, LogInfo, RegisterEventHandler, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution
from launch.event_handlers import OnProcessExit

def generate_launch_description():
    pkg_share = get_package_share_directory('triago_qp_controller')
    custom_models_path = os.path.join(pkg_share, 'models')
    custom_worlds_path = os.path.join(pkg_share, 'worlds')

    set_gazebo_model_path = SetEnvironmentVariable(
        name='GAZEBO_MODEL_PATH', 
        value=custom_models_path
    )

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
            # ('world_name', custom_worlds_path + '/pick_and_place'),
        ]
    )

    # 2. Load TSID Controllers (Can happen anytime, it just loads them into memory)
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
        output='screen'
    )

    # 4. The Magic: Register an Event Handler
    # This listens for any process exiting. If the exited process contains 'tuck_arm' 
    # in its command line execution, it triggers our sequence.
    handle_tuck_arm_exit = RegisterEventHandler(
        event_handler=OnProcessExit(
            on_exit=lambda event, context: (
                [
                    LogInfo(msg="[QP Controller] tuck_arm finished! Safely switching controllers..."),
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
        gazebo_sim,
        load_tsid_controllers,
        handle_tuck_arm_exit
    ])