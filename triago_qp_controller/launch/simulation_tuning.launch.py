"""
simulation_tuning.launch.py
===========================

Headless, parameter-injectable variant of ``simulation.launch.py`` used by the
``triago_tuning`` auto-tuning framework. It brings up exactly the same node graph
(Gazebo + TSID controllers + CBF constructor + QP controller) but:

* **runs headless** by default (``gui:=false``): RViz and the image visualiser
  are skipped, and the ``gui`` flag is forwarded to the Gazebo bring-up as
  ``gzclient`` so the Gazebo client window is not started. This lets the tuner
  run many simulations back-to-back, much faster.
* **injects per-run parameters**: ``qp_config`` selects the QP controller YAML
  and ``cbf_params_file`` selects a YAML of CBF-node parameters, so each tuning
  run can override the knobs under test without editing any tracked file.

Launch arguments
----------------
  gui               (default: false)  start RViz / image visualiser / gzclient
  world_name        (default: tutorial)
  use_vision        (default: false)
  qp_config         (default: <pkg>/config/qp_controller_sim.yaml)
  cbf_params_file   (default: '' -> use the built-in safe defaults below)
  start_base_stabilizer (default: true)

NOTE: the ``gui`` flag is forwarded to ``triago_gazebo.launch.py`` as its
``gzclient`` argument (i.e. ``gui:=false`` -> ``gzclient:=false`` -> headless),
matching this project's bring-up. If your Gazebo launch used a different name
(e.g. ``gui`` or ``headless``), change the single marked line below.
"""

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
    OpaqueFunction,
)
from launch.substitutions import LaunchConfiguration
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution
from launch.event_handlers import OnProcessExit


def _build(context, *args, **kwargs):
    pkg_share = get_package_share_directory('triago_qp_controller')
    custom_models_path = os.path.join(pkg_share, 'models')
    custom_worlds_path = os.path.join(pkg_share, 'worlds')

    gui = LaunchConfiguration('gui')
    gui_str = context.perform_substitution(gui).lower()
    gui_on = gui_str in ('true', '1', 'yes')

    world_name = LaunchConfiguration('world_name')
    use_vision = LaunchConfiguration('use_vision')
    start_base_stabilizer = LaunchConfiguration('start_base_stabilizer')

    qp_config = context.perform_substitution(LaunchConfiguration('qp_config'))
    if not qp_config:
        qp_config = os.path.join(pkg_share, 'config', 'qp_controller_sim.yaml')
    cbf_params_file = context.perform_substitution(LaunchConfiguration('cbf_params_file'))

    with open(qp_config, 'r') as f:
        qp_controller_params = yaml.safe_load(f)['qp_controller_node']['ros__parameters']

    set_gazebo_model_path = SetEnvironmentVariable(
        name='GAZEBO_MODEL_PATH', value=custom_models_path)

    # 1. Gazebo (headless unless gui:=true). 'gui' forwarded to the bring-up.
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
            # This project's triago_gazebo declares 'gzclient' as a choice arg that
            # only accepts the capitalised strings 'True'/'False' (gzclient:=False
            # -> headless). Map our gui flag to exactly that. Change the arg NAME
            # here (and/or the accepted values) if your Gazebo bring-up differs.
            ('gzclient', 'True' if gui_on else 'False'),
        ]
    )

    load_tsid_controllers = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('triago_controller_configuration'),
                'launch', 'tsid_default_controllers.launch.py'
            ])
        ])
    )

    switch_right_arm = ExecuteProcess(cmd=[
        'ros2', 'control', 'switch_controllers',
        '--activate', 'arm_right_joint_space_controller_vel',
        '--deactivate', 'arm_right_controller'], output='screen')
    switch_left_arm = ExecuteProcess(cmd=[
        'ros2', 'control', 'switch_controllers',
        '--activate', 'arm_left_joint_space_controller_vel',
        '--deactivate', 'arm_left_controller'], output='screen')
    switch_head_arm = ExecuteProcess(cmd=[
        'ros2', 'control', 'switch_controllers',
        '--activate', 'arm_head_joint_space_controller_vel',
        '--deactivate', 'arm_head_controller'], output='screen')

    # GUI-only nodes
    gui_nodes = []
    if gui_on:
        rviz_config_path = PathJoinSubstitution([
            FindPackageShare('triago_qp_controller'), 'rviz', 'rviz2.conf.rviz'])
        gui_nodes.append(Node(package='rviz2', executable='rviz2', name='rviz2',
                              output='screen', arguments=['-d', rviz_config_path]))
        gui_nodes.append(Node(
            package='triago_qp_controller', executable='visualizer_node.py',
            name='vision_visualizer_node', output='screen',
            parameters=[{
                'camera_link_name': qp_controller_params['camera_link_name'],
                'camera_name_prefix': qp_controller_params['camera_name_prefix'],
                'camera_optical_frame_name': qp_controller_params['camera_optical_frame_name'],
                'optical_translation': qp_controller_params['optical_translation'],
                'optical_rpy': qp_controller_params['optical_rpy'],
                'left_ee_frame_name': qp_controller_params['left_ee_frame_name'],
                'right_ee_frame_name': qp_controller_params['right_ee_frame_name'],
            }]))

    base_stabilizer = Node(
        package='triago_qp_controller', executable='base_stabilizer_node.py',
        name='base_stabilizer', output='screen',
        parameters=[os.path.join(pkg_share, 'config', 'base_sim.yaml')],
        condition=IfCondition(start_base_stabilizer))

    # CBF node: built-in safe defaults, overridable by a params file.
    cbf_default_params = {
        'use_sim_time': True,
        'cbf_alpha': 0.5,
        'cbf_safety_margin': 0.03,
        'cbf_detection_horizon': 0.20,
        'cbf_k_brake': 0.5,
    }
    cbf_parameters = [cbf_default_params]
    if cbf_params_file:
        # a YAML param file overrides / augments the inline defaults
        cbf_parameters = [{'use_sim_time': True}, cbf_params_file]
    cbf_node = Node(
        package='triago_cbf_constructor', executable='test1_cbf',
        name='cbf_constructor_node', output='screen', parameters=cbf_parameters)

    qp_node = Node(
        package='triago_qp_controller', executable='qp_controller_node',
        name='qp_controller_node', output='screen',
        parameters=[qp_config, {'use_sim_time': True, 'use_vision': use_vision}])

    start_qp_action = TimerAction(period=2.0, actions=[
        LogInfo(msg="Starting QP controller node..."), qp_node])

    start_simulation_controllers = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=switch_head_arm,
            on_exit=[LogInfo(msg="Controllers switched. Launching CBF + QP..."),
                     cbf_node, start_qp_action]))

    handle_tuck_arm_exit = RegisterEventHandler(
        event_handler=OnProcessExit(
            on_exit=lambda event, context: (
                [LogInfo(msg="tuck_arm finished! Switching controllers..."),
                 switch_right_arm, switch_left_arm, switch_head_arm] + gui_nodes
                if 'tuck_arm.py' in event.action.cmd[0] or 'tuck_arm' in event.action.name
                else [])))

    return [set_gazebo_model_path, gazebo_sim, load_tsid_controllers,
            handle_tuck_arm_exit, base_stabilizer, start_simulation_controllers]


def generate_launch_description():
    pkg_share = get_package_share_directory('triago_qp_controller')
    default_qp = os.path.join(pkg_share, 'config', 'qp_controller_sim.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false',
                              description='Start RViz / image visualiser / gzclient.'),
        DeclareLaunchArgument('world_name', default_value='tutorial'),
        DeclareLaunchArgument('use_vision', default_value='false'),
        DeclareLaunchArgument('qp_config', default_value=default_qp,
                              description='QP controller parameter YAML (per-run override).'),
        DeclareLaunchArgument('cbf_params_file', default_value='',
                              description='CBF-node parameter YAML (per-run override).'),
        DeclareLaunchArgument('start_base_stabilizer', default_value='true'),
        OpaqueFunction(function=_build),
    ])
