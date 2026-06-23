import os
import subprocess
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration
from launch.actions import (
    IncludeLaunchDescription, 
    DeclareLaunchArgument,
    ExecuteProcess, 
    RegisterEventHandler, 
    GroupAction, 
    EmitEvent, 
    LogInfo,
    OpaqueFunction,
    TimerAction
)
from launch.conditions import IfCondition, UnlessCondition
from launch.events import Shutdown
from launch.event_handlers import OnProcessExit, OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    FindExecutable, 
    PythonExpression, 
    PathJoinSubstitution
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    ld = LaunchDescription()
    pkg_share = get_package_share_directory('triago_qp_controller')
    qp_controller_config_path = os.path.join(pkg_share, 'config', 'qp_controller_real.yaml')
    with open(qp_controller_config_path, 'r') as config_file:
        qp_controller_params = yaml.safe_load(config_file)['qp_controller_node']['ros__parameters']
    grasp_translation = [str(value) for value in qp_controller_params['grasp_translation']]
    grasp_rpy = [str(value) for value in qp_controller_params['grasp_rpy']]


    use_vision_arg = DeclareLaunchArgument(
        'use_vision',
        default_value='false'
    )

    use_vision = LaunchConfiguration('use_vision')
    # 1. Define visualizer nodes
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

    static_tf_left = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_tf_left_grasping',
        arguments=[
            *grasp_translation,
            *grasp_rpy,
            qp_controller_params['left_gripper_base_link_name'],
            qp_controller_params['left_ee_frame_name']
        ]
    )

    static_tf_right = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_tf_right_grasping',
        arguments=[
            *grasp_translation,
            *grasp_rpy,
            qp_controller_params['right_gripper_base_link_name'],
            qp_controller_params['right_ee_frame_name']
        ]
    )

    # 2. Define custom controller nodes for the Real Hardware
    cbf_node = Node(
        package='triago_cbf_constructor',
        executable='test1_cbf', 
        name='cbf_constructor_node',
        output='screen',
        parameters=[{'use_sim_time': False}] # Explicitly False for real hardware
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
                'use_sim_time': False,
                'use_vision': use_vision
            }
        ] # Explicitly False for real hardware
    )

    start_qp_action = TimerAction(
        period=2.0,
        actions=[
            LogInfo(msg="Starting QP controller node..."),
            qp_node
        ]
    )

    # Define controllers to switch
    activated_controllers = [
        "arm_right_joint_space_controller_vel",
        "arm_left_joint_space_controller_vel",
        "arm_head_joint_space_controller_vel"
    ]
    
    deactivated_controllers = [
        "arm_right_controller",
        "arm_left_controller",
        "arm_head_controller"
    ]

    tsid_package = "triago_controller_configuration"
    tsid_launch = "tsid_default_controllers.launch.py"

    # 3. Check if the TSID controllers must be loaded
    tsid_checker = ExecuteProcess(
        cmd=[
            FindExecutable(name="ros2"),
            " control list_controllers",
            " | grep -c " + activated_controllers[0],
            " > /tmp/checkTSID"
        ],
        output="screen",
        shell=True
    )

    # Conditionally launch TSID controllers if not present (count == 0)
    tsid_launcher = ExecuteProcess(
        condition=IfCondition(PythonExpression('int(open("/tmp/checkTSID", "r").read(1)) == 0')),
        cmd=[
            FindExecutable(name="ros2"),
            " launch ",
            tsid_package + " ",
            tsid_launch
        ],
        output="screen",
        shell=True
    )

    tsid_unless = ExecuteProcess(
        condition=UnlessCondition(PythonExpression('int(open("/tmp/checkTSID", "r").read(1)) == 0')),
        cmd=[
            "echo 'TSID controllers already loaded in memory.'"
        ],
        output="screen",
        shell=True
    )

    # Route the execution path depending on the checker result
    launch_tsid_process = RegisterEventHandler(
        OnProcessExit(
            target_action=tsid_checker,
            on_exit=[tsid_launcher, tsid_unless]
        )
    )

    # 4. Check active state and switch controllers dynamically
    switch_checkers = []
    switch_controllers = []
    switch_unlesses = []
    switch_processes = []

    for i in range(len(activated_controllers)):
        activated_controller = activated_controllers[i]
        deactivated_controller = deactivated_controllers[i]

        # Check if the desired controller is already ACTIVE (ignoring inactive ones)
        switch_checker = ExecuteProcess(
            cmd=[
                FindExecutable(name="ros2"),
                " control list_controllers",
                " | grep -iv inactive",
                " | grep -c " + activated_controller,
                " > /tmp/checkSwitch-" + activated_controller
            ],
            output="screen",
            shell=True
        )
        switch_checkers.append(switch_checker)

        deactivation_cmd = ""
        if len(deactivated_controller) > 0:
            deactivation_cmd = " --deactivate " + deactivated_controller

        # Perform the switch if the controller is NOT active (count == 0)
        switch_controller = ExecuteProcess(
            condition=IfCondition(PythonExpression('int(open("/tmp/checkSwitch-' + activated_controller + '", "r").read(1)) == 0')),
            cmd=[[
                FindExecutable(name="ros2"),
                " control switch_controllers",
                " --activate " + activated_controller,
                deactivation_cmd
            ]],
            output="screen",
            shell=True
        )
        switch_controllers.append(switch_controller)

        switch_unless = ExecuteProcess(
            condition=UnlessCondition(PythonExpression('int(open("/tmp/checkSwitch-' + activated_controller + '", "r").read(1)) == 0')),
            cmd=[
                "echo '" + activated_controller + " is already active.'"
            ],
            output="screen",
            shell=True
        )
        switch_unlesses.append(switch_unless)

        # Chain the evaluation of the checker to the actual switch action
        switch_process = RegisterEventHandler(
            OnProcessExit(
                target_action=switch_checker,
                on_exit=[switch_controller, switch_unless]
            )
        )
        switch_processes.append(switch_process)

    # Group checkers to execute them together
    switch_checkers_group = GroupAction(switch_checkers)

    # Start checking switches only after TSID is guaranteed to be handled
    switch_setup = RegisterEventHandler(
        OnProcessExit(
            target_action=tsid_launcher,
            on_exit=[switch_checkers_group]
        )
    )
    switch_setup_unless = RegisterEventHandler(
        OnProcessExit(
            target_action=tsid_unless,
            on_exit=[switch_checkers_group]
        )
    )

    switch_processes_group = GroupAction(switch_processes)

    # 5. Spawn User Nodes once the final controller switch process has evaluated
    spawn_process = GroupAction([
        LogInfo(msg="All hardware controllers verified/switched. Launching visualization and control nodes..."),
        static_tf_left,
        static_tf_right,
        rviz_visual,
        image_visualizer_node,
        cbf_node,
        start_qp_action
    ])

    spawn_event = RegisterEventHandler(
        OnProcessExit(
            target_action=switch_controllers[-1],
            on_exit=[spawn_process],
        )
    )
    spawn_event_unless = RegisterEventHandler(
        OnProcessExit(
            target_action=switch_unlesses[-1],
            on_exit=[spawn_process],
        )
    )

    # Close the launch file gracefully if visualizer node dies
    ld.add_action(RegisterEventHandler(
        OnProcessExit(
            target_action=image_visualizer_node,
            on_exit=[
                LogInfo(msg="Vision node closed, triggering safe shutdown..."),
                EmitEvent(event=Shutdown(reason="Vision node closed"))
            ]
        )
    ))

    def switch_back_to_default_controllers(context, *args, **kwargs):
        command = [
            "ros2",
            "control",
            "switch_controllers",
            "--deactivate",
            *activated_controllers,
            "--activate",
            *deactivated_controllers,
        ]

        try:
            subprocess.run(command, check=True, timeout=10.0)
        except FileNotFoundError:
            return [LogInfo(msg="Shutdown controller switch skipped: ros2 executable not found.")]
        except subprocess.TimeoutExpired:
            return [LogInfo(msg="Shutdown controller switch timed out; controllers may still be in QP mode.")]
        except subprocess.CalledProcessError as exc:
            return [LogInfo(msg=f"Shutdown controller switch failed with exit code {exc.returncode}.")]

        return [LogInfo(msg="Hardware controllers restored to default controllers.")]

    ld.add_action(RegisterEventHandler(
        OnShutdown(
            on_shutdown=[
                LogInfo(msg="Shutting down: Reverting hardware to default controllers..."),
                OpaqueFunction(function=switch_back_to_default_controllers)
            ]
        )
    ))

    # Assemble LaunchDescription
    ld.add_action(use_vision_arg)
    ld.add_action(tsid_checker)
    ld.add_action(launch_tsid_process)
    ld.add_action(switch_setup)
    ld.add_action(switch_setup_unless)
    ld.add_action(switch_processes_group)
    ld.add_action(spawn_event)
    ld.add_action(spawn_event_unless)


    return ld
