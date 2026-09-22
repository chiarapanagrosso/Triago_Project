"""Launch TRIAGo arm teleoperation for the Gazebo handover simulation."""

import os
import subprocess

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from triago_teleop_arms.condition_mapping import (
    InvalidConditionError,
    resolve_condition,
)


HAPTION_NODE_NAMES = {'/virtuose_server', '/virtuose_server_node_config'}
HAPTION_TOPICS = {'/virtuose/pose', '/virtuose/velocity', '/virtuose/deadman'}
FEEDBACK_STRATEGIES = {
    'none': 'none',
    'sync': 'clutch_shared_autonomy',
    'shared_guidance': 'clutch_shared_autonomy',
}


def _default_world_name():
    """Read the simulation world from the QP controller configuration."""
    try:
        qp_controller_share = get_package_share_directory(
            'triago_qp_controller')
    except LookupError:
        return 'tutorial'
    config_path = os.path.join(
        qp_controller_share,
        'config',
        'qp_controller_sim.yaml',
    )
    try:
        with open(config_path, 'r', encoding='utf-8') as config_file:
            data = yaml.safe_load(config_file) or {}
        return str(
            data.get('qp_controller_node', {})
            .get('ros__parameters', {})
            .get('world_name', 'tutorial'))
    except (FileNotFoundError, yaml.YAMLError):
        return 'tutorial'


def _ros2_list(kind):
    try:
        result = subprocess.run(
            ['ros2', kind, 'list'],
            check=True,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return set()
    return {
        line.strip() for line in result.stdout.splitlines() if line.strip()
    }


def _haption_server_running():
    return bool(
        HAPTION_NODE_NAMES & _ros2_list('node')
        or HAPTION_TOPICS & _ros2_list('topic'))


def _launch_value(context, name):
    return context.perform_substitution(LaunchConfiguration(name)).strip()


def _resolve_runtime_configuration(context):
    """Resolve the small public API into the existing runtime parameters."""
    device = _launch_value(context, 'teleop_device').lower()
    haption_mode = _launch_value(context, 'haption_mode').lower()
    condition = _launch_value(context, 'condition').upper()
    requested_blending = _launch_value(context, 'blending').lower() == 'true'
    requested_feedback = _launch_value(context, 'feedback_mode').lower()

    if condition:
        if device != 'haption' or haption_mode != 'clutch':
            raise RuntimeError(
                'condition:=C/CF/CB/CFB requires teleop_device:=haption '
                'and haption_mode:=clutch')
        try:
            resolved_condition = resolve_condition(condition)
        except InvalidConditionError as exc:
            raise RuntimeError(str(exc)) from exc
        blending = resolved_condition['guidance_mode'] in {
            'blending_only', 'haptic_and_blending'}
        guidance_enabled = resolved_condition['guidance_enabled']
        guidance_mode = resolved_condition['guidance_mode']
        feedback_strategy = 'clutch_shared_autonomy'
    else:
        blending = requested_blending
        guidance_enabled = requested_feedback == 'shared_guidance'
        if blending and guidance_enabled:
            guidance_mode = 'haptic_and_blending'
        elif blending:
            guidance_mode = 'blending_only'
        else:
            guidance_mode = 'haptic_only'
        feedback_strategy = FEEDBACK_STRATEGIES[requested_feedback]

    if device != 'haption' and feedback_strategy != 'none':
        raise RuntimeError(
            'feedback_mode requires teleop_device:=haption; blending itself '
            'is available with every teleoperation device')

    # Shared guidance needs the learned reference even when it is felt only on
    # the handle. Canonical experimental conditions also keep the same shared
    # pipeline in every cell. The assisted simulation task is currently the
    # complete right-pick/left-handover task.
    assistance_enabled = bool(condition) or blending or guidance_enabled
    strategy = (
        f'haption_{haption_mode}' if device == 'haption' else device)
    return {
        'device': device,
        'strategy': strategy,
        'condition': condition,
        'blending': blending,
        'guidance_enabled': guidance_enabled,
        'guidance_mode': guidance_mode,
        'feedback_strategy': feedback_strategy,
        'assistance_enabled': assistance_enabled,
        'teleop_mode': 'shared' if assistance_enabled else 'pure',
    }


def _target_manager_node(share, qp_controller_share, world_name, runtime):
    world_sdf_path = os.path.join(
        qp_controller_share, 'worlds', world_name + '.world')
    return Node(
        package='triago_teleop_arms',
        executable='target_manager',
        name='target_manager',
        output='screen',
        emulate_tty=True,
        parameters=[
            os.path.join(share, 'config', 'teleop_sim.yaml'),
            {
                'strategy': runtime['strategy'],
                'teleop.mode': runtime['teleop_mode'],
                'use_sim_time': True,
                'grasp_module.world_sdf_path': world_sdf_path,
            },
        ],
    )


def _haption_server_actions(haption_interface_share):
    """Start the Virtuose bridge unless an existing interface is available."""
    actions = []
    virtuose_config = os.path.join(
        haption_interface_share, 'config', 'virtuose_config.yaml')
    if _haption_server_running():
        actions.append(LogInfo(
            msg='Haption server already running; reusing existing '
                '/virtuose interface.'))
    else:
        actions.append(Node(
            package='haption_interface',
            executable='virtuose_server_node_config',
            name='virtuose_server',
            output='screen',
            emulate_tty=True,
            parameters=[
                virtuose_config,
                {'virtuose.debug_mode': False, 'use_sim_time': True},
            ],
        ))
    return actions


def _haption_force_actions(feedback_manager_share, runtime, renderer):
    """Start force routing and the selected optional feedback strategy."""
    feedback_config = os.path.join(
        feedback_manager_share, 'config', 'haption_feedback_desktop.yaml')
    actions = []

    actions.append(Node(
        package='haption_force_manager',
        executable='haption_force_router',
        name='haption_force_router',
        output='screen',
        emulate_tty=True,
        parameters=[feedback_config, {'use_sim_time': True}],
    ))

    if runtime['feedback_strategy'] != 'none':
        parameters = [
            feedback_config,
            {'feedback.strategy': runtime['feedback_strategy']},
            {'use_sim_time': True},
        ]
        if runtime['feedback_strategy'] == 'clutch_shared_autonomy':
            parameters.extend([
                {
                    'feedback.clutch_shared_autonomy.guidance_enabled':
                        runtime['guidance_enabled'],
                },
                {
                    'feedback.clutch_shared_autonomy.guidance.renderer':
                        renderer,
                },
            ])
        actions.append(Node(
            package='haption_force_manager',
            executable='haption_manager_node',
            name='haption_force_manager',
            output='screen',
            emulate_tty=True,
            parameters=parameters,
        ))
    return actions


def _assistance_actions(runtime):
    prodmp_launch = os.path.join(
        get_package_share_directory('prodmp_processing'),
        'launch', 'prodmp_reference.launch.py')
    arbitrator_launch = os.path.join(
        get_package_share_directory('shared_autonomy_arbitrator'),
        'launch', 'arbitrator.launch.py')
    phase_source = (
        'blended_reference'
        if runtime['guidance_mode'] == 'haptic_and_blending'
        else 'prodmp_rollout')
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(prodmp_launch),
            launch_arguments={
                'arm': 'right',
                'use_sim_time': 'true',
                'pick_selection_mode': 'object_id',
                'pick_object_id': 'black_box',
                # Kept in sync with grasp_module.pregrasp_distance_m /
                # top_down_pregrasp_distance_m in teleop_sim.yaml -- this is
                # the same physical standoff, generated by a different node.
                'pregrasp_distance_m': '0.10',
                'top_down_pregrasp_distance_m': '0.07',
                'rviz_phase_gripper_source': phase_source,
                'both_arms': 'true',
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(arbitrator_launch),
            launch_arguments={
                'guidance_mode': runtime['guidance_mode'],
                'use_sim_time': 'true',
                'initial_assistance_arm': 'right',
            }.items(),
        ),
        Node(
            package='triago_teleop_arms',
            executable='held_object_tracker',
            name='held_object_tracker',
            output='screen',
            emulate_tty=True,
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='triago_teleop_arms',
            executable='handover_task_coordinator',
            name='handover_task_coordinator',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'use_sim_time': True,
                'giver_arm': 'right',
                'receiver_arm': 'left',
                'target_object_id': 'black_box',
                # Kept in sync with grasp_module.pregrasp_distance_m /
                # top_down_pregrasp_distance_m in teleop_sim.yaml.
                'pregrasp_distance_m': 0.10,
                'top_down_pregrasp_distance_m': 0.07,
            }],
        ),
    ]


def _launch_setup(context, *args, **kwargs):
    runtime = _resolve_runtime_configuration(context)
    renderer = _launch_value(context, 'guidance_renderer').lower()
    world_name = _launch_value(context, 'world_name')
    share = get_package_share_directory('triago_teleop_arms')
    qp_controller_share = get_package_share_directory(
        'triago_qp_controller')

    actions = [LogInfo(msg=(
        f"teleop_device:={runtime['device']}, "
        f"strategy:={runtime['strategy']}, "
        f"condition:={runtime['condition'] or '<manual>'}, "
        f"blending:={str(runtime['blending']).lower()}, "
        f"feedback:={runtime['feedback_strategy']}, "
        f"guidance_mode:={runtime['guidance_mode']}, "
        f"task:={'handover' if runtime['assistance_enabled'] else 'none'}")),
    ]

    if runtime['device'] == 'joypad':
        actions.append(Node(
            package='joy',
            executable='joy_node',
            name='joy_node',
            output='screen',
            parameters=[
                os.path.join(share, 'config', 'joypad.yaml'),
                {'use_sim_time': True},
            ],
        ))

    actions.append(_target_manager_node(
        share, qp_controller_share, world_name, runtime))

    if runtime['device'] == 'haption':
        actions.extend(_haption_server_actions(
            get_package_share_directory('haption_interface')))

    if runtime['assistance_enabled']:
        actions.extend(_assistance_actions(runtime))

    if runtime['device'] == 'haption':
        actions.extend(_haption_force_actions(
            get_package_share_directory('haption_force_manager'),
            runtime,
            renderer,
        ))
    return actions


def generate_launch_description():
    """Declare the operator-facing simulation interface."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'teleop_device',
            default_value='haption',
            choices=['rviz', 'keyboard', 'joypad', 'haption'],
            description='Teleoperation input device.'),
        DeclareLaunchArgument(
            'haption_mode',
            default_value='clutch',
            choices=['direct', 'clutch', 'joystick'],
            description='Haption control mode; used only with '
                        'teleop_device:=haption.'),
        DeclareLaunchArgument(
            'blending',
            default_value='false',
            choices=['true', 'false'],
            description='Enable shared-autonomy blending. Available with '
                        'every teleoperation device and currently starts the '
                        'complete handover assistance task.'),
        DeclareLaunchArgument(
            'feedback_mode',
            default_value='sync',
            choices=['none', 'sync', 'shared_guidance'],
            description='Haptic feedback mode; valid only with '
                        'teleop_device:=haption. "sync" renders only the '
                        'clutch_shared_autonomy strategy\'s W_sync spring '
                        '(handle tracks the actual robot EE) with '
                        'guidance_enabled left at its default false, so '
                        'W_guide never engages and the shared-autonomy '
                        'pipeline (target_manager shared mode, reference '
                        'generators, arbitrator) never starts -- unlike '
                        '"shared_guidance", it needs no trained model and '
                        'cannot bias a demonstration recording.'),
        DeclareLaunchArgument(
            'condition',
            default_value='',
            description='Canonical Haption clutch experiment condition: '
                        'C, CF, CB, or CFB (case-insensitive). Overrides '
                        'blending and feedback_mode.'),
        DeclareLaunchArgument(
            'guidance_renderer',
            default_value='impedance',
            choices=['impedance', 'vector_field'],
            description='Renderer for shared haptic guidance.'),
        DeclareLaunchArgument(
            'world_name',
            default_value=_default_world_name(),
            description='Gazebo world name used for grasp-object discovery. '
                        'Defaults to qp_controller_sim.yaml.'),
        OpaqueFunction(function=_launch_setup),
    ])
