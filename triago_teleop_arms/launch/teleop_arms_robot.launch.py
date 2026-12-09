"""Launch TRIAGo arm teleoperation for the real robot."""

import os
import subprocess

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, LogInfo, OpaqueFunction, IncludeLaunchDescription,
    SetLaunchConfiguration,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from triago_teleop_arms.condition_mapping import (
    CONDITION_FEEDBACK_STRATEGY, InvalidConditionError, resolve_condition,
    resolve_guidance_renderer, shows_learned_trajectory,
)


# Renderer used when guidance_renderer:= is empty and no condition:= fixes it.
DEFAULT_GUIDANCE_RENDERER = 'vector_field'

HAPTION_STRATEGIES = {'haption_direct', 'haption_clutch', 'haption_joystick'}
HAPTION_NODE_NAMES = {'/virtuose_server', '/virtuose_server_node'}
HAPTION_TOPICS = {'/virtuose/pose', '/virtuose/velocity', '/virtuose/deadman'}


def _resolve_condition_launch_config(context, *args, **kwargs):
    """Resolve the 'condition' launch argument (C/CFI/CFV/CB/CFBI/CFBV) into
    the lower-level 'mode', 'guidance_mode', 'feedback',
    'clutch_guidance_enabled' and 'guidance_renderer' launch configurations
    it implies.

    With 'condition' empty, this only fills an empty 'guidance_renderer'
    with its default and the 'mode'/'guidance_mode'/'feedback' arguments are
    used as given. A non-empty 'condition' OVERRIDES
    mode/guidance_mode/feedback/guidance_renderer with the canonical
    mapping (condition_mapping.py)."""
    condition = context.perform_substitution(LaunchConfiguration('condition'))
    requested_renderer = context.perform_substitution(
        LaunchConfiguration('guidance_renderer'))
    try:
        renderer = resolve_guidance_renderer(
            condition, requested_renderer, DEFAULT_GUIDANCE_RENDERER)
        resolved = resolve_condition(condition) if condition else None
    except InvalidConditionError as exc:
        raise RuntimeError(str(exc)) from exc
    if resolved is None:
        return [SetLaunchConfiguration('guidance_renderer', renderer),
                SetLaunchConfiguration('show_learned_trajectory', 'true')]
    return [
        SetLaunchConfiguration('guidance_renderer', renderer),
        # Pure teleoperation (C) draws no learned trajectory.
        SetLaunchConfiguration(
            'show_learned_trajectory',
            'true' if shows_learned_trajectory(condition) else 'false'),
        SetLaunchConfiguration('mode', 'shared'),
        SetLaunchConfiguration('guidance_mode', resolved['guidance_mode']),
        SetLaunchConfiguration('feedback', CONDITION_FEEDBACK_STRATEGY),
        SetLaunchConfiguration(
            'clutch_guidance_enabled', 'true' if resolved['guidance_enabled'] else 'false'),
        LogInfo(msg=(
            f"condition:={condition.upper()} resolved to mode:=shared, "
            f"guidance_mode:={resolved['guidance_mode']}, "
            f"feedback:={CONDITION_FEEDBACK_STRATEGY}, "
            f"feedback.clutch_shared_autonomy.guidance_enabled:="
            f"{resolved['guidance_enabled']}, guidance_renderer:={renderer}")),
    ]


def _set_pregrasp_height_offset_from_config(context, *args, **kwargs):
    """Set the 'pregrasp_height_offset_m' launch configuration from
    grasp_module.pregrasp_height_offset_m in the config:= YAML, the file the
    grasp module itself loads, so the ProDMP pick path ends at the pose where
    GRASP READY is declared."""
    config_path = context.perform_substitution(LaunchConfiguration('config'))
    with open(config_path, encoding='utf-8') as config_file:
        params = yaml.safe_load(config_file)['/**']['ros__parameters']
    key = 'grasp_module.pregrasp_height_offset_m'
    if key not in params:
        raise RuntimeError(f"'{key}' is missing from {config_path}.")
    return [SetLaunchConfiguration('pregrasp_height_offset_m', str(float(params[key])))]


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
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def _haption_server_running():
    return bool(HAPTION_NODE_NAMES & _ros2_list('node') or HAPTION_TOPICS & _ros2_list('topic'))


def _maybe_start_haption_server(context, *args, **kwargs):
    strategy = context.perform_substitution(LaunchConfiguration('strategy'))
    if strategy not in HAPTION_STRATEGIES:
        return []

    if _haption_server_running():
        return [LogInfo(msg='Haption server already running; reusing existing /virtuose interface.')]

    return [
        Node(
            package='haption_interface', executable='virtuose_server_node', name='virtuose_server',
            output='screen', emulate_tty=True,
            parameters=[
                LaunchConfiguration('virtuose_config'),
                {'virtuose.debug_mode': False,
                 'use_sim_time': ParameterValue(
                     LaunchConfiguration('use_sim_time'), value_type=bool)},
            ],
        )
    ]

def _create_haption_manager_node(context, *args, **kwargs):
    """Build the haption_manager_node Node, adding the
    feedback.clutch_shared_autonomy.guidance_enabled parameter override ONLY
    when 'clutch_guidance_enabled' was explicitly resolved (i.e. condition:=
    was set, or the user passed clutch_guidance_enabled:= directly). Left
    at its default empty string, the YAML value of guidance_enabled is
    used."""
    feedback = context.perform_substitution(LaunchConfiguration('feedback'))
    is_haption = context.perform_substitution(LaunchConfiguration('strategy')) in HAPTION_STRATEGIES
    if not (is_haption and feedback != 'none'):
        return []

    parameters = [
        LaunchConfiguration('feedback_config'),
        {'use_sim_time': ParameterValue(
            LaunchConfiguration('use_sim_time'), value_type=bool)},
    ]
    clutch_guidance_enabled = context.perform_substitution(
        LaunchConfiguration('clutch_guidance_enabled'))
    if clutch_guidance_enabled:
        parameters.append({
            'feedback.clutch_shared_autonomy.guidance_enabled':
                clutch_guidance_enabled == 'true'})

    return [Node(
        package='haption_force_manager', executable='haption_manager_node',
        name='haption_force_manager', output='screen', emulate_tty=True,
        # This OpaqueFunction runs the node for any feedback != 'none'.
        parameters=parameters,
    )]


def generate_launch_description():
    robot_model_dir = os.path.join(
        get_package_share_directory('prodmp_processing'), 'data', 'tutorial')
    share = get_package_share_directory('triago_teleop_arms')
    haption_interface_share = get_package_share_directory('haption_interface')
    config_default = os.path.join(share, 'config', 'teleop_robot.yaml')
    joy_default = os.path.join(share, 'config', 'joypad.yaml')
    strategy = LaunchConfiguration('strategy')
    feedback_config = LaunchConfiguration('feedback_config')
    is_haption = PythonExpression([
        "'", strategy, "' in ['haption_direct', 'haption_clutch', 'haption_joystick']"
    ])
    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time', default_value='false', choices=['true', 'false'],
            description='Clock policy for every coordinated teleoperation, '
                        'ProDMP, arbitration, grasp and haptic-feedback node. '
                        'The real-robot launch must use false.'),
        DeclareLaunchArgument('strategy', default_value='rviz',
                              description='rviz, keyboard, joypad, haption_direct, haption_clutch, or haption_joystick'),
        DeclareLaunchArgument('config', default_value=config_default,
                              description='TargetManager ROS parameter YAML file.'),
        DeclareLaunchArgument('joy_config', default_value=joy_default,
                              description='joy_node ROS parameter YAML file.'),
        DeclareLaunchArgument(
            'virtuose_config',
            default_value=os.path.join(
                haption_interface_share, 'config', 'virtuose_config_desktop.yaml'),
            description='virtuose_server_node ROS parameter YAML file.'),
        # --- Experiment condition selector. Resolved by
        # _resolve_condition_launch_config below, which OVERRIDES
        # mode/guidance_mode/feedback/clutch_guidance_enabled when non-empty.
        # Leave at '' to set mode/guidance_mode/feedback individually.
        DeclareLaunchArgument('condition', default_value='',
                              description="Clutch shared-autonomy experimental condition: "
                                          "C, CFI, CFV, CB, CFBI, or CFBV (case-insensitive). When set, this "
                                          "OVERRIDES mode, guidance_mode, feedback, and "
                                          "clutch_guidance_enabled and guidance_renderer with the canonical mapping "
                                          "(see haption_force_manager/README.md and this "
                                          "package's README for the full table): "
                                          "C=(haptic_only,F=off), CFI/CFV=(haptic_only,F=on, "
                                          "impedance/vector_field renderer), "
                                          "CB=(blending_only,F=off), "
                                          "CFBI/CFBV=(haptic_and_blending,F=on, "
                                          "impedance/vector_field renderer). feedback is always "
                                          "set to clutch_shared_autonomy. Leave empty ('') to "
                                          "use mode/guidance_mode/feedback directly instead."),
        DeclareLaunchArgument('feedback', default_value='none',
                              description='Haption feedback STRATEGY selector (this starts the '
                                          'haption_force_manager node): none or '
                                          'clutch_shared_autonomy (the only strategy). '
                                          'Prefer condition:= over setting this directly for the '
                                          'canonical C/CFI/CFV/CB/CFBI/CFBV experiment. Do NOT confuse with '
                                          'feedback_config (the YAML file path).'),
        # F on/off for feedback:=clutch_shared_autonomy specifically. Empty
        # string (default) means "don't override; use the YAML value of
        # feedback.clutch_shared_autonomy.guidance_enabled". Set automatically
        # by condition:=, or settable directly ('true'/'false').
        DeclareLaunchArgument('clutch_guidance_enabled', default_value='',
                              description="Override for "
                                          "feedback.clutch_shared_autonomy.guidance_enabled "
                                          "('true'/'false'). Empty ('') leaves the YAML value "
                                          "unchanged. Set automatically when condition:= is used."),
        # Selects the physical rendering law for W_guide when F is on. It is
        # handed to the arbitrator, which prepares the matching path geometry
        # and names the renderer in the message. Orthogonal to condition:= --
        # see haption_force_manager/README.md.
        # With condition:= the renderer is part of the condition name and is
        # resolved automatically (a contradicting value is rejected).
        DeclareLaunchArgument('guidance_renderer', default_value='',
                              description="Haptic guidance renderer ('impedance' / "
                                          "'vector_field'), forwarded to the arbitrator. "
                                          "Empty (default) means "
                                          f"'{DEFAULT_GUIDANCE_RENDERER}' without condition:=; "
                                          "with condition:= it is resolved from the condition "
                                          "(CFI/CFBI impedance, CFV/CFBV vector_field)."),
        DeclareLaunchArgument(
            'feedback_config',
            default_value=os.path.join(
                get_package_share_directory('haption_force_manager'),
                'config', 'haption_feedback_desktop.yaml'),
            description='Haption force-manager ROS parameter YAML FILE PATH (not the strategy '
                        'name -- use the feedback arg to pick the strategy). Defaults to the '
                        'conservative Virtuose Desktop profile.'),
        # PURE vs SHARED teleoperation. 'shared' needs the ProDMP reference
        # generators and the shared_autonomy_arbitrator; this launch file
        # starts them when mode:=shared.
        DeclareLaunchArgument('mode', default_value='pure',
                              description="Teleoperation mode: 'pure' (target_manager writes "
                                          "directly to /qp/target_state/<arm>) or 'shared' (target_manager writes to "
                                          "/teleop/target_state/<arm>; the ProDMP reference "
                                          "generator and shared_autonomy_arbitrator are started "
                                          "automatically and publish the blended command on "
                                          "/qp/target_state/<arm>). Set automatically to 'shared' "
                                          "by condition:=."),
        DeclareLaunchArgument('arbitrator_arm', default_value='right',
                              description="Arm driven by the ProDMP reference generator + "
                                          "arbitrator at task startup. Keep 'right' for the "
                                          "right-pick/left-handover workflow."),
        DeclareLaunchArgument(
            'left_handover', default_value='false', choices=['true', 'false'],
            description="If true (and mode:=shared), start the learned left-arm "
                        "handover reference generator and task coordinator. The "
                        "right arm remains the pick/giver arm."),
        DeclareLaunchArgument(
            'left_handover_object_id', default_value='',
            description="Restrict handover activation to one RGB-D object ID. "
                        "Leave empty on hardware so the coordinator follows the "
                        "single box actually held by the giver."),
        DeclareLaunchArgument('guidance_mode', default_value='haptic_only',
                              description="Arbitrator guidance mode (only used when mode:=shared): "
                                          "'haptic_only' (QP follows human target, blend only "
                                          "felt on the handle), 'blending_only' (QP follows the "
                                          "blend, no haptic feedback), or 'haptic_and_blending' "
                                          "(blend forwarded to the QP + felt on handle). Set "
                                          "automatically by condition:=; pair manual "
                                          "'haptic_and_blending' with "
                                          "feedback:=clutch_shared_autonomy."),
        # Resolve condition:= into mode/guidance_mode/feedback/
        # clutch_guidance_enabled/guidance_renderer BEFORE any node/include below reads them.
        OpaqueFunction(function=_resolve_condition_launch_config),
        OpaqueFunction(function=_set_pregrasp_height_offset_from_config),
        Node(
            package='triago_teleop_arms', executable='real_target_manager',
            name='target_manager',
            output='screen', emulate_tty=True,
            parameters=[LaunchConfiguration('config'),
                        {'strategy': strategy,
                         'teleop.mode': LaunchConfiguration('mode'),
                         'use_sim_time': ParameterValue(
                             LaunchConfiguration('use_sim_time'), value_type=bool)}],
        ),
        Node(
            package='triago_teleop_arms', executable='held_object_tracker',
            name='held_object_tracker', output='screen', emulate_tty=True,
            parameters=[{'use_sim_time': ParameterValue(
                LaunchConfiguration('use_sim_time'), value_type=bool)}],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                PathJoinSubstitution([
                    get_package_share_directory('prodmp_processing'),
                    'launch', 'prodmp_reference.launch.py'])]),
            launch_arguments={
                # The real robot uses the models learned from the tutorial
                # world's demonstrations; the arbitrator loads the same folder.
                'model_dir': robot_model_dir,
                'arm': LaunchConfiguration('arbitrator_arm'),
                'use_sim_time': LaunchConfiguration('use_sim_time'),
                'pick_selection_mode': 'single_box',
                'pick_object_id': '',
                # Kept in sync with grasp_module.pregrasp_distance_m /
                # top_down_pregrasp_distance_m in teleop_robot.yaml -- this is
                # the same physical standoff, generated by a different node.
                'pregrasp_distance_m': '0.10',
                'top_down_pregrasp_distance_m': '0.07',
                # Read from the config:= YAML by
                # _set_pregrasp_height_offset_from_config.
                'pregrasp_height_offset_m': LaunchConfiguration('pregrasp_height_offset_m'),
                # The second generator is the left held-object-relative skill.
                # It remains inert until the coordinator publishes an explicit
                # HandoverSkillActivation after the right-arm lift completes.
                'both_arms': LaunchConfiguration('left_handover'),
                'publish_rviz': LaunchConfiguration('show_learned_trajectory'),
            }.items(),
            condition=IfCondition(PythonExpression(["'", LaunchConfiguration('mode'), "' == 'shared'"])),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                PathJoinSubstitution([
                    get_package_share_directory('shared_autonomy_arbitrator'),
                    'launch', 'arbitrator.launch.py'])]),
            launch_arguments={
                'guidance_mode': LaunchConfiguration('guidance_mode'),
                'guidance_renderer': LaunchConfiguration('guidance_renderer'),
                'use_sim_time': LaunchConfiguration('use_sim_time'),
                'model_dir': robot_model_dir,
                # Always launches exactly ONE arbitrator process owning both
                # arm contexts. The coordinator publishes the right -> none ->
                # left task-assistance lifecycle when handover is enabled.
                'initial_assistance_arm': LaunchConfiguration('arbitrator_arm'),
                'rviz_guidance_arrow': LaunchConfiguration('show_learned_trajectory'),
            }.items(),
            condition=IfCondition(PythonExpression(["'", LaunchConfiguration('mode'), "' == 'shared'"])),
        ),
        Node(
            package='triago_teleop_arms',
            executable='handover_task_coordinator',
            name='handover_task_coordinator',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool),
                'giver_arm': LaunchConfiguration('arbitrator_arm'),
                'receiver_arm': 'left',
                'target_object_id': LaunchConfiguration(
                    'left_handover_object_id'),
                # RGB-D exploration freezes this transient-local snapshot
                # before teleoperation normally starts.
                'snapshot_topic': '/perception/world_snapshot',
                # Kept in sync with grasp_module.pregrasp_distance_m /
                # top_down_pregrasp_distance_m in teleop_robot.yaml.
                'pregrasp_distance_m': 0.10,
                'top_down_pregrasp_distance_m': 0.07,
            }],
            condition=IfCondition(PythonExpression([
                "'", LaunchConfiguration('left_handover'), "' == 'true' and '",
                LaunchConfiguration('mode'), "' == 'shared'",
            ])),
        ),
        Node(
            package='joy', executable='joy_node', name='joy_node', output='screen',
            parameters=[LaunchConfiguration('joy_config'), {
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool)}],
            condition=IfCondition(PythonExpression(["'", strategy, "' == 'joypad'"])),
        ),
        OpaqueFunction(function=_maybe_start_haption_server),
        Node(
            package='haption_force_manager', executable='haption_force_router',
            name='haption_force_router', output='screen', emulate_tty=True,
            parameters=[feedback_config, {'use_sim_time': ParameterValue(
                LaunchConfiguration('use_sim_time'), value_type=bool)}],
            condition=IfCondition(is_haption),
        ),
        OpaqueFunction(function=_create_haption_manager_node),
    ])
