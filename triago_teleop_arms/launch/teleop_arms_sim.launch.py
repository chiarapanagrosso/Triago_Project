"""Launch TRIAGo arm teleoperation for the Gazebo grasp simulation."""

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
)


HAPTION_STRATEGIES = {'haption_direct', 'haption_clutch', 'haption_joystick'}
HAPTION_NODE_NAMES = {'/virtuose_server', '/virtuose_server_node_config'}
HAPTION_TOPICS = {'/virtuose/pose', '/virtuose/velocity', '/virtuose/deadman'}


def _resolve_condition_launch_config(context, *args, **kwargs):
    """See teleop_arms_robot.launch.py::_resolve_condition_launch_config --
    identical logic, kept in sync by both files importing the same
    triago_teleop_arms.condition_mapping module (single source of truth for
    the condition -> guidance_mode/guidance_enabled mapping itself)."""
    condition = context.perform_substitution(LaunchConfiguration('condition'))
    if not condition:
        return []
    try:
        resolved = resolve_condition(condition)
    except InvalidConditionError as exc:
        raise RuntimeError(str(exc)) from exc
    return [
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
            f"{resolved['guidance_enabled']}")),
    ]


def _default_world_name():
    """Read the default world name from qp_controller_sim.yaml.

    This is the SAME file read by triago_qp_controller/launch/simulation.launch.py,
    so both launches -- started separately, in separate terminals -- default to
    the same Gazebo world without the user having to pass world_name:=... on
    both command lines. Editing the world_name field in qp_controller_sim.yaml
    once is enough; either launch file can still override it explicitly with
    world_name:=... on the CLI.
    """
    try:
        qp_controller_share = get_package_share_directory('triago_qp_controller')
    except LookupError:
        return 'tutorial'
    config_path = os.path.join(qp_controller_share, 'config', 'qp_controller_sim.yaml')
    try:
        with open(config_path, 'r') as config_file:
            data = yaml.safe_load(config_file) or {}
        return str(data.get('qp_controller_node', {}).get('ros__parameters', {}).get('world_name', 'tutorial'))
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
            package='haption_interface', executable='virtuose_server_node_config', name='virtuose_server',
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
    feedback.clutch_shared_autonomy.guidance_enabled and
    feedback.clutch_shared_autonomy.guidance.renderer parameter overrides
    ONLY when explicitly resolved (condition:=/guidance_renderer:= set, or
    clutch_guidance_enabled:= passed directly). Left at their default empty
    strings, the YAML values govern unchanged -- this keeps
    feedback:=clutch_shared_autonomy usable exactly as any other feedback
    strategy without condition:= (backward compatible). See
    teleop_arms_robot.launch.py for the identical pattern."""
    feedback = context.perform_substitution(LaunchConfiguration('feedback'))
    is_haption = context.perform_substitution(LaunchConfiguration('strategy')) in HAPTION_STRATEGIES
    if not (is_haption and feedback != 'none'):
        return []

    pulse_enabled = context.perform_substitution(LaunchConfiguration('pulse')) == 'true'
    parameters = [
        LaunchConfiguration('feedback_config'),
        {'feedback.strategy': feedback},
        {'feedback.pulse.enabled': pulse_enabled},
        {'use_sim_time': ParameterValue(
            LaunchConfiguration('use_sim_time'), value_type=bool)},
    ]
    clutch_guidance_enabled = context.perform_substitution(
        LaunchConfiguration('clutch_guidance_enabled'))
    if clutch_guidance_enabled:
        parameters.append({
            'feedback.clutch_shared_autonomy.guidance_enabled':
                clutch_guidance_enabled == 'true'})
    guidance_renderer = context.perform_substitution(LaunchConfiguration('guidance_renderer'))
    if guidance_renderer:
        parameters.append({
            'feedback.clutch_shared_autonomy.guidance.renderer': guidance_renderer})

    return [Node(
        package='haption_force_manager', executable='haption_manager_node',
        name='haption_force_manager', output='screen', emulate_tty=True,
        # This OpaqueFunction runs the node for any feedback != 'none'.
        # NOTE: the event topic must match on both sides -- workspace.event.topic
        # (teleop config) and feedback.pulse.event_topic (feedback config) both
        # default to 'teleop/workspace_boundary_event', so no remap is needed.
        parameters=parameters,
    )]


def _create_target_manager_node(context, *args, **kwargs):
    """Create the target_manager node with world_sdf_path resolved at runtime.

    This OpaqueFunction defers the SDF path computation so that CLI overrides
    of world_name (e.g. world_name:=handover) are respected by the grasp module.
    """
    runtime_world_name = context.perform_substitution(LaunchConfiguration('world_name'))

    try:
        qp_controller_share = get_package_share_directory('triago_qp_controller')
        runtime_world_sdf_path = os.path.join(qp_controller_share, 'worlds', runtime_world_name + '.world')
    except LookupError:
        runtime_world_sdf_path = ''

    strategy = context.perform_substitution(LaunchConfiguration('strategy'))
    workspace = context.perform_substitution(LaunchConfiguration('workspace'))
    mode = context.perform_substitution(LaunchConfiguration('mode'))
    # use_sim_time MUST be true in simulation. target_manager integrates the
    # teleop reference on its control-loop timer (self.create_timer -> node clock)
    # and stamps QpTarget with the node clock. With use_sim_time=true the timer
    # fires on /clock (simulation time), so the reference advances at the correct
    # sim rate and the (sim-time) QP controller consumes target updates at a
    # consistent sim cadence. Without it the node runs on WALL time; at RTF != 1
    # (e.g. 0.5 in Gazebo) the reference stream desyncs from the QP's sim-time
    # loop -> glitchy teleoperated arm motion (the head, which has no external
    # reference, stays smooth). This is the teleop-side counterpart of the QP
    # sim-time fix; every timer-driven node feeding the QP must share this policy.
    use_sim_time = context.perform_substitution(
        LaunchConfiguration('use_sim_time')).lower() == 'true'
    pregrasp_distance = 0.15
    top_down_pregrasp_distance = 0.15

    return [Node(
        package='triago_teleop_arms', executable='target_manager', name='target_manager',
        output='screen', emulate_tty=True,
        # workspace.enabled overrides the config YAML so operators can turn on
        # reference clamping from the CLI without editing YAML (default false).
        parameters=[LaunchConfiguration('config'),
                    {'strategy': strategy,
                     'workspace.enabled': workspace == 'true',
                     'teleop.mode': mode,
                     'use_sim_time': use_sim_time,
                     'grasp_module.pregrasp_distance_m': pregrasp_distance,
                     'grasp_module.top_down_pregrasp_distance_m':
                         top_down_pregrasp_distance,
                     'grasp_module.world_sdf_path': runtime_world_sdf_path}],
    )]





def generate_launch_description():
    share = get_package_share_directory('triago_teleop_arms')
    haption_interface_share = get_package_share_directory('haption_interface')

    # The world SDF path for grasp module auto-discovery is now computed at
    # runtime inside an OpaqueFunction to respect the CLI world_name override.

    # Map of world_name -> grasp config file. When the user passes
    # world_name:=handover (matching the simulation.launch.py arg), the
    # appropriate config is selected automatically. An explicit `config` arg
    # still overrides this mapping.
    joy_default = os.path.join(share, 'config', 'joypad.yaml')
    strategy = LaunchConfiguration('strategy')
    feedback_config = LaunchConfiguration('feedback_config')
    # Optional CLI switch to turn the workspace clamp on without editing YAML.
    # Defaults to 'false' so behaviour is unchanged. (The boundary-pulse
    # override is read directly inside _create_haption_manager_node.)
    workspace = LaunchConfiguration('workspace')
    is_haption = PythonExpression([
        "'", strategy, "' in ['haption_direct', 'haption_clutch', 'haption_joystick']"
    ])

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true',
                              choices=['true', 'false'],
                              description='Use the Gazebo /clock (simulation time) for the teleop '
                                          'control nodes. MUST stay true in simulation so '
                                          'target_manager\'s control loop and QpTarget stamps run '
                                          'on sim time and stay in cadence with the sim-time QP '
                                          'controller (prevents RTF-dependent arm glitching). Set '
                                          'false only when driving from a real-time clock.'),
        DeclareLaunchArgument('strategy', default_value='rviz',
                              description='rviz, keyboard, joypad, haption_direct, haption_clutch, or haption_joystick'),
        DeclareLaunchArgument('world_name', default_value=_default_world_name(),
                              description='World scenario name (tutorial, handover). Defaults '
                                          'to the world_name field in qp_controller_sim.yaml, '
                                          'shared with simulation.launch.py so both launches agree '
                                          'on the same world without repeating the argument. '
                                          'Auto-selects the grasp config unless overridden by config arg.'),
        DeclareLaunchArgument('config', default_value=os.path.join(
            share, 'config', 'teleop_sim.yaml'),
            description='TargetManager ROS parameter YAML file.'),
        DeclareLaunchArgument('joy_config', default_value=joy_default,
                              description='joy_node ROS parameter YAML file.'),
        DeclareLaunchArgument(
            'virtuose_config',
            default_value=os.path.join(haption_interface_share, 'config', 'virtuose_config.yaml'),
            description='virtuose_server_node_config ROS parameter YAML file.'),
        # --- Experiment-friendly condition selector (see completion handoff,
        # Section 4.2 and teleop_arms_robot.launch.py). Overrides
        # mode/guidance_mode/feedback/clutch_guidance_enabled when non-empty;
        # leave at '' for the pre-existing manual workflow (backward
        # compatible).
        DeclareLaunchArgument('condition', default_value='',
                              description="Clutch shared-autonomy experimental condition: "
                                          "C, CF, CB, or CFB (case-insensitive). When set, this "
                                          "OVERRIDES mode, guidance_mode, feedback, and "
                                          "clutch_guidance_enabled with the canonical mapping "
                                          "(see haption_force_manager/README.md and this "
                                          "package's README for the full table): "
                                          "C=(haptic_only,F=off), CF=(haptic_only,F=on), "
                                          "CB=(blending_only,F=off), "
                                          "CFB=(haptic_and_blending,F=on). feedback is always "
                                          "set to clutch_shared_autonomy. Leave empty ('') to "
                                          "use mode/guidance_mode/feedback directly instead. "
                                          "Example: condition:=CFB guidance_renderer:=vector_field."),
        DeclareLaunchArgument('feedback', default_value='none',
                              description='Haption feedback STRATEGY selector (this starts the '
                                          'haption_force_manager node): none, '
                                          'clutch_shared_autonomy, or workspace_boundaries. '
                                          'Prefer condition:= over setting this directly for the '
                                          'canonical C/CF/CB/CFB experiment. Do NOT confuse with '
                                          'feedback_config (the YAML file path).'),
        DeclareLaunchArgument('clutch_guidance_enabled', default_value='',
                              description="Override for "
                                          "feedback.clutch_shared_autonomy.guidance_enabled "
                                          "('true'/'false'). Empty ('') leaves the YAML value "
                                          "unchanged. Set automatically when condition:= is used."),
        # Selects the physical rendering law for W_guide when F is on
        # (feedback.clutch_shared_autonomy.guidance.renderer). Orthogonal to
        # condition:= -- see haption_force_manager/README.md.
        DeclareLaunchArgument('guidance_renderer', default_value='',
                              description="Override for "
                                          "feedback.clutch_shared_autonomy.guidance.renderer "
                                          "('impedance'/'vector_field'). Empty ('') leaves the "
                                          "YAML value unchanged."),
        DeclareLaunchArgument(
            'feedback_config',
            default_value=os.path.join(
                get_package_share_directory('haption_force_manager'),
                'config', 'haption_feedback.yaml'),
            description='Haption force-manager ROS parameter YAML FILE PATH (not the strategy '
                        'name -- use the feedback arg to pick the strategy).'),
        # Enable the one-shot workspace-boundary vibration pulse from the CLI
        # (overrides feedback.pulse.enabled in feedback_config). Default 'false'
        # keeps the YAML value (also false), so behaviour is unchanged.
        DeclareLaunchArgument('pulse', default_value='false',
                              description='If true, enable the workspace-boundary haptic pulse '
                                          '(feedback.pulse.enabled) on haption_manager_node.'),
        # Enable teleop reference clamping (workspace.enabled) from the CLI. The
        # target_manager loads workspace.* from the config YAML; this overrides
        # only the master switch. Default 'false' preserves current behaviour.
        DeclareLaunchArgument('workspace', default_value='false',
                              description='If true, enable teleop workspace reference clamping '
                                          '(workspace.enabled) on target_manager.'),
        # PURE vs SHARED teleoperation. 'pure' (default) is the unchanged
        # legacy behaviour. 'shared' additionally starts the ProDMP reference
        # generator and the shared_autonomy_arbitrator for arbitrator_arm.
        DeclareLaunchArgument('mode', default_value='pure',
                              description="Teleoperation mode: 'pure' (target_manager writes "
                                          "directly to /qp/target_state/<arm>, unchanged legacy "
                                          "behaviour) or 'shared' (target_manager writes to "
                                          "/teleop/target_state/<arm>; the ProDMP reference "
                                          "generator and shared_autonomy_arbitrator are started "
                                          "automatically and publish the blended command on "
                                          "/qp/target_state/<arm>)."),
        DeclareLaunchArgument('arbitrator_arm', default_value='right',
                              description="Arm driven by the RIGHT ProDMP reference generator "
                                          "at task startup. "
                                          "Also seeds the single arbitrator's "
                                          "initial_assistance_arm before "
                                          "handover_task_coordinator's first publish on "
                                          "/handover/assistance_arm arrives (single-arbitrator "
                                          "refactor: this no longer selects which arbitrator "
                                          "PROCESS is launched -- there is always exactly one, "
                                          "owning both arm contexts -- only which arm is "
                                          "assisted before the task coordinator says otherwise)."),
        # --- Bimanual handover: left-arm shared-autonomy extension. ---------
        # Only takes effect when mode:=shared. Starts a SECOND ProDMP
        # reference generator + arbitrator instance (arm=left), the
        # held-object tracker, and the handover task coordinator, alongside
        # the existing right-arm pick/lift instance (arbitrator_arm:=right).
        # See triago_teleop_arms/handover_task_coordinator.py and
        # prodmp_reference_generator_with_arbitrator_phase.py's held_object
        # goal source for the runtime behavior this wires together.
        DeclareLaunchArgument('left_handover', default_value='false',
                              description="If true (and mode:=shared), also launch the "
                                          "left-arm handover-approach shared-autonomy "
                                          "skill: a second ProDMP reference generator "
                                          "(arm=left, grasp_goal.source=held_object) and "
                                          "arbitrator instance, plus "
                                          "held_object_tracker and "
                                          "handover_task_coordinator. Requires a trained "
                                          "left-arm ProDMP model (see prodmp_processing's "
                                          "extractor_node.py) and arbitrator_arm left at "
                                          "its default 'right' (the giver)."),
        DeclareLaunchArgument('left_handover_object_id', default_value='',
                              description="Restrict left-handover activation to this "
                                          "object_id (empty = activate for ANY object the "
                                          "giver arm holds). Passed to "
                                          "handover_task_coordinator's target_object_id "
                                          "parameter."),
        DeclareLaunchArgument('guidance_mode', default_value='haptic_only',
                              description="Arbitrator guidance mode (only used when mode:=shared): "
                                          "'haptic_only' (QP follows human target, blend only "
                                          "felt on the handle), 'blending_only' (QP follows the "
                                          "blend, no haptic feedback), or 'haptic_and_blending' "
                                          "(blend forwarded to the QP + felt on handle). Set "
                                          "automatically by condition:=; pair manual "
                                          "'haptic_and_blending' with "
                                          "feedback:=clutch_shared_autonomy or "
                                          "feedback:=blended_guidance."),
        # Resolve condition:= into mode/guidance_mode/feedback/
        # clutch_guidance_enabled BEFORE any node/include below reads them.
        OpaqueFunction(function=_resolve_condition_launch_config),
        Node(
            package='joy', executable='joy_node', name='joy_node', output='screen',
            parameters=[LaunchConfiguration('joy_config'), {
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool)}],
            condition=IfCondition(PythonExpression(["'", strategy, "' == 'joypad'"])),
        ),
        OpaqueFunction(function=_create_target_manager_node),
        OpaqueFunction(function=_maybe_start_haption_server),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                PathJoinSubstitution([
                    get_package_share_directory('prodmp_processing'),
                    'launch', 'prodmp_reference.launch.py'])]),
            launch_arguments={
                'arm': LaunchConfiguration('arbitrator_arm'),
                'use_sim_time': LaunchConfiguration('use_sim_time'),
                # Simulation remains intentionally tied to the known Gazebo
                # object, but consumes its canonical PerceivedScene geometry.
                'pick_selection_mode': 'object_id',
                'pick_object_id': 'black_box',
                'pregrasp_distance_m': '0.15',
                'top_down_pregrasp_distance_m': '0.15',
                # When the arbitrator blends the input to the QP, the RViz
                # gripper should show the BLENDED pose (where the arm actually
                # goes), not the pure ProDMP rollout.
                'rviz_phase_gripper_source': PythonExpression([
                    "'blended_reference' if '",
                    LaunchConfiguration('guidance_mode'),
                    "' == 'haptic_and_blending' else 'prodmp_rollout'"]),
                # Start the LEFT reference generator too (grasp_goal.source
                # defaults to 'held_object' -- the handover-approach skill;
                # it stays uninitialized until handover_task_coordinator
                # publishes a HandoverSkillActivation).
                'both_arms': LaunchConfiguration('left_handover'),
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
                'use_sim_time': LaunchConfiguration('use_sim_time'),
                # Always launches exactly ONE arbitrator process (owning
                # both left and right ArmContexts -- see arbitrator_node.py's
                # module docstring for the single-arbitrator, dual-arm-
                # context architecture). Which arm may actually receive
                # blending is controlled at runtime by
                # handover_task_coordinator's /handover/assistance_arm
                # publish (started below when left_handover:=true) combined
                # with the Haption active-arm gate; it is NOT determined by
                # which nodes are launched here.
                'initial_assistance_arm': LaunchConfiguration('arbitrator_arm'),
            }.items(),
            condition=IfCondition(PythonExpression(["'", LaunchConfiguration('mode'), "' == 'shared'"])),
        ),
        # --- Bimanual handover coordination nodes. ---------------------------
        # Independent of mode:=shared/pure at the launch-description level
        # (they only gate the LEFT skill, which is itself inert without
        # mode:=shared's arbitrator/generator pair above), but gated on
        # left_handover:=true so they are not started for ordinary single-arm
        # runs.
        Node(
            package='triago_teleop_arms', executable='held_object_tracker',
            name='held_object_tracker', output='screen', emulate_tty=True,
            parameters=[{'use_sim_time': ParameterValue(
                LaunchConfiguration('use_sim_time'), value_type=bool)}],
            condition=IfCondition(LaunchConfiguration('left_handover')),
        ),
        Node(
            package='triago_teleop_arms', executable='handover_task_coordinator',
            name='handover_task_coordinator', output='screen', emulate_tty=True,
            parameters=[{
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool),
                'giver_arm': LaunchConfiguration('arbitrator_arm'),
                'receiver_arm': 'left',
                'target_object_id': LaunchConfiguration('left_handover_object_id'),
                'pregrasp_distance_m': 0.15,
                'top_down_pregrasp_distance_m': 0.15,
            }],
            condition=IfCondition(LaunchConfiguration('left_handover')),
        ),
        Node(
            package='haption_force_manager', executable='haption_force_router',
            name='haption_force_router', output='screen', emulate_tty=True,
            parameters=[feedback_config, {'use_sim_time': ParameterValue(
                LaunchConfiguration('use_sim_time'), value_type=bool)}],
            condition=IfCondition(is_haption),
        ),
        OpaqueFunction(function=_create_haption_manager_node),
    ])
