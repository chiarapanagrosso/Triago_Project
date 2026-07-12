"""Launch TRIAGo arm teleoperation for the Gazebo grasp simulation."""

import os
import subprocess

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, LogInfo, OpaqueFunction, IncludeLaunchDescription,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


HAPTION_STRATEGIES = {'haption_direct', 'haption_clutch', 'haption_joystick'}
HAPTION_NODE_NAMES = {'/virtuose_server', '/virtuose_server_node_config'}
HAPTION_TOPICS = {'/virtuose/pose', '/virtuose/velocity', '/virtuose/deadman'}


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
            parameters=[LaunchConfiguration('virtuose_config'), {'virtuose.debug_mode': False}],
        )
    ]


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
    close_mode = 'hold' if strategy in ('keyboard', 'joypad') else 'latched'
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

    return [Node(
        package='triago_teleop_arms', executable='target_manager', name='target_manager',
        output='screen', emulate_tty=True,
        # workspace.enabled overrides the config YAML so operators can turn on
        # reference clamping from the CLI without editing YAML (default false).
        parameters=[LaunchConfiguration('config'),
                    {'strategy': strategy, 'grippers.real.close_mode': close_mode,
                     'workspace.enabled': workspace == 'true',
                     'teleop.mode': mode,
                     'use_sim_time': use_sim_time,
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
    feedback = LaunchConfiguration('feedback')
    feedback_config = LaunchConfiguration('feedback_config')
    # Optional CLI switches to turn the workspace clamp / boundary pulse on
    # without editing YAML. Both default to 'false' so behaviour is unchanged.
    pulse = LaunchConfiguration('pulse')
    workspace = LaunchConfiguration('workspace')
    is_haption = PythonExpression([
        "'", strategy, "' in ['haption_direct', 'haption_clutch', 'haption_joystick']"
    ])

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true',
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
        DeclareLaunchArgument('feedback', default_value='none',
                              description='Haption feedback STRATEGY selector (this starts the '
                                          'haption_force_manager node): none, qp_residual, '
                                          'pose_error, workspace_boundaries, pulse_only, '
                                          'trajectory_guidance, or blended_guidance. Use '
                                          'feedback:=trajectory_guidance to spring toward the '
                                          'ProDMP mean mu(s), or feedback:=blended_guidance to '
                                          'spring toward the arbitrator blended command (pair '
                                          'with guidance_mode:=haptic_and_blending). Do NOT '
                                          'confuse with feedback_config (the YAML file path).'),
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
                              description="Arm driven by the ProDMP reference generator + "
                                          "arbitrator in mode:=shared (only right has a trained "
                                          "model by default)."),
        DeclareLaunchArgument('guidance_mode', default_value='haptic_only',
                              description="Arbitrator guidance mode (only used when mode:=shared): "
                                          "'haptic_only' (QP follows human target, blend only "
                                          "felt on the handle) or 'haptic_and_blending' (blend "
                                          "forwarded to the QP + felt on handle). Pair "
                                          "'haptic_and_blending' with feedback:=blended_guidance "
                                          "for full blending support."),
        Node(
            package='joy', executable='joy_node', name='joy_node', output='screen',
            parameters=[LaunchConfiguration('joy_config')],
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
                'top_down_pregrasp_distance_m': '0.10',
                # When the arbitrator blends the input to the QP, the RViz
                # gripper should show the BLENDED pose (where the arm actually
                # goes), not the pure ProDMP rollout.
                'rviz_phase_gripper_source': PythonExpression([
                    "'blended_reference' if '",
                    LaunchConfiguration('guidance_mode'),
                    "' == 'haptic_and_blending' else 'prodmp_rollout'"]),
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
            }.items(),
            condition=IfCondition(PythonExpression(["'", LaunchConfiguration('mode'), "' == 'shared'"])),
        ),
        Node(
            package='haption_force_manager', executable='haption_force_router',
            name='haption_force_router', output='screen', emulate_tty=True,
            parameters=[feedback_config], condition=IfCondition(is_haption),
        ),
        Node(
            package='haption_force_manager', executable='haption_manager_node',
            name='haption_force_manager', output='screen', emulate_tty=True,
            # feedback.strategy accepts 'pulse_only' too; the condition below runs
            # the node for any feedback != 'none' (including pulse_only).
            # The 'pulse' arg overrides feedback.pulse.enabled from the YAML so the
            # boundary vibration can be enabled from the CLI (default false).
            # NOTE: the event topic must match on both sides -- workspace.event.topic
            # (teleop config) and feedback.pulse.event_topic (feedback config) both
            # default to 'teleop/workspace_boundary_event', so no remap is needed.
            parameters=[feedback_config, {'feedback.strategy': feedback},
                        {'feedback.pulse.enabled': ParameterValue(
                            PythonExpression(["'", pulse, "' == 'true'"]), value_type=bool)}],
            condition=IfCondition(PythonExpression([
                is_haption, " and '", feedback, "' != 'none'"
            ])),
        ),
    ])
