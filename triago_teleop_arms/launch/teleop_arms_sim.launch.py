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
    CONDITION_CHOICES,
    InvalidConditionError,
    resolve_condition,
    resolve_guidance_renderer,
    shows_learned_trajectory,
)


HAPTION_NODE_NAMES = {'/virtuose_server', '/virtuose_server_node'}
HAPTION_TOPICS = {'/virtuose/pose', '/virtuose/velocity', '/virtuose/deadman'}
# Renderer used when guidance_renderer:= is empty and no condition:= fixes it.
DEFAULT_GUIDANCE_RENDERER = 'impedance'

FEEDBACK_STRATEGIES = {
    'none': 'none',
    'sync': 'clutch_shared_autonomy',
    'shared_guidance': 'clutch_shared_autonomy',
}

# Right-pick/left-handover target object id, per world. The right arm's
# ProDMP model and the handover coordinator both need a canonical
# PerceivedObject id to generalize/track toward; each world has its own
# graspable objects, so this can't be a single hardcoded literal. The
# learned model itself is NOT swapped per world (see
# HANDOVER_OBJECT_ID_BY_WORLD's use in _assistance_actions below) -- it is
# still the one trained on tutorial.world's demonstrations, reused as-is and
# generalized toward whichever object this mapping names. Worlds not listed
# here fall back to 'black_box' (tutorial's object), matching the previous
# hardcoded behavior.
HANDOVER_OBJECT_ID_BY_WORLD = {
    'tutorial': 'black_box',
    'shield_world': 'blue_cylinder',
    'rack_world': 'red_cylinder',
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
    requested_renderer = _launch_value(context, 'guidance_renderer').lower()

    if condition:
        if device != 'haption' or haption_mode != 'clutch':
            raise RuntimeError(
                f'condition:={CONDITION_CHOICES} requires '
                'teleop_device:=haption and haption_mode:=clutch')
        try:
            resolved_condition = resolve_condition(condition)
        except InvalidConditionError as exc:
            raise RuntimeError(str(exc)) from exc
        blending = resolved_condition['guidance_mode'] in {
            'blending_only', 'haptic_and_blending'}
        guidance_enabled = resolved_condition['guidance_enabled']
        guidance_mode = resolved_condition['guidance_mode']
        feedback_strategy = 'clutch_shared_autonomy'
        show_learned_trajectory = shows_learned_trajectory(condition)
    else:
        show_learned_trajectory = True
        blending = requested_blending
        guidance_enabled = requested_feedback == 'shared_guidance'
        if blending and guidance_enabled:
            guidance_mode = 'haptic_and_blending'
        elif blending:
            guidance_mode = 'blending_only'
        else:
            guidance_mode = 'haptic_only'
        feedback_strategy = FEEDBACK_STRATEGIES[requested_feedback]

    # With condition:= the renderer is part of the condition name (CFI/CFBI:
    # impedance, CFV/CFBV: vector_field); a contradicting guidance_renderer:=
    # is rejected. Without it, guidance_renderer:= keeps its manual meaning.
    try:
        guidance_renderer = resolve_guidance_renderer(
            condition, requested_renderer, DEFAULT_GUIDANCE_RENDERER)
    except InvalidConditionError as exc:
        raise RuntimeError(str(exc)) from exc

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
        'guidance_renderer': guidance_renderer,
        'feedback_strategy': feedback_strategy,
        'assistance_enabled': assistance_enabled,
        # False only in pure teleoperation (C): the pipeline still runs, but
        # the learned path and its look-ahead arrow are not drawn.
        'show_learned_trajectory': show_learned_trajectory,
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
        haption_interface_share, 'config', 'virtuose_config_desktop.yaml')
    if _haption_server_running():
        actions.append(LogInfo(
            msg='Haption server already running; reusing existing '
                '/virtuose interface.'))
    else:
        actions.append(Node(
            package='haption_interface',
            executable='virtuose_server_node',
            name='virtuose_server',
            output='screen',
            emulate_tty=True,
            parameters=[
                virtuose_config,
                {'virtuose.debug_mode': False, 'use_sim_time': True},
            ],
        ))
    return actions


def _haption_force_actions(feedback_manager_share, runtime):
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
            parameters.append({
                'feedback.clutch_shared_autonomy.guidance_enabled':
                    runtime['guidance_enabled'],
            })
        actions.append(Node(
            package='haption_force_manager',
            executable='haption_manager_node',
            name='haption_force_manager',
            output='screen',
            emulate_tty=True,
            parameters=parameters,
        ))
    return actions


# (giver, receiver) of the handover per world. Worlds not listed use the
# right-pick / left-receive flow. rack_world is reversed: the left arm picks
# the red cylinder from the table (side grasp) and the right arm receives it.
HANDOVER_ROLES_BY_WORLD = {
    'rack_world': ('left', 'right'),
}
DEFAULT_HANDOVER_ROLES = ('right', 'left')

# Worlds whose GIVER takes the cylinder with a side grasp instead of from the top.
LATERAL_GIVER_WORLDS = ('rack_world',)

# Worlds where, when the RECEIVER has no learned model yet, the assistance
# covers ONLY the first part of the task: the named arm's approach to the pick,
# with that arm's own base-frame model. No handover coordinator runs then;
# pick_assistance_gate hands the arm back once the object is held. (The
# receiver's table-pick model, if any, is not usable as an object-frame
# receiving model, so the handover flow needs the receiver's own learned model.)
PICK_ASSISTANCE_ARM_BY_WORLD = {
    'rack_world': 'left',
}


def _learning_model_dir(world_name, arm='right'):
    """Directory of this world's prodmp_learning model for `arm`
    (<prodmp_processing share>/data/<world>/<arm>/prodmp_learning_model_<arm>.npz),
    or '' when the world has none -- then the arm keeps the prodmp_processing
    model exactly as before."""
    directory = os.path.join(
        get_package_share_directory('prodmp_processing'), 'data', world_name)
    model = os.path.join(directory, arm, f'prodmp_learning_model_{arm}.npz')
    return directory if os.path.isfile(model) else ''



def _bool_argument(value):
    return 'true' if value else 'false'


def _pick_assistance_actions(runtime, world_name, arm):
    """Assist only `arm`'s approach to the pick, with its learned base-frame
    model generalized to the perceived object: the goal is the LATERAL
    pre-grasp that reaches the object with the learned final orientation,
    resolved from the object's pose in the frozen scene, so the learned path
    follows the object wherever the world places it (it is NOT the nominal
    demonstrated pre-grasp, which belongs to wherever the object stood while
    recording)."""
    learning_dir = _learning_model_dir(world_name, arm)
    show_trajectory = runtime.get('show_learned_trajectory', True)
    pick_object_id = HANDOVER_OBJECT_ID_BY_WORLD.get(world_name, 'black_box')
    prodmp_launch = os.path.join(
        get_package_share_directory('prodmp_processing'),
        'launch', 'prodmp_reference.launch.py')
    arbitrator_launch = os.path.join(
        get_package_share_directory('shared_autonomy_arbitrator'),
        'launch', 'arbitrator.launch.py')
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(prodmp_launch),
            launch_arguments={
                'arm': arm,
                'use_sim_time': 'true',
                'pick_goal_enabled': 'true',
                'pick_selection_mode': 'object_id',
                'pick_object_id': pick_object_id,
                # Side grasp with the model's learned final orientation (the
                # demonstrations are lateral grasps), not a top-down one.
                'cylinder_grasp': 'lateral',
                'model_backend': 'prodmp_learning' if learning_dir else 'prodmp_processing',
                'learning_model_dir': learning_dir,
                # Kept in sync with grasp_module.pregrasp_distance_m in
                # teleop_sim.yaml: the lateral pre-grasp standoff.
                'pregrasp_distance_m': '0.10',
                'both_arms': 'false',
                'publish_rviz': _bool_argument(show_trajectory),
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(arbitrator_launch),
            launch_arguments={
                'guidance_mode': runtime['guidance_mode'],
                'guidance_renderer': runtime['guidance_renderer'],
                'use_sim_time': 'true',
                'initial_assistance_arm': arm,
                'learning_model_arms': f'[{arm}]' if learning_dir else "['']",
                'learning_model_dir': learning_dir,
                'left_trajectory_frame': 'base',
                'rviz_guidance_arrow': _bool_argument(show_trajectory),
            }.items(),
        ),
        Node(
            package='triago_teleop_arms',
            executable='pick_assistance_gate',
            name='pick_assistance_gate',
            output='screen',
            emulate_tty=True,
            parameters=[{'use_sim_time': True, 'assisted_arm': arm}],
        ),
    ]


def _assistance_actions(runtime, world_name):
    giver, receiver = HANDOVER_ROLES_BY_WORLD.get(world_name, DEFAULT_HANDOVER_ROLES)
    pick_arm = PICK_ASSISTANCE_ARM_BY_WORLD.get(world_name)
    if pick_arm is not None and not _learning_model_dir(world_name, receiver):
        return _pick_assistance_actions(runtime, world_name, pick_arm)
    giver_learning_dir = _learning_model_dir(world_name, giver)
    # The receiver's model is chosen per world exactly like the giver's. Its
    # trajectory stays generalized once per activation and held in the object
    # frame by the arbitrator (<receiver>_trajectory_frame: object), whichever
    # model format it comes from.
    receiver_learning_dir = _learning_model_dir(world_name, receiver)
    learning_arms = [arm for arm, directory in (
        (giver, giver_learning_dir), (receiver, receiver_learning_dir)) if directory]
    prodmp_launch = os.path.join(
        get_package_share_directory('prodmp_processing'),
        'launch', 'prodmp_reference.launch.py')
    arbitrator_launch = os.path.join(
        get_package_share_directory('shared_autonomy_arbitrator'),
        'launch', 'arbitrator.launch.py')
    handover_object_id = HANDOVER_OBJECT_ID_BY_WORLD.get(world_name, 'black_box')
    show_trajectory = runtime.get('show_learned_trajectory', True)
    lateral_giver = world_name in LATERAL_GIVER_WORLDS
    giver_grasp_arguments = (
        # Side grasp with the model's learned final orientation (the
        # demonstrations are lateral grasps), not a top-down one.
        {'pick_goal_enabled': 'true', 'cylinder_grasp': 'lateral'}
        if lateral_giver else
        # Kept in sync with grasp_module.pregrasp_height_offset_m in
        # teleop_sim.yaml: the pose where GRASP READY is declared.
        {'top_down_pregrasp_distance_m': '0.07', 'pregrasp_height_offset_m': '0.05'})
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(prodmp_launch),
            launch_arguments={
                'arm': giver,
                'use_sim_time': 'true',
                'pick_selection_mode': 'object_id',
                'pick_object_id': handover_object_id,
                'model_backend': (
                    'prodmp_learning' if giver_learning_dir else 'prodmp_processing'),
                'learning_model_dir': giver_learning_dir,
                'receiver_arm': receiver,
                'receiver_model_backend': (
                    'prodmp_learning' if receiver_learning_dir else 'prodmp_processing'),
                'receiver_learning_model_dir': receiver_learning_dir,
                # Kept in sync with grasp_module.pregrasp_distance_m /
                # top_down_pregrasp_distance_m in teleop_sim.yaml -- this is
                # the same physical standoff, generated by a different node.
                'pregrasp_distance_m': '0.10',
                **giver_grasp_arguments,
                'both_arms': 'true',
                'publish_rviz': _bool_argument(show_trajectory),
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(arbitrator_launch),
            launch_arguments={
                'guidance_mode': runtime['guidance_mode'],
                'guidance_renderer': runtime['guidance_renderer'],
                'use_sim_time': 'true',
                'initial_assistance_arm': giver,
                'learning_model_arms': (
                    f"[{','.join(learning_arms)}]" if learning_arms else "['']"),
                'learning_model_dir': giver_learning_dir or receiver_learning_dir,
                # The giver follows a base-frame pick; the receiver's trajectory
                # lives in the held object's frame.
                f'{giver}_trajectory_frame': 'base',
                f'{receiver}_trajectory_frame': 'object',
                'rviz_guidance_arrow': _bool_argument(show_trajectory),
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
                'giver_arm': giver,
                'receiver_arm': receiver,
                'target_object_id': handover_object_id,
                # Kept in sync with grasp_module.pregrasp_distance_m /
                # top_down_pregrasp_distance_m in teleop_sim.yaml.
                'pregrasp_distance_m': 0.10,
                'top_down_pregrasp_distance_m': 0.07,
            }],
        ),
    ]


def _launch_setup(context, *args, **kwargs):
    runtime = _resolve_runtime_configuration(context)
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
        f"guidance_renderer:={runtime['guidance_renderer']}, "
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
        actions.extend(_assistance_actions(runtime, world_name))

    if runtime['device'] == 'haption':
        actions.extend(_haption_force_actions(
            get_package_share_directory('haption_force_manager'),
            runtime,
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
                        'C, CFI, CFV, CB, CFBI, or CFBV (case-insensitive). '
                        'F = explicit haptic guidance, B = blending, '
                        'I = impedance renderer, V = tube / vector-field '
                        'renderer. Overrides blending, feedback_mode and '
                        'guidance_renderer.'),
        DeclareLaunchArgument(
            'guidance_renderer',
            default_value='',
            description="Renderer for shared haptic guidance: 'impedance' or "
                        "'vector_field'. Empty (default) means "
                        f"'{DEFAULT_GUIDANCE_RENDERER}' without condition:=. "
                        'With condition:= it is resolved from the condition '
                        '(CFI/CFBI impedance, CFV/CFBV vector_field) and '
                        'must be left empty or agree with it.'),
        DeclareLaunchArgument(
            'world_name',
            default_value=_default_world_name(),
            description='Gazebo world name used for grasp-object discovery. '
                        'Defaults to qp_controller_sim.yaml.'),
        OpaqueFunction(function=_launch_setup),
    ])
