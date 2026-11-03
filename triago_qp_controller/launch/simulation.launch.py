import os
import sys
import yaml
from ament_index_python.packages import get_package_share_directory

sys.path.insert(0, os.path.dirname(__file__))
from window_layout import (  # noqa: E402
    saved_layout,
    write_gazebo_gui_ini,
)
from launch import LaunchDescription
from launch.actions import (
    IncludeLaunchDescription,
    ExecuteProcess,
    LogInfo,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
    DeclareLaunchArgument,
    OpaqueFunction,
    GroupAction,
)
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution
from launch.event_handlers import OnProcessExit
from launch_ros.parameter_descriptions import ParameterValue


def _default_world_name():
    """Read the default world name from qp_controller_sim.yaml.

    This lets `simulation.launch.py` and `teleop_arms_sim.launch.py` (started
    separately, in separate terminals) agree on the same world without the
    user having to pass world_name:=... to both commands. Editing the
    world_name field in qp_controller_sim.yaml once is enough; either launch
    file can still override it explicitly with world_name:=... on the CLI.
    """
    pkg_share = get_package_share_directory('triago_qp_controller')
    config_path = os.path.join(pkg_share, 'config', 'qp_controller_sim.yaml')
    try:
        with open(config_path, 'r') as config_file:
            data = yaml.safe_load(config_file) or {}
        return str(data.get('qp_controller_node', {}).get('ros__parameters', {}).get('world_name', 'tutorial'))
    except (FileNotFoundError, yaml.YAMLError):
        return 'tutorial'


# Per-world ROS parameter file consumed by
# triago_perception/scripts/gazebo_groundtruth_obstacles.py. This node is a
# TOGGLEABLE simulation stand-in for real perception: it publishes the known
# Gazebo ground-truth obstacles (tables, platforms) on
# /perception/bounding_boxes, the same topic the CBF already subscribes to.
# Disable it (groundtruth_obstacles.enabled:=false) once real perception (or
# another source) reports these obstacles instead.
#
# Object discovery is now automatic via SDF parsing (world_sdf_path parameter).
# A single shared config file provides non-world-specific settings.
#
# Single-source convention (engineering brief, Section 1.4): exactly one node
# may publish /perception/bounding_boxes at a time. `start_groundtruth_obstacles`
# below is this launch file's half of that contract; the other half is the
# `perception_source` argument on triago_perception/launch/perception.launch.py
# ('rgbd' vs 'gazebo_groundtruth' vs 'none'). If both this launch file (with
# start_groundtruth_obstacles:=true) and perception.launch.py (with
# perception_source:=rgbd) are run at the same time, tabletop_perception_node's
# own runtime guard will detect the duplicate publisher and log an error, but
# the operational contract is still: pick exactly one source per run.
GROUNDTRUTH_OBSTACLES_CONFIG = 'groundtruth_obstacles.yaml'

# Per-world target pose (x, y, yaw) for the Gazebo-only base_stabilizer node,
# overriding base_sim.yaml's shared default of (0.0, 0.0, 0.0). Gazebo always
# spawns TRIAGo at world (0,0,0) and runs tuck_arm there before anything else;
# a world whose furniture sits close to the origin may need tuck to happen
# somewhere with open space around it, and then rely on base_stabilizer to
# drive the base from its spawn pose to the actual operating distance once
# tuck finishes. The two concerns are independent: a world-file origin offset
# only exists to keep tuck collision-free, while an entry here is the actual
# operating distance and can be tuned freely without touching the world file.
# Worlds not listed here keep the shared (0.0, 0.0, 0.0) default unchanged.
#
# Targets below give the same base-to-table clearance as tutorial.world: its
# picking_table front edge is 0.50 m ahead of the operating base pose, and
# the base's front collision edge is at x=0.36 (robot-relative), so 0.14 m
# clearance. Target x = (table front edge, world frame) - 0.50. This puts
# every table 0.50 m ahead of the robot, which also brings the reused
# tutorial ProDMP model closer to the geometry it was trained on and makes
# top-down grasps reachable. All objects are perceived in the base frame
# (gazebo_groundtruth_obstacles uses the live robot pose), so nothing else
# needs shifting. Tune the x values freely.
#   shield_world: work_table x=1.00, half-depth 0.30 -> front edge 0.70
#   rack_world:   work_table x=0.94, half-depth 0.30 -> front edge 0.64
#                 (backed off a further 0.12 m for shelf clearance: target x = 0.02)
BASE_TARGET_POSE_BY_WORLD = {
    'shield_world': (0.20, 0.0, 0.0),
    'rack_world': (0.02, 0.0, 0.0),
}


def generate_launch_description():
    """Build the simulation launch.

    Production-only: the QP controller and CBF constructor each run their
    single production executable ('qp_controller_node' and 'test1_cbf'). The
    CBF's only velocity source is the vector the QP selects from raw
    /joint_states and republishes -- there is no velocity-source selector,
    no direct-velocity ros2_control path, and no open-loop/timer-driven test
    scaffolding here. Diagnostic-only variants of this launch live under
    test/diagnostic/launch/.
    """
    pkg_share = get_package_share_directory('triago_qp_controller')
    custom_models_path = os.path.join(pkg_share, 'models')
    custom_worlds_path = os.path.join(pkg_share, 'worlds')
    qp_controller_config_path = os.path.join(pkg_share, 'config', 'qp_controller_sim.yaml')
    with open(qp_controller_config_path, 'r') as config_file:
        qp_controller_params = yaml.safe_load(config_file)['qp_controller_node']['ros__parameters']

    optical_translation = [str(value) for value in qp_controller_params['optical_translation']]
    optical_rpy = [str(value) for value in qp_controller_params['optical_rpy']]
    camera_optical_frame_name = qp_controller_params['camera_optical_frame_name']
    camera_link_name = qp_controller_params['camera_link_name']

    # Resolve the groundtruth obstacles config path (single shared config).
    perception_share = get_package_share_directory('triago_perception')
    groundtruth_config_path = os.path.join(perception_share, 'config', GROUNDTRUTH_OBSTACLES_CONFIG)

    set_gazebo_model_path = SetEnvironmentVariable(
        name='GAZEBO_MODEL_PATH',
        value=custom_models_path
    )

    # Gazebo's window position/size (top-left of the standard layout, see
    # window_layout.py) is seeded into ~/.gazebo/gui.ini here, synchronously
    # at launch-description build time -- before gzclient actually starts --
    # so it picks up the geometry on its very first frame. RViz windows
    # below load their Window Geometry directly from their own .rviz files
    # instead (no equivalent seeding step needed).
    window_layout = saved_layout()
    write_gazebo_gui_ini(*window_layout['gazebo'])

    use_vision_arg = DeclareLaunchArgument(
        'use_vision',
        default_value='false',
    )

    multi_view_rviz_arg = DeclareLaunchArgument(
        'multi_view_rviz',
        default_value='true',
        description='Launch left-arm and right-arm RViz windows in addition '
                    'to the rear teleoperation view.',
    )


    use_vision = LaunchConfiguration('use_vision')

    world_name_arg = DeclareLaunchArgument(
        'world_name',
        default_value=_default_world_name(),
        description='World to load: tutorial, shield_world, rack_world. Defaults to the '
                    'world_name field in qp_controller_sim.yaml, shared with '
                    'teleop_arms_sim.launch.py so both launches agree on the '
                    'same world without repeating the argument.'
    )

    world_name = LaunchConfiguration('world_name')
    randomize_handover_objects = LaunchConfiguration('randomize_handover_objects')
    handover_random_seed = LaunchConfiguration('handover_random_seed')
    start_base_stabilizer = LaunchConfiguration('start_base_stabilizer')

    # 1. Start Gazebo Sim (This includes the PAL tuck_arm node)
    gazebo_sim = GroupAction(
        scoped=True,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource([
                    PathJoinSubstitution([
                        FindPackageShare('triago_gazebo'),
                        'launch',
                        'triago_gazebo.launch.py'
                    ])
                ]),
                launch_arguments=[
                    ('end_effector_left', 'pal-pro-gripper'),
                    ('end_effector_right', 'pal-pro-gripper'),
                    ('world_name', PathJoinSubstitution([custom_worlds_path, world_name])),
                ]
            )
        ],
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

    # -d points straight at the installed share/ config -- no temp-copy
    # patching. Window Geometry (position/size) is therefore whatever is
    # baked into the .rviz file itself, edited and saved directly in
    # triago_qp_controller/rviz/ (e.g. from an open RViz session's own
    # File > Save Config), not overwritten per-launch from saved_layout().
    rviz_configs_dir = os.path.join(pkg_share, 'rviz')

    rviz_visual = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', os.path.join(rviz_configs_dir, 'rviz2.conf.rviz')]
    )
    rviz_left_arm = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2_left_arm',
        output='screen',
        arguments=['-d', os.path.join(rviz_configs_dir, 'rviz2.left_arm.rviz')],
        condition=IfCondition(LaunchConfiguration('multi_view_rviz')),
    )
    rviz_right_arm = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2_right_arm',
        output='screen',
        arguments=['-d', os.path.join(rviz_configs_dir, 'rviz2.right_arm.rviz')],
        condition=IfCondition(LaunchConfiguration('multi_view_rviz')),
    )
    rviz_image_view = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2_image_view',
        output='screen',
        arguments=['-d', os.path.join(rviz_configs_dir, 'rviz2.image_view.rviz')],
        condition=IfCondition(LaunchConfiguration('multi_view_rviz')),
    )

    # Two republished robot_description variants, for RViz displays that opt
    # in via Description Source: Topic (see scripts/robot_model_filter.py for
    # why this exists instead of RViz's own per-link Links toggles, which
    # don't survive a relaunch). One instance per variant:
    #   - /robot_description_no_head:            head arm + head camera removed
    #   - /robot_description_no_head_no_torso:    head arm + head camera + torso removed
    robot_model_filter_no_head_node = Node(
        package='triago_qp_controller',
        executable='robot_model_filter.py',
        name='robot_model_filter_no_head',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'remove_link_substrings': ['head', 'camera'],
            'filtered_topic': '/robot_description_no_head',
        }],
    )
    robot_model_filter_no_head_no_torso_node = Node(
        package='triago_qp_controller',
        executable='robot_model_filter.py',
        name='robot_model_filter_no_head_no_torso',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'remove_link_substrings': ['head', 'camera', 'torso_'],
            'filtered_topic': '/robot_description_no_head_no_torso',
        }],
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

    # Created via OpaqueFunction (like _create_groundtruth_node below) so the
    # target pose is derived from the runtime-resolved world_name, not the
    # parse-time default. This ensures world_name:=... overrides on the CLI
    # pick the right target pose, not just the right world file.
    def _create_base_stabilizer_node(context, *args, **kwargs):
        runtime_world_name = context.perform_substitution(LaunchConfiguration('world_name'))
        target_x, target_y, target_yaw = BASE_TARGET_POSE_BY_WORLD.get(
            runtime_world_name, (0.0, 0.0, 0.0))
        return [Node(
            package='triago_qp_controller',
            executable='base_stabilizer_node.py',
            name='base_stabilizer',
            output='screen',
            parameters=[
                os.path.join(pkg_share, 'config', 'base_sim.yaml'),
                {'target_x': target_x, 'target_y': target_y, 'target_yaw': target_yaw},
            ],
            condition=IfCondition(start_base_stabilizer),
        )]

    base_stabilizer_action = OpaqueFunction(function=_create_base_stabilizer_node)

    handover_object_randomizer = Node(
        package='triago_qp_controller',
        executable='randomize_handover_objects.py',
        name='handover_object_randomizer',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'world_name': world_name,
            'seed': ParameterValue(handover_random_seed, value_type=int),
        }],
        condition=IfCondition(randomize_handover_objects),
    )

    start_handover_object_randomizer = TimerAction(
        period=5.0,
        actions=[
            LogInfo(msg='QP startup complete; randomizing handover objects...'),
            handover_object_randomizer,
        ],
    )

    static_tf_camera_optical = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_tf_head_camera_optical',
        arguments=[
            *optical_translation,
            *optical_rpy,
            [camera_link_name],
            [camera_optical_frame_name]
        ],
        condition=IfCondition(use_vision)
    )

    # 4. Define custom controller nodes
    cbf_node = Node(
        package='triago_cbf_constructor',
        executable='test1_cbf',
        name='cbf_constructor_node',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            # --- CBF safety knobs (raised for safety; tune & re-validate on the obstacle test) ---
            'cbf_alpha': 0.5,               # class-K gain (lower = more conservative approach)
            'cbf_safety_margin': 0.03,      # hard standoff from contact [m]
            'cbf_detection_horizon': 0.20,  # start braking this far out [m] (was 0.10)
            'cbf_k_brake': 0.5,             # predictive braking lookahead [s]
        }]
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
                'use_vision': use_vision,
            }
        ]
    )

    start_qp_action = TimerAction(
        period=2.0,
        actions=[
            LogInfo(msg="Starting QP controller node..."),
            qp_node
        ],
    )

    # Gazebo ground-truth obstacle publisher: a TOGGLEABLE simulation stand-in
    # for real perception. Publishes known Gazebo static obstacles (tables,
    # platforms) on /perception/bounding_boxes -- the same topic the CBF already
    # subscribes to. Disable via start_groundtruth_obstacles:=false once real
    # perception covers these obstacles.
    #
    # The node is created via OpaqueFunction so that world_sdf_path is derived
    # from the runtime-resolved LaunchConfiguration('world_name'), not the
    # parse-time YAML default. This ensures CLI overrides like
    # world_name:=tutorial are respected by the groundtruth obstacle publisher.
    def _create_groundtruth_node(context, *args, **kwargs):
        runtime_world_name = context.perform_substitution(LaunchConfiguration('world_name'))
        runtime_world_sdf_path = os.path.join(custom_worlds_path, runtime_world_name + '.world')
        return [Node(
            package='triago_perception',
            executable='gazebo_groundtruth_obstacles.py',
            name='gazebo_groundtruth_obstacles',
            output='screen',
            parameters=[groundtruth_config_path, {'use_sim_time': True, 'world_sdf_path': runtime_world_sdf_path}],
            condition=IfCondition(LaunchConfiguration('start_groundtruth_obstacles')),
        )]

    groundtruth_obstacles_action = OpaqueFunction(function=_create_groundtruth_node)

    # 5. Event Handlers for sequential logic

    # Trigger only after the last trajectory-controller switch has completed.
    start_simulation_controllers = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=switch_head_arm,
            on_exit=[
                LogInfo(msg='Controllers switched successfully. Launching CBF and QP nodes...'),
                static_tf_camera_optical,
                cbf_node,
                start_qp_action,
                groundtruth_obstacles_action,
                start_handover_object_randomizer,
            ]
        )
    )

    # This listens for any process exiting. If the exited process contains 'tuck_arm', it triggers the switch.
    #
    # base_stabilizer_action is gated here too, not launched at the top level:
    # it commands the omni-base toward its target pose ((0,0,0) by default,
    # or a per-world relocation - see BASE_TARGET_POSE_BY_WORLD above) as
    # soon as it receives odometry, with no notion of tuck_arm's progress.
    # Starting it before tuck_arm exits would let the base drive while the
    # arms were still mid-tuck, defeating the point of any world-file origin
    # offset (tuck is only guaranteed collision-free while the base is
    # stationary at its spawn pose).
    handle_tuck_arm_exit = RegisterEventHandler(
        event_handler=OnProcessExit(
            on_exit=lambda event, context: (
                [
                    LogInfo(msg='tuck_arm finished! Safely switching controllers...'),
                    switch_right_arm,
                    switch_left_arm,
                    switch_head_arm,
                    rviz_visual,
                    rviz_left_arm,
                    rviz_right_arm,
                    rviz_image_view,
                    robot_model_filter_no_head_node,
                    robot_model_filter_no_head_no_torso_node,
                    image_visualizer_node,
                    base_stabilizer_action,
                ]
                if 'tuck_arm.py' in event.action.cmd[0] or 'tuck_arm' in event.action.name
                else []
            )
        )
    )

    return LaunchDescription([
        set_gazebo_model_path,
        use_vision_arg,
        multi_view_rviz_arg,
        world_name_arg,
        gazebo_sim,
        load_tsid_controllers,
        handle_tuck_arm_exit,
        DeclareLaunchArgument(
            'start_base_stabilizer', default_value='true',
            description='Run the Gazebo-only base stabilizer.'),
        DeclareLaunchArgument(
            'randomize_handover_objects', default_value='false',
            description='Randomize graspable object poses on the handover table at startup.'),
        DeclareLaunchArgument(
            'handover_random_seed', default_value='-1',
            description='Seed for handover object randomization. Negative means random each run.'),
        DeclareLaunchArgument(
            'start_groundtruth_obstacles', default_value='true',
            description='Run the Gazebo ground-truth obstacle publisher '
                        '(simulation stand-in for real perception on '
                        '/perception/bounding_boxes). Set to false once real '
                        'perception (or another source) covers these obstacles.'),
        handover_object_randomizer,
        start_simulation_controllers,
    ])
