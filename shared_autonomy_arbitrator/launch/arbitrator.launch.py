"""Launch the single-process, dual-arm shared-autonomy arbitrator.

This launches exactly ONE shared_autonomy_arbitrator node, which owns both
the left and right ArmContext objects and both final QP command outputs
(/qp/target_state/right and /qp/target_state/left). See
shared_autonomy_arbitrator/shared_autonomy_arbitrator/arbitrator_node.py's
module docstring for the full single-arbitrator, dual-arm-context
architecture and the task_assistance_arm / active_arm gating rule.

This supersedes the previous two-process design (a second Node named
shared_autonomy_arbitrator_left, toggled by a both_arms launch argument).
There is no both_arms argument here any more; use the 'arms' parameter
(default ['right', 'left']) to control which arm contexts the single node
loads.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    package_share = get_package_share_directory("shared_autonomy_arbitrator")
    default_params = os.path.join(package_share, "config", "arbitrator_params.yaml")
    prodmp_data_dir = os.path.join(
        get_package_share_directory("prodmp_processing"), "data")

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params,
        description="Full path to the arbitrator parameter YAML file.",
    )

    # NOTE: 'arms' (which ArmContexts this node loads) is intentionally NOT
    # exposed as a launch argument here: it is a string-array ROS parameter,
    # and passing a list through a LaunchConfiguration substitution resolves
    # to a literal string (e.g. "['right', 'left']") rather than a proper
    # string array, which would silently break declare_parameter('arms',
    # [...]) at runtime. Set it directly in params_file's YAML (a real list
    # value there is loaded correctly) if you need to override the default
    # ['right', 'left'] -- e.g. to run a single-arm-only deployment.
    #
    # NOTE: the per-arm expected trajectory_frame selection
    # (right_trajectory_frame/left_trajectory_frame -- the frame each arm's
    # ProDMPGeneralization messages are expected to declare on
    # /prodmp/generalization/<arm>), the HandoverSkillReady readiness topic,
    # and the object-tracking safety parameters (object_pose_timeout_s,
    # max_object_pose_jump_m, etc. -- see arbitrator_node.py's module
    # docstring "GENERALIZATION DEPENDENCY" section and arbitrator_params.yaml's
    # trajectory-frame section) are likewise YAML-only for the same reason:
    # they are either non-scalar or intentionally not meant to be casually
    # overridden per-launch. Edit params_file's YAML to change them.

    initial_assistance_arm_arg = DeclareLaunchArgument(
        "initial_assistance_arm",
        default_value="right",
        description=(
            "Which arm task_assistance_arm defaults to before the task "
            "coordinator's first publish on assistance_arm_topic is "
            "received. 'right', 'left', or 'none'. For the handover task, "
            "the right arm's pick approach is assisted first."
        ),
    )

    assistance_arm_topic_arg = DeclareLaunchArgument(
        "assistance_arm_topic",
        default_value="/handover/assistance_arm",
        description=(
            "Topic (std_msgs/String, TRANSIENT_LOCAL) on which the task "
            "coordinator (triago_teleop_arms/handover_task_coordinator.py) "
            "publishes which arm may currently receive shared-autonomy "
            "assistance: 'right', 'left', or 'none'."
        ),
    )

    guidance_mode_arg = DeclareLaunchArgument(
        "guidance_mode",
        default_value="blending_only",
        description=(
            "How the architecture runs. One of: "
            "'blending_only' (QP follows the blended reference, no haptic "
            "feedback -- the mode this refactor targets); "
            "'haptic_only' (x_ref integrates the operator's twist only, QP "
            "follows pure teleop; reserved for the haptic layer, not wired "
            "yet); "
            "'haptic_and_blending' (QP follows the blend AND the operator feels "
            "the guidance; haptic layer TBD). Applied identically to both "
            "arm contexts."
        ),
    )

    angular_tunnel_enabled_arg = DeclareLaunchArgument(
        "angular_tunnel_enabled",
        default_value="true",
        description=(
            "Enable the pure-damping angular policy tunnel. Rotation along the "
            "learned angular twist at the policy j* is free; backward and "
            "outward off-axis rotation are resisted."
        ),
    )

    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="true",
        description=(
            "Use simulation time (/clock). Must match the QP controller and "
            "target_manager so the arbitrator's 200 Hz timer, header stamps, "
            "and human-input timeout are on the same clock."
        ),
    )

    arbitrator_node = Node(
        package="shared_autonomy_arbitrator",
        executable="arbitrator_node",
        name="shared_autonomy_arbitrator",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {"data_dir": prodmp_data_dir,
             "initial_assistance_arm": LaunchConfiguration("initial_assistance_arm"),
             "assistance_arm_topic": LaunchConfiguration("assistance_arm_topic"),
             "guidance_mode": LaunchConfiguration("guidance_mode"),
             "policy_field.angular_enabled": ParameterValue(
                 LaunchConfiguration("angular_tunnel_enabled"), value_type=bool),
             "use_sim_time": ParameterValue(
                 LaunchConfiguration("use_sim_time"), value_type=bool)},
        ],
    )

    return LaunchDescription([
        params_file_arg, initial_assistance_arm_arg,
        assistance_arm_topic_arg, guidance_mode_arg,
        angular_tunnel_enabled_arg, use_sim_time_arg,
        arbitrator_node])
