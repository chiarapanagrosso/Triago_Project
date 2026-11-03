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
from typing import List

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
    # NOTE: the per-arm expected trajectory_frame IS a launch argument
    # (left_trajectory_frame/right_trajectory_frame below -- the frame each
    # arm's ProDMPGeneralization messages are expected to declare on
    # /prodmp/generalization/<arm>): the receiver is the left arm in most
    # worlds and the right arm in rack_world. The HandoverSkillReady
    # readiness topic and the object-tracking safety parameters
    # (object_pose_timeout_s, max_object_pose_jump_m, etc. -- see
    # arbitrator_node.py's module docstring "GENERALIZATION DEPENDENCY"
    # section and arbitrator_params.yaml's trajectory-frame section) are
    # YAML-only: they are either non-scalar or intentionally not meant to be
    # casually overridden per-launch. Edit params_file's YAML to change them.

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

    guidance_renderer_arg = DeclareLaunchArgument(
        "guidance_renderer",
        default_value="impedance",
        choices=["impedance", "vector_field"],
        description=(
            "Haptic guidance renderer. Chooses which path sample the arbitrator "
            "publishes on /arbitrator/guidance_geometry/<arm> and, through the "
            "message, which law haption_force_manager renders: 'impedance' "
            "(spring toward the look-ahead pose) or 'vector_field' (tube around "
            "the path, nearest to the raw operator)."
        ),
    )

    learning_model_arms_arg = DeclareLaunchArgument(
        "learning_model_arms",
        default_value="['']",
        description=(
            "YAML list of arms whose model is a prodmp_learning model, e.g. "
            "'[right]'. Every other arm loads the prodmp_processing .npz as before."
        ),
    )
    learning_model_dir_arg = DeclareLaunchArgument(
        "learning_model_dir",
        default_value="",
        description=(
            "Directory holding <arm>/prodmp_learning_model_<arm>.npz for the arms "
            "in learning_model_arms. Empty -> data_dir."
        ),
    )

    left_trajectory_frame_arg = DeclareLaunchArgument(
        "left_trajectory_frame",
        default_value="object",
        choices=["base", "object"],
        description=(
            "Trajectory frame expected for the LEFT arm: 'object' (the handover "
            "receiver, default) or 'base' (a pick from the table, e.g. the giver "
            "in rack_world)."
        ),
    )
    right_trajectory_frame_arg = DeclareLaunchArgument(
        "right_trajectory_frame",
        default_value="base",
        choices=["base", "object"],
        description=(
            "Trajectory frame expected for the RIGHT arm: 'base' (a pick from "
            "the table, default) or 'object' (the handover receiver, e.g. "
            "rack_world)."
        ),
    )

    rviz_guidance_arrow_arg = DeclareLaunchArgument(
        "rviz_guidance_arrow",
        default_value="true",
        choices=["true", "false"],
        description=(
            "Draw the cyan look-ahead arrow from x_ref toward the learned "
            "trajectory. false in pure teleoperation (condition C)."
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
             "learning_model_arms": ParameterValue(
                 LaunchConfiguration("learning_model_arms"), value_type=List[str]),
             "learning_model_dir": LaunchConfiguration("learning_model_dir"),
             "left_trajectory_frame": LaunchConfiguration("left_trajectory_frame"),
             "right_trajectory_frame": LaunchConfiguration("right_trajectory_frame"),
             "guidance_renderer": LaunchConfiguration("guidance_renderer"),
             "rviz_guidance_arrow": ParameterValue(
                 LaunchConfiguration("rviz_guidance_arrow"), value_type=bool),
             "use_sim_time": ParameterValue(
                 LaunchConfiguration("use_sim_time"), value_type=bool)},
        ],
    )

    return LaunchDescription([
        params_file_arg, initial_assistance_arm_arg,
        assistance_arm_topic_arg, guidance_mode_arg,
        guidance_renderer_arg, learning_model_arms_arg, learning_model_dir_arg,
        left_trajectory_frame_arg, right_trajectory_frame_arg,
        rviz_guidance_arrow_arg, use_sim_time_arg,
        arbitrator_node])
