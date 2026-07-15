"""Launch the shared-autonomy arbitration node with its default parameters.

Supports running ONE instance for a single arm (the historical, default
behavior: arm comes from arbitrator_params.yaml, currently "right") or TWO
simultaneous instances -- one per arm -- via both_arms:=true, mirroring the
prodmp_processing/launch/prodmp_reference.launch.py pattern for the same
left-arm handover extension (handoff Section 10.2 "Instance requirements":
run shared_autonomy_arbitrator_right and shared_autonomy_arbitrator_left as
separate node instances with unique names and per-arm topics).

Each instance's topics (human_target_topic, blended_target_topic,
generalization_topic, and the guidance/alpha publishers) are already
per-arm-derived inside arbitrator_node.py from its own 'arm' parameter (see
that file's _declare_and_read_parameters and the Section 11 per-arm haptic
metadata namespacing), so passing a distinct 'arm' override here is
sufficient to make two simultaneous instances safe -- no topic remapping is
required.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    package_share = get_package_share_directory("shared_autonomy_arbitrator")
    default_params = os.path.join(package_share, "config", "arbitrator_params.yaml")

    arm = LaunchConfiguration("arm")
    both_arms = LaunchConfiguration("both_arms")
    node_name = LaunchConfiguration("node_name")

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params,
        description="Full path to the arbitrator parameter YAML file.",
    )

    arm_arg = DeclareLaunchArgument(
        "arm",
        default_value="right",
        description=(
            "Arm this (primary) instance drives: left or right. Overrides "
            "the 'arm' key in params_file (default 'right', the only arm "
            "with a trained model unless a left-arm model has also been "
            "extracted -- see prodmp_processing's extractor_node.py)."
        ),
    )

    node_name_arg = DeclareLaunchArgument(
        "node_name",
        default_value="shared_autonomy_arbitrator",
        description=(
            "ROS node name for the primary instance. Give each simultaneous "
            "instance a unique name; the left instance launched via "
            "both_arms:=true is automatically named "
            "'shared_autonomy_arbitrator_left' and does not need this arg."
        ),
    )

    both_arms_arg = DeclareLaunchArgument(
        "both_arms",
        default_value="false",
        description=(
            "Also start a SECOND arbitrator instance for the LEFT arm "
            "(named 'shared_autonomy_arbitrator_left'), in addition to the "
            "primary instance configured by arm:=/node_name: above. Use "
            "this for the bimanual handover architecture where the right "
            "arm keeps its pick-and-lift skill and the left arm runs the "
            "handover-approach skill simultaneously. Do not also set "
            "arm:=left with both_arms:=true (that would run two "
            "left-driving instances under different names)."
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
            "the guidance; haptic layer TBD). Applied identically to BOTH "
            "instances when both_arms:=true."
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
        name=node_name,
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {"arm": arm,
             "guidance_mode": LaunchConfiguration("guidance_mode"),
             "use_sim_time": LaunchConfiguration("use_sim_time")},
        ],
    )

    arbitrator_node_left = Node(
        package="shared_autonomy_arbitrator",
        executable="arbitrator_node",
        name="shared_autonomy_arbitrator_left",
        output="screen",
        parameters=[
            LaunchConfiguration("params_file"),
            {"arm": "left",
             "guidance_mode": LaunchConfiguration("guidance_mode"),
             "use_sim_time": LaunchConfiguration("use_sim_time")},
        ],
        condition=IfCondition(both_arms),
    )

    return LaunchDescription([
        params_file_arg, arm_arg, node_name_arg, both_arms_arg,
        guidance_mode_arg, use_sim_time_arg,
        arbitrator_node, arbitrator_node_left])
