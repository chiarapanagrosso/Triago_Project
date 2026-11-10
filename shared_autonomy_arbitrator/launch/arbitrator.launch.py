"""Launch the shared-autonomy arbitrator: one node serving both arms."""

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
    default_model_dir = os.path.join(
        get_package_share_directory("prodmp_processing"), "data", "tutorial")

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params,
        description="Full path to the arbitrator parameter YAML file.",
    )

    # 'arms' is not a launch argument: a list passed through a
    # LaunchConfiguration arrives as a plain string. Set it in params_file.
    # The held-object topics and safety limits are also YAML-only.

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
            "What the QP follows: 'blending_only' and "
            "'haptic_and_blending' send the blended reference, 'haptic_only' "
            "sends the operator's own reference. The haptic guidance geometry "
            "is published in every mode. Applied to both arms."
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

    model_dir_arg = DeclareLaunchArgument(
        "model_dir",
        default_value=default_model_dir,
        description=(
            "Directory holding <arm>/prodmp_model_<arm>.npz for every arm: "
            "prodmp_processing/data/<world>. Defaults to the tutorial models, "
            "which the real robot also uses."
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
            "trajectory."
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
            {"model_dir": LaunchConfiguration("model_dir"),
             "initial_assistance_arm": LaunchConfiguration("initial_assistance_arm"),
             "assistance_arm_topic": LaunchConfiguration("assistance_arm_topic"),
             "guidance_mode": LaunchConfiguration("guidance_mode"),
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
        guidance_renderer_arg, model_dir_arg,
        left_trajectory_frame_arg, right_trajectory_frame_arg,
        rviz_guidance_arrow_arg, use_sim_time_arg,
        arbitrator_node])
