"""
prodmp_reference.launch.py
=========================

Starts the online ProDMP reference generator(s). Does NOT launch RViz: RViz is
expected to already be running (e.g. via simulation.launch.py), and there is
no mechanism to add a display to an already running RViz session from a
launch file or CLI. To view the trajectory in that already-running instance,
either:
  (a) add the display live via the GUI: Panels -> Displays -> Add -> By topic
      -> /rviz/prodmp_reference_<arm> -> MarkerArray, or
  (b) merge the "ProDMP <arm>" MarkerArray display from
      prodmp_processing/rviz/prodmp_reference.rviz into the config that
      instance was launched with (e.g. triago_qp_controller/rviz/rviz2.conf.rviz)
      so it is preloaded the next time RViz starts.
      (This has already been done for triago_qp_controller/rviz/rviz2.conf.rviz.)

The generator anchors to the current end-effector pose (``/qp_debug/ee_real``),
integrates the learned ProDMP and publishes:
  * ``/prodmp/generalization/<arm>``      (ProDMPGeneralization) -> shared_autonomy_arbitrator
        The ONLY channel from this node into the control graph, published once
        per generalization on a latched topic. It carries the generalization
        SPECIFICATION (start, goal, tau, orientation goal, trajectory frame,
        anchor), from which the arbitrator rebuilds the full trajectory
        distribution -- mean path AND per-step covariance -- using the same
        .npz weights. The arbitrator blends that with the human's teleop
        target and publishes the final command on ``/qp/target_state/<arm>``.

        A previous ``/prodmp/target_state/<arm>`` QpTarget topic was removed:
        it was documented here as the arbitrator's input, but the arbitrator
        never subscribed to it and has no prodmp_target_topic parameter. For
        the per-tick autonomous contribution, use
        ``/arbitrator/guidance_target/<arm>`` -- same message type, and it is
        the look-ahead target that actually blends.
  * ``/rviz/prodmp_reference_<arm>``      (MarkerArray)       -> RViz live view
        planned mean path, +/-2 sigma uncertainty tube, start/goal, the live
        moving target and the travelled path.

Arguments:
    arm:=left|right     which arm to drive (default: right)
    both_arms:=true     launch a second generator for the left arm too. For the
                        left-handover shared-autonomy skill (see the repo's
                        left-handover implementation notes), the second
                        instance defaults to grasp_goal.source:=held_object
                        (left_grasp_goal_source:=), which waits for an
                        explicit HandoverSkillActivation from
                        triago_teleop_arms/handover_task_coordinator.py
                        instead of resolving a goal at startup. This instance
                        generalizes its ProDMP EXACTLY ONCE per activation and
                        publishes a single, typed triago_shared_autonomy_msgs/
                        ProDMPGeneralization message on the SAME unified
                        topic every arm uses, /prodmp/generalization/left,
                        with its trajectory_frame field set to
                        ProDMPGeneralization.TRAJECTORY_FRAME_OBJECT (plus
                        anchor_id/anchor_pose/candidate_id identifying the
                        held-object anchor). shared_autonomy_arbitrator
                        dispatches on that trajectory_frame field to install
                        the tables in the object-relative frame instead of
                        rebroadcasting a live-retargeted stream itself.
    left_grasp_goal_source:=held_object|scene_box  goal source for the LEFT
                        instance started by both_arms:=true (default
                        held_object; see prodmp_reference_generator_with_
                        arbitrator_phase.py).
    pick_selection_mode:=object_id|single_box  right-pick selector. The
                        standalone launch defaults to the deterministic
                        simulation contract object_id + black_box; the real
                        parent launch overrides it to single_box.
    pick_object_id:=black_box  required object ID in object_id mode.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    model_data_dir = os.path.join(
        get_package_share_directory('prodmp_processing'), 'data')
    arm = LaunchConfiguration("arm")
    both_arms = LaunchConfiguration("both_arms")
    rviz_phase_gripper_source = LaunchConfiguration("rviz_phase_gripper_source")
    use_sim_time = LaunchConfiguration("use_sim_time")
    left_grasp_goal_source = LaunchConfiguration("left_grasp_goal_source")
    pick_selection_mode = LaunchConfiguration("pick_selection_mode")
    pick_object_id = LaunchConfiguration("pick_object_id")

    return LaunchDescription([
        DeclareLaunchArgument("arm", default_value="right",
                              description="Arm to drive: left or right. Trained models for "
                                          "the right pick and left handover are installed."),
        DeclareLaunchArgument("both_arms", default_value="false",
                              description="Also start the learned LEFT handover generator. "
                                          "For the shared-autonomy skill, "
                                          "leave left_grasp_goal_source at its default "
                                          "'held_object' so this second instance waits "
                                          "for an explicit HandoverSkillActivation "
                                          "instead of initializing at startup."),
        DeclareLaunchArgument("left_grasp_goal_source", default_value="held_object",
                              description="grasp_goal.source override for the LEFT "
                                          "instance started by both_arms:=true: "
                                          "'held_object' (default -- the left-handover "
                                          "skill; waits for an explicit "
                                          "HandoverSkillActivation and tracks the live "
                                          "held-object pose, see "
                                          "prodmp_reference_generator_with_arbitrator_"
                                          "phase.py) or 'scene_box' (the single "
                                          "graspable box in the canonical frozen "
                                          "PerceivedScene; only useful for a "
                                          "standalone left-arm pick skill)."),
        DeclareLaunchArgument("rviz_phase_gripper_source", default_value="prodmp_rollout",
                              description="What the RViz phase gripper marker shows: "
                                          "'prodmp_rollout' (the generalized ProDMP "
                                          "reference at j*) or 'blended_reference' "
                                          "(the actual blended command the QP tracks "
                                          "when guidance_mode:=haptic_and_blending)."),
        DeclareLaunchArgument("use_sim_time", default_value="true",
                              description="Use simulation time (/clock). Must match the "
                                          "QP controller and target_manager so the "
                                          "generator's timer, header stamps, and the "
                                          "generalization broadcast are on the same clock."),
        DeclareLaunchArgument("top_down_pregrasp_distance_m", default_value="0.15",
                              description="Top-down pregrasp standoff distance [m]. "
                                          "Should match grasp_module.top_down_pregrasp_distance_m "
                                          "in the teleop config (single source of truth)."),
        DeclareLaunchArgument("pregrasp_distance_m", default_value="0.15",
                              description="Lateral pregrasp standoff distance [m]. "
                                          "The parent teleop launch passes the same value to "
                                          "the grasp manager and handover coordinator."),
        DeclareLaunchArgument(
            "pick_selection_mode", default_value="object_id",
            choices=["single_box", "object_id"],
            description="Right-pick scene selection. Standalone/simulation "
                        "defaults to object_id; the real parent launch passes "
                        "single_box for RGB-D track-ID independence."),
        DeclareLaunchArgument(
            "pick_object_id", default_value="black_box",
            description="Required canonical PerceivedObject ID when "
                        "pick_selection_mode:=object_id."),

        # NOTE: prodmp_params.yaml is NOT passed here as a --params-file source.
        # prodmp_reference_generator.py already reads it directly in Python
        # (load_yaml_parameters()) via get_package_share_directory(), to seed its
        # declare_parameter(...) defaults. The file also contains a top-level
        # "shared_prodmp_params" anchor-only block (merged into the real
        # ros__parameters sections via YAML "<<:" merge keys) that is NOT itself a
        # valid "<node_name>: {ros__parameters: {...}}" entry. rclpy's own
        # --params-file loader enforces that structure strictly and fails to parse
        # the file for that reason if it is forwarded here. Only the small,
        # well-formed "{arm: ...}" override dict is passed instead.
        Node(
            package="prodmp_processing",
            executable="prodmp_reference_generator",
            name="prodmp_reference_generator",
            output="screen",
            parameters=[{"arm": arm,
                         "data_dir": model_data_dir,
                         "rviz_phase_gripper_source": rviz_phase_gripper_source,
                         "use_sim_time": ParameterValue(
                             use_sim_time, value_type=bool),
                         "grasp_goal.selection_mode": pick_selection_mode,
                         "grasp_goal.object_id": pick_object_id,
                         "grasp_goal.pregrasp_distance_m": ParameterValue(
                             LaunchConfiguration("pregrasp_distance_m"),
                             value_type=float),
                         "grasp_goal.top_down_pregrasp_distance_m":
                             ParameterValue(
                                 LaunchConfiguration(
                                     "top_down_pregrasp_distance_m"),
                                 value_type=float)}],
        ),

        Node(
            package="prodmp_processing",
            executable="prodmp_reference_generator",
            name="prodmp_reference_generator_left",
            output="screen",
            parameters=[{"arm": "left",
                         "data_dir": model_data_dir,
                         "arbitrator_phase_topic": "/arbitrator/left/j_star",
                         "blended_reference_topic":
                             "/arbitrator/blended_reference/left",
                         "rviz_phase_gripper_source": rviz_phase_gripper_source,
                         "use_sim_time": ParameterValue(
                             use_sim_time, value_type=bool),
                         "grasp_goal.source": left_grasp_goal_source,
                         "grasp_goal.pregrasp_distance_m": ParameterValue(
                             LaunchConfiguration("pregrasp_distance_m"),
                             value_type=float),
                         "grasp_goal.top_down_pregrasp_distance_m":
                             ParameterValue(
                                 LaunchConfiguration(
                                     "top_down_pregrasp_distance_m"),
                                 value_type=float)}],
            condition=IfCondition(both_arms),
        ),
    ])
