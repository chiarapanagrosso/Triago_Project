"""Record a complete TRIAGo perception/shared-autonomy experiment.

The default topic set is deliberately source-independent and low enough in
bandwidth for every trial. Set ``include_rgbd:=true`` when perception itself
must be reconstructed; point clouds and images can dominate bag size.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import socket

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration


CORE_TOPICS = [
    # Time, transforms, robot state and hardware commands.
    '/tf',
    '/tf_static',
    '/clock',
    '/joint_states',
    '/robot_description',
    '/diagnostics',
    '/parameter_events',
    '/rosout',
    '/arm_left_joint_space_controller_vel/joint_velocity_cmd',
    '/arm_right_joint_space_controller_vel/joint_velocity_cmd',
    '/arm_head_joint_space_controller_vel/joint_velocity_cmd',
    '/gripper_left_controller/joint_trajectory',
    '/gripper_right_controller/joint_trajectory',
    '/gripper_left_controller/controller_state',
    '/gripper_right_controller/controller_state',

    # RGB-D scene contract and exploration lifecycle.
    '/perception/bounding_boxes',
    '/perception/tracked_scene',
    '/perception/world_snapshot',
    '/perception/shape_debug',
    '/perception/world_state',
    '/perception/world_exploration_debug',
    '/perception/integration_enabled',
    '/perception/head_control_owner',

    # CBF and QP: requested, executed and constrained motion.
    '/triago/cbf_results',
    '/triago/cbf_val',
    '/triago/wls_metrics',
    '/triago/freq_cbf',
    '/qp_debug/ee_real',
    '/qp_debug/slack_scalar',
    '/qp_debug/slack_vision',
    '/qp_debug/clf_lambdas',
    '/qp_debug/clf_gamma',
    '/qp_debug/manip_info',
    '/qp_debug/lagrange_cbf_multipliers',
    '/qp_debug/lagrange_joints_multipliers',
    '/qp_debug/lagrange_vision_multipliers',
    '/qp_debug/freq_qp',
    '/qp_debug/head_tracking',
    '/qp/cbf_vision_constraint',
    '/qp/cbf_haptic_wrench/left',
    '/qp/cbf_haptic_wrench/right',
    '/teleop/target_state/left',
    '/teleop/target_state/right',
    '/qp/target_state/left',
    '/qp/target_state/right',

    # Grasp lifecycle and the moving object representation.
    '/grasp_module/grasp_state',
    '/grasp_module/error/left',
    '/grasp_module/error/right',
    '/handover/held_object_pose',
    '/handover/held_object_twist',
    '/handover/held_object_valid',
    '/handover/held_object_id',
    '/handover/held_object_owner',
    '/handover/assistance_arm',
    '/handover/left_skill_command',
    '/handover/left_skill_ready',

    # Learned references and per-arm generalization contracts.
    '/prodmp/target_state/left',
    '/prodmp/target_state/right',
    '/prodmp/generalization/left',
    '/prodmp/generalization/right',
    '/prodmp/learned_terminal_orientation/left',
    '/prodmp/learned_terminal_orientation/right',

    # Arbitrator outputs. Record both arms even when one is pass-through.
    '/arbitrator/guidance_target/left',
    '/arbitrator/guidance_target/right',
    '/arbitrator/policy_field/left',
    '/arbitrator/policy_field/right',
    '/arbitrator/left/alpha_lin',
    '/arbitrator/left/alpha_ang',
    '/arbitrator/right/alpha_lin',
    '/arbitrator/right/alpha_ang',
    '/arbitrator/left/j_star',
    '/arbitrator/right/j_star',
    '/arbitrator/left/guidance_stiffness_scale_lin',
    '/arbitrator/left/guidance_stiffness_scale_ang',
    '/arbitrator/right/guidance_stiffness_scale_lin',
    '/arbitrator/right/guidance_stiffness_scale_ang',
    '/arbitrator/confidence_debug_lin',
    '/arbitrator/confidence_debug_ang',
    '/arbitrator/C_R_lin',
    '/arbitrator/C_R_ang',
    '/arbitrator/C_H_lin',
    '/arbitrator/C_H_ang',
    '/arbitrator/C_Rs_lin',
    '/arbitrator/C_Rs_ang',
    '/arbitrator/C_Hs_lin',
    '/arbitrator/C_Hs_ang',

    # Haption input, trial gates, rendered feedback and final device command.
    '/virtuose/pose',
    '/virtuose/velocity',
    '/virtuose/buttons',
    '/virtuose/deadman',
    '/virtuose/active_arm',
    '/virtuose/feedback_enabled',
    '/virtuose/joystick_mode_active',
    '/virtuose/external_force_cmd',
    '/virtuose/joystick_force_cmd',
    '/virtuose/force_cmd',
    '/haption_force_manager/debug/sync_wrench',
    '/haption_force_manager/debug/guidance_wrench',
    '/haption_force_manager/debug/composed_wrench',
    '/teleop/workspace_boundary_event',
]


def _safe_label(value: str, fallback: str) -> str:
    label = re.sub(r'[^A-Za-z0-9_.-]+', '-', value.strip()).strip('-')
    return label or fallback


def _rgbd_topics(camera_prefix: str) -> list[str]:
    prefix = camera_prefix.strip('/')
    return [
        f'/{prefix}/depth/color/points',
        f'/{prefix}/color/image_raw',
        f'/{prefix}/color/camera_info',
        f'/{prefix}/aligned_depth_to_color/image_raw',
        f'/{prefix}/aligned_depth_to_color/camera_info',
        '/throttle_filtering_points/filtered_points',
        '/filtered_cloud',
        '/perception/table_cloud',
        '/perception/objects_cloud',
        '/perception/internal/bounding_boxes',
        '/perception/internal/tracked_scene',
    ]


def _start_recorder(context):
    value = lambda name: LaunchConfiguration(name).perform(context)
    include_rgbd = value('include_rgbd').lower() in ('true', '1', 'yes')
    output_root = Path(value('output_root')).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    condition = _safe_label(value('condition'), 'unknown-condition')
    participant = _safe_label(value('participant_id'), 'unknown-participant')
    trial = _safe_label(value('trial_id'), 'trial')
    timestamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%z')
    bag_path = output_root / f'{timestamp}_{participant}_{condition}_{trial}'

    topics = list(CORE_TOPICS)
    if include_rgbd:
        topics.extend(_rgbd_topics(value('camera_prefix')))
    topics = list(dict.fromkeys(topics))

    metadata = {
        'bag_path': str(bag_path),
        'recording_started_local': datetime.now().astimezone().isoformat(),
        'hostname': socket.gethostname(),
        'participant_id': value('participant_id'),
        'trial_id': value('trial_id'),
        'condition': value('condition'),
        'notes': value('notes'),
        'include_rgbd': include_rgbd,
        'camera_prefix': value('camera_prefix'),
        'storage_id': value('storage_id'),
        'topics': topics,
    }
    metadata_path = Path(f'{bag_path}_trial.yaml')
    with metadata_path.open('w', encoding='utf-8') as stream:
        yaml.safe_dump(metadata, stream, sort_keys=False)

    command = [
        'ros2', 'bag', 'record',
        '--output', str(bag_path),
        '--storage', value('storage_id'),
        *topics,
    ]
    return [
        LogInfo(msg=(
            f'Recording {len(topics)} topics to {bag_path} '
            f'(metadata: {metadata_path}, include_rgbd={include_rgbd}).')),
        ExecuteProcess(cmd=command, output='screen'),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'output_root', default_value='~/triago_bags',
            description='Directory containing bags and trial metadata sidecars.'),
        DeclareLaunchArgument(
            'participant_id', default_value='P000'),
        DeclareLaunchArgument(
            'trial_id', default_value='T001'),
        DeclareLaunchArgument(
            'condition', default_value='CF',
            description='Trial condition label, normally CF or CFB.'),
        DeclareLaunchArgument(
            'notes', default_value=''),
        DeclareLaunchArgument(
            'include_rgbd', default_value='false', choices=['true', 'false'],
            description='Also record point clouds and RGB/depth images.'),
        DeclareLaunchArgument(
            'camera_prefix', default_value='head_arm_rgbd',
            description='Real: head_arm_rgbd; simulation: camera_head_camera_rgbd.'),
        DeclareLaunchArgument(
            'storage_id', default_value='sqlite3',
            description='rosbag2 storage plugin, normally sqlite3 on Humble.'),
        OpaqueFunction(function=_start_recorder),
    ])
