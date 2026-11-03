"""Record a simple TRIAGo perception/shared-autonomy experiment bag.

The default topic set is deliberately source-independent and low enough in
bandwidth for every trial. Set ``include_rgbd:=true`` when perception itself
must be reconstructed; point clouds and images can dominate bag size.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
import socket

from ament_index_python.packages import get_package_share_directory
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def profile_topics(profile: str) -> list[str]:
    """Topics of one recording profile of config/experiment_topics.yaml.

    The experiment-manager GUI records from the same file, so a bag made with
    this launch file and one made from the GUI always hold the same topics.
    """
    path = Path(get_package_share_directory('triago_experiment_manager')) / 'config' / 'experiment_topics.yaml'
    with path.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    if profile not in config['profiles']:
        raise RuntimeError(
            f"Unknown recording profile '{profile}'; choose one of {sorted(config['profiles'])}.")
    topics = [
        topic
        for group in config['profiles'][profile]['groups']
        for topic in config['topic_groups'][group]]
    return list(dict.fromkeys(topics))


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
    trial = _safe_label(value('trial_id'), 'trial')
    timestamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%z')
    bag_path = output_root / f'{timestamp}_{condition}_{trial}'

    topics = profile_topics(value('profile'))
    if include_rgbd:
        topics.extend(_rgbd_topics(value('camera_prefix')))
    topics = list(dict.fromkeys(topics))

    metadata = {
        'bag_path': str(bag_path),
        'recording_started_local': datetime.now().astimezone().isoformat(),
        'hostname': socket.gethostname(),
        'trial_id': value('trial_id'),
        'condition': value('condition'),
        'notes': value('notes'),
        'profile': value('profile'),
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
            'output_root', default_value='./Triago_Real_Bags',
            description=(
                'Directory containing bags and trial metadata sidecars. '
                'Defaults to Triago_Real_Bags under the current working directory.')),
        DeclareLaunchArgument(
            'trial_id', default_value='T001'),
        DeclareLaunchArgument(
            'condition', default_value='CFI',
            description='Trial condition: C, CFI, CFV, CB, CFBI or CFBV.'),
        DeclareLaunchArgument(
            'notes', default_value=''),
        DeclareLaunchArgument(
            'profile', default_value='full_with_logs',
            description=(
                'Recording profile of config/experiment_topics.yaml: full, '
                'full_with_logs (adds /rosout) or lightweight.')),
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
