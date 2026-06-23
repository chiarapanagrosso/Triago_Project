#!/usr/bin/env python3

import os

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _read_bag_duration_seconds(bag_path):
    metadata_path = os.path.join(bag_path, 'metadata.yaml')
    with open(metadata_path, 'r') as metadata_file:
        metadata = yaml.safe_load(metadata_file)

    bag_info = metadata.get('rosbag2_bagfile_information', {})
    duration = bag_info.get('duration', 0)

    if isinstance(duration, dict):
        if 'nanoseconds' in duration:
            return float(duration['nanoseconds']) / 1e9
        if 'sec' in duration or 'nanosec' in duration:
            return float(duration.get('sec', 0)) + float(duration.get('nanosec', 0)) / 1e9

    return float(duration) / 1e9


def _as_bool(value):
    return value.lower() in ('1', 'true', 'yes', 'on')


def _setup_replay(context, *args, **kwargs):
    bag_path = os.path.expanduser(LaunchConfiguration('bag_path').perform(context))
    settling_time = LaunchConfiguration('settling_time').perform(context)
    play_delay = float(LaunchConfiguration('play_delay').perform(context))
    is_simulation = _as_bool(LaunchConfiguration('is_simulation').perform(context))

    if settling_time.lower() == 'auto':
        try:
            settling_time = f'{_read_bag_duration_seconds(bag_path):.6f}'
        except Exception as exc:
            return [
                LogInfo(msg=f'Could not read bag duration from {bag_path}: {exc}'),
                LogInfo(msg='Set settling_time explicitly, for example settling_time:=12.0'),
            ]

    plotter = Node(
        package='triago_dashboard',
        executable='static_plotter',
        name='triago_experiment_logger',
        output='screen',
        parameters=[{
            'is_simulation': is_simulation,
            'use_sim_time': True,
            'settling_time': float(settling_time),
        }],
    )

    bag_player = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', bag_path, '--clock'],
        output='screen',
    )

    return [
        LogInfo(msg=f"Replay source: {'simulation' if is_simulation else 'real robot'}"),
        LogInfo(msg=f'Static plotter settling_time: {settling_time}s'),
        LogInfo(msg=f'Playing rosbag: {bag_path}'),
        plotter,
        TimerAction(period=play_delay, actions=[bag_player]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'bag_path',
            default_value='~/exchange/triago_bags/triago_qp_data',
            description='Path to the rosbag directory to replay.',
        ),
        DeclareLaunchArgument(
            'settling_time',
            default_value='auto',
            description='Seconds passed to static_plotter. Use auto to read the bag Duration from metadata.yaml.',
        ),
        DeclareLaunchArgument(
            'play_delay',
            default_value='2.0',
            description='Seconds to wait before starting ros2 bag play, so the plotter subscriptions are ready.',
        ),
        DeclareLaunchArgument(
            'is_simulation',
            default_value='false',
            description='Whether to run in simulation mode.',
        ),
        OpaqueFunction(function=_setup_replay),
    ])
