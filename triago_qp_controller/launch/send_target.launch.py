#!/usr/bin/env python3

import ast
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _as_bool(value):
    return value.lower() in ('1', 'true', 'yes', 'on')


def _read_config(config_file):
    with open(config_file, 'r') as file:
        return yaml.safe_load(file)


def _launch_value(context, name):
    return LaunchConfiguration(name).perform(context)


def _param_value(context, defaults, name):
    value = _launch_value(context, name)
    if value.lower() == 'auto':
        return defaults[name]
    return value


def _parse_vector(value, name):
    if isinstance(value, (list, tuple)):
        parsed = value
    else:
        parsed = ast.literal_eval(value)
    if not isinstance(parsed, (list, tuple)) or len(parsed) != 3:
        raise ValueError(f'{name} must be a 3-element list, got: {value}')
    return [float(item) for item in parsed]


def _setup_launch(context, *args, **kwargs):
    config_file = os.path.expanduser(_launch_value(context, 'send_target_config'))
    config = _read_config(config_file)
    defaults = config['target_shooter_node']['ros__parameters']
    record_topics = config.get('record_topics', [])
    if not record_topics:
        raise ValueError(f'No record_topics configured in {config_file}')

    bag_output = os.path.expanduser(_launch_value(context, 'bag_output'))
    record_bag = _as_bool(_launch_value(context, 'record_bag'))
    target_start_delay = float(_launch_value(context, 'target_start_delay'))
    # send_target drives its whole 5th-order trajectory from this->now(), so its
    # clock MUST match the QP it feeds: true in Gazebo (QP on /clock), false on
    # real hardware (QP on wall time). This launch file is shared between both,
    # so the value is exposed as an argument. Default false keeps the (working)
    # real-hardware behaviour; pass use_sim_time:=true in simulation, otherwise
    # the reference runs ~1/RTF too fast and the arms lag / stop early.
    use_sim_time = _as_bool(_launch_value(context, 'use_sim_time'))

    target_node = Node(
        package='triago_qp_controller',
        executable='send_target',
        name='target_shooter_node',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'right_pos': _parse_vector(_param_value(context, defaults, 'right_pos'), 'right_pos'),
            'left_pos': _parse_vector(_param_value(context, defaults, 'left_pos'), 'left_pos'),
            'right_rpy': _parse_vector(_param_value(context, defaults, 'right_rpy'), 'right_rpy'),
            'left_rpy': _parse_vector(_param_value(context, defaults, 'left_rpy'), 'left_rpy'),
            'duration': float(_param_value(context, defaults, 'duration')),
            'v_max': float(_param_value(context, defaults, 'v_max')),
            'w_max': float(_param_value(context, defaults, 'w_max')),
        }],
    )

    if not record_bag:
        shutdown_when_target_done = RegisterEventHandler(
            OnProcessExit(
                target_action=target_node,
                on_exit=[
                    LogInfo(msg='send_target finished; shutting down launch.'),
                    EmitEvent(event=Shutdown(reason='send_target finished')),
                ],
            )
        )
        return [
            LogInfo(msg=f'send_target use_sim_time={use_sim_time} '
                        '(must be true in Gazebo, false on real hardware).'),
            LogInfo(msg='Bag recording disabled. Starting send_target trajectory publisher.'),
            target_node,
            shutdown_when_target_done,
        ]

    bag_recorder = ExecuteProcess(
        cmd=['ros2', 'bag', 'record', *record_topics, '-o', bag_output],
        output='screen',
    )
    log_target_done = RegisterEventHandler(
        OnProcessExit(
            target_action=target_node,
            on_exit=[
                LogInfo(msg='send_target finished. Press Ctrl+C when you want to stop rosbag recording.'),
            ],
        )
    )

    return [
        LogInfo(msg=f'send_target use_sim_time={use_sim_time} '
                    '(must be true in Gazebo, false on real hardware).'),
        LogInfo(msg=f'Using send_target defaults from: {config_file}'),
        LogInfo(msg=f'Recording QP experiment bag to: {bag_output}'),
        bag_recorder,
        TimerAction(
            period=target_start_delay,
            actions=[
                LogInfo(msg='Starting send_target trajectory publisher.'),
                target_node,
            ],
        ),
        log_target_done,
    ]


def generate_launch_description():
    pkg_share = get_package_share_directory('triago_qp_controller')
    default_config_file = os.path.join(pkg_share, 'config', 'send_target.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'send_target_config',
            default_value=default_config_file,
            description='YAML file containing default send_target parameters.',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='Use the Gazebo /clock (simulation time). MUST be true in '
                        'simulation so send_target\'s trajectory advances in sim '
                        'time and stays in cadence with the sim-time QP (otherwise '
                        'the arms lag and stop before reaching the target). Leave '
                        'false on real hardware. This launch file is shared by both.',
        ),
        DeclareLaunchArgument(
            'right_pos',
            default_value='auto',
            description='Right end-effector target position [x, y, z], or auto to use YAML.',
        ),
        DeclareLaunchArgument(
            'left_pos',
            default_value='auto',
            description='Left end-effector target position [x, y, z], or auto to use YAML.',
        ),
        DeclareLaunchArgument(
            'right_rpy',
            default_value='auto',
            description='Right end-effector target roll/pitch/yaw [rad], or auto to use YAML.',
        ),
        DeclareLaunchArgument(
            'left_rpy',
            default_value='auto',
            description='Left end-effector target roll/pitch/yaw [rad], or auto to use YAML.',
        ),
        DeclareLaunchArgument(
            'duration',
            default_value='auto',
            description='Minimum trajectory duration in seconds, or auto to use YAML.',
        ),
        DeclareLaunchArgument(
            'v_max',
            default_value='auto',
            description='Maximum linear velocity [m/s], or auto to use YAML.',
        ),
        DeclareLaunchArgument(
            'w_max',
            default_value='auto',
            description='Maximum angular velocity [rad/s], or auto to use YAML.',
        ),
        DeclareLaunchArgument(
            'record_bag',
            default_value='false',
            description='Whether to start ros2 bag record together with send_target.',
        ),
        DeclareLaunchArgument(
            'bag_output',
            default_value='triago_qp_data',
            description='Output directory/name passed to ros2 bag record -o.',
        ),
        DeclareLaunchArgument(
            'target_start_delay',
            default_value='2.0',
            description='Seconds to wait before launching send_target so rosbag subscriptions are ready.',
        ),
        OpaqueFunction(function=_setup_launch),
    ])
