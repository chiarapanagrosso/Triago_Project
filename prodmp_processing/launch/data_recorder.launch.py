"""Launch the ProDMP demonstration recorder for a single arm.

The left and right arms are recorded separately. Launch one instance per arm,
e.g.:
    ros2 launch prodmp_processing data_recorder.launch.py arm:=left
    ros2 launch prodmp_processing data_recorder.launch.py arm:=right output_dir:=/data/demos
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    arm_arg = DeclareLaunchArgument('arm', default_value='left',
                                    description="Arm to record: left, right or head.")
    output_dir_arg = DeclareLaunchArgument('output_dir', default_value='/tmp/prodmp_demos',
                                           description="Directory where the CSV takes are written.")
    state_topic_arg = DeclareLaunchArgument('state_topic', default_value='/qp_debug/ee_real',
                                            description="QpState topic carrying the EE poses.")
    auto_stop_arg = DeclareLaunchArgument('auto_stop_duration', default_value='0.0',
                                          description="Auto-stop a take after N seconds (0 = manual).")

    recorder_node = Node(
        package='prodmp_processing',
        executable='data_recorder_node',
        name='data_recorder',
        output='screen',
        parameters=[{
            'arm': LaunchConfiguration('arm'),
            'output_dir': LaunchConfiguration('output_dir'),
            'state_topic': LaunchConfiguration('state_topic'),
            'auto_stop_duration': LaunchConfiguration('auto_stop_duration'),
        }],
    )

    return LaunchDescription([arm_arg, output_dir_arg, state_topic_arg, auto_stop_arg, recorder_node])
