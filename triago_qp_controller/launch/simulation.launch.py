from launch import LaunchDescription
from launch.actions import TimerAction, LogInfo 
from launch_ros.actions import Node

def generate_launch_description():

    cbf_node = Node(
        package='triago_cbf_constructor',
        executable='test1_cbf', 
        name='cbf_constructor_node',
        output='screen'
    )

    qp_node = Node(
        package='triago_qp_controller',
        executable='test_interactive', 
        name='qp_controller_node',
        output='screen',
        parameters=[{'right': [0.5, 0.0, 0.5], 'left': [0.5, 0.0, 0.5]}]
    )

    start_custom_nodes = TimerAction(
        period=2.0,
        actions=[
            LogInfo(msg="Starting QP controller node..."),
            qp_node
        ]
    )

    return LaunchDescription([
        cbf_node,
        start_custom_nodes
    ])