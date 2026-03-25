from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.conditions import IfCondition, UnlessCondition
from launch_ros.actions import Node

def generate_launch_description():

    strategy_arg = DeclareLaunchArgument(
        'strategy',
        default_value='rviz',
        description="Choose input strategy: 'rviz', 'joypad', o 'keyboard'"
    )

    strategy_val = LaunchConfiguration('strategy')

    is_keyboard_condition = PythonExpression(["'", strategy_val, "' == 'keyboard'"])
    is_joypad_condition = PythonExpression(["'", strategy_val, "' == 'joypad'"])

    target_manager_node_key = Node(
        package='triago_teleop_arms',
        executable='target_manager',
        name='target_manager_node',
        output='screen',
        emulate_tty=True,
        prefix=["xterm "
                "-title 'Triago Teleop Control Panel' "
                "-geometry 75x20 "
                "-bg  '#1e1e1e' "
                "-fg '#00ff00' "
                "-fa 'Monospace' "
                "-fs 14 "
                "-e"],                                      
        parameters=[{
            'strategy': strategy_val
        }],
        condition=IfCondition(is_keyboard_condition)
    )

    target_manager_node = Node(
        package='triago_teleop_arms',
        executable='target_manager',
        name='target_manager_node',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'strategy': strategy_val
        }],
        condition=UnlessCondition(is_keyboard_condition)
    )

    joy_driver_node = Node(
        package='joy',
        executable='joy_node',
        name='joy_node',
        output='screen',
        emulate_tty=True, 
        parameters=[{
            'deadzone': 0.05,        
            'autorepeat_rate': 20.0,  
            'device_id': 0         
        }],
        condition=IfCondition(is_joypad_condition)
    )

    return LaunchDescription([
        strategy_arg,
        target_manager_node_key,
        target_manager_node,
        joy_driver_node
    ])