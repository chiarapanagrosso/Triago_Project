"""Launch RGB-D perception plus the first settled-view world explorer."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    environment = LaunchConfiguration("environment")
    publish_camera_tf = LaunchConfiguration("publish_camera_tf")

    # Scope the scene adapter's normal converged output to an internal candidate
    # topic. The explorer is then the only publisher of the trusted canonical
    # /perception/world_snapshot during this launch.
    perception = GroupAction(
        scoped=True,
        actions=[
            SetParameter(
                name="world_snapshot_topic",
                value="/perception/internal/converged_candidate",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [FindPackageShare("triago_perception"), "launch", "perception.launch.py"]
                    )
                ),
                launch_arguments={
                    "environment": environment,
                    "perception_source": "rgbd",
                    "publish_camera_tf": publish_camera_tf,
                }.items(),
            ),
        ],
    )

    explorer = Node(
        package="triago_perception",
        executable="world_explorer.py",
        name="world_explorer",
        output="screen",
        parameters=[
            {
                "use_sim_time": ParameterValue(
                    LaunchConfiguration("use_sim_time"), value_type=bool
                ),
                "enabled": True,
                "minimum_views": ParameterValue(
                    LaunchConfiguration("minimum_views"), value_type=int
                ),
            }
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "environment",
                default_value="simulation",
                choices=["simulation", "real"],
            ),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("publish_camera_tf", default_value="false"),
            DeclareLaunchArgument("minimum_views", default_value="3"),
            perception,
            explorer,
        ]
    )
