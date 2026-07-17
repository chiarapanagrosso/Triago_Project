"""Launch RGB-D perception with Cartesian TSID world exploration."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _create_explorer(context):
    """Resolve the environment-specific camera optical frame at launch time."""
    environment = LaunchConfiguration("environment").perform(context)
    requested_frame = LaunchConfiguration("camera_optical_frame").perform(context)
    if requested_frame:
        optical_frame = requested_frame
    elif environment == "real":
        optical_frame = "head_arm_rgbd_color_optical_frame"
    else:
        optical_frame = "camera_optical_frame"

    return [
        Node(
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
                    "world_frame": LaunchConfiguration("world_frame"),
                    "controlled_ee_frame": "arm_head_7_link",
                    "camera_optical_frame": optical_frame,
                }
            ],
        )
    ]


def generate_launch_description():
    environment = LaunchConfiguration("environment")
    publish_camera_tf = LaunchConfiguration("publish_camera_tf")

    # Redirect the adapter's continuously converged candidate internally so the
    # explorer remains the only authoritative /perception/world_snapshot publisher.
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
            DeclareLaunchArgument("world_frame", default_value="base_footprint"),
            DeclareLaunchArgument(
                "camera_optical_frame",
                default_value="",
                description=(
                    "Optional optical-frame override. Empty selects camera_optical_frame "
                    "in simulation and head_arm_rgbd_color_optical_frame on the real robot."
                ),
            ),
            perception,
            OpaqueFunction(function=_create_explorer),
        ]
    )
