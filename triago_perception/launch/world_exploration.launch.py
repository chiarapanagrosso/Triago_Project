"""Launch RGB-D perception with belief-driven QP head exploration."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _create_explorer(context):
    """Resolve environment-specific frames and the QP head-target topic."""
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
                    "motion_timeout_s": ParameterValue(
                        LaunchConfiguration("motion_timeout_s"), value_type=float
                    ),
                    "world_frame": LaunchConfiguration("world_frame"),
                    "controlled_ee_frame": "arm_head_7_link",
                    "camera_optical_frame": optical_frame,
                    "qp_head_target_topic": LaunchConfiguration(
                        "qp_head_target_topic"
                    ),
                }
            ],
        )
    ]


def generate_launch_description():
    environment = LaunchConfiguration("environment")
    publish_camera_tf = LaunchConfiguration("publish_camera_tf")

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
            DeclareLaunchArgument(
                "motion_timeout_s",
                default_value="35.0",
                description="Per-view and return-home timeout for the soft QP head task.",
            ),
            DeclareLaunchArgument("world_frame", default_value="base_footprint"),
            DeclareLaunchArgument(
                "camera_optical_frame",
                default_value="",
                description=(
                    "Optional optical-frame override. Empty selects camera_optical_frame "
                    "in simulation and head_arm_rgbd_color_optical_frame on the real robot."
                ),
            ),
            DeclareLaunchArgument(
                "qp_head_target_topic",
                default_value="/qp/head_tracking/target",
                description=(
                    "PoseStamped optical-frame target consumed by the QP soft head task."
                ),
            ),
            perception,
            OpaqueFunction(function=_create_explorer),
        ]
    )
