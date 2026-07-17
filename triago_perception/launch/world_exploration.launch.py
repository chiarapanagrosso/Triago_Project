"""Launch RGB-D perception with belief-driven Cartesian-velocity exploration."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _create_explorer(context):
    """Resolve environment-specific frames and Cartesian-velocity parameters."""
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
                    "cartesian_velocity_controller": LaunchConfiguration(
                        "cartesian_velocity_controller"
                    ),
                    "cartesian_velocity_command_topic": LaunchConfiguration(
                        "cartesian_velocity_command_topic"
                    ),
                    "maximum_linear_velocity_m_s": ParameterValue(
                        LaunchConfiguration("maximum_linear_velocity_m_s"),
                        value_type=float,
                    ),
                    "maximum_angular_velocity_rad_s": ParameterValue(
                        LaunchConfiguration("maximum_angular_velocity_rad_s"),
                        value_type=float,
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
                "cartesian_velocity_controller",
                default_value="arm_head_cartesian_vel_controller_ee_frame",
            ),
            DeclareLaunchArgument(
                "cartesian_velocity_command_topic",
                default_value="/arm_head_cartesian_vel_controller_ee_frame/vel_cmd",
                description=(
                    "Float64MultiArray controller input ordered as "
                    "[vx, vy, vz, wx, wy, wz] in the current EE frame."
                ),
            ),
            DeclareLaunchArgument(
                "maximum_linear_velocity_m_s",
                default_value="0.04",
            ),
            DeclareLaunchArgument(
                "maximum_angular_velocity_rad_s",
                default_value="0.15",
            ),
            perception,
            OpaqueFunction(function=_create_explorer),
        ]
    )
