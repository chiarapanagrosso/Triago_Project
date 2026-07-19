"""Launch RGB-D perception plus the reference-style close-inspection manager."""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _load_qp_params(environment):
    share = get_package_share_directory("triago_qp_controller")
    name = "qp_controller_sim.yaml" if environment == "simulation" else "qp_controller_real.yaml"
    with open(os.path.join(share, "config", name), "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["qp_controller_node"]["ros__parameters"]


def _create_explorer(context):
    environment = LaunchConfiguration("environment").perform(context)
    qp = _load_qp_params(environment)
    camera_name = qp["camera_name_prefix"].strip("/")
    config = os.path.join(
        get_package_share_directory("triago_perception"),
        "config",
        "tabletop_perception.yaml",
    )
    return [
        Node(
            package="triago_perception",
            executable="world_explorer.py",
            name="world_explorer",
            output="screen",
            parameters=[
                config,
                {
                    "use_sim_time": environment == "simulation",
                    "expected_objects": ParameterValue(
                        LaunchConfiguration("expected_objects"), value_type=int
                    ),
                    "world_frame": qp["head_tracking_world_frame"],
                    "camera_optical_frame": qp["camera_optical_frame_name"],
                    "camera_info_topic": f"/{camera_name}/color/camera_info",
                    "head_joint_names": qp["head_names"],
                    "require_head_velocity_feedback": environment == "real",
                },
            ],
        )
    ]


def generate_launch_description():
    perception_launch = os.path.join(
        get_package_share_directory("triago_perception"),
        "launch",
        "perception.launch.py",
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "environment",
                default_value="simulation",
                choices=["simulation", "real"],
            ),
            DeclareLaunchArgument(
                "publish_camera_tf",
                default_value="false",
                choices=["true", "false"],
            ),
            DeclareLaunchArgument(
                "expected_objects",
                default_value="2",
                description="Number of objects used for the close-view centroid.",
            ),
            LogInfo(
                msg=(
                    "Start triago_qp_controller first. In simulation set "
                    "start_groundtruth_obstacles:=false; this launch owns the "
                    "perception obstacle source."
                )
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(perception_launch),
                launch_arguments={
                    "environment": LaunchConfiguration("environment"),
                    "publish_camera_tf": LaunchConfiguration("publish_camera_tf"),
                    "perception_source": "rgbd",
                }.items(),
            ),
            OpaqueFunction(function=_create_explorer),
        ]
    )
