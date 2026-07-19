"""Launch the RGB-D tabletop detector and primitive classifier."""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _load_qp_params(environment):
    share = get_package_share_directory("triago_qp_controller")
    name = "qp_controller_sim.yaml" if environment == "simulation" else "qp_controller_real.yaml"
    with open(os.path.join(share, "config", name), "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["qp_controller_node"]["ros__parameters"]


def _setup_launch(context):
    environment = LaunchConfiguration("environment").perform(context)
    source = LaunchConfiguration("perception_source").perform(context)
    if source != "rgbd":
        return [
            LogInfo(
                msg=(
                    f"perception_source='{source}': the RGB-D pipeline is disabled. "
                    "The selected external source must be the only publisher on "
                    "/perception/bounding_boxes."
                )
            )
        ]

    qp = _load_qp_params(environment)
    camera_name = qp["camera_name_prefix"].strip("/")
    use_sim_time = environment == "simulation"
    common_parameters = {"use_sim_time": use_sim_time}
    publish_camera_tf = (
        LaunchConfiguration("publish_camera_tf").perform(context).lower()
        in ("true", "1", "yes")
    )

    actions = []
    if use_sim_time:
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="sim_camera_tf_bridge",
                parameters=[common_parameters],
                arguments=[
                    "0",
                    "0",
                    "0",
                    "-1.5708",
                    "0",
                    "-1.5708",
                    qp["camera_link_name"],
                    f"{camera_name}_depth_optical_frame",
                ],
            )
        )
    elif publish_camera_tf:
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="real_camera_mount_tf",
                parameters=[common_parameters],
                arguments=[
                    *[str(value) for value in qp["camera_mount_translation"]],
                    *[str(value) for value in qp["camera_mount_quaternion_xyzw"]],
                    qp["camera_mount_parent_frame"],
                    qp["camera_link_name"],
                ],
            )
        )

    actions.append(
        Node(
            package="topic_tools",
            executable="throttle",
            name="perception_cloud_throttle",
            parameters=[common_parameters],
            arguments=[
                "messages",
                f"/{camera_name}/depth/color/points",
                LaunchConfiguration("throttle_rate"),
                "/throttle_filtering_points/filtered_points",
            ],
        )
    )

    config = os.path.join(
        get_package_share_directory("triago_perception"),
        "config",
        "tabletop_perception.yaml",
    )
    actions.extend(
        [
            Node(
                package="triago_perception",
                executable="tabletop_perception_node",
                name="tabletop_perception_node",
                output="screen",
                parameters=[config, common_parameters],
            ),
            Node(
                package="triago_perception",
                executable="primitive_classifier.py",
                name="primitive_classifier",
                output="screen",
                parameters=[config, common_parameters],
            ),
        ]
    )
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "environment",
                default_value="simulation",
                choices=["simulation", "real"],
            ),
            DeclareLaunchArgument(
                "throttle_rate",
                default_value="10.0",
                description=(
                    "Maximum /throttle_filtering_points/filtered_points "
                    "publication rate in Hz."
                ),
            ),
            DeclareLaunchArgument(
                "publish_camera_tf",
                default_value="false",
                choices=["true", "false"],
            ),
            DeclareLaunchArgument(
                "perception_source",
                default_value="rgbd",
                choices=["rgbd", "gazebo_groundtruth", "none"],
                description="Select exactly one authoritative obstacle source.",
            ),
            OpaqueFunction(function=_setup_launch),
        ]
    )
