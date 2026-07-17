"""Launch RGB-D perception with a settled QP head-observation lifecycle."""

import os

import yaml
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _load_qp_params(environment):
    share = get_package_share_directory("triago_qp_controller")
    name = "qp_controller_sim.yaml" if environment == "simulation" else "qp_controller_real.yaml"
    with open(os.path.join(share, "config", name), "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)["qp_controller_node"]["ros__parameters"]


def _create_explorer(context):
    """Resolve environment-specific frames and the QP head-target topic."""
    environment = LaunchConfiguration("environment").perform(context)
    use_sim_time = environment == "simulation"
    require_known_shapes = (
        LaunchConfiguration("require_known_graspable_shapes")
        .perform(context)
        .lower()
        in ("true", "1", "yes")
    )
    qp_params = _load_qp_params(environment)
    world_frame = qp_params["head_tracking_world_frame"]
    optical_frame = qp_params["camera_optical_frame_name"]
    camera_name = qp_params["camera_name_prefix"].strip("/")

    return [
        Node(
            package="triago_perception",
            executable="world_explorer.py",
            name="world_explorer",
            output="screen",
            parameters=[
                {
                    "use_sim_time": use_sim_time,
                    "enabled": True,
                    "viewpoint_strategy": LaunchConfiguration(
                        "viewpoint_strategy"
                    ),
                    "required_stable_fused_updates": ParameterValue(
                        LaunchConfiguration("required_stable_fused_updates"),
                        value_type=int,
                    ),
                    "expected_objects": ParameterValue(
                        LaunchConfiguration("expected_objects"),
                        value_type=int,
                    ),
                    "minimum_object_confidence": ParameterValue(
                        LaunchConfiguration("minimum_object_confidence"),
                        value_type=float,
                    ),
                    "minimum_shape_confidence": ParameterValue(
                        LaunchConfiguration("minimum_shape_confidence"),
                        value_type=float,
                    ),
                    "require_known_graspable_shapes": require_known_shapes,
                    "settled_scene_ema_alpha": ParameterValue(
                        LaunchConfiguration("settled_scene_ema_alpha"),
                        value_type=float,
                    ),
                    "max_fused_position_drift_m": ParameterValue(
                        LaunchConfiguration("max_fused_position_drift_m"),
                        value_type=float,
                    ),
                    "max_fused_dimension_drift_m": ParameterValue(
                        LaunchConfiguration("max_fused_dimension_drift_m"),
                        value_type=float,
                    ),
                    "max_fused_orientation_drift_rad": ParameterValue(
                        LaunchConfiguration("max_fused_orientation_drift_rad"),
                        value_type=float,
                    ),
                    "motion_timeout_s": ParameterValue(
                        LaunchConfiguration("motion_timeout_s"), value_type=float
                    ),
                    "cartesian_position_tolerance_m": ParameterValue(
                        LaunchConfiguration("viewpoint_position_tolerance_m"),
                        value_type=float,
                    ),
                    "cartesian_orientation_tolerance_rad": ParameterValue(
                        LaunchConfiguration("viewpoint_orientation_tolerance_rad"),
                        value_type=float,
                    ),
                    "camera_info_topic": f"/{camera_name}/color/camera_info",
                    "close_inspect_phase1_duration_s": ParameterValue(
                        LaunchConfiguration("close_inspect_phase1_duration_s"),
                        value_type=float,
                    ),
                    "close_inspect_elevation_deg": ParameterValue(
                        LaunchConfiguration("close_inspect_elevation_deg"),
                        value_type=float,
                    ),
                    "close_inspect_min_standoff_m": ParameterValue(
                        LaunchConfiguration("close_inspect_min_standoff_m"),
                        value_type=float,
                    ),
                    "close_inspect_max_standoff_m": ParameterValue(
                        LaunchConfiguration("close_inspect_max_standoff_m"),
                        value_type=float,
                    ),
                    "close_inspect_overhang_margin_m": ParameterValue(
                        LaunchConfiguration("close_inspect_overhang_margin_m"),
                        value_type=float,
                    ),
                    "close_inspect_fov_margin_fraction": ParameterValue(
                        LaunchConfiguration("close_inspect_fov_margin_fraction"),
                        value_type=float,
                    ),
                    "world_frame": world_frame,
                    "controlled_ee_frame": "arm_head_7_link",
                    "camera_optical_frame": optical_frame,
                    "head_joint_names": qp_params["head_names"],
                    "qp_head_target_topic": "/qp/head_tracking/target",
                    # Real depth data must not update the map while measured
                    # head motion is above the settled-camera threshold.
                    "require_head_velocity_feedback": environment == "real",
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
            DeclareLaunchArgument("publish_camera_tf", default_value="false"),
            DeclareLaunchArgument(
                "viewpoint_strategy",
                default_value="close_inspect",
                choices=["fixed_current", "close_inspect"],
                description=(
                    "close_inspect reproduces main_head's two-phase permanent "
                    "elevated view; fixed_current is a no-motion diagnostic."
                ),
            ),
            DeclareLaunchArgument(
                "required_stable_fused_updates",
                default_value="15",
                description=(
                    "Consecutive settled scene updates required before freezing."
                ),
            ),
            DeclareLaunchArgument(
                "expected_objects",
                default_value="2",
                description=(
                    "Number of highest-confidence tabletop objects used to "
                    "compute the close-view centroid and required before freezing."
                ),
            ),
            DeclareLaunchArgument(
                "minimum_object_confidence",
                default_value="0.60",
                description="Per-object confidence required by the explorer gate.",
            ),
            DeclareLaunchArgument(
                "minimum_shape_confidence",
                default_value="0.0",
                description="Primitive-fit confidence required for graspable objects.",
            ),
            DeclareLaunchArgument(
                "require_known_graspable_shapes",
                default_value="false",
                choices=["true", "false"],
                description=(
                    "If true, UNKNOWN graspable geometry cannot satisfy the "
                    "minimum object count."
                ),
            ),
            DeclareLaunchArgument(
                "settled_scene_ema_alpha",
                default_value="0.30",
                description="EMA alpha for geometry within one stationary dwell.",
            ),
            DeclareLaunchArgument(
                "max_fused_position_drift_m",
                default_value="0.005",
                description="Maximum settled object/table position drift.",
            ),
            DeclareLaunchArgument(
                "max_fused_dimension_drift_m",
                default_value="0.003",
                description="Maximum settled object/table dimension drift.",
            ),
            DeclareLaunchArgument(
                "max_fused_orientation_drift_rad",
                default_value="0.05",
                description=(
                    "Maximum settled orientation drift for anisotropic boxes."
                ),
            ),
            DeclareLaunchArgument(
                "close_inspect_phase1_duration_s",
                default_value="3.0",
                description="Initial localization dwell before close inspection.",
            ),
            DeclareLaunchArgument(
                "close_inspect_elevation_deg",
                default_value="65.0",
                description="Elevation of the camera from the selected-object centroid.",
            ),
            DeclareLaunchArgument(
                "close_inspect_min_standoff_m",
                default_value="0.45",
                description="Closest permitted centroid-to-camera distance.",
            ),
            DeclareLaunchArgument(
                "close_inspect_max_standoff_m",
                default_value="0.60",
                description=(
                    "Farthest permitted distance and missing-CameraInfo fallback."
                ),
            ),
            DeclareLaunchArgument(
                "close_inspect_overhang_margin_m",
                default_value="0.05",
                description="Coverage radius added around all selected objects.",
            ),
            DeclareLaunchArgument(
                "close_inspect_fov_margin_fraction",
                default_value="0.90",
                description="Fraction of each image axis available to the object pair.",
            ),
            DeclareLaunchArgument(
                "motion_timeout_s",
                default_value="35.0",
                description="Per-view and return-home timeout for the soft QP head task.",
            ),
            DeclareLaunchArgument(
                "viewpoint_position_tolerance_m",
                default_value="0.03",
                description=(
                    "A viewpoint is reached when optical-frame position error is "
                    "below this threshold."
                ),
            ),
            DeclareLaunchArgument(
                "viewpoint_orientation_tolerance_rad",
                default_value="0.10",
                description=(
                    "A viewpoint is reached when optical-frame orientation error is "
                    "below this threshold."
                ),
            ),
            LogInfo(
                msg=(
                    "world_exploration starts RGB-D perception and the explorer, "
                    "but not the QP controller. Start triago_qp_controller first; "
                    "in simulation use start_groundtruth_obstacles:=false so "
                    "bounding-box sources do not conflict."
                )
            ),
            perception,
            OpaqueFunction(function=_create_explorer),
        ]
    )
