"""
prodmp_reference.launch.py
=========================

Starts the online ProDMP reference generator and (optionally) RViz preloaded
with the live-reference visualisation.

The generator anchors to the current end-effector pose (``/qp_debug/ee_real``),
integrates the learned ProDMP and publishes:
  * ``/qp/target_state/<arm>``            (QpTarget)          -> QP controller
  * ``/rviz/prodmp_reference_<arm>``      (MarkerArray)       -> RViz live view
        planned mean path, +/-2 sigma uncertainty tube, start/goal, the live
        moving target and the travelled path.

Arguments:
    arm:=left|right     which arm to drive (default: right, the only arm with
                        recorded demonstrations right now)
    rviz:=true|false    also open a NEW RViz window with the bundled config
                        (default: false). If simulation.launch.py (or any
                        other RViz instance) is already running, leave this
                        false and either:
                          (a) add the display live in the running RViz via
                              Panels -> Displays -> Add -> By topic ->
                              /rviz/prodmp_reference_<arm> -> MarkerArray, or
                          (b) merge the "ProDMP <arm>" MarkerArray display
                              from prodmp_processing/rviz/prodmp_reference.rviz
                              into the config that instance was launched with
                              (e.g. triago_qp_controller/rviz/rviz2.conf.rviz)
                              so it is preloaded on the next restart.
                        RViz has no mechanism to add a display to an already
                        running session from a launch file or CLI; the display
                        must either be added live via the GUI, or baked into
                        the .rviz config BEFORE that RViz process starts.
    both_arms:=true     launch a second generator for the left arm too (only
                        useful once left-arm demonstrations/model exist)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("prodmp_processing")
    rviz_cfg = os.path.join(pkg_share, "rviz", "prodmp_reference.rviz")

    arm = LaunchConfiguration("arm")
    use_rviz = LaunchConfiguration("rviz")
    both_arms = LaunchConfiguration("both_arms")

    return LaunchDescription([
        DeclareLaunchArgument("arm", default_value="right",
                              description="Arm to drive: left or right. Defaults to "
                                          "right (the only arm with recorded "
                                          "demonstrations right now); left has no "
                                          "trained .npz model unless you have run the "
                                          "offline extractor for it."),
        DeclareLaunchArgument("rviz", default_value="false",
                              description="Open a NEW RViz window with the bundled "
                                          "config. Defaults to false because RViz is "
                                          "normally already open from "
                                          "simulation.launch.py; opening a second "
                                          "instance here would not show the ProDMP "
                                          "markers in the FIRST one anyway. See the "
                                          "module docstring for how to view the "
                                          "trajectory in an already-running RViz."),
        DeclareLaunchArgument("both_arms", default_value="false",
                              description="Also start a second generator for the LEFT "
                                          "arm (only useful once left-arm demos/model "
                                          "exist; do not enable this otherwise)."),

        # NOTE: prodmp_params.yaml is NOT passed here as a --params-file source.
        # prodmp_reference_generator.py already reads it directly in Python
        # (load_yaml_parameters()) via get_package_share_directory(), to seed its
        # declare_parameter(...) defaults. The file also contains a top-level
        # "shared_prodmp_params" anchor-only block (merged into the real
        # ros__parameters sections via YAML "<<:" merge keys) that is NOT itself a
        # valid "<node_name>: {ros__parameters: {...}}" entry. rclpy's own
        # --params-file loader enforces that structure strictly and fails to parse
        # the file for that reason if it is forwarded here. Only the small,
        # well-formed "{arm: ...}" override dict is passed instead.
        Node(
            package="prodmp_processing",
            executable="prodmp_reference_generator",
            name="prodmp_reference_generator",
            output="screen",
            parameters=[{"arm": arm}],
        ),

        Node(
            package="prodmp_processing",
            executable="prodmp_reference_generator",
            name="prodmp_reference_generator_left",
            output="screen",
            parameters=[{"arm": "left"}],
            condition=IfCondition(both_arms),
        ),

        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_cfg],
            output="screen",
            condition=IfCondition(use_rviz),
        ),
    ])
