#!/usr/bin/env python3
"""
Visualize a Pinocchio model (visual + collision meshes) in Meshcat.

Usage:
  python3 visualize_meshcat.py --urdf /path/to/robot.urdf --package-dir /path/to/packages

If your URDF references meshes with package:// URLs, pass one or more --package-dir entries.
"""
import argparse
import time
import pinocchio as pin
from pinocchio.robot_wrapper import RobotWrapper
from pinocchio.visualize import MeshcatVisualizer
# import meshcat.servers.zmqserver

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--urdf", required=False, default="/home/user/exchange/ros2_ws/pal_sea_arm.urdf", help="Path to robot URDF")
    p.add_argument("--package-dir", action="append", default=None, help="Directories for package:// meshes (can be repeated)")
    args = p.parse_args()

    # Normalize inputs: ensure a str for urdf and a list for package_dirs
    urdf_path = args.urdf if isinstance(args.urdf, str) else args.urdf[0]
    package_dirs = args.package_dir if args.package_dir is not None else ["/opt/pal/alum/share"]

    # # Start a local ZMQ Meshcat server (serves at http://127.0.0.1:7000 by default)
    # meshcat.servers.zmqserver.start_zmq_server_in_thread()

    # Build the robot wrapper (loads model, collision and visual geometries when present)
    robot = RobotWrapper.BuildFromURDF(urdf_path, package_dirs=package_dirs)

    # Ensure we pass GeometryModel objects (not None) to MeshcatVisualizer
    visual_geom =  robot.visual_model if hasattr(robot, "visual_model") and robot.visual_model is not None else pin.GeometryModel()
    collision_geom = robot.collision_model if hasattr(robot, "collision_model") and robot.collision_model is not None else pin.GeometryModel()

    # Create the Meshcat visualizer using the model and the collision/visual models
    viz = MeshcatVisualizer(robot.model, visual_geom, collision_geom)
    # Initialize the viewer and load the model into Meshcat
    viz.initViewer()
    viz.loadViewerModel()

    # Display the reference pose (q0). For floating-base robots you may want to set a different q.
    q0 = robot.q0 if hasattr(robot, "q0") else pin.neutral(robot.model)
    viz.display(q0)

    print("Meshcat server started. Open http://127.0.0.1:7000 to view the robot.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Exiting.")

if __name__ == "__main__":
    main()