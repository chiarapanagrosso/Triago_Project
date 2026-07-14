#!/usr/bin/env python3
"""
perception_groundtruth_plotter.py - Live Matplotlib dashboard that compares the
tabletop_perception_node output against hard-coded Gazebo ground truth.

This is the triago_perception analogue of head_plotter.py. The perception node
does NOT publish any telemetry or know the ground truth; the GT below is taken
from the Gazebo SDF and used HERE ONLY for visual quality assessment.

It maps the head_plotter structure onto the topics this node actually publishes:
    /perception/bounding_boxes   visualization_msgs/MarkerArray  (CUBE markers)
        ns="table_bbox"       -> table AABB (green)
        ns="target_<id>"      -> targets   (red, oriented box), one namespace
                                 PER TRACKED OBJECT (unique persistent id)
        ns="obstacle_<id>"    -> obstacles (orange, oriented box), likewise
                                 one namespace per tracked object

    NOTE: prior to the Phase-1 identity fix every target/obstacle shared a
    single fixed namespace ("target_obb"/"obstacle_obb"); the CBF keys
    obstacles solely by marker.ns, which collapsed all targets into one CBF
    object and all obstacles into another. Namespaces are now unique per
    track (prefix-matched below), matching the identity contract the CBF
    depends on.
    /perception/target_pose      geometry_msgs/PoseStamped   (ProDMP attractor)
    /perception/table_cloud      sensor_msgs/PointCloud2
    /perception/objects_cloud    sensor_msgs/PointCloud2

RUN:  ros2 run triago_perception perception_groundtruth_plotter.py
      python3 perception_groundtruth_plotter.py

PLOTS (4x2):
    [0,0] Top-down XY view: table footprint + GT vs detected target/obstacles
    [0,1] Primary-target position error vs GT [cm] over time
    [1,0] Target footprint size (OBB length & width) vs GT [cm] over time
    [1,1] Target height (OBB z) vs GT [cm] over time
    [2,0] Detected table-top Z vs GT [m] over time
    [2,1] Tracked-object counts (targets / obstacles) over time
    [3,0] Attractor yaw [deg] over time (PCA flip detector)
    [3,1] Output cloud sizes (table & objects points) over time
"""

import math
import threading
import time
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker, MarkerArray

# =============================================================================
# GROUND TRUTH (from the Gazebo SDF - EDIT to match your scene).
# Used ONLY for visual comparison; the node has no knowledge of these values.
# center is [x, y, z] in base_footprint; dims is the box [length, width, height]
# in metres. Set GT_TARGET = None if you only want the table/obstacle view.
# =============================================================================
GT_TARGET = {"label": "target", "center": np.array([0.80, 0.00, 0.78]),
             "dims": np.array([0.06, 0.06, 0.16])}
# Optional GT obstacle positions (top-down circles), edit/extend as needed.
GT_OBSTACLES = [
    {"label": "obstacle_1", "center": np.array([0.80, -0.20, 0.74])},
]
GT_TABLE_TOP_Z = 0.70
# Table footprint rectangle for the XY plot: (x0, y0, width_x, width_y).
GT_TABLE_FOOTPRINT = (0.55, -0.40, 0.60, 0.80)

# Namespaces produced by the C++ node. Target/obstacle namespaces now carry a
# unique per-track suffix ("target_17", "obstacle_3", ...), so match by prefix.
NS_TABLE = "table_bbox"
NS_TARGET_PREFIX = "target_"
NS_OBSTACLE_PREFIX = "obstacle_"


def quat_to_yaw_deg(qx, qy, qz, qw) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.degrees(math.atan2(siny_cosp, cosy_cosp))


def cloud_point_count(msg: PointCloud2) -> int:
    return int(msg.width) * int(msg.height)


class PerceptionGroundTruthNode(Node):
    def __init__(self):
        super().__init__("perception_groundtruth_plotter")

        self.lock = threading.Lock()
        self.WINDOW = 60.0
        self.MAXLEN = int(self.WINDOW * 10)  # generous for ~5-10 Hz
        self.start_time = time.time()

        # Primary-target time series. Driven entirely by the markers callback so
        # every series shares one consistent time base (markers carry the full
        # pose + scale of each tracked target on every frame).
        self.tgt = {k: deque(maxlen=self.MAXLEN)
                    for k in ("t", "len", "wid", "hgt", "err", "yaw")}
        # Latest detected box centres for the XY scatter (per frame).
        self.det_target_xy = (None, None)
        self.det_obstacles_xy = []  # list of (x, y)
        # Attractor actually published on /perception/target_pose (overlay).
        self.attractor_xy = (None, None)

        self.plane_z = deque(maxlen=self.MAXLEN)       # (t, z)
        self.n_targets = deque(maxlen=self.MAXLEN)     # (t, count)
        self.n_obstacles = deque(maxlen=self.MAXLEN)   # (t, count)
        self.table_pts = deque(maxlen=self.MAXLEN)     # (t, points)
        self.objects_pts = deque(maxlen=self.MAXLEN)   # (t, points)

        self.create_subscription(
            MarkerArray, "/perception/bounding_boxes", self._markers_cb, 10)
        self.create_subscription(
            PoseStamped, "/perception/target_pose", self._pose_cb, 10)
        self.create_subscription(
            PoseStamped, "/perception/table_pose", self._table_pose_cb, 10)
        self.create_subscription(
            PointCloud2, "/perception/table_cloud", self._table_cb, 10)
        self.create_subscription(
            PointCloud2, "/perception/objects_cloud", self._objects_cb,
            qos_profile_sensor_data)

        self.get_logger().info(
            "Perception ground-truth plotter started. Waiting for "
            "/perception/bounding_boxes ...")

    def now(self) -> float:
        return time.time() - self.start_time

    def _markers_cb(self, msg: MarkerArray):
        t = self.now()
        target_boxes = []      # (x, y, z, sx, sy, sz, qx, qy, qz, qw)
        obstacle_centers = []
        for m in msg.markers:
            if m.action == Marker.DELETE or m.action == Marker.DELETEALL:
                continue
            c = m.pose.position
            o = m.pose.orientation
            if m.ns == NS_TABLE:
                # Table-top Z is read from /perception/table_pose instead of
                # reconstructed from this marker: as of Phase 2 the table
                # marker is an ORIENTED rectangle following the fitted
                # plane's own (u, v, normal) basis (not necessarily an
                # axis-aligned box with z="up"), so "c.z + scale.z/2" is no
                # longer a reliable way to recover the table-top height. See
                # _table_pose_cb below.
                continue
            elif m.ns.startswith(NS_TARGET_PREFIX):
                target_boxes.append((c.x, c.y, c.z, m.scale.x, m.scale.y,
                                     m.scale.z, o.x, o.y, o.z, o.w))
            elif m.ns.startswith(NS_OBSTACLE_PREFIX):
                obstacle_centers.append((c.x, c.y))

        with self.lock:
            self.n_targets.append((t, len(target_boxes)))
            self.n_obstacles.append((t, len(obstacle_centers)))
            self.det_obstacles_xy = obstacle_centers

            # Pick the target nearest the GT (or first one) as the "primary".
            if target_boxes:
                if GT_TARGET is not None:
                    gt = GT_TARGET["center"]
                    target_boxes.sort(
                        key=lambda c: (c[0]-gt[0])**2 + (c[1]-gt[1])**2 + (c[2]-gt[2])**2)
                cx, cy, cz, sx, sy, sz, qx, qy, qz, qw = target_boxes[0]
                self.det_target_xy = (cx, cy)
                self.tgt["t"].append(t)
                self.tgt["len"].append(max(sx, sy) * 100.0)
                self.tgt["wid"].append(min(sx, sy) * 100.0)
                self.tgt["hgt"].append(sz * 100.0)
                self.tgt["yaw"].append(quat_to_yaw_deg(qx, qy, qz, qw))
                if GT_TARGET is not None:
                    err = np.linalg.norm(
                        np.array([cx, cy, cz]) - GT_TARGET["center"]) * 100.0
                else:
                    err = 0.0
                self.tgt["err"].append(err)
            else:
                self.det_target_xy = (None, None)

    def _pose_cb(self, msg: PoseStamped):
        # The attractor actually sent downstream; kept as an XY overlay so you
        # can see when it lags or goes missing while a target is still detected.
        with self.lock:
            self.attractor_xy = (msg.pose.position.x, msg.pose.position.y)

    def _table_pose_cb(self, msg: PoseStamped):
        # Authoritative table-top Z: as of Phase 2 this is derived by the
        # node from the fitted plane equation evaluated at the plane
        # centroid (not the raw max-inlier-point Z), so read it directly
        # here rather than re-deriving it from the table marker's geometry.
        with self.lock:
            self.plane_z.append((self.now(), msg.pose.position.z))

    def _table_cb(self, msg: PointCloud2):
        with self.lock:
            self.table_pts.append((self.now(), cloud_point_count(msg)))

    def _objects_cb(self, msg: PointCloud2):
        with self.lock:
            self.objects_pts.append((self.now(), cloud_point_count(msg)))


def _xy(series_t, series_v):
    return list(series_t), list(series_v)


def _pairs(dq):
    return [p[0] for p in dq], [p[1] for p in dq]


def main():
    rclpy.init()
    node = PerceptionGroundTruthNode()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    plt.ion()
    fig, axs = plt.subplots(4, 2, figsize=(14, 12))
    fig.canvas.manager.set_window_title("Triago Perception - Ground-Truth Dashboard")

    ax_xy = axs[0, 0]
    ax_err = axs[0, 1]
    ax_size = axs[1, 0]
    ax_hgt = axs[1, 1]
    ax_plane = axs[2, 0]
    ax_count = axs[2, 1]
    ax_yaw = axs[3, 0]
    ax_cloud = axs[3, 1]

    # --- XY top-down --------------------------------------------------------
    ax_xy.set_title("Top-Down View (XY in base_footprint)")
    ax_xy.set_xlabel("X [m]")
    ax_xy.set_ylabel("Y [m]")
    ax_xy.set_aspect("equal")
    fx0, fy0, fwx, fwy = GT_TABLE_FOOTPRINT
    ax_xy.set_xlim(fx0 - 0.1, fx0 + fwx + 0.1)
    ax_xy.set_ylim(fy0 - 0.1, fy0 + fwy + 0.1)
    ax_xy.add_patch(Rectangle((fx0, fy0), fwx, fwy, fill=True, facecolor="wheat",
                              edgecolor="brown", linewidth=2, alpha=0.4))
    if GT_TARGET is not None:
        g = GT_TARGET["center"]
        ax_xy.plot([g[0]], [g[1]], "rx", markersize=12, markeredgewidth=3,
                   label="GT target")
    for ob in GT_OBSTACLES:
        g = ob["center"]
        ax_xy.plot([g[0]], [g[1]], "x", color="darkorange", markersize=11,
                   markeredgewidth=3)
    scat_target, = ax_xy.plot([], [], "ro", markersize=11, label="Det target")
    scat_obstacles, = ax_xy.plot([], [], "s", color="orange", markersize=9,
                                 label="Det obstacles")
    scat_attractor, = ax_xy.plot([], [], "g*", markersize=16, label="Attractor")
    ax_xy.legend(loc="upper left", fontsize=8)
    ax_xy.grid(True, alpha=0.3)

    # --- Position error -----------------------------------------------------
    ax_err.set_title("Primary-Target Position Error vs GT")
    ax_err.set_ylabel("Error [cm]")
    ax_err.set_xlabel("Time [s]")
    ax_err.grid(True, alpha=0.3)
    line_err, = ax_err.plot([], [], "r-", linewidth=1.5, label="target")
    ax_err.legend(loc="upper right", fontsize=8)

    # --- Footprint size -----------------------------------------------------
    ax_size.set_title("Target OBB Footprint (length & width)")
    ax_size.set_ylabel("Size [cm]")
    ax_size.set_xlabel("Time [s]")
    ax_size.grid(True, alpha=0.3)
    if GT_TARGET is not None:
        d = GT_TARGET["dims"]
        ax_size.axhline(max(d[0], d[1]) * 100, color="gray", linestyle="--",
                        label=f"GT len ({max(d[0],d[1])*100:.1f}cm)")
        ax_size.axhline(min(d[0], d[1]) * 100, color="silver", linestyle=":",
                        label=f"GT wid ({min(d[0],d[1])*100:.1f}cm)")
    line_len, = ax_size.plot([], [], "r-", linewidth=1.5, label="length")
    line_wid, = ax_size.plot([], [], "m-", linewidth=1.5, label="width")
    ax_size.legend(loc="upper right", fontsize=8)

    # --- Height -------------------------------------------------------------
    ax_hgt.set_title("Target OBB Height (Z extent)")
    ax_hgt.set_ylabel("Height [cm]")
    ax_hgt.set_xlabel("Time [s]")
    ax_hgt.grid(True, alpha=0.3)
    if GT_TARGET is not None:
        ax_hgt.axhline(GT_TARGET["dims"][2] * 100, color="gray", linestyle="--",
                       label=f"GT ({GT_TARGET['dims'][2]*100:.1f}cm)")
    line_hgt, = ax_hgt.plot([], [], "b-", linewidth=1.5, label="height")
    ax_hgt.legend(loc="upper right", fontsize=8)

    # --- Table-top Z --------------------------------------------------------
    ax_plane.set_title("Detected Table-Top Z vs GT")
    ax_plane.set_ylabel("Z [m]")
    ax_plane.set_xlabel("Time [s]")
    ax_plane.grid(True, alpha=0.3)
    ax_plane.axhline(GT_TABLE_TOP_Z, color="gray", linestyle="--",
                     label=f"GT ({GT_TABLE_TOP_Z:.2f}m)")
    line_plane, = ax_plane.plot([], [], "g-", linewidth=2, label="detected")
    ax_plane.legend(loc="upper right", fontsize=8)

    # --- Object counts ------------------------------------------------------
    ax_count.set_title("Tracked-Object Counts")
    ax_count.set_ylabel("count")
    ax_count.set_xlabel("Time [s]")
    ax_count.grid(True, alpha=0.3)
    line_nt, = ax_count.plot([], [], "r-", linewidth=1.5, label="targets")
    line_no, = ax_count.plot([], [], color="orange", linewidth=1.5, label="obstacles")
    ax_count.legend(loc="upper right", fontsize=8)

    # --- Yaw ----------------------------------------------------------------
    ax_yaw.set_title("Attractor Yaw (PCA flips -> +-90/180 jumps)")
    ax_yaw.set_ylabel("yaw [deg]")
    ax_yaw.set_xlabel("Time [s]")
    ax_yaw.grid(True, alpha=0.3)
    line_yaw, = ax_yaw.plot([], [], color="purple", linewidth=1.5)

    # --- Cloud sizes --------------------------------------------------------
    ax_cloud.set_title("Output Cloud Sizes")
    ax_cloud.set_ylabel("points")
    ax_cloud.set_xlabel("Time [s]")
    ax_cloud.grid(True, alpha=0.3)
    line_tab, = ax_cloud.plot([], [], "green", linewidth=1.5, label="table")
    line_obj, = ax_cloud.plot([], [], "purple", linewidth=1.5, label="objects")
    ax_cloud.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    plt.show(block=False)

    try:
        while rclpy.ok():
            with node.lock:
                tt = list(node.tgt["t"])
                current_t = tt[-1] if tt else node.now()

                err = list(node.tgt["err"])
                length = list(node.tgt["len"])
                width = list(node.tgt["wid"])
                height = list(node.tgt["hgt"])
                yaw = list(node.tgt["yaw"])

                dtx, dty = node.det_target_xy
                atx, aty = node.attractor_xy
                obs_xy = list(node.det_obstacles_xy)

                plane = list(node.plane_z)
                nt = list(node.n_targets)
                no = list(node.n_obstacles)
                tabp = list(node.table_pts)
                objp = list(node.objects_pts)

            # XY scatter (latest detections)
            if dtx is not None:
                scat_target.set_data([dtx], [dty])
            else:
                scat_target.set_data([], [])
            if atx is not None:
                scat_attractor.set_data([atx], [aty])
            else:
                scat_attractor.set_data([], [])
            if obs_xy:
                scat_obstacles.set_data([p[0] for p in obs_xy],
                                        [p[1] for p in obs_xy])
            else:
                scat_obstacles.set_data([], [])

            # All primary-target series share the marker time base `tt`.
            line_err.set_data(tt, err)
            line_yaw.set_data(tt, yaw)
            line_len.set_data(tt, length)
            line_wid.set_data(tt, width)
            line_hgt.set_data(tt, height)

            if plane:
                line_plane.set_data(*_pairs(plane))
            if nt:
                line_nt.set_data(*_pairs(nt))
            if no:
                line_no.set_data(*_pairs(no))
            if tabp:
                line_tab.set_data(*_pairs(tabp))
            if objp:
                line_obj.set_data(*_pairs(objp))

            window_lo = max(0, current_t - node.WINDOW)
            for ax in (ax_err, ax_size, ax_hgt, ax_plane, ax_count, ax_yaw, ax_cloud):
                ax.set_xlim(window_lo, current_t + 1)
            for ax in (ax_err, ax_size, ax_hgt, ax_plane, ax_count, ax_yaw, ax_cloud):
                ax.relim()
                ax.autoscale_view(scalex=False, scaley=True)

            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(0.2)

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
