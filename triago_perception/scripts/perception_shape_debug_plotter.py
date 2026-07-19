#!/usr/bin/env python3
"""Live recognition and reconstruction dashboard for ``triago_perception``.

The perception pipeline remains display-free. This optional node subscribes to
existing debug/output topics and opens two live matplotlib windows:

* Recognition: table and object candidate clouds, incoming tracked OBBs,
  final BOX/CYLINDER markers, and per-track classifier scores.
* Reconstruction: top, side, and front orthographic views of the canonical
  table/object geometry consumed downstream.

Run:
    ros2 run triago_perception perception_shape_debug_plotter.py

On a headless machine the figures are refreshed as PNG files under
``$TRIAGO_PERCEPTION_DEBUG_DIR`` (default:
``/tmp/triago_perception_debug``).
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import matplotlib

_HAS_DISPLAY = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
if _HAS_DISPLAY:
    try:
        matplotlib.use("TkAgg")
    except (ImportError, RuntimeError):
        _HAS_DISPLAY = False
        matplotlib.use("Agg")
else:
    matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

_DEFAULT_SAVE_DIR = "/tmp/triago_perception_debug"
_TRACK_NAMESPACE = re.compile(r"^object_(\d+)$")
_SHAPE_COLOR = {
    "BOX": "#d62728",
    "CYLINDER": "#1f77b4",
    "UNKNOWN": "#7f7f7f",
    "OBSTACLE": "#8c564b",
}


def track_id_from_namespace(namespace: str) -> Optional[int]:
    """Return the persistent track ID encoded by ``object_<id>``."""

    match = _TRACK_NAMESPACE.match(str(namespace))
    return None if match is None else int(match.group(1))


def quaternion_to_yaw_xyzw(quaternion: Sequence[float]) -> float:
    """Return Z yaw from an ``[x, y, z, w]`` quaternion."""

    q = np.asarray(quaternion, dtype=float).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("quaternion must be finite and non-zero")
    x, y, z, w = q / norm
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def rotated_rectangle_xy(
    center_xy: Sequence[float],
    size_xy: Sequence[float],
    yaw: float,
    *,
    close: bool = True,
) -> np.ndarray:
    """Return world-frame corners of a Z-aligned rectangle."""

    center = np.asarray(center_xy, dtype=float).reshape(2)
    size = np.asarray(size_xy, dtype=float).reshape(2)
    half_x, half_y = 0.5 * size
    local = np.asarray(
        [
            [-half_x, -half_y],
            [half_x, -half_y],
            [half_x, half_y],
            [-half_x, half_y],
        ],
        dtype=float,
    )
    cosine = math.cos(float(yaw))
    sine = math.sin(float(yaw))
    world = local @ np.asarray(
        [[cosine, -sine], [sine, cosine]], dtype=float
    ).T + center
    return np.vstack((world, world[0])) if close else world


def projected_half_extent_xy(
    size_xy: Sequence[float], yaw: float, axis_index: int
) -> float:
    """Project a rotated rectangle's half extent onto world X or Y."""

    size = np.asarray(size_xy, dtype=float).reshape(2)
    cosine = abs(math.cos(float(yaw)))
    sine = abs(math.sin(float(yaw)))
    if axis_index == 0:
        return 0.5 * (cosine * size[0] + sine * size[1])
    return 0.5 * (sine * size[0] + cosine * size[1])


def stable_subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Return a deterministic, approximately uniform point subset."""

    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
    return points[indices]
_SHAPE_LABEL = {
    Marker.CUBE: "BOX",
    Marker.CYLINDER: "CYLINDER",
    Marker.SPHERE: "SPHERE",
}


def _cloud_to_xyz(message: PointCloud2) -> np.ndarray:
    """Decode finite XYZ points while supporting older ``sensor_msgs_py``."""

    try:
        points = point_cloud2.read_points_numpy(
            message,
            field_names=("x", "y", "z"),
            skip_nans=True,
        )
        array = np.asarray(points)
        if array.dtype.names:
            array = np.column_stack((array["x"], array["y"], array["z"]))
        array = np.asarray(array, dtype=float).reshape((-1, 3))
    except (AttributeError, TypeError, ValueError):
        array = np.asarray(
            list(
                point_cloud2.read_points(
                    message,
                    field_names=("x", "y", "z"),
                    skip_nans=True,
                )
            ),
            dtype=float,
        ).reshape((-1, 3))
    return array[np.all(np.isfinite(array), axis=1)]


def _marker_quaternion(marker: Marker) -> np.ndarray:
    orientation = marker.pose.orientation
    return np.asarray(
        [orientation.x, orientation.y, orientation.z, orientation.w],
        dtype=float,
    )


def _marker_center(marker: Marker) -> np.ndarray:
    position = marker.pose.position
    return np.asarray([position.x, position.y, position.z], dtype=float)


def _marker_size(marker: Marker) -> np.ndarray:
    return np.asarray([marker.scale.x, marker.scale.y, marker.scale.z], dtype=float)


def _shape_name_for_marker(marker: Marker, debug_track: Optional[dict]) -> str:
    if debug_track is not None:
        return str(debug_track.get("committed_shape", "UNKNOWN"))
    if marker.color.g >= 0.25 and marker.type == Marker.CUBE:
        return "OBSTACLE"
    return _SHAPE_LABEL.get(marker.type, "UNKNOWN")


def _update_marker_store(
    store: Dict[Tuple[str, int], Marker], message: MarkerArray
) -> None:
    """Apply ADD/DELETE/DELETEALL actions to a persistent marker dictionary."""

    for marker in message.markers:
        if marker.action == Marker.DELETEALL:
            store.clear()
        elif marker.action == Marker.DELETE:
            store.pop((marker.ns, int(marker.id)), None)
        elif marker.action == Marker.ADD:
            store[(marker.ns, int(marker.id))] = copy.deepcopy(marker)


class PerceptionShapeDebugPlotter(Node):
    """Display recognition evidence and canonical scene geometry live."""

    def __init__(self) -> None:
        super().__init__("perception_shape_debug_plotter")

        self.declare_parameter(
            "table_cloud_topic", "/perception/table_cloud"
        )
        self.declare_parameter("objects_cloud_topic", "/perception/objects_cloud")
        self.declare_parameter(
            "detector_boxes_topic",
            "/perception/internal/bounding_boxes",
        )
        self.declare_parameter(
            "canonical_boxes_topic", "/perception/bounding_boxes"
        )
        self.declare_parameter("shape_debug_topic", "/perception/shape_debug")
        self.declare_parameter("redraw_period_s", 0.5)
        self.declare_parameter("max_cloud_points", 5000)

        self._redraw_period_s = max(
            0.05, float(self.get_parameter("redraw_period_s").value)
        )
        self._max_cloud_points = max(
            100, int(self.get_parameter("max_cloud_points").value)
        )
        self._table_points: Optional[np.ndarray] = None
        self._object_points: Optional[np.ndarray] = None
        self._geometry_markers: Dict[Tuple[str, int], Marker] = {}
        self._canonical_markers: Dict[Tuple[str, int], Marker] = {}
        self._debug: Optional[dict] = None
        self._last_redraw_wall_s = 0.0
        self._last_receipt: Dict[str, float] = {}
        self._input_topics = {
            "table_cloud": str(self.get_parameter("table_cloud_topic").value),
            "objects_cloud": str(self.get_parameter("objects_cloud_topic").value),
            "detector_boxes": str(self.get_parameter("detector_boxes_topic").value),
            "canonical_boxes": str(self.get_parameter("canonical_boxes_topic").value),
            "shape_debug": str(self.get_parameter("shape_debug_topic").value),
        }

        self.create_subscription(
            PointCloud2,
            str(self.get_parameter("table_cloud_topic").value),
            self._table_cloud_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            PointCloud2,
            str(self.get_parameter("objects_cloud_topic").value),
            self._objects_cloud_callback,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            MarkerArray,
            str(self.get_parameter("detector_boxes_topic").value),
            self._geometry_boxes_callback,
            10,
        )
        self.create_subscription(
            MarkerArray,
            str(self.get_parameter("canonical_boxes_topic").value),
            self._canonical_boxes_callback,
            10,
        )
        self.create_subscription(
            String,
            str(self.get_parameter("shape_debug_topic").value),
            self._shape_debug_callback,
            10,
        )

        self._figure_recognition, self._recognition_axes = plt.subplots(
            1,
            2,
            figsize=(14, 7),
            num="Triago perception debug 1 — recognition",
        )
        self._figure_reconstruction, self._reconstruction_axes = plt.subplots(
            1,
            3,
            figsize=(16, 5.5),
            num="Triago perception debug 2 — reconstruction",
        )
        if _HAS_DISPLAY:
            plt.ion()
            plt.show(block=False)

        self._save_dir = Path(
            os.environ.get("TRIAGO_PERCEPTION_DEBUG_DIR", _DEFAULT_SAVE_DIR)
        )
        if not _HAS_DISPLAY:
            self._save_dir.mkdir(parents=True, exist_ok=True)

        self.get_logger().info(
            "Perception shape debug plotter ready. Recognition uses table "
            "and object candidate clouds; reconstruction uses canonical markers. "
            + (
                "Live matplotlib windows enabled."
                if _HAS_DISPLAY
                else f"No display detected; writing PNGs to {self._save_dir}."
            )
        )

    def _remember_receipt(self, key: str) -> None:
        self._last_receipt[key] = time.monotonic()

    def _table_cloud_callback(self, message: PointCloud2) -> None:
        try:
            self._table_points = _cloud_to_xyz(message)
            self._remember_receipt("table_cloud")
        except Exception as error:
            self.get_logger().warning(f"Could not decode table cloud: {error}")

    def _objects_cloud_callback(self, message: PointCloud2) -> None:
        try:
            self._object_points = _cloud_to_xyz(message)
            self._remember_receipt("objects_cloud")
        except Exception as error:
            self.get_logger().warning(f"Could not decode object cloud: {error}")

    def _geometry_boxes_callback(self, message: MarkerArray) -> None:
        _update_marker_store(self._geometry_markers, message)
        self._remember_receipt("detector_boxes")

    def _canonical_boxes_callback(self, message: MarkerArray) -> None:
        _update_marker_store(self._canonical_markers, message)
        self._remember_receipt("canonical_boxes")

    def _shape_debug_callback(self, message: String) -> None:
        try:
            payload = json.loads(message.data)
        except json.JSONDecodeError as error:
            self.get_logger().warning(f"Invalid /perception/shape_debug JSON: {error}")
            return
        if not isinstance(payload, dict):
            return
        self._debug = payload
        self._remember_receipt("shape_debug")

    @staticmethod
    def _table_marker(markers: Iterable[Marker]) -> Optional[Marker]:
        return next(
            (
                marker
                for marker in markers
                if marker.ns == "table_bbox" and marker.action == Marker.ADD
            ),
            None,
        )

    @staticmethod
    def _object_markers(markers: Iterable[Marker]) -> Dict[int, Marker]:
        objects: Dict[int, Marker] = {}
        for marker in markers:
            track_id = track_id_from_namespace(marker.ns)
            if track_id is not None and marker.action == Marker.ADD:
                objects[track_id] = marker
        return objects

    def _debug_tracks(self) -> Dict[int, dict]:
        if self._debug is None:
            return {}
        tracks = self._debug.get("tracks", [])
        if not isinstance(tracks, list):
            return {}
        return {
            int(track["track_id"]): track
            for track in tracks
            if isinstance(track, dict) and "track_id" in track
        }

    def maybe_redraw(self) -> None:
        now = time.monotonic()
        if now - self._last_redraw_wall_s < self._redraw_period_s:
            return
        self._last_redraw_wall_s = now

        self._draw_recognition()
        self._draw_reconstruction()

        if _HAS_DISPLAY:
            self._figure_recognition.canvas.draw_idle()
            self._figure_reconstruction.canvas.draw_idle()
            plt.pause(0.001)
        else:
            self._figure_recognition.savefig(
                self._save_dir / "perception_recognition.png", dpi=130
            )
            self._figure_reconstruction.savefig(
                self._save_dir / "perception_reconstruction.png", dpi=130
            )

    def _draw_recognition(self) -> None:
        evidence_axis, score_axis = self._recognition_axes
        evidence_axis.clear()
        score_axis.clear()

        if self._table_points is not None and len(self._table_points):
            table_points = stable_subsample(
                self._table_points, self._max_cloud_points
            )
            evidence_axis.scatter(
                table_points[:, 0],
                table_points[:, 1],
                s=2,
                alpha=0.18,
                c="#2ca02c",
                label="table inliers",
            )

        if self._object_points is not None and len(self._object_points):
            object_points = stable_subsample(
                self._object_points, self._max_cloud_points
            )
            evidence_axis.scatter(
                object_points[:, 0],
                object_points[:, 1],
                s=5,
                alpha=0.45,
                c="black",
                marker=".",
                label="object candidate cloud",
            )

        debug_tracks = self._debug_tracks()
        geometry_objects = self._object_markers(self._geometry_markers.values())
        canonical_objects = self._object_markers(self._canonical_markers.values())
        has_evidence = bool(
            (self._table_points is not None and len(self._table_points))
            or (self._object_points is not None and len(self._object_points))
            or geometry_objects
            or canonical_objects
        )

        for track_id, marker in sorted(geometry_objects.items()):
            self._draw_top_marker(
                evidence_axis,
                marker,
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.2,
                fill=False,
                label="input tracked OBB" if track_id == min(geometry_objects) else None,
            )

        for track_id, marker in sorted(canonical_objects.items()):
            debug_track = debug_tracks.get(track_id)
            shape_name = _shape_name_for_marker(marker, debug_track)
            color = _SHAPE_COLOR.get(shape_name, "#7f7f7f")
            self._draw_top_marker(
                evidence_axis,
                marker,
                color=color,
                linestyle="-",
                linewidth=2.0,
                fill=False,
                label=None,
            )
            center = _marker_center(marker)
            if debug_track is None:
                annotation = f"#{track_id} {shape_name}"
            else:
                annotation = (
                    f"#{track_id} {debug_track.get('committed_shape', 'UNKNOWN')}\n"
                    f"pts={debug_track.get('assigned_points', 0)} "
                    f"B={debug_track.get('box_score', 0.0):.2f} "
                    f"C={debug_track.get('cylinder_score', 0.0):.2f}\n"
                    f"rect={debug_track.get('top_rectangularity', 0.0):.2f} "
                    f"circ={debug_track.get('top_circularity', 0.0):.2f}\n"
                    f"box rms={debug_track.get('box_rms', 0.0):.3f} "
                    f"in={debug_track.get('box_inliers', 0.0):.2f}"
                )
            evidence_axis.annotate(
                annotation,
                (center[0], center[1]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.82),
            )

        evidence_axis.set_title(
            "Recognition evidence\n"
            "black = object candidates, dashed = input OBB, solid = final primitive"
        )
        evidence_axis.set_xlabel("X [m] (base_footprint)")
        evidence_axis.set_ylabel("Y [m]")
        evidence_axis.set_aspect("equal", adjustable="datalim")
        evidence_axis.grid(True, alpha=0.3)
        _handles, labels = evidence_axis.get_legend_handles_labels()
        if labels:
            evidence_axis.legend(loc="best", fontsize=8)
        evidence_axis.relim()
        evidence_axis.autoscale_view()
        if not has_evidence:
            evidence_axis.text(
                0.03,
                0.95,
                "No recognition evidence received.\n" + self._topic_age_summary(),
                va="top",
                family="monospace",
                transform=evidence_axis.transAxes,
            )

        self._draw_score_panel(score_axis, debug_tracks)
        self._figure_recognition.tight_layout()

    def _draw_score_panel(self, axis, debug_tracks: Dict[int, dict]) -> None:
        if not debug_tracks:
            axis.axis("off")
            axis.text(
                0.03,
                0.95,
                "Waiting for /perception/shape_debug ...\n"
                + self._topic_age_summary(),
                va="top",
                family="monospace",
                transform=axis.transAxes,
            )
            return

        ordered = sorted(debug_tracks.items())
        positions = np.arange(len(ordered), dtype=float)
        box_scores = [float(track.get("box_score", 0.0)) for _, track in ordered]
        cylinder_scores = [
            float(track.get("cylinder_score", 0.0)) for _, track in ordered
        ]

        axis.barh(
            positions - 0.17,
            box_scores,
            height=0.30,
            label="box score",
            color="#d62728",
            alpha=0.78,
        )
        axis.barh(
            positions + 0.17,
            cylinder_scores,
            height=0.30,
            label="cylinder score",
            color="#1f77b4",
            alpha=0.78,
        )
        min_confidence, min_score_margin = self._shape_gates()
        axis.axvline(
            min_confidence,
            color="black",
            linestyle="--",
            linewidth=1,
            label=f"confidence gate {min_confidence:.2f}",
        )
        axis.set_xlim(0.0, 1.05)
        axis.set_yticks(positions)
        axis.set_yticklabels(
            [
                (
                    f"#{track_id} "
                    f"{track.get('observed_shape', '?')}→"
                    f"{track.get('committed_shape', '?')}\n"
                    f"pts={track.get('assigned_points', 0)} "
                    f"margin={track.get('score_margin', 0.0):.2f}\n"
                    f"{self._shape_gate_reason(track)}"
                )
                for track_id, track in ordered
            ],
            fontsize=8,
        )
        axis.invert_yaxis()
        axis.set_xlabel("model score")
        source_count = (
            int(self._debug.get("source_point_count", 0))
            if self._debug is not None
            else 0
        )
        axis.set_title(
            "Per-track primitive decision\n"
            f"source points={source_count}, required score margin="
            f"{min_score_margin:.2f}"
        )
        axis.grid(True, axis="x", alpha=0.3)
        axis.legend(loc="lower right", fontsize=8)

    def _shape_gate_reason(self, track: dict) -> str:
        if track.get("status") != "fit":
            return str(track.get("status", "no fit"))
        box_score = float(track.get("box_score", 0.0))
        cylinder_score = float(track.get("cylinder_score", 0.0))
        winner = max(box_score, cylinder_score)
        margin = float(track.get("score_margin", 0.0))
        min_confidence, min_score_margin = self._shape_gates()
        if winner < min_confidence:
            return f"REJECT score<{min_confidence:.2f}"
        if margin < min_score_margin:
            return f"REJECT ambiguous<{min_score_margin:.2f}"
        return "PASS; waiting hysteresis" if track.get("observed_shape") != track.get("committed_shape") else "PASS"

    def _shape_gates(self) -> Tuple[float, float]:
        gates = {} if self._debug is None else self._debug.get("gates", {})
        return (
            float(gates.get("min_confidence", 0.55)),
            float(gates.get("min_score_margin", 0.12)),
        )

    def _draw_reconstruction(self) -> None:
        top_axis, side_axis, front_axis = self._reconstruction_axes
        for axis in self._reconstruction_axes:
            axis.clear()

        debug_tracks = self._debug_tracks()
        table_marker = self._table_marker(self._canonical_markers.values())
        objects = self._object_markers(self._canonical_markers.values())

        if table_marker is not None:
            self._draw_top_marker(
                top_axis,
                table_marker,
                color="#2ca02c",
                linestyle="-",
                linewidth=1.6,
                fill=True,
                alpha=0.20,
            )
            self._draw_side_marker(
                side_axis, table_marker, axis_index=0, color="#2ca02c", alpha=0.20
            )
            self._draw_side_marker(
                front_axis, table_marker, axis_index=1, color="#2ca02c", alpha=0.20
            )

        for track_id, marker in sorted(objects.items()):
            debug_track = debug_tracks.get(track_id)
            shape_name = _shape_name_for_marker(marker, debug_track)
            color = _SHAPE_COLOR.get(shape_name, "#7f7f7f")
            self._draw_top_marker(
                top_axis,
                marker,
                color=color,
                linestyle="-",
                linewidth=1.5,
                fill=True,
                alpha=0.42,
            )
            self._draw_side_marker(
                side_axis, marker, axis_index=0, color=color, alpha=0.55
            )
            self._draw_side_marker(
                front_axis, marker, axis_index=1, color=color, alpha=0.55
            )
            center = _marker_center(marker)
            top_axis.annotate(
                f"#{track_id}\n{shape_name}",
                (center[0], center[1]),
                ha="center",
                va="center",
                fontsize=7,
            )
            side_axis.annotate(
                f"#{track_id}",
                (center[0], center[2] + 0.5 * marker.scale.z),
                ha="center",
                va="bottom",
                fontsize=7,
            )
            front_axis.annotate(
                f"#{track_id}",
                (center[1], center[2] + 0.5 * marker.scale.z),
                ha="center",
                va="bottom",
                fontsize=7,
            )

        top_axis.set_title("TOP view (X-Y)")
        top_axis.set_xlabel("X [m]")
        top_axis.set_ylabel("Y [m]")
        side_axis.set_title("SIDE view (X-Z)")
        side_axis.set_xlabel("X [m]")
        side_axis.set_ylabel("Z [m]")
        front_axis.set_title("FRONT view (Y-Z)")
        front_axis.set_xlabel("Y [m]")
        front_axis.set_ylabel("Z [m]")

        for axis in self._reconstruction_axes:
            axis.set_aspect("equal", adjustable="datalim")
            axis.grid(True, alpha=0.3)
            axis.relim()
            axis.autoscale_view()

        if table_marker is None and not objects:
            for index, axis in enumerate(self._reconstruction_axes):
                detail = self._topic_age_summary() if index == 0 else "No canonical geometry"
                axis.text(
                    0.03,
                    0.95,
                    "Waiting for /perception/bounding_boxes ...\n" + detail,
                    va="top",
                    family="monospace",
                    transform=axis.transAxes,
                )
        self._figure_reconstruction.tight_layout()

    @staticmethod
    def _draw_top_marker(
        axis,
        marker: Marker,
        *,
        color: str,
        linestyle: str,
        linewidth: float,
        fill: bool,
        label: Optional[str] = None,
        alpha: float = 0.35,
    ) -> None:
        center = _marker_center(marker)
        size = _marker_size(marker)
        if marker.type in (Marker.CYLINDER, Marker.SPHERE):
            radius = 0.5 * max(float(size[0]), float(size[1]))
            patch = patches.Circle(
                (center[0], center[1]),
                radius,
                fill=fill,
                facecolor=color if fill else "none",
                edgecolor=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=alpha if fill else 1.0,
                label=label,
            )
            axis.add_patch(patch)
            return

        try:
            yaw = quaternion_to_yaw_xyzw(_marker_quaternion(marker))
        except ValueError:
            yaw = 0.0
        corners = rotated_rectangle_xy(center[:2], size[:2], yaw, close=False)
        patch = patches.Polygon(
            corners,
            closed=True,
            fill=fill,
            facecolor=color if fill else "none",
            edgecolor=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha if fill else 1.0,
            label=label,
        )
        axis.add_patch(patch)

    @staticmethod
    def _draw_side_marker(
        axis,
        marker: Marker,
        *,
        axis_index: int,
        color: str,
        alpha: float,
    ) -> None:
        center = _marker_center(marker)
        size = _marker_size(marker)
        if marker.type in (Marker.CYLINDER, Marker.SPHERE):
            half_horizontal = 0.5 * max(float(size[0]), float(size[1]))
        else:
            try:
                yaw = quaternion_to_yaw_xyzw(_marker_quaternion(marker))
            except ValueError:
                yaw = 0.0
            half_horizontal = projected_half_extent_xy(
                size[:2], yaw, axis_index
            )
        horizontal_center = center[axis_index]
        patch = patches.Rectangle(
            (horizontal_center - half_horizontal, center[2] - 0.5 * size[2]),
            2.0 * half_horizontal,
            size[2],
            facecolor=color,
            edgecolor="black",
            alpha=alpha,
        )
        axis.add_patch(patch)

    def _topic_age_summary(self) -> str:
        now = time.monotonic()
        return "\n".join(
            f"{name:22s}: "
            + (
                f"{now - self._last_receipt[name]:5.1f}s ago"
                if name in self._last_receipt
                else "never"
            )
            + f"  pub={self.count_publishers(topic)}"
            for name, topic in self._input_topics.items()
        )

    def close_figures(self) -> None:
        plt.close(self._figure_recognition)
        plt.close(self._figure_reconstruction)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionShapeDebugPlotter()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            node.maybe_redraw()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close_figures()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
