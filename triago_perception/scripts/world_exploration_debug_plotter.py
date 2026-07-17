#!/usr/bin/env python3
"""Live desired-vs-actual viewpoint debugger for ``world_explorer``.

The existing shape debugger answers what the perception pipeline recognized.
This dashboard answers why an observation pose was accepted, skipped, stalled,
or unreachable.  It consumes only ``/perception/world_exploration_debug``.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Optional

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

import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def _pose(value) -> Optional[np.ndarray]:
    if value is None:
        return None
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        return None
    return matrix


def _finite(value) -> float:
    return float(value) if value is not None and math.isfinite(float(value)) else math.nan


class WorldExplorationDebugPlotter(Node):
    """Plot planned views, live camera error, QP slacks and acceptance state."""

    def __init__(self) -> None:
        super().__init__("world_exploration_debug_plotter")
        self.declare_parameter(
            "debug_topic", "/perception/world_exploration_debug"
        )
        self.declare_parameter("redraw_period_s", 0.25)
        self.declare_parameter("history_seconds", 60.0)
        self._redraw_period = max(
            0.05, float(self.get_parameter("redraw_period_s").value)
        )
        self._history_seconds = max(
            5.0, float(self.get_parameter("history_seconds").value)
        )
        self._debug = None
        self._receipt_s = None
        self._last_redraw_s = 0.0
        self._history = {
            name: deque()
            for name in (
                "time",
                "qp_position_error",
                "qp_orientation_error",
                "tf_position_error",
                "tf_orientation_error",
                "position_slack",
                "orientation_slack",
                "head_velocity",
                "head_command",
                "integration",
                "accepted_observations",
                "stable_updates",
            )
        }
        self.create_subscription(
            String,
            str(self.get_parameter("debug_topic").value),
            self._debug_callback,
            10,
        )

        self._figure, self._axes = plt.subplots(
            2,
            2,
            figsize=(15, 10),
            num="TRIAGo world exploration debug",
        )
        if _HAS_DISPLAY:
            plt.ion()
            plt.show(block=False)
        self._save_dir = Path(
            os.environ.get(
                "TRIAGO_PERCEPTION_DEBUG_DIR", "/tmp/triago_perception_debug"
            )
        )
        if not _HAS_DISPLAY:
            self._save_dir.mkdir(parents=True, exist_ok=True)
        self.get_logger().info(
            "World-exploration debugger ready: planned/actual camera poses, QP "
            "errors and slacks, settled-cloud gate, and accepted/failed views. "
            + (
                "Live matplotlib window enabled."
                if _HAS_DISPLAY
                else f"Writing PNG to {self._save_dir}."
            )
        )

    def _debug_callback(self, message: String) -> None:
        try:
            payload = json.loads(message.data)
        except json.JSONDecodeError as error:
            self.get_logger().warning(f"Invalid exploration debug JSON: {error}")
            return
        if not isinstance(payload, dict):
            return
        self._debug = payload
        self._receipt_s = time.monotonic()
        self._append_history(payload)

    def _append_history(self, payload: dict) -> None:
        now = time.monotonic()
        motion = payload.get("motion") or {}
        qp = motion.get("qp") or {}
        self._history["time"].append(now)
        self._history["qp_position_error"].append(
            _finite(qp.get("position_error_m"))
        )
        self._history["qp_orientation_error"].append(
            _finite(qp.get("orientation_error_rad"))
        )
        self._history["tf_position_error"].append(
            _finite(motion.get("position_error_m"))
        )
        self._history["tf_orientation_error"].append(
            _finite(motion.get("orientation_error_rad"))
        )
        self._history["position_slack"].append(_finite(qp.get("position_slack")))
        self._history["orientation_slack"].append(
            _finite(qp.get("orientation_slack"))
        )
        self._history["head_velocity"].append(
            _finite(payload.get("head_velocity_norm"))
        )
        self._history["head_command"].append(
            _finite(qp.get("head_command_norm"))
        )
        self._history["integration"].append(
            1.0 if payload.get("integration_enabled") else 0.0
        )
        self._history["accepted_observations"].append(
            float(payload.get("accepted_observation_count", 0))
        )
        self._history["stable_updates"].append(
            float(payload.get("stable_fused_updates", 0))
        )
        cutoff = now - self._history_seconds
        while self._history["time"] and self._history["time"][0] < cutoff:
            for values in self._history.values():
                values.popleft()

    def maybe_redraw(self) -> None:
        now = time.monotonic()
        if now - self._last_redraw_s < self._redraw_period:
            return
        self._last_redraw_s = now
        if self._debug is None:
            self._draw_waiting()
        else:
            self._draw_spatial(self._axes[0, 0], horizontal_axis=1)
            self._draw_spatial(self._axes[0, 1], horizontal_axis=2)
            self._draw_history(self._axes[1, 0])
            self._draw_status(self._axes[1, 1])
        self._figure.tight_layout()
        if _HAS_DISPLAY:
            self._figure.canvas.draw_idle()
            plt.pause(0.001)
        else:
            self._figure.savefig(
                self._save_dir / "world_exploration_debug.png", dpi=130
            )

    def _draw_waiting(self) -> None:
        for axis in self._axes.flat:
            axis.clear()
            axis.axis("off")
        self._axes[0, 0].text(
            0.05,
            0.9,
            "Waiting for /perception/world_exploration_debug ...\n"
            "Start world_exploration.launch.py together with this debugger.",
            va="top",
            family="monospace",
            transform=self._axes[0, 0].transAxes,
        )

    def _draw_spatial(self, axis, horizontal_axis: int) -> None:
        axis.clear()
        payload = self._debug
        assert payload is not None
        table = payload.get("table")
        if table is not None:
            center = np.asarray(table["center"], dtype=float)
            rotation = np.asarray(table["rotation"], dtype=float)
            half_u = float(table["half_extent_u"])
            half_v = float(table["half_extent_v"])
            corners = np.asarray(
                [
                    center + su * half_u * rotation[:, 0] + sv * half_v * rotation[:, 1]
                    for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))
                ]
            )
            axis.fill(
                corners[:, 0],
                corners[:, horizontal_axis],
                color="#d2b48c",
                alpha=0.35,
                label="locked table",
            )

        accepted = set(payload.get("accepted_view_indices", []))
        failed = set(payload.get("failed_view_indices", []))
        current_index = int(payload.get("view_index", -1))
        for index, raw_pose in enumerate(payload.get("viewpoints", [])):
            pose = _pose(raw_pose)
            if pose is None:
                continue
            if index in failed:
                color, marker, label = "#d62728", "x", "failed"
            elif index in accepted:
                color, marker, label = "#2ca02c", "o", "accepted"
            elif index == current_index:
                color, marker, label = "#ff7f0e", "*", "current plan"
            else:
                color, marker, label = "#7f7f7f", "o", "planned"
            point = pose[:3, 3]
            axis.scatter(
                point[0], point[horizontal_axis], c=color, marker=marker, s=90
            )
            direction = pose[:3, 2]
            axis.plot(
                [point[0], point[0] + 0.20 * direction[0]],
                [
                    point[horizontal_axis],
                    point[horizontal_axis] + 0.20 * direction[horizontal_axis],
                ],
                color=color,
                linewidth=1.3,
                label=label,
            )
            axis.annotate(
                f"V{index + 1}", (point[0], point[horizontal_axis]), fontsize=8
            )

        motion = payload.get("motion") or {}
        for key, color, marker, label in (
            ("desired_pose", "#9467bd", "+", "desired camera"),
            ("current_pose", "black", "D", "actual camera"),
        ):
            pose = _pose(motion.get(key))
            if pose is None:
                continue
            point = pose[:3, 3]
            axis.scatter(
                point[0],
                point[horizontal_axis],
                c=color,
                marker=marker,
                s=75,
                label=label,
                zorder=5,
            )

        axis.set_xlabel("X [m]")
        axis.set_ylabel("Y [m]" if horizontal_axis == 1 else "Z [m]")
        axis.set_title(
            "TOP: planned vs actual viewpoints"
            if horizontal_axis == 1
            else "SIDE: height and standoff"
        )
        axis.set_aspect("equal", adjustable="datalim")
        axis.grid(True, alpha=0.3)
        handles, labels = axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        if unique:
            axis.legend(unique.values(), unique.keys(), fontsize=7, loc="best")

    def _draw_history(self, axis) -> None:
        axis.clear()
        if not self._history["time"]:
            return
        time_values = np.asarray(self._history["time"], dtype=float)
        relative = time_values - time_values[-1]
        qp_position_cm = 100.0 * np.asarray(
            self._history["qp_position_error"], dtype=float
        )
        qp_orientation_deg = np.rad2deg(
            np.asarray(self._history["qp_orientation_error"], dtype=float)
        )
        tf_position_cm = 100.0 * np.asarray(
            self._history["tf_position_error"], dtype=float
        )
        tf_orientation_deg = np.rad2deg(
            np.asarray(self._history["tf_orientation_error"], dtype=float)
        )
        axis.plot(
            relative,
            qp_position_cm,
            label="QP-model position [cm]",
            color="#d62728",
        )
        axis.plot(
            relative,
            qp_orientation_deg,
            label="QP-model orientation [deg]",
            color="#1f77b4",
        )
        axis.plot(
            relative,
            tf_position_cm,
            ":",
            label="TF position [cm]",
            color="#d62728",
        )
        axis.plot(
            relative,
            tf_orientation_deg,
            ":",
            label="TF orientation [deg]",
            color="#1f77b4",
        )
        axis.plot(
            relative,
            np.asarray(self._history["position_slack"], dtype=float),
            "--",
            label="QP position slack",
            color="#ff9896",
        )
        axis.plot(
            relative,
            np.asarray(self._history["orientation_slack"], dtype=float),
            "--",
            label="QP orientation slack",
            color="#aec7e8",
        )
        axis.set_xlabel("seconds from now")
        axis.set_title(
            "Reachability: QP model (solid) vs live TF (dotted); slack should stay small"
        )
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8, loc="best")

    def _draw_status(self, axis) -> None:
        axis.clear()
        axis.axis("off")
        payload = self._debug
        assert payload is not None
        motion = payload.get("motion") or {}
        qp = motion.get("qp") or {}
        scene = payload.get("scene") or {}
        view_index = int(payload.get("view_index", 0)) + 1
        view_count = int(payload.get("view_count", 0))
        age = (
            math.nan
            if self._receipt_s is None
            else max(0.0, time.monotonic() - self._receipt_s)
        )
        lines = [
            f"STATE                 {payload.get('state', '?')}",
            f"strategy              {payload.get('viewpoint_strategy', '?')}",
            f"close focus           {payload.get('close_inspect_focus')}",
            f"close standoff        "
            f"{_finite(payload.get('close_inspect_standoff_m')):.3f} m",
            f"camera intrinsics     {payload.get('camera_intrinsics_available')}",
            f"view                  {view_index}/{view_count}",
            f"accepted / failed     {payload.get('accepted_view_indices', [])} / "
            f"{payload.get('failed_view_indices', [])}",
            f"observations          {payload.get('accepted_observation_count', 0)}",
            f"required objects      {payload.get('minimum_confirmed_objects', 1)}",
            f"qualifying graspables {payload.get('qualifying_graspable_count', 0)}",
            f"settled stability     {payload.get('stable_fused_updates', 0)} / "
            f"{payload.get('required_stable_fused_updates', 0)}",
            "",
            f"integration enabled   {payload.get('integration_enabled')}",
            f"post-settle scene     {payload.get('post_settle_scene_available')}",
            f"head stationary       {payload.get('head_stationary')}",
            f"head |qdot|           {_finite(payload.get('head_velocity_norm')):.4f}",
            f"QP head |cmd|         {_finite(qp.get('head_command_norm')):.4f}",
            f"QP command age        {_finite(qp.get('head_command_age_s')):.2f} s",
            f"scene objects         {scene.get('confirmed_object_count', 0)} confirmed / "
            f"{scene.get('object_count', 0)} total",
            f"scene age             {_finite(scene.get('age_s')):.2f} s",
            "",
            f"QP active / owner     {qp.get('active')} / {qp.get('explorer_owns_head')}",
            f"QP pos error          {_finite(qp.get('position_error_m')):.4f} m",
            f"QP rot error          {math.degrees(_finite(qp.get('orientation_error_rad'))):.2f} deg",
            f"TF pos error          {_finite(motion.get('position_error_m')):.4f} m",
            f"TF rot error          {math.degrees(_finite(motion.get('orientation_error_rad'))):.2f} deg",
            f"QP pos / rot slack    {_finite(qp.get('position_slack')):.4g} / "
            f"{_finite(qp.get('orientation_slack')):.4g}",
            f"debug age             {age:.2f} s",
        ]
        if payload.get("error"):
            lines.extend(("", f"ERROR: {payload['error']}"))
        axis.text(
            0.02,
            0.98,
            "\n".join(lines),
            va="top",
            family="monospace",
            fontsize=10,
            transform=axis.transAxes,
        )
        axis.set_title("Explorer acceptance and settled-cloud gate")

    def close(self) -> None:
        plt.close(self._figure)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WorldExplorationDebugPlotter()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            node.maybe_redraw()
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
