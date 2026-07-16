#!/usr/bin/env python3
"""Run the Batch-4 shape adapter with corrected exact-stamp synchronization.

The original classifier remains the single implementation of point association,
primitive scoring, hysteresis, marker output and diagnostics.  This runtime
subclass replaces only its frame-buffer policy:

* an exact ROS-timestamp triple is always processed;
* wall-clock age never invalidates an already coherent triple;
* wall time expires only genuinely incomplete timestamp groups;
* markers plus a scene can still produce a safe UNKNOWN-OBB fallback when the
  matching object cloud never arrives.

Keeping this correction isolated makes the synchronization fix independently
reviewable and avoids mixing it with another classifier rewrite.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import rclpy

from triago_perception.shape_synchronization import (
    plan_synchronization_maintenance,
)


def _load_base_adapter_class():
    """Load the existing runtime adapter from the same installed directory.

    CMake installs the original implementation as ``object_shape_adapter_base.py``
    and this synchronized wrapper as the public ``object_shape_adapter.py``
    executable.  The source-tree fallback keeps direct developer execution useful.
    """

    directory = Path(__file__).resolve().parent
    base_path = directory / "object_shape_adapter_base.py"
    if not base_path.exists():
        base_path = directory / "object_shape_adapter.py"

    spec = importlib.util.spec_from_file_location(
        "triago_object_shape_adapter_base",
        base_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load base shape adapter from {base_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ObjectShapeAdapter


BaseObjectShapeAdapter = _load_base_adapter_class()


class SynchronizedObjectShapeAdapter(BaseObjectShapeAdapter):
    """Shape adapter whose exact-stamp triples are immune to wall latency."""

    def __init__(self) -> None:
        super().__init__()

        # The timeout applies only while one or more streams are still missing.
        # Ten wall seconds accommodates the measured slow Gazebo processing chain
        # without allowing abandoned cache entries to accumulate indefinitely.
        self._incomplete_frame_timeout_wall_s = float(
            self.declare_parameter(
                "synchronization.incomplete_frame_timeout_wall_s",
                10.0,
            ).value
        )

        # Cache maintenance is intentionally independent from the timeout.  A short
        # periodic check discovers abandoned groups promptly after their full grace
        # period, while complete groups are normally processed directly in callbacks.
        self._maintenance_period_wall_s = float(
            self.declare_parameter(
                "synchronization.maintenance_period_wall_s",
                0.5,
            ).value
        )

        if self._incomplete_frame_timeout_wall_s <= 0.0:
            raise ValueError(
                "synchronization.incomplete_frame_timeout_wall_s must be positive"
            )
        if self._maintenance_period_wall_s <= 0.0:
            raise ValueError(
                "synchronization.maintenance_period_wall_s must be positive"
            )

        # The base constructor creates its legacy fallback timer.  Cancel it before
        # spinning and replace it with the corrected incomplete-group maintenance.
        self._fallback_timer.cancel()
        self._fallback_timer = self.create_timer(
            self._maintenance_period_wall_s,
            self._flush_expired_frames,
        )

        self.get_logger().info(
            "Corrected shape synchronization active: exact-stamp triples always "
            "process; incomplete_timeout=%.2fs maintenance_period=%.2fs"
            % (
                self._incomplete_frame_timeout_wall_s,
                self._maintenance_period_wall_s,
            )
        )

    def _try_process_key(self, key: int) -> None:
        """Classify a complete exact-timestamp frame without an age rejection."""

        if key not in self._clouds or key not in self._boxes or key not in self._scenes:
            return

        # Arrival timestamps are deliberately ignored here.  The common ROS stamp
        # already proves that cloud, markers and scene describe the same sensor frame.
        points, _ = self._clouds.pop(key)
        boxes, _ = self._boxes.pop(key)
        scene, _ = self._scenes.pop(key)

        try:
            shaped_boxes, shaped_scene, diagnostics = self._classify_frame(
                points,
                boxes,
                scene,
                key,
            )
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            # Geometric failures still fall back conservatively.  Only the invalid
            # wall-latency rejection has been removed.
            self._publish_fallback(
                boxes,
                scene,
                f"shape fitting failed: {error}",
                key,
            )
            return

        self._boxes_publisher.publish(shaped_boxes)
        self._scene_publisher.publish(shaped_scene)
        self._publish_diagnostics(diagnostics)

    @staticmethod
    def _arrival_map(cache) -> dict[int, float]:
        """Extract timestamp->wall-arrival mappings from one runtime cache."""

        return {int(key): float(value[1]) for key, value in cache.items()}

    def _flush_expired_frames(self) -> None:
        """Process complete frames and expire only incomplete timestamp groups."""

        now = time.monotonic()
        plan = plan_synchronization_maintenance(
            cloud_arrivals=self._arrival_map(self._clouds),
            box_arrivals=self._arrival_map(self._boxes),
            scene_arrivals=self._arrival_map(self._scenes),
            now_wall_s=now,
            incomplete_timeout_wall_s=self._incomplete_frame_timeout_wall_s,
        )

        # A complete triple may be discovered here if callbacks interleaved with the
        # timer.  Process it first; complete status always takes precedence over age.
        for key in sorted(plan.complete_keys):
            self._try_process_key(key)

        for key in sorted(plan.fallback_keys):
            # Markers and scene form a coherent conservative output even though the
            # object cloud never arrived.  Remove every remnant of this timestamp so
            # a very late cloud cannot resurrect an already completed fallback frame.
            boxes_entry = self._boxes.pop(key, None)
            scene_entry = self._scenes.pop(key, None)
            self._clouds.pop(key, None)
            if boxes_entry is None or scene_entry is None:
                continue

            missing_streams = []
            if key not in self._clouds:
                missing_streams.append("objects_cloud")
            reason = (
                "incomplete exact-stamp frame timeout: missing "
                + ",".join(missing_streams or ["input"])
            )
            self._publish_fallback(
                boxes_entry[0],
                scene_entry[0],
                reason,
                key,
            )

        # Groups without both marker geometry and scene metadata cannot produce any
        # coherent output.  Drop them silently except for one throttled summary.
        dropped = 0
        for key in sorted(plan.drop_keys):
            removed = False
            removed = self._clouds.pop(key, None) is not None or removed
            removed = self._boxes.pop(key, None) is not None or removed
            removed = self._scenes.pop(key, None) is not None or removed
            dropped += int(removed)

        if dropped:
            self._warn(
                "Dropped %d incomplete shape timestamp group(s) after %.2fs"
                % (dropped, self._incomplete_frame_timeout_wall_s)
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SynchronizedObjectShapeAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
