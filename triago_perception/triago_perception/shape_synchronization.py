"""Pure synchronization policy for the RGB-D object-shape adapter.

The three shape inputs are synchronized by their ROS sensor timestamp:

* ``/perception/objects_cloud``;
* corrected internal ``MarkerArray`` geometry;
* internal ``PerceivedScene`` tracking metadata.

Once all three messages with the same timestamp are present, the frame is
coherent and must be processed regardless of wall-clock latency.  Wall time is
used only to expire genuinely incomplete timestamp groups whose missing stream
never arrives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Mapping


@dataclass(frozen=True)
class SynchronizationPlan:
    """Maintenance actions for timestamp-keyed input caches.

    ``complete_keys`` are safe to classify immediately. ``fallback_keys`` have
    markers and a scene but no cloud after the configured timeout, so the node
    can still publish a coherent UNKNOWN-OBB fallback. ``drop_keys`` do not have
    enough data to publish a coherent output and are removed only to bound memory.
    """

    complete_keys: FrozenSet[int]
    fallback_keys: FrozenSet[int]
    drop_keys: FrozenSet[int]


def plan_synchronization_maintenance(
    *,
    cloud_arrivals: Mapping[int, float],
    box_arrivals: Mapping[int, float],
    scene_arrivals: Mapping[int, float],
    now_wall_s: float,
    incomplete_timeout_wall_s: float,
) -> SynchronizationPlan:
    """Return deterministic actions for the three timestamp caches.

    A complete exact-timestamp triple always wins over timeout checks.  This is
    the central correction: processing latency does not invalidate a frame that
    is already synchronized by ROS time.
    """

    timeout = float(incomplete_timeout_wall_s)
    if timeout <= 0.0:
        raise ValueError("incomplete_timeout_wall_s must be positive")

    cloud_keys = set(cloud_arrivals)
    box_keys = set(box_arrivals)
    scene_keys = set(scene_arrivals)

    complete = cloud_keys & box_keys & scene_keys
    fallback = set()
    drop = set()

    # Inspect only incomplete groups. Complete triples are intentionally exempt
    # from wall-age rejection and are returned for immediate classification.
    for key in (cloud_keys | box_keys | scene_keys) - complete:
        arrivals = []
        if key in cloud_arrivals:
            arrivals.append(float(cloud_arrivals[key]))
        if key in box_arrivals:
            arrivals.append(float(box_arrivals[key]))
        if key in scene_arrivals:
            arrivals.append(float(scene_arrivals[key]))
        if not arrivals:
            continue

        # Waiting starts when the first stream for this sensor timestamp arrives.
        # A later companion message does not restart the timeout indefinitely.
        age = float(now_wall_s) - min(arrivals)
        if age < timeout:
            continue

        if key in box_keys and key in scene_keys:
            # Markers plus scene are sufficient to publish a safe UNKNOWN-OBB
            # result when the matching object cloud never arrives.
            fallback.add(key)
        else:
            # A lone cloud, marker array or scene cannot produce a coherent frame.
            drop.add(key)

    return SynchronizationPlan(
        complete_keys=frozenset(complete),
        fallback_keys=frozenset(fallback),
        drop_keys=frozenset(drop),
    )
