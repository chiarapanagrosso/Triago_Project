"""Layout of the per-arm grasp solution published for post-analysis.

``grasp_module_manager.py`` publishes one ``Float64MultiArray`` per arm on
``/grasp_module/solution/<arm>`` every continuous-tracking update (the same rate
as ``/grasp_module/error/<arm>``), and the label of the candidate behind it on
``/grasp_module/solution_key/<arm>`` (``std_msgs/String``) whenever it changes,
so how often and when the shown pose switches can be recovered from the bag.

All poses are in ``base_footprint``. With no candidate (no object within the
activation radius) the vector is all zeros and ``found`` is 0.

    pregrasp_position     the pose the operator lines up with (gold gripper)
    pregrasp_orientation  its orientation, quaternion xyzw
    grasp_position        the contact point the final approach drives to
    object_position       centre of the object the candidate belongs to
    grasp_type            0 = lateral, 1 = top-down
    ready                 1 while GRASP READY holds (pose locked)
    found                 1 when a candidate exists
    position_error        |EE - pregrasp_position| [m]
    orientation_error     geodesic EE-to-pregrasp angle [rad]
    leash_scale           1 = full steadiness, 0 = the pose follows the raw EE
"""
from __future__ import annotations

import numpy as np

FIELDS = (
    ('pregrasp_position', 3),
    ('pregrasp_orientation', 4),
    ('grasp_position', 3),
    ('object_position', 3),
    ('grasp_type', 1),
    ('ready', 1),
    ('found', 1),
    ('position_error', 1),
    ('orientation_error', 1),
    ('leash_scale', 1),
)
SIZE = sum(width for _, width in FIELDS)

GRASP_TYPE_CODE = {'lateral': 0.0, 'top_down': 1.0}


def topic(arm: str) -> str:
    return f'/grasp_module/solution/{arm}'


def key_topic(arm: str) -> str:
    return f'/grasp_module/solution_key/{arm}'


def pack(**values) -> list:
    """Flatten keyword values into the published float list."""
    out: list = []
    for name, width in FIELDS:
        vector = np.atleast_1d(np.asarray(values[name], dtype=float))
        if vector.shape != (width,):
            raise ValueError(f'{name}: expected {width} values, got {vector.shape}')
        out.extend(float(v) for v in vector)
    return out


def unpack(data) -> dict:
    """Inverse of :func:`pack` (for analysis code)."""
    if len(data) != SIZE:
        raise ValueError(f'expected {SIZE} values, got {len(data)}')
    values: dict = {}
    start = 0
    for name, width in FIELDS:
        chunk = np.asarray(data[start:start + width], dtype=float)
        values[name] = chunk if width > 1 else float(chunk[0])
        start += width
    return values


def empty() -> list:
    return [0.0] * SIZE


def label(result, key) -> str:
    """Human-readable identity of a candidate, e.g. ``box:black_box:3``."""
    if result is None:
        return 'none'
    if 'handover_candidate_id' in result:
        return f"handover:{result['object_id']}:{result['handover_candidate_id']}"
    if key:
        return ':'.join(str(part) for part in key)
    return f"{result.get('grasp_type', 'lateral')}:{result['object_id']}"
