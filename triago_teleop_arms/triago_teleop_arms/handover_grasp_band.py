"""Compatibility rule between the giver's grasp and the receiver's grasp.

During a handover both grippers touch the same object while CBF collision
pairs between the two hands and the object are relaxed, so nothing in the QP
stops the receiver's hand from being commanded *through* the giver's. This
module restricts where along a cylinder's axis the receiver may grasp so that
the two hands never overlap:

* the receiver only grasps in the half of the cylinder OPPOSITE the giver's
  hand (a top-down giver sits at the top, so the receiver takes the lower
  half; a lateral giver in the upper half leaves the lower half free, and
  vice versa);
* nobody grasps around mid-height. A giver hand near the middle therefore
  still leaves one end usable, but the receiver never picks the middle;
* within the free half the receiver may grasp ANYWHERE from the free end up
  to just short of mid-height (``receiver_axial_range``): an object that is
  not lifted high leaves its lower end too close to the table, and the
  receiver must be able to take the higher part of that half instead. The
  grasp is rejected outright (``None``) when no point of the half keeps at
  least ``min_separation`` from the giver's hand.

Axial coordinates are measured along the cylinder axis (object frame +Z),
origin at the object's centre.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

def usable_half_length(length: float, margin_fraction: float) -> float:
    """Largest |axial| at which a gripper may grasp (object end margin kept)."""
    return 0.5 * float(length) * (1.0 - float(margin_fraction))


def giver_axial_coordinate(
    giver_ee_position: np.ndarray,
    object_position: np.ndarray,
    object_orientation: np.ndarray,
    length: float,
) -> float:
    """Axial position of the giver's hand along the held cylinder's axis."""
    axis = Rotation.from_quat(object_orientation).apply([0.0, 0.0, 1.0])
    axial = float(np.dot(
        np.asarray(giver_ee_position, dtype=float)
        - np.asarray(object_position, dtype=float), axis))
    half = 0.5 * float(length)
    return float(np.clip(axial, -half, half))


def receiver_axial_target(
    giver_axial: float,
    length: float,
    margin_fraction: float,
    min_separation: float,
    preferred_sign: float = 0.0,
) -> float | None:
    """Axial coordinate the receiver must grasp at, or None if none is safe.

    ``preferred_sign`` (+1/-1/0) breaks the tie when the giver is exactly at
    mid-height and both halves are equally free.
    """
    usable = usable_half_length(length, margin_fraction)
    if usable <= 0.0:
        return None
    if giver_axial > 1e-6:
        sign = -1.0
    elif giver_axial < -1e-6:
        sign = 1.0
    else:
        sign = 1.0 if preferred_sign >= 0.0 else -1.0
    target = sign * usable
    if abs(target - giver_axial) < float(min_separation):
        return None
    return float(target)


def receiver_axial_range(
    giver_axial: float,
    length: float,
    margin_fraction: float,
    min_separation: float,
    mid_guard: float = 0.0,
    preferred_sign: float = 0.0,
) -> tuple[float, float] | None:
    """(low, high) axial interval the receiver may grasp in, or None.

    The whole half opposite the giver's hand, from the free end (kept
    ``margin_fraction`` of the length off the tip) up to ``mid_guard`` short of
    mid-height, and never closer than ``min_separation`` to the giver's hand.
    ``preferred_sign`` breaks the tie when the giver is exactly at mid-height.
    """
    usable = usable_half_length(length, margin_fraction)
    if usable <= 0.0:
        return None
    if giver_axial > 1e-6:
        sign = -1.0
    elif giver_axial < -1e-6:
        sign = 1.0
    else:
        sign = 1.0 if preferred_sign >= 0.0 else -1.0
    guard = max(0.0, float(mid_guard))
    if sign < 0.0:
        low, high = -usable, min(-guard, giver_axial - float(min_separation))
    else:
        low, high = max(guard, giver_axial + float(min_separation)), usable
    if low > high:
        return None
    return float(low), float(high)


def clamp_to_range(value: float, axial_range: tuple[float, float]) -> float:
    """``value`` limited to the interval (the point of the band nearest it)."""
    return float(np.clip(value, axial_range[0], axial_range[1]))


def cylinder_receiver_candidates(
    object_position: np.ndarray,
    object_orientation: np.ndarray,
    diameter: float,
    axial: float,
    pregrasp_distance: float,
    angle_samples: int = 72,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Lateral pregrasp poses at one fixed axial height, all yaw / Z-sign.

    Reuses ``ContinuousGraspManifold`` (same lateral orientation convention
    as the grasp module) with the height range pinned to ``axial``. Returns
    ``(pregrasp_position, orientation_xyzw, grasp_position)`` in the frame of
    ``object_position``.
    """
    # Deferred: grasp_module_manager itself uses this module.
    from triago_teleop_arms.grasp_module_manager import ContinuousGraspManifold

    object_position = np.asarray(object_position, dtype=float)
    object_orientation = np.asarray(object_orientation, dtype=float)
    rotation = Rotation.from_quat(object_orientation)
    axis_object = np.array([0.0, 0.0, 1.0])
    probe_distance = 0.5 * float(diameter) + 1.0
    candidates = []
    for z_sign in (-1.0, 1.0):
        manifold = ContinuousGraspManifold(
            cylinder_axis_object=axis_object,
            ee_z_direction_object=z_sign * axis_object,
            grasp_offset=np.zeros(3),
            approach_axis_grasp=np.array([1.0, 0.0, 0.0]),
            pregrasp_distance=float(pregrasp_distance),
            height_range=(float(axial), float(axial)),
        )
        for theta in np.linspace(0.0, 2.0 * np.pi, int(angle_samples), endpoint=False):
            probe_object = np.array([
                probe_distance * np.cos(theta),
                probe_distance * np.sin(theta),
                axial])
            probe_base = object_position + rotation.apply(probe_object)
            candidates.append(manifold.solve(
                probe_base, object_position, object_orientation))
    return candidates
