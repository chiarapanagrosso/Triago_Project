"""policy_field.py

Pure trajectory-flow policy-field mathematics for the haptic vector_field
guidance renderer (TRIAGo Trajectory-Flow Policy-Field Guidance handoff,
Section 6.1).

This module intentionally contains NO ROS publishers, subscriptions, or node
state -- only plain numpy functions operating on already-extracted arrays
(a trajectory mean array, a query position, a tangent vector, scalar gains).
This lets the trajectory-flow math be exercised without constructing an
rclpy.Node, and keeps arbitrator_node.py's ROS wiring separate from the
underlying vector-field law.

--------------------------------------------------------------------------
THE POLICY FIELD
--------------------------------------------------------------------------
Given:
  * x_h   : the raw operator target position (NOT the executed/blended
            reference -- see arbitrator_node.py's _run_base_frame_arbitration
            / _run_object_frame_arbitration call sites, which pass
            ctx.human_target's position, never ctx.x_ref).
  * x_j   : the nearest point on the learned ProDMP mean trajectory to x_h
            (found by a DEDICATED phase search -- see
            arbitrator_node.py's _find_policy_nearest_point -- which must
            NOT be confused with the blending phase search / ctx.j_prev).
  * t_j   : the local unit trajectory tangent at x_j.

the field combines two terms:
  1. A TANGENTIAL PROGRESSION term: a cue along the trajectory direction,
     scaled by how fast the trajectory is locally moving (progress_speed)
     and attenuated by a capture weight w_capture that fades to zero as the
     operator gets far from the corridor (so far-off-path operators are not
     dragged forward blindly).
  2. A NORMAL RECOVERY term: a cue toward the corridor (the component of
     (x_j - x_h) perpendicular to the tangent), scaled by a normal gain and
     by robot confidence (tight corridor -> stronger recovery; wide/unsure
     corridor -> weaker recovery).

     v_field = w_capture * progress_scale * progress_speed * t_j
               + normal_gain * robot_confidence * e_normal

     w_capture = exp(-||e_normal||^2 / (2 * capture_radius^2))
     e_normal  = (I - t_j t_j^T) (x_j - x_h)        (normal_error())

Resulting behavior (handoff Section 4):
  * Operator on path (e_normal ~ 0): w_capture ~ 1, field is mostly
    tangential -- a forward cue along the trajectory.
  * Operator slightly off path: both a tangential cue and a normal recovery
    cue are present.
  * Operator far off path: w_capture -> 0, the tangential cue fades and the
    (unattenuated) normal recovery term dominates -- the operator is pulled
    back toward the corridor rather than dragged forward off-corridor.
  * Operator at/near the trajectory end: progress_speed -> 0 (the trajectory
    stops moving there), so the tangential term vanishes on its own; normal
    recovery may still be nonzero if the operator is off the corridor at the
    endpoint.

The final field is speed-limited (max_speed) to bound the haptic cue's
magnitude regardless of how the two terms above combine.

All operations here are plain vector arithmetic (differences, dot products,
scalar scaling) with no privileged coordinate axes, so the field is rotation-
equivariant: rigidly rotating the trajectory and the query position rotates
the resulting field by the same rotation. This is what lets
arbitrator_node.py reuse this module unchanged for both the base-frame
(right arm) and object-frame (left arm) policy calculations -- the
object-frame call site simply passes object-frame trajectory/query arrays
and rotates the resulting field back to base_footprint itself (see
_run_object_frame_arbitration).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def trajectory_tangent_and_speed(
    trajectory: np.ndarray,
    index: int,
    dt: float,
    half_window: int,
    active_length: int,
) -> Tuple[np.ndarray, float]:
    """Local unit tangent and progress speed of `trajectory` at `index`.

    Estimated by a centered finite difference over a window of
    +/- half_window samples around `index`, clipped to
    [0, active_length - 1] (the settle-tail-excluded active portion of the
    trajectory -- see arbitrator_node.py's ArmContext.n_active). Using a
    window (rather than a single-sample forward/backward difference) damps
    sample-to-sample noise in the learned mean trajectory.

    Returns (tangent, progress_speed):
      * tangent: unit vector (zeros(3) if the window is degenerate, i.e. the
        two window endpoints coincide -- e.g. index is deep in the converged
        settle tail, or active_length <= 1).
      * progress_speed: the scalar speed [distance/s] the trajectory moves
        across that window, ALWAYS >= 0. Approaches zero near the trajectory
        end (the mean trajectory stops moving there), which is what makes
        the tangential term of compute_trajectory_flow_field fade out at the
        endpoint without any special-case handling.
    """
    n = trajectory.shape[0]
    active_length = max(1, min(int(active_length), n))
    index = max(0, min(int(index), active_length - 1))
    half_window = max(1, int(half_window))

    lo = max(0, index - half_window)
    hi = min(active_length - 1, index + half_window)
    if hi <= lo:
        return np.zeros(3), 0.0

    delta = trajectory[hi] - trajectory[lo]
    distance = float(np.linalg.norm(delta))
    window_time = (hi - lo) * float(dt)
    progress_speed = distance / window_time if window_time > 1e-12 else 0.0

    if distance < 1e-12:
        return np.zeros(3), progress_speed
    tangent = delta / distance
    return tangent, progress_speed


def normal_error(
    query_position: np.ndarray,
    nearest_position: np.ndarray,
    tangent: np.ndarray,
) -> np.ndarray:
    """Component of (nearest_position - query_position) perpendicular to
    `tangent` -- i.e. the displacement from the operator toward the
    trajectory corridor, with the along-tangent component removed:

        e          = nearest_position - query_position
        e_normal   = e - tangent * (tangent . e)   =  (I - tangent tangent^T) e

    Sign convention: e_normal points FROM the operator TOWARD the corridor
    (nonzero only in the direction(s) orthogonal to the tangent), so
    compute_trajectory_flow_field can ADD a positive multiple of it to pull
    the operator back onto the path. `tangent` is assumed unit-norm (or
    zero, in the degenerate case from trajectory_tangent_and_speed, in which
    case this reduces to e_normal == e).
    """
    e = np.asarray(nearest_position, dtype=float) - np.asarray(query_position, dtype=float)
    tangent = np.asarray(tangent, dtype=float)
    return e - tangent * float(np.dot(tangent, e))


def compute_trajectory_flow_field(
    tangent: np.ndarray,
    progress_speed: float,
    normal_displacement: np.ndarray,
    normal_gain: float,
    capture_radius: float,
    robot_confidence: float,
    progress_scale: float,
    max_speed: float,
) -> np.ndarray:
    """Combine the tangential-progression and normal-recovery terms into the
    final, speed-limited trajectory-flow policy field (see module
    docstring for the full equation and resulting behavior table).

    All scalar gains are assumed already validated non-negative by the
    caller (arbitrator_node.py's _declare_and_read_parameters). capture_radius
    <= 0 disables the capture weighting (w_capture is then treated as 1.0
    unconditionally -- the tangential term is never attenuated by normal
    distance); max_speed <= 0 disables the final speed limit.
    """
    normal_displacement = np.asarray(normal_displacement, dtype=float)
    tangent = np.asarray(tangent, dtype=float)

    if capture_radius > 1e-12:
        normal_distance_sq = float(np.dot(normal_displacement, normal_displacement))
        capture_weight = float(np.exp(-normal_distance_sq / (2.0 * capture_radius ** 2)))
    else:
        capture_weight = 1.0

    tangential_term = capture_weight * progress_scale * progress_speed * tangent
    normal_term = normal_gain * robot_confidence * normal_displacement

    field = tangential_term + normal_term

    if max_speed > 1e-12:
        speed = float(np.linalg.norm(field))
        if speed > max_speed:
            field = field * (max_speed / speed)
    return field
