"""policy_field.py

Pure trajectory-flow / tunnel haptic policy-field mathematics for the
haptic ``vector_field`` guidance renderer.

This module intentionally contains NO ROS publishers, subscriptions, or node
state -- only plain numpy functions operating on already-extracted arrays
(a trajectory mean array, a query position, the operator's velocity, a
tangent vector, scalar gains). This lets the field math be exercised without
constructing an rclpy.Node, and keeps arbitrator_node.py's ROS wiring
separate from the underlying field law.

--------------------------------------------------------------------------
THE TUNNEL FIELD (anisotropic virtual fixture)
--------------------------------------------------------------------------
Goal (from operator feedback): moving ALONG the trajectory should feel FREE,
while moving in directions NOT concordant with the trajectory's own twist
direction at the current nearest point (lateral, or backward) should feel
"tunnelized" -- the operator meets a resisting force, as if inside a tube.

This is deliberately NOT the previous feed-forward "flow" field (which
pushed the operator forward along the path and only weakly pulled toward the
centerline). A forward push is not "free"; a tunnel is an ANISOTROPIC
RESISTANCE keyed to the operator's own motion direction.

Given:
  * x_h   : the raw operator target position (NOT the executed/blended
            reference -- see arbitrator_node.py's _run_base_frame_arbitration
            / _run_object_frame_arbitration call sites, which pass
            ctx.human_target's pose/twist, never ctx.x_ref).
  * v_h   : the raw operator commanded linear velocity
            (ctx.human_target.twist.linear).
  * x_j   : the nearest point on the learned ProDMP mean trajectory to x_h
            (found by a DEDICATED phase search -- see
            arbitrator_node.py's _find_policy_nearest_point -- distinct from
            the blending phase search / ctx.j_prev).
  * t_j   : the local unit trajectory tangent at x_j -- i.e. the direction
            of the trajectory's OWN twist at the CURRENT nearest point j*
            (NOT j*+lookahead; the tunnel's "allowed direction" is where the
            trajectory is going right here, not where the assistive spring
            is pulling x_ref).

Decompose the operator's velocity relative to that tangent:
  v_par  = (v_h . t_j)          # signed speed ALONG the trajectory
  v_perp = v_h - v_par * t_j    # LATERAL velocity (off the tunnel axis)

The field is the sum of three terms (see compute_tunnel_field):
  1. LATERAL WALL: resist lateral velocity.
       -lateral_damping_gain * v_perp
  2. BACKWARD WALL: resist ONLY backward motion (motion against the twist);
     forward motion is free, because min(0, v_par) == 0 when v_par >= 0.
       -backward_damping_gain * min(0, v_par) * t_j
  3. CENTERING: a steady-state pull back toward the corridor centerline
     (so a static lateral offset does not simply persist), optionally scaled
     by robot confidence.
       +centering_gain * robot_confidence * e_normal
     where e_normal = (I - t_j t_j^T)(x_j - x_h) points from the operator
     toward the corridor (normal_error()).

  field = -lateral_damping_gain * v_perp
          - backward_damping_gain * min(0, v_par) * t_j
          + centering_gain * robot_confidence * e_normal

Resulting behavior:
  * Purely forward, on-centerline motion (v_perp = 0, v_par > 0, e_normal =
    0): field = 0 -> FREE.
  * Off-centerline: a centering pull toward the corridor (terms 3), growing
    with lateral offset.
  * Pushing laterally: term 1 opposes the lateral velocity -> "walls".
  * Pushing backward: term 2 opposes it -> resistance; forward stays free.

The final field is magnitude-limited (max_field_magnitude) as a safety cap;
the operative force limit is the renderer's max_force_n downstream.

All operations are plain vector arithmetic (dot products, projections,
scalar scaling) with no privileged coordinate axes, so the field is
rotation-equivariant: rigidly rotating the trajectory, query position, and
operator velocity rotates the resulting field by the same rotation. This is
what lets arbitrator_node.py reuse this module unchanged for both the
base-frame (right arm) and object-frame (left arm) policy calculations --
the object-frame call site passes object-frame trajectory/query/velocity and
rotates the resulting field back to base_footprint itself.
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
      * tangent: unit vector pointing in the direction of INCREASING index
        (i.e. the trajectory's forward twist direction) at `index`. zeros(3)
        if the window is degenerate (the two window endpoints coincide --
        e.g. index is deep in the converged settle tail, or
        active_length <= 1).
      * progress_speed: the scalar speed [distance/s] the trajectory moves
        across that window, ALWAYS >= 0. Retained for diagnostics; the
        tunnel field does not use it (the tunnel keys off the operator's
        velocity direction, not the trajectory's own speed).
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
    compute_tunnel_field can ADD a positive multiple of it to pull the
    operator back toward the centerline. `tangent` is assumed unit-norm (or
    zero, in the degenerate case from trajectory_tangent_and_speed, in which
    case this reduces to e_normal == e).
    """
    e = np.asarray(nearest_position, dtype=float) - np.asarray(query_position, dtype=float)
    tangent = np.asarray(tangent, dtype=float)
    return e - tangent * float(np.dot(tangent, e))


def decompose_velocity(
    velocity: np.ndarray,
    tangent: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Decompose `velocity` into its signed component ALONG `tangent` and its
    perpendicular (lateral) vector component:

        v_par  = velocity . tangent          (scalar; > 0 = forward)
        v_perp = velocity - v_par * tangent  (vector; lateral)

    `tangent` is assumed unit-norm (or zero -- in which case v_par == 0 and
    v_perp == velocity, so a degenerate tangent treats ALL motion as lateral,
    which is the safe behavior near the trajectory end where there is no
    well-defined forward direction).
    """
    velocity = np.asarray(velocity, dtype=float)
    tangent = np.asarray(tangent, dtype=float)
    v_par = float(np.dot(velocity, tangent))
    v_perp = velocity - v_par * tangent
    return v_par, v_perp


def compute_tunnel_field(
    tangent: np.ndarray,
    operator_velocity: np.ndarray,
    normal_displacement: np.ndarray,
    lateral_damping_gain: float,
    backward_damping_gain: float,
    centering_gain: float,
    robot_confidence: float,
    max_field_magnitude: float,
) -> np.ndarray:
    """Anisotropic "tunnel" haptic field (see module docstring for the full
    derivation and behavior).

        v_par, v_perp = decompose_velocity(operator_velocity, tangent)

        field = -lateral_damping_gain  * v_perp                    # lateral wall
                - backward_damping_gain * min(0, v_par) * tangent  # backward wall
                + centering_gain * robot_confidence * normal_displacement  # centering

    Free along +tangent by construction: a purely forward, on-centerline
    operator motion has v_perp == 0, min(0, v_par) == 0, and
    normal_displacement == 0, so the field is exactly zero.

    All scalar gains are assumed already validated non-negative by the caller
    (arbitrator_node.py's _declare_and_read_parameters).
    max_field_magnitude <= 0 disables the (safety) magnitude cap; the real
    force limit is applied downstream by the renderer's max_force_n.
    """
    tangent = np.asarray(tangent, dtype=float)
    normal_displacement = np.asarray(normal_displacement, dtype=float)

    v_par, v_perp = decompose_velocity(operator_velocity, tangent)

    lateral_term = -lateral_damping_gain * v_perp
    backward_term = -backward_damping_gain * min(0.0, v_par) * tangent
    centering_term = centering_gain * robot_confidence * normal_displacement

    field = lateral_term + backward_term + centering_term

    if max_field_magnitude > 1e-12:
        magnitude = float(np.linalg.norm(field))
        if magnitude > max_field_magnitude:
            field = field * (max_field_magnitude / magnitude)
    return field
