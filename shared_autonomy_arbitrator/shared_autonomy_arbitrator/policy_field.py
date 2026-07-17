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

The field is PURELY DISSIPATIVE (velocity damping only -- NO position
spring). It is the sum of two asymmetric wall terms (see
compute_tunnel_field), each scaled by a confidence factor
conf_factor = confidence_floor + (1 - confidence_floor) * robot_confidence:

  1. LATERAL WALL: resist ONLY the OUTWARD (leaving) component of the lateral
     velocity. With e_normal = (I - t_j t_j^T)(x_j - x_h) pointing from the
     operator TOWARD the centerline (normal_error()) and outward = -e_normal/
     ||e_normal||:
         leaving_speed = v_perp . outward
         lateral = -lateral_damping_gain * conf_factor * max(0, leaving_speed) * outward
     Inward (returning) and along-wall motion are NOT resisted. Exactly on
     the centerline (||e_normal|| ~ 0, no defined outward direction), any
     lateral motion is treated as leaving and fully resisted.
  2. BACKWARD WALL: resist ONLY backward motion (against the twist); forward
     is free (min(0, v_par) == 0 when v_par >= 0):
         backward = -backward_damping_gain * conf_factor * min(0, v_par) * t_j

  field = lateral + backward

WHY NO CENTERING SPRING: a position spring rendered against a haptic device
is a virtual wall that stores energy and oscillates (buzzes) under the
discrete-time + filter + device-dynamics loop -- it was the source of the
reported oscillation. A velocity damper is purely dissipative (can only
remove energy), so it is far more stable.

Resulting behavior:
  * Forward, on-centerline, returning, or AT REST: field = 0 -> FREE, and
    since the field is zero whenever the operator is not actively leaving,
    W_sync is the ONLY external force at steady state (W_sync dominant by
    construction).
  * Actively pushing laterally OUTWARD: resisted -> "walls" (softer where
    robot confidence is low, but never below confidence_floor -> still
    feelable).
  * Moving laterally INWARD (returning toward the path): FREE (never
    resisted, and no spring fighting the return).
  * Pushing backward (against the twist): resisted; forward stays free.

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
    robot_confidence: float,
    confidence_floor: float,
    max_field_magnitude: float,
) -> np.ndarray:
    """Anisotropic "tunnel" haptic field -- PURE DISSIPATIVE DAMPING, no
    position spring (see module docstring for the full derivation and
    behavior).

        v_par, v_perp = decompose_velocity(operator_velocity, tangent)
        conf_factor   = confidence_floor + (1 - confidence_floor) * robot_confidence

        # LATERAL WALL -- resist ONLY the outward (leaving) component of the
        # lateral velocity; inward (returning) and along-wall motion are free:
        outward       = -normal_displacement / ||normal_displacement||   (away from centerline)
        leaving_speed = v_perp . outward
        lateral       = -lateral_damping_gain * conf_factor * max(0, leaving_speed) * outward
                        (or, exactly on the centerline, -k * conf_factor * v_perp)

        # BACKWARD WALL -- resist ONLY backward motion (forward is free):
        backward      = -backward_damping_gain * conf_factor * min(0, v_par) * tangent

        field = lateral + backward

    Why no centering/position spring: a position spring rendered against a
    haptic device is a virtual wall that stores energy and oscillates
    (buzzes) under the discrete-time + filter + device-dynamics loop -- it
    was the source of the reported oscillation. This field is PURELY
    DISSIPATIVE (a velocity damper can only remove energy), which is far more
    stable. It also means:
      * When the operator is not actively moving in a "bad" direction
        (forward, returning, or at rest), the field is EXACTLY ZERO -- so
        W_sync is the only external force at steady state (W_sync dominant by
        construction).
      * "Returning is always easy": inward lateral motion is never resisted
        (no spring fighting it, and the lateral damper is gated to outward
        motion only).

    conf_factor scales the walls with robot confidence but never below
    confidence_floor (so the walls stay feelable even in low-confidence
    regions -- confidence_floor == 1.0 disables confidence scaling entirely).

    All scalar gains are assumed already validated non-negative by the caller
    (arbitrator_node.py's _declare_and_read_parameters), and confidence_floor
    is assumed already clamped to [0, 1]. max_field_magnitude <= 0 disables
    the (safety) magnitude cap; the real force limit is applied downstream by
    the renderer's max_force_n.
    """
    tangent = np.asarray(tangent, dtype=float)
    normal_displacement = np.asarray(normal_displacement, dtype=float)

    v_par, v_perp = decompose_velocity(operator_velocity, tangent)

    confidence = min(1.0, max(0.0, float(robot_confidence)))
    conf_factor = confidence_floor + (1.0 - confidence_floor) * confidence

    # LATERAL WALL: resist ONLY the outward (leaving) component of the
    # lateral velocity. normal_displacement points FROM the operator TOWARD
    # the centerline (see normal_error), so "outward" is its negation.
    e_norm = float(np.linalg.norm(normal_displacement))
    if e_norm > 1e-9:
        outward = -normal_displacement / e_norm
        leaving_speed = float(np.dot(v_perp, outward))
        if leaving_speed > 0.0:
            # max(0, .) makes this continuous through zero: as the operator
            # stops leaving, the wall force smoothly vanishes (no on/off
            # chatter), and returning (leaving_speed < 0) is exactly free.
            lateral_term = (-lateral_damping_gain * conf_factor * leaving_speed) * outward
        else:
            lateral_term = np.zeros(3)
    else:
        # Exactly on the centerline: there is no defined outward direction,
        # so ANY lateral motion is "leaving" -> resist all of it.
        lateral_term = -lateral_damping_gain * conf_factor * v_perp

    # BACKWARD WALL: resist ONLY backward motion; forward is free
    # (min(0, v_par) == 0 when v_par >= 0). Already asymmetric.
    backward_term = -backward_damping_gain * conf_factor * min(0.0, v_par) * tangent

    field = lateral_term + backward_term

    if max_field_magnitude > 1e-12:
        magnitude = float(np.linalg.norm(field))
        if magnitude > max_field_magnitude:
            field = field * (max_field_magnitude / magnitude)
    return field
