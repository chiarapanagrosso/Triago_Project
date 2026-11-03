"""Path-following assistance velocity for the linear (translation) channel.

Reference: Rahal et al., "Adaptive Confidence-Based Shared Control Method for
Robotic Teleoperation", Sec. IV-A/B.  The paper's automation is a geometric
path follower (Eq. 7) that steers a unicycle's heading at the USER's forward
speed, and the result is mixed with the user's input as
``(1 - alpha) * user + alpha * automation`` (Eq. 6).  This module is the 3D,
holonomic analogue of that automation term; it does not touch alpha.

Eq. 7 steers a heading angle, which a holonomic end-effector does not have, so
the structure is kept and the steered quantity becomes the velocity DIRECTION:

* the user's speed ``||u||`` sets the pace of the automation (the paper's
  ``xdot_u`` factor), so the path is followed in space, not in time, and the
  automation stops when the user stops;
* the automation chooses the direction, a vector field made of the path
  tangent and a lateral pull toward the path.

Everything is evaluated on the reference ``x_ref`` (the integrated command),
never on the measured end-effector pose: the QP does not guarantee that x_ref
is tracked, and the assistance corrects the reference itself.

Path ends.  The learned path is a finite segment.  Projecting onto its tangent
line discards the along-path error, which is right in the interior but means
nothing would ever call a reference back that ran past the goal (or that
started behind the first sample).  With the arc-length position of the
projection available, the module treats the ends like this, continuously:

* the along-path drive fades to zero over ``lambda_m`` before the end it is
  heading for, so the automation stops pushing at the goal instead of at
  the operator's whim;
* beyond an end, the along-path residual joins the lateral error, so the
  automation pulls the reference back toward that endpoint.

The operator still keeps ``1 - alpha`` of their input, so they can always
leave the path through an end; the automation only stops helping them do it.

Pure numpy, no ROS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

_EPS = 1e-9


@dataclass(frozen=True)
class PathFollowingParams:
    """Shape of the direction field.

    psi_max:   largest approach angle between the automation's direction and
               the path tangent [rad].  Below 90 deg so the automation never
               pulls purely sideways while the user is making progress.
    lambda_m:  lateral error [m] at which the approach angle reaches about
               76 % of psi_max (tanh(1)).  Smaller -> steeper merge.
    sense_cos0: |cos(angle between u and tangent)| at which the sense of
               travel along the path is fully trusted.  Below it the along-path
               part fades to zero, so a sideways push never invents forward
               progress.
    """
    psi_max: float = math.radians(60.0)
    lambda_m: float = 0.05
    sense_cos0: float = 0.3


def approach_angle(lateral_error: float, params: PathFollowingParams) -> float:
    """psi(|e|) = psi_max * tanh(|e| / lambda): 0 on the path, saturating."""
    lam = max(float(params.lambda_m), _EPS)
    return float(params.psi_max) * math.tanh(max(float(lateral_error), 0.0) / lam)


def path_following_velocity(
    user_velocity: np.ndarray,
    position: np.ndarray,
    nearest_point: np.ndarray,
    tangent: np.ndarray,
    params: PathFollowingParams = PathFollowingParams(),
    arc_at_nearest: Optional[float] = None,
    path_length: Optional[float] = None,
) -> np.ndarray:
    """Automation velocity v_auto for one tick.

    ``position`` is x_ref and ``nearest_point`` the point on the learned mean
    at the current phase j*; ``tangent`` is the path direction there (need not
    be normalised).  ``user_velocity`` is the operator's twist.

    ``arc_at_nearest`` (path length from the first sample to ``nearest_point``)
    and ``path_length`` (length of the whole active path) enable the end
    handling described in the module docstring; without both, the path is
    treated as infinite.

        e_n   = component of (nearest_point - position) normal to the tangent
        n_hat = e_n / |e_n|                          (toward the path)
        psi   = psi_max * tanh(|e_n| / lambda)
        sigma = clip((u . t_hat) / (|u| * sense_cos0), -1, 1)
        v_auto = |u| * (sigma * cos(psi) * t_hat + sin(psi) * n_hat)

    Properties (all covered by tests):
    * |v_auto| <= |u|: the automation never adds speed beyond the user's;
    * v_auto = |u| * t_hat when on the path and pushing along it;
    * v_auto is linear in |u| (positively homogeneous): halving the user's
      speed traces the same path in twice the time;
    * u = 0 -> v_auto = 0;
    * the component of v_auto toward the path is |u| * sin(psi) >= 0 for any
      u, so with alpha = 1 the lateral error never grows (in the interior;
      beyond an end the same holds toward the endpoint).

    If the tangent is degenerate (no path direction available) the user's
    velocity is returned unchanged, so mixing stays transparent.
    """
    u = np.asarray(user_velocity, dtype=float)
    speed = float(np.linalg.norm(u))
    if speed < _EPS:
        return np.zeros(3)

    t = np.asarray(tangent, dtype=float)
    t_norm = float(np.linalg.norm(t))
    if t_norm < _EPS:
        return u.copy()
    t_hat = t / t_norm

    offset = np.asarray(nearest_point, dtype=float) - np.asarray(position, dtype=float)
    e_par = float(np.dot(t_hat, offset))
    e_n = offset - t_hat * e_par

    cos0 = max(float(params.sense_cos0), _EPS)
    sigma = max(-1.0, min(1.0, float(np.dot(u, t_hat)) / (speed * cos0)))

    if arc_at_nearest is not None and path_length is not None:
        lam = max(float(params.lambda_m), _EPS)
        s_x = float(arc_at_nearest) - e_par          # along-path coordinate of x_ref
        remaining_end = float(path_length) - s_x
        remaining_start = s_x
        # Beyond an end, the along-path residual to that endpoint is an error
        # like any other and joins the pull; continuous at the end (residual 0).
        if remaining_end < 0.0:
            e_n = e_n + t_hat * remaining_end
        elif remaining_start < 0.0:
            e_n = e_n - t_hat * remaining_start
        # The along-path drive fades over lambda before the end it heads for.
        room = remaining_end if sigma > 0.0 else remaining_start
        sigma *= max(0.0, min(1.0, room / lam))

    e_norm = float(np.linalg.norm(e_n))
    n_hat = e_n / e_norm if e_norm > _EPS else np.zeros(3)
    psi = approach_angle(e_norm, params)

    direction = sigma * math.cos(psi) * t_hat + math.sin(psi) * n_hat
    # Beyond an end n_hat is no longer orthogonal to t_hat, so the sum can
    # exceed unit length; the automation never adds speed beyond the user's.
    d_norm = float(np.linalg.norm(direction))
    if d_norm > 1.0:
        direction = direction / d_norm
    return speed * direction


def blend_velocity(
    user_velocity: np.ndarray,
    automation_velocity: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Paper Eq. 6 input mixing: (1 - alpha) * user + alpha * automation."""
    a = min(1.0, max(0.0, float(alpha)))
    return (1.0 - a) * np.asarray(user_velocity, dtype=float) \
        + a * np.asarray(automation_velocity, dtype=float)
