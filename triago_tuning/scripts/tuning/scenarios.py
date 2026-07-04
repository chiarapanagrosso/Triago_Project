"""
scenarios.py -- reproducible reference trajectories for tuning.

Two scenarios, both bimanual, designed to *excite every component of the task
error* (x, y, z position and roll/pitch/yaw orientation on both arms) while
staying simple and repeatable:

* ``free``    -- each arm follows a short multi-waypoint path **on its own side**
                 of the workspace (no arm-vs-arm proximity), with position
                 offsets on all 3 axes and orientation deltas about all 3 axes at
                 *different* times, so the controller's tracking of every error
                 channel is stressed. No CBF should activate here: this measures
                 pure tracking + convergence + smoothness.
* ``collide`` -- the two arms are commanded to **swapped goals** (left target on
                 the right side and vice-versa) so their straight-line paths
                 cross through the workspace centre and the arm-vs-arm collision
                 barrier must engage. This measures safety (barrier never
                 breached) and whether the QP *slides* around the constraint to
                 make progress instead of stalling.

The trajectory itself is a synchronized **multi-segment quintic** (5th-order
time scaling) through the waypoints: position is linearly blended per segment
and orientation is SLERP-ed, both driven by the same smooth ``s(t)`` so the
published feed-forward twist is consistent. Each segment's duration is stretched
to respect ``v_max`` / ``w_max`` (same peak-velocity factor 1.875 used by the
existing ``send_target``), guaranteeing identical kinematic limits across runs.

Pure module: numpy only (a tiny self-contained quaternion helper is included so
the ROS node needs no extra dependency).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Peak-velocity multiplier of a 0->1 quintic time-scaling (max of ds/dt over the
# unit interval == 15/8). Matches send_target.cpp so limits are identical.
QUINTIC_PEAK = 1.875


# ---------------------------------------------------------------------------
# Minimal quaternion utilities (w, x, y, z), no external dependency
# ---------------------------------------------------------------------------
def quat_from_rpy(rpy: Sequence[float]) -> np.ndarray:
    """ZYX intrinsic (yaw*pitch*roll) -> quaternion [w,x,y,z], matching Eigen's
    AngleAxis(yaw,Z)*AngleAxis(pitch,Y)*AngleAxis(roll,X) convention used by
    send_target.cpp."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    # q = qz(y) * qy(p) * qx(r)
    w = cy * cp * cr + sy * sp * sr
    x = cy * cp * sr - sy * sp * cr
    y_ = cy * sp * cr + sy * cp * sr
    z = sy * cp * cr - cy * sp * sr
    q = np.array([w, x, y_, z], dtype=float)
    return q / np.linalg.norm(q)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=float)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    q = q / n
    return q if q[0] >= 0 else -q  # canonical hemisphere


def quat_slerp(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:  # nearly aligned -> linear + normalize
        return quat_normalize(q0 + s * (q1 - q0))
    theta0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta0 * s
    q2 = quat_normalize(q1 - q0 * dot)
    return q0 * np.cos(theta) + q2 * np.sin(theta)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Rotation vector (axis*angle) of a quaternion [w,x,y,z]."""
    q = quat_normalize(q)
    w = np.clip(q[0], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(0.0, 1.0 - w * w))
    if s < 1e-9:
        return np.zeros(3)
    axis = q[1:] / s
    if angle > np.pi:
        angle -= 2.0 * np.pi
    return axis * angle


def rpy_to_R(rpy: Sequence[float]) -> np.ndarray:
    q = quat_from_rpy(rpy)
    return quat_to_matrix(q)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


# ---------------------------------------------------------------------------
# Scenario definition
# ---------------------------------------------------------------------------
@dataclass
class Waypoint:
    pos: Tuple[float, float, float]
    rpy: Tuple[float, float, float]
    # If True, rpy is a *delta* applied to the measured start orientation
    # (safe, guaranteed-moderate excitation); if False, rpy is absolute in the
    # base frame (matches send_target / the historical collide scenario).
    rpy_relative: bool = True
    # If True, pos is an *offset* from the measured phase-start position (keeps
    # the arm near a known-good region and the two arms well separated -> no
    # spurious CBF activation in the "free" scenario); if False, pos is absolute
    # in the base frame (used by the collide scenario's swapped goals).
    pos_relative: bool = False


@dataclass
class Scenario:
    name: str
    left: List[Waypoint]
    right: List[Waypoint]
    v_max: float = 0.15       # [m/s] linear feed-forward speed cap
    w_max: float = 0.30       # [rad/s] angular feed-forward speed cap
    min_seg_duration: float = 4.0   # [s] floor on each segment's duration
    settle_time: float = 6.0        # [s] hold at the last waypoint (convergence)
    expect_cbf_active: bool = False  # documentation / sanity for reports


def _mk(pos, rpy, rel=True, prel=False) -> Waypoint:
    return Waypoint(tuple(pos), tuple(rpy), rel, prel)


# Defaults derived from the historical iter_*.yaml workspace magnitudes.
# Free: each arm on its own side, 3 waypoints exciting all axes at different
# times, orientation as *relative* deltas so it is workspace-agnostic.
# Collide: single swapped-goal P2P with absolute rpy (reproduces the old test).
def default_scenarios() -> Dict[str, Scenario]:
    # Free scenario: SMALL OFFSETS from each arm's measured start pose (pos_relative
    # + rpy_relative). This keeps each arm near a known-good region, keeps the two
    # arms well separated (no arm-vs-arm CBF), and still excites all 3 position and
    # all 3 orientation error channels at different times. Same pattern for both
    # arms (each relative to its own start) -> symmetric and workspace-agnostic.
    free_offsets = [
        _mk([0.12, 0.10, 0.10], [0.4, -0.3, 0.5], rel=True, prel=True),
        _mk([-0.10, -0.10, -0.10], [-0.4, 0.4, -0.4], rel=True, prel=True),
        _mk([0.10, 0.12, 0.12], [0.3, 0.4, 0.3], rel=True, prel=True),
    ]
    free = Scenario(
        name="free",
        left=[_mk(w.pos, w.rpy, rel=True, prel=True) for w in free_offsets],
        right=[_mk(w.pos, w.rpy, rel=True, prel=True) for w in free_offsets],
        v_max=0.15, w_max=0.30, min_seg_duration=4.0, settle_time=6.0,
        expect_cbf_active=False,
    )
    collide = Scenario(
        name="collide",
        # swapped goals: left arm driven to the right side, right arm to the left
        left=[_mk([0.60, -0.50, 1.00], [3.14, 0.0, 0.0], rel=False)],
        right=[_mk([0.60, 0.50, 1.00], [3.14, 0.0, 0.0], rel=False)],
        v_max=0.15, w_max=0.30, min_seg_duration=10.0, settle_time=6.0,
        expect_cbf_active=True,
    )
    return {"free": free, "collide": collide}


def scenario_from_dict(name: str, d: dict) -> Scenario:
    """Build a Scenario from a campaign-YAML mapping (see tuning_config.yaml)."""
    def wps(key) -> List[Waypoint]:
        out = []
        for w in d[key]:
            out.append(Waypoint(tuple(w["pos"]), tuple(w["rpy"]),
                                bool(w.get("rpy_relative", True)),
                                bool(w.get("pos_relative", False))))
        return out
    return Scenario(
        name=name,
        left=wps("left"),
        right=wps("right"),
        v_max=float(d.get("v_max", 0.15)),
        w_max=float(d.get("w_max", 0.30)),
        min_seg_duration=float(d.get("min_seg_duration", 4.0)),
        settle_time=float(d.get("settle_time", 6.0)),
        expect_cbf_active=bool(d.get("expect_cbf_active", False)),
    )


# ---------------------------------------------------------------------------
# Trajectory generation (shared by the ROS sender node and tests)
# ---------------------------------------------------------------------------
@dataclass
class ArmTimeline:
    t: np.ndarray            # (T,)
    pos: np.ndarray          # (T,3)
    quat: np.ndarray         # (T,4)  [w,x,y,z]
    lin_vel: np.ndarray      # (T,3)
    ang_vel: np.ndarray      # (T,3)
    duration: float


def _segment_goal_R(start_R: np.ndarray, wp: Waypoint) -> np.ndarray:
    goal_R = rpy_to_R(wp.rpy)
    if wp.rpy_relative:
        return goal_R @ start_R  # apply delta in base frame
    return goal_R


def build_arm_timeline(start_pos: np.ndarray, start_quat: np.ndarray,
                       waypoints: Sequence[Waypoint],
                       v_max: float, w_max: float,
                       min_seg_duration: float, settle_time: float,
                       rate_hz: float = 100.0) -> ArmTimeline:
    """
    Multi-segment quintic through ``waypoints`` starting from the measured start
    pose. Returns densely-sampled reference arrays plus a trailing ``settle``
    hold at the final waypoint. Each segment's duration respects v_max/w_max.
    """
    dt = 1.0 / rate_hz
    p0 = np.asarray(start_pos, float).copy()
    q0 = quat_normalize(np.asarray(start_quat, float).copy())

    ts, ps, qs, vs, ws = [], [], [], [], []
    t_global = 0.0

    cur_p = p0
    cur_q = q0
    cur_R = quat_to_matrix(cur_q)

    for wp in waypoints:
        # pos_relative -> offset from the phase-start anchor p0; else absolute.
        goal_p = (p0 + np.asarray(wp.pos, float)) if wp.pos_relative \
            else np.asarray(wp.pos, float)
        goal_R = _segment_goal_R(cur_R, wp)
        goal_q = quat_normalize(matrix_to_quat(goal_R))

        dist_lin = float(np.linalg.norm(goal_p - cur_p))
        dR = goal_R @ cur_R.T
        rotvec = quat_to_rotvec(matrix_to_quat(dR))
        dist_ang = float(np.linalg.norm(rotvec))

        t_lin = QUINTIC_PEAK * dist_lin / v_max if v_max > 0 else 0.0
        t_ang = QUINTIC_PEAK * dist_ang / w_max if w_max > 0 else 0.0
        seg_T = max(min_seg_duration, t_lin, t_ang)
        n = max(2, int(round(seg_T * rate_hz)))

        for k in range(1, n + 1):
            tau = k / n
            s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
            ds = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / seg_T
            p = cur_p + s * (goal_p - cur_p)
            v = ds * (goal_p - cur_p)
            q = quat_slerp(cur_q, goal_q, s)
            w = ds * rotvec  # base-frame angular velocity feed-forward
            t_global += dt
            ts.append(t_global); ps.append(p); qs.append(q); vs.append(v); ws.append(w)

        cur_p = goal_p
        cur_q = goal_q
        cur_R = goal_R

    # settle hold at the final waypoint (zero feed-forward velocity)
    n_hold = max(1, int(round(settle_time * rate_hz)))
    for _ in range(n_hold):
        t_global += dt
        ts.append(t_global); ps.append(cur_p); qs.append(cur_q)
        vs.append(np.zeros(3)); ws.append(np.zeros(3))

    return ArmTimeline(
        t=np.asarray(ts), pos=np.asarray(ps), quat=np.asarray(qs),
        lin_vel=np.asarray(vs), ang_vel=np.asarray(ws), duration=t_global,
    )


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion [w,x,y,z] (Shepperd's method)."""
    m = np.asarray(R, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (m[2, 1] - m[1, 2]) / S
        y = (m[0, 2] - m[2, 0]) / S
        z = (m[1, 0] - m[0, 1]) / S
    elif (m[0, 0] > m[1, 1]) and (m[0, 0] > m[2, 2]):
        S = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / S
        x = 0.25 * S
        y = (m[0, 1] + m[1, 0]) / S
        z = (m[0, 2] + m[2, 0]) / S
    elif m[1, 1] > m[2, 2]:
        S = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / S
        x = (m[0, 1] + m[1, 0]) / S
        y = 0.25 * S
        z = (m[1, 2] + m[2, 1]) / S
    else:
        S = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / S
        x = (m[0, 2] + m[2, 0]) / S
        y = (m[1, 2] + m[2, 1]) / S
        z = 0.25 * S
    return quat_normalize(np.array([w, x, y, z], dtype=float))


def excitation_report(tl: ArmTimeline, start_quat: np.ndarray) -> Dict[str, float]:
    """
    Diagnostic used by tests/reports to confirm the trajectory really excites all
    6 error channels: peak absolute position offset per axis and peak orientation
    offset per axis (rotation-vector components) relative to the start pose.
    """
    dp = tl.pos - tl.pos[0]
    peaks = {f"pos_{ax}": float(np.max(np.abs(dp[:, i]))) for i, ax in enumerate("xyz")}
    q0c = quat_conj(quat_normalize(np.asarray(start_quat, float)))
    rv = np.array([quat_to_rotvec(quat_mul(q, q0c)) for q in tl.quat])
    for i, ax in enumerate(["roll", "pitch", "yaw"]):
        peaks[f"ori_{ax}"] = float(np.max(np.abs(rv[:, i])))
    return peaks
