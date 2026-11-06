"""Quaternion helpers on plain (x, y, z, w) arrays, shared by the reference
generator and the arbitrator.

Rotation vectors are measured from a reference quaternion q0:
q = q0 * exp(rv).
"""
import numpy as np


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions in (x, y, z, w) convention."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternions) in (x, y, z, w) convention."""
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Convert a single unit quaternion (x, y, z, w) to a rotation vector (3,).

    The rotation vector rv has direction = rotation axis, magnitude = rotation
    angle (radians). Uses the logarithmic map: rv = 2 * atan2(||v||, w) * v/||v||
    where v = (x, y, z).
    """
    q = np.asarray(q, dtype=float)
    # Ensure w >= 0 for shorter-path convention
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    w = q[3]
    sin_half = np.linalg.norm(v)
    if sin_half < 1e-10:
        # Small angle: rv ~ 2 * v (Taylor expansion of atan2)
        return 2.0 * v
    angle = 2.0 * np.arctan2(sin_half, w)
    return (angle / sin_half) * v


def _rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    """Convert a rotation vector (3,) to a unit quaternion (x, y, z, w).

    Inverse of quat_to_rotvec: exponential map.
    """
    rv = np.asarray(rv, dtype=float)
    angle = np.linalg.norm(rv)
    if angle < 1e-10:
        # Small angle: q ~ (rv/2, 1) normalized
        return np.array([rv[0] / 2.0, rv[1] / 2.0, rv[2] / 2.0, 1.0])
    half = angle / 2.0
    axis = rv / angle
    s = np.sin(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(half)])


def rotvec_to_quaternion(rv: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """Convert a rotation vector back to a quaternion given the reference q0.

    q_out = q0 * exp(rv)

    Args:
        rv: (3,) rotation vector in the relative frame.
        q0: (4,) reference quaternion (x, y, z, w).

    Returns:
        (4,) quaternion (x, y, z, w).
    """
    q_rel = _rotvec_to_quat(rv)
    return quat_multiply(q0, q_rel)
