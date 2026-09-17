"""Rotation-based global spatial scaling: reusing a learned shape at a new
start and goal.

Cai and Liu 2023, IFAC-PapersOnLine 56(2), Sec. 2.2, Eqs. 4-7.
"""
import numpy as np

from .boundary import position_terms


def unit_direction(start, goal):
    """(goal - start) normalised, and its length. Cai & Liu Eqs. 5-6 (n_d, n)."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    vector = goal - start
    length = np.linalg.norm(vector)
    if length == 0.0:
        raise ValueError("start and goal coincide; direction is undefined")
    return vector / length, length


def rotation_matrix(n_from, n_to):
    """The rotation R with R @ n_from = n_to, for unit vectors. Cai & Liu Eq. 7,
    implemented exactly as written: R = -I at 180 degrees. That case is a
    reflection (determinant -1), not a rotation -- a documented property of
    the source equation, not something this code corrects.

    [Addition]: the paper's Eq. 7 only names the 180-degree case, but its own
    axis n_from x n_to is *also* the zero vector at 0 degrees (n_from = n_to),
    which divides by zero the same way. That case is not a reflection, only
    the ordinary "nothing to rotate" case, so it returns the identity.
    """
    cos_theta = np.clip(np.dot(n_from, n_to), -1.0, 1.0)
    if np.isclose(cos_theta, 1.0):
        return np.eye(3)
    if np.isclose(cos_theta, -1.0):
        return -np.eye(3)
    axis = np.cross(n_from, n_to)
    axis = axis / np.linalg.norm(axis)
    sin_theta = np.sqrt(1.0 - cos_theta ** 2)
    skew = np.array([[0.0, -axis[2], axis[1]],
                      [axis[2], 0.0, -axis[0]],
                      [-axis[1], axis[0], 0.0]])
    return np.eye(3) + sin_theta * skew + (1.0 - cos_theta) * (skew @ skew)


def scaling(start_d, goal_d, start, goal):
    """(gamma, R) that reuse the shape learned between (start_d, goal_d) at a
    new (start, goal). Cai & Liu Eqs. 5-7: gamma is the ratio of reach
    lengths, R rotates the old direction onto the new one.
    """
    n_d, length_d = unit_direction(start_d, goal_d)
    n, length = unit_direction(start, goal)
    return length / length_d, rotation_matrix(n_d, n)


def scaled_position(basis, t, t_b, y_b, dy_b, weights, goal, gamma, rotation):
    """Position of the 3 position degrees of freedom with gamma*R applied to
    the nudges only; the goal term is untouched, so the path still reaches
    `goal` exactly. [Addition, build-log Sec. 6]: substitutes Cai & Liu's
    f -> gamma R f_d into Li et al.'s closed form (Eq. 15/16).

    weights : array (3, n_basis) -- learned nudge weights, one row per axis,
        in the nominal frame the shape was learned in (no goal column).
    y_b, dy_b, goal : array (3,) -- new boundary state and new goal.
    """
    xi1, xi2, h = position_terms(basis, t, t_b)
    h_nudges, h_goal = h[:, :-1], h[:, -1]          # split off the goal column
    push = h_nudges @ np.asarray(weights, dtype=float).T   # (T, 3), un-rotated
    scaled_push = push @ (gamma * rotation).T
    y_b = np.asarray(y_b, dtype=float)
    dy_b = np.asarray(dy_b, dtype=float)
    goal = np.asarray(goal, dtype=float)
    return xi1[:, None] * y_b + xi2[:, None] * dy_b + scaled_push + h_goal[:, None] * goal
