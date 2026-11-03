"""How high a picked object must be lifted for the other hand to grasp it.

After a pick the object may be handed to the other arm without moving it. That
arm grasps laterally in the LOWER part of the object, with a gripper capsule of
radius ``capsule_radius`` hanging below its grasp point, and the CBF keeps the
capsule ``safety_margin`` (+ ``slack``) away from the table. If the object was
only lifted a little, the lowest grasp point the solvers allow puts the capsule
inside that margin: the QP finds no feasible target there and the assistance
keeps pushing towards a pre-grasp the QP refuses.

The object rests on the table when the LIFT starts, so its bottom clearance
after the LIFT equals the lift distance, and the lift needed is

    capsule_radius + safety_margin + slack - h_low

where ``h_low`` is the height of the lowest grasp point the solver generates
above the object's lowest point, along the table normal. It follows each
solver's own rule:

* cylinder: the receiver's band stops ``end_margin_fraction`` of the half length
  short of the free end (``handover_grasp_band.usable_half_length``);
* box: the lateral grasp height is clamped to ``height_margin_fraction`` of the
  half height from the lower face (``DiscreteBoxGraspSolver``).

Shapes without a lateral grasp rule (sphere, unknown) return ``None``: no
extra lift is requested for them.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# Fraction of the half height kept clear at each end of a box's lateral grasp
# height range (DiscreteBoxGraspSolver's default).
BOX_HEIGHT_MARGIN_FRACTION = 0.2

SHAPE_CYLINDER = 0
SHAPE_BOX = 1


def lowest_grasp_height_above_bottom(
    shape_type: int,
    dims,
    orientation_xyzw,
    table_normal,
    cylinder_end_margin_fraction: float,
    box_height_margin_fraction: float = BOX_HEIGHT_MARGIN_FRACTION,
) -> float | None:
    """Height of the lowest solver-allowed grasp point above the object's bottom.

    ``dims`` are the collision half extents (cylinder: radius, half length;
    box: half x, y, z). ``orientation_xyzw`` is the object's orientation in the
    frame ``table_normal`` is expressed in (None -> upright).
    """
    normal = np.asarray(table_normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    rotation = (np.eye(3) if orientation_xyzw is None
                else Rotation.from_quat(orientation_xyzw).as_matrix())
    # |cos| between the table normal and each object axis.
    cosines = np.abs(rotation.T @ normal)

    if shape_type == SHAPE_CYLINDER:
        radius, half_length = float(dims[0]), float(dims[1])
        axial = float(cosines[2])
        radial = float(np.sqrt(max(0.0, 1.0 - axial * axial)))
        usable = half_length * (1.0 - float(cylinder_end_margin_fraction))
        return float((half_length - usable) * axial + radius * radial)

    if shape_type == SHAPE_BOX:
        half = np.asarray(dims[:3], dtype=float)
        extent = float(np.dot(half, cosines))
        usable = half[2] * (1.0 - float(box_height_margin_fraction))
        return float(extent - usable * cosines[2])

    return None


def required_lift_distance(
    shape_type: int,
    dims,
    orientation_xyzw,
    table_normal,
    capsule_radius: float,
    safety_margin: float,
    slack: float,
    cylinder_end_margin_fraction: float,
    box_height_margin_fraction: float = BOX_HEIGHT_MARGIN_FRACTION,
) -> float | None:
    """Lift that keeps the lowest grasp's gripper capsule clear of the table,
    or None when the shape has no lateral grasp rule."""
    h_low = lowest_grasp_height_above_bottom(
        shape_type, dims, orientation_xyzw, table_normal,
        cylinder_end_margin_fraction, box_height_margin_fraction)
    if h_low is None:
        return None
    return max(0.0, float(capsule_radius) + float(safety_margin)
               + float(slack) - h_low)
