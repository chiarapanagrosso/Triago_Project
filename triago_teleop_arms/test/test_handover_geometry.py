import math

import pytest

from triago_teleop_arms.handover_geometry import (
    PrimitiveGeometry,
    SHAPE_BOX,
    SHAPE_CYLINDER,
    SHAPE_SPHERE,
)


def test_box_half_extents_convert_to_full_solver_dimensions():
    geometry = PrimitiveGeometry.from_values(SHAPE_BOX, [0.015, 0.025, 0.05])
    assert geometry.full_box_dimensions() == {
        'x': pytest.approx(0.03),
        'y': pytest.approx(0.05),
        'z': pytest.approx(0.10),
    }


def test_cylinder_geometry_is_valid_but_not_a_box_candidate():
    geometry = PrimitiveGeometry.from_values(SHAPE_CYLINDER, [0.02, 0.06, 0.0])
    with pytest.raises(ValueError, match='requires SHAPE_BOX'):
        geometry.full_box_dimensions()


def test_sphere_geometry_accepts_radius_contract():
    geometry = PrimitiveGeometry.from_values(SHAPE_SPHERE, [0.03, 0.0, 0.0])
    assert geometry.dimensions[0] == pytest.approx(0.03)


@pytest.mark.parametrize(
    'shape_type, dimensions',
    [
        (SHAPE_BOX, [0.0, 0.02, 0.03]),
        (SHAPE_CYLINDER, [0.02, 0.0, 0.0]),
        (SHAPE_SPHERE, [-0.01, 0.0, 0.0]),
        (SHAPE_BOX, [math.nan, 0.02, 0.03]),
        (99, [0.01, 0.02, 0.03]),
    ],
)
def test_invalid_geometry_is_rejected(shape_type, dimensions):
    with pytest.raises(ValueError):
        PrimitiveGeometry.from_values(shape_type, dimensions)
