import math

import pytest
from triago_perception_msgs.msg import PerceivedObject

from triago_teleop_arms.handover_task_coordinator_sdf_geometry import (
    SceneGeometryHandoverTaskCoordinator,
)


def _object(shape_type, dimensions):
    obj = PerceivedObject()
    obj.shape_type = shape_type
    obj.dimensions = list(dimensions)
    return obj


def test_detected_box_full_extents_are_preserved():
    geometry = SceneGeometryHandoverTaskCoordinator._validated_detected_geometry(
        _object(PerceivedObject.SHAPE_BOX, [0.031, 0.052, 0.099]))

    assert geometry is not None
    shape_type, dimensions = geometry
    assert shape_type == PerceivedObject.SHAPE_BOX
    assert dimensions == pytest.approx((0.031, 0.052, 0.099))


def test_detected_cylinder_uses_diameter_and_height_contract():
    geometry = SceneGeometryHandoverTaskCoordinator._validated_detected_geometry(
        _object(PerceivedObject.SHAPE_CYLINDER, [0.041, 0.12]))

    assert geometry is not None
    shape_type, dimensions = geometry
    assert shape_type == PerceivedObject.SHAPE_CYLINDER
    assert dimensions == pytest.approx((0.041, 0.12))


@pytest.mark.parametrize(
    'shape_type, dimensions',
    [
        (PerceivedObject.SHAPE_BOX, [0.03, 0.05]),
        (PerceivedObject.SHAPE_BOX, [0.03, 0.0, 0.10]),
        (PerceivedObject.SHAPE_BOX, [0.03, math.nan, 0.10]),
        (PerceivedObject.SHAPE_UNKNOWN, [0.03, 0.05, 0.10]),
    ],
)
def test_invalid_detected_geometry_is_rejected(shape_type, dimensions):
    assert (
        SceneGeometryHandoverTaskCoordinator._validated_detected_geometry(
            _object(shape_type, dimensions))
        is None
    )
