"""Regression tests for the frozen RViz scene representation."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

from triago_perception_msgs.msg import PerceivedObject, PerceivedScene, SupportSurface
from visualization_msgs.msg import Marker


_SCRIPT = Path(__file__).parents[1] / "scripts" / "world_explorer.py"
_SPEC = spec_from_file_location("world_explorer_script", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

_GAZEBO_SCRIPT = (
    Path(__file__).parents[1] / "scripts" / "gazebo_groundtruth_obstacles.py"
)
_GAZEBO_SPEC = spec_from_file_location(
    "gazebo_groundtruth_obstacles_script", _GAZEBO_SCRIPT
)
assert _GAZEBO_SPEC is not None and _GAZEBO_SPEC.loader is not None
_GAZEBO_MODULE = module_from_spec(_GAZEBO_SPEC)
_GAZEBO_SPEC.loader.exec_module(_GAZEBO_MODULE)


def _object(track_id: int, shape: int, dimensions, role: int) -> PerceivedObject:
    obj = PerceivedObject()
    obj.track_id = track_id
    obj.shape_type = shape
    obj.role = role
    obj.dimensions = dimensions
    obj.pose.orientation.w = 1.0
    return obj


def test_snapshot_markers_contain_table_and_all_supported_object_shapes() -> None:
    scene = PerceivedScene()
    scene.header.frame_id = "base_footprint"

    surface = SupportSurface()
    surface.centroid.z = 0.75
    surface.surface_height_m = 0.75
    surface.orientation.w = 1.0
    surface.half_extent_u = 0.30
    surface.half_extent_v = 0.20
    scene.surfaces = [surface]
    scene.objects = [
        _object(
            10,
            PerceivedObject.SHAPE_BOX,
            [0.10, 0.08, 0.15],
            PerceivedObject.ROLE_GRASPABLE,
        ),
        _object(
            11,
            PerceivedObject.SHAPE_CYLINDER,
            [0.07, 0.18],
            PerceivedObject.ROLE_GRASPABLE,
        ),
        _object(
            12,
            PerceivedObject.SHAPE_UNKNOWN,
            [0.12, 0.09, 0.11],
            PerceivedObject.ROLE_OBSTACLE,
        ),
    ]

    markers = _MODULE.WorldExplorer._snapshot_to_markers(scene).markers

    assert len(markers) == 4
    table = next(marker for marker in markers if marker.ns.endswith("surfaces"))
    assert table.type == Marker.CUBE
    assert table.header.frame_id == "base_footprint"
    assert table.scale.x == 0.60
    assert table.scale.y == 0.40

    objects = {marker.id: marker for marker in markers if marker.ns.endswith("objects")}
    assert objects[10].type == Marker.CUBE
    assert objects[11].type == Marker.CYLINDER
    assert objects[11].scale.x == objects[11].scale.y == 0.07
    assert objects[12].type == Marker.CUBE
    assert objects[12].color.r > objects[12].color.g


def test_gazebo_snapshot_markers_use_the_frozen_scene_namespace() -> None:
    scene = PerceivedScene()
    scene.header.frame_id = "base_footprint"
    scene.objects = [
        _object(
            4,
            PerceivedObject.SHAPE_CYLINDER,
            [0.08, 0.20],
            PerceivedObject.ROLE_GRASPABLE,
        )
    ]

    scene.objects[0].object_id = "blue_cylinder"

    # _scene_to_markers only reads the node's per-model colours, so a stand-in
    # carrying that table is enough; no ROS node is started.
    node = SimpleNamespace(colors_by_model={"blue_cylinder": (0.0, 0.0, 1.0, 1.0)})
    markers = _GAZEBO_MODULE.GazeboGroundTruthObstacles._scene_to_markers(
        node, scene, namespace="world_snapshot/objects"
    ).markers

    assert len(markers) == 1
    assert markers[0].ns == "world_snapshot/objects"
    assert markers[0].type == Marker.CYLINDER
    assert (markers[0].color.b, markers[0].color.a) == (1.0, 1.0)
