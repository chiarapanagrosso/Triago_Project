"""Contract tests for PerceivedScene -> grasp registry conversion."""
from triago_perception_msgs.msg import PerceivedObject

from triago_teleop_arms.scene_grasp_module_manager import SceneGraspModuleManager


def _manager():
    manager = SceneGraspModuleManager.__new__(SceneGraspModuleManager)
    manager._shape_strategies = {
        'cylinder': [
            {'generator': 'cylinder_lateral', 'grasp_offset_radius_scale': 0.0},
            {'generator': 'top_down_only'},
        ],
        'box': [{'generator': 'discrete_box'}],
    }
    return manager


def test_cylinder_full_dimensions_become_half_extent_collision_geometry():
    obj = PerceivedObject()
    obj.object_id = 'red_cylinder'
    obj.attachment_model = 'red_cylinder'
    obj.attachment_link = 'link'
    obj.shape_type = PerceivedObject.SHAPE_CYLINDER
    obj.dimensions = [0.08, 0.24]

    entry = _manager()._registry_entry(obj)

    assert entry['collision_shape']['type'] == 'cylinder'
    assert entry['collision_shape']['dimensions'] == [0.04, 0.12, 0.0]
    assert entry['visualization']['dimensions'] == [0.04, 0.24]
    assert [grasp['generator'] for grasp in entry['grasps']] == [
        'cylinder_lateral', 'top_down_only']


def test_box_geometry_and_real_provider_attachment_fallback():
    obj = PerceivedObject()
    obj.object_id = 'object_17'
    obj.shape_type = PerceivedObject.SHAPE_BOX
    obj.dimensions = [0.10, 0.06, 0.20]

    entry = _manager()._registry_entry(obj)

    assert entry['gazebo_model'] == 'object_17'
    assert entry['gazebo_link'] == 'link'
    assert entry['collision_shape']['dimensions'] == [0.05, 0.03, 0.10]
    assert entry['grasps'][0]['generator'] == 'discrete_box'


def test_unknown_shape_is_not_graspable():
    obj = PerceivedObject()
    obj.object_id = 'ambiguous_object'
    obj.shape_type = PerceivedObject.SHAPE_UNKNOWN
    obj.dimensions = [0.1, 0.1, 0.1]

    assert _manager()._registry_entry(obj) is None
