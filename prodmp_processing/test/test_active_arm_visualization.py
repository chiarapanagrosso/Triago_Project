from prodmp_processing.prodmp_reference_generator_active_visibility import (
    ActiveArmVisibleProDMPReferenceGenerator,
)


def _generator():
    node = ActiveArmVisibleProDMPReferenceGenerator.__new__(
        ActiveArmVisibleProDMPReferenceGenerator)
    node.arm = 'left'
    node.grasp_goal_source = 'held_object'
    node._skill_active = True
    node.initialized = True
    node.publish_rviz = True
    node._runtime_active_arm = 'left'
    return node


def test_reference_visible_only_for_active_arm():
    node = _generator()
    assert node._reference_should_be_visible()

    node._runtime_active_arm = 'right'
    assert not node._reference_should_be_visible()


def test_held_object_reference_hidden_outside_active_skill():
    node = _generator()
    node._skill_active = False
    assert not node._reference_should_be_visible()

    node._skill_active = True
    node.initialized = False
    assert not node._reference_should_be_visible()


def test_reference_hidden_when_the_display_is_disabled():
    """Pure teleoperation (condition C) launches the generator with publish_rviz:=false."""
    node = _generator()
    node.publish_rviz = False
    assert not node._reference_should_be_visible()
