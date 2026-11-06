"""The handover flow gives each arm its world's model, and the receiver (left,
or right in rack_world) is the one held in the object frame."""

import importlib.util
from pathlib import Path

import pytest

LAUNCH_PATH = Path(__file__).resolve().parents[1] / 'launch' / 'teleop_arms_sim.launch.py'
RUNTIME = {'guidance_mode': 'blending_only', 'guidance_renderer': 'impedance'}


def _module():
    spec = importlib.util.spec_from_file_location('teleop_arms_sim_launch', LAUNCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arguments(action):
    return {k: v for k, v in action.launch_arguments}


def _handover(world, models):
    """`models`: arms whose learned model is installed for this world."""
    module = _module()
    module._model_dir = (
        lambda _world, arm: f'/share/data/{_world}' if arm in models else '')
    actions = module._assistance_actions(RUNTIME, world)
    gen, arb = _arguments(actions[0]), _arguments(actions[1])
    coordinator = actions[3]
    return gen, arb, coordinator


def test_shield_world_right_gives_and_left_receives_in_the_object_frame():
    gen, arb, _ = _handover('shield_world', ('right', 'left'))
    assert gen['arm'] == 'right' and gen['receiver_arm'] == 'left'
    assert gen['model_dir'] == '/share/data/shield_world'
    assert arb['model_dir'] == '/share/data/shield_world'
    assert arb['initial_assistance_arm'] == 'right'
    assert arb['right_trajectory_frame'] == 'base'
    assert arb['left_trajectory_frame'] == 'object'


def test_rack_world_left_picks_and_right_receives_in_the_object_frame():
    gen, arb, coordinator = _handover('rack_world', ('right', 'left'))
    assert gen['arm'] == 'left' and gen['receiver_arm'] == 'right'
    assert gen['both_arms'] == 'true'
    # the giver takes the cylinder from the side, following the perceived object
    assert gen['cylinder_grasp'] == 'lateral' and gen['pick_goal_enabled'] == 'true'
    assert 'pregrasp_height_offset_m' not in gen
    assert gen['model_dir'] == '/share/data/rack_world'
    assert arb['model_dir'] == '/share/data/rack_world'
    assert arb['initial_assistance_arm'] == 'left'
    assert arb['left_trajectory_frame'] == 'base'
    assert arb['right_trajectory_frame'] == 'object'
    assert coordinator.node_executable == 'handover_task_coordinator'


def test_a_world_without_a_receiver_model_is_refused():
    with pytest.raises(RuntimeError, match='left arm in shield_world'):
        _handover('shield_world', ('right',))


def test_a_world_with_no_models_is_refused():
    with pytest.raises(RuntimeError, match='right arm in tutorial'):
        _handover('tutorial', ())
