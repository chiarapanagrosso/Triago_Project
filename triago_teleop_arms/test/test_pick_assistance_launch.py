"""rack_world: left pick + right receive; pick-only until the right model exists."""

import importlib.util
from pathlib import Path

LAUNCH_PATH = Path(__file__).resolve().parents[1] / 'launch' / 'teleop_arms_sim.launch.py'


def _module():
    spec = importlib.util.spec_from_file_location('teleop_arms_sim_launch', LAUNCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arguments(action):
    return {k: v for k, v in action.launch_arguments}


def test_rack_world_without_a_right_model_uses_the_pick_only_profile():
    module = _module()
    assert module.PICK_ASSISTANCE_ARM_BY_WORLD == {'rack_world': 'left'}
    runtime = {'guidance_mode': 'blending_only', 'guidance_renderer': 'impedance'}
    module._learning_model_dir = (
        lambda world, arm='right': '/share/data/rack_world' if arm == 'left' else '')

    actions = module._assistance_actions(runtime, 'rack_world')

    generator, arbitrator, gate = actions
    gen = _arguments(generator)
    assert gen['arm'] == 'left' and gen['both_arms'] == 'false'
    # the goal follows the perceived object, not the demonstrated pre-grasp
    assert gen['pick_goal_enabled'] == 'true'
    assert gen['pick_selection_mode'] == 'object_id'
    assert gen['pick_object_id'] == 'red_cylinder'
    assert gen['cylinder_grasp'] == 'lateral'
    assert gen['pregrasp_distance_m'] == '0.10'
    assert gen['model_backend'] == 'prodmp_learning'
    assert gen['learning_model_dir'] == '/share/data/rack_world'
    arb = _arguments(arbitrator)
    assert arb['initial_assistance_arm'] == 'left'
    assert arb['learning_model_arms'] == '[left]'
    assert arb['left_trajectory_frame'] == 'base'
    assert gate.node_executable == 'pick_assistance_gate'
    # no handover coordinator and no held-object tracker in this profile
    assert len(actions) == 3


def test_without_a_model_the_pick_profile_falls_back_to_the_old_backend():
    module = _module()
    module._learning_model_dir = lambda world, arm='right': ''
    actions = module._assistance_actions(
        {'guidance_mode': 'blending_only', 'guidance_renderer': 'impedance'}, 'rack_world')
    assert len(actions) == 3  # still the pick-only profile
    assert _arguments(actions[0])['model_backend'] == 'prodmp_processing'


def test_other_worlds_keep_the_handover_flow():
    module = _module()
    module._learning_model_dir = lambda world, arm='right': ''
    actions = module._assistance_actions({'guidance_mode': 'blending_only', 'guidance_renderer': 'impedance'}, 'shield_world')
    assert len(actions) == 4  # generator, arbitrator, held_object_tracker, handover_task_coordinator


def _display_arguments(actions):
    shown = {}
    for action in actions:
        arguments = _arguments(action) if hasattr(action, 'launch_arguments') else {}
        for key in ('publish_rviz', 'rviz_guidance_arrow'):
            if key in arguments:
                shown.setdefault(key, set()).add(arguments[key])
    return shown


def test_hiding_the_learned_trajectory_reaches_every_generator_and_arbitrator():
    module = _module()
    module._learning_model_dir = lambda world, arm='right': ''
    for world in ('rack_world', 'shield_world', 'tutorial'):
        runtime = {'guidance_mode': 'haptic_only', 'guidance_renderer': 'impedance',
                   'show_learned_trajectory': False}
        shown = _display_arguments(module._assistance_actions(runtime, world))
        assert shown == {'publish_rviz': {'false'}, 'rviz_guidance_arrow': {'false'}}, world


def test_the_learned_trajectory_is_shown_unless_hidden():
    module = _module()
    module._learning_model_dir = lambda world, arm='right': ''
    runtime = {'guidance_mode': 'haptic_only', 'guidance_renderer': 'impedance'}
    shown = _display_arguments(module._assistance_actions(runtime, 'shield_world'))
    assert shown == {'publish_rviz': {'true'}, 'rviz_guidance_arrow': {'true'}}
