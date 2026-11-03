"""Behavioral contracts for the simulation launch's public interface."""

import importlib.util
from pathlib import Path

from launch import LaunchContext
import pytest


LAUNCH_PATH = (
    Path(__file__).resolve().parents[1]
    / 'launch'
    / 'teleop_arms_sim.launch.py'
)


def _load_launch_module():
    spec = importlib.util.spec_from_file_location(
        'teleop_arms_sim_launch', LAUNCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve(**overrides):
    values = {
        'teleop_device': 'rviz',
        'haption_mode': 'clutch',
        'blending': 'false',
        'feedback_mode': 'none',
        'condition': '',
        'guidance_renderer': '',
    }
    values.update(overrides)
    context = LaunchContext()
    context.launch_configurations.update(values)
    return _load_launch_module()._resolve_runtime_configuration(context)


def test_default_runtime_remains_pure_rviz_teleoperation():
    """The no-argument launch must preserve the current RViz behavior."""
    runtime = _resolve()
    assert runtime['strategy'] == 'rviz'
    assert runtime['teleop_mode'] == 'pure'
    assert runtime['feedback_strategy'] == 'none'
    assert runtime['assistance_enabled'] is False


@pytest.mark.parametrize('device', ['rviz', 'keyboard', 'joypad', 'haption'])
def test_blending_is_available_with_every_device(device):
    """Every supported input device can feed the shared pipeline."""
    runtime = _resolve(teleop_device=device, blending='true')
    assert runtime['teleop_mode'] == 'shared'
    assert runtime['guidance_mode'] == 'blending_only'
    assert runtime['assistance_enabled'] is True


@pytest.mark.parametrize(
    ('condition', 'guidance_mode', 'guidance_enabled', 'renderer'),
    [
        ('C', 'haptic_only', False, 'impedance'),
        ('CFI', 'haptic_only', True, 'impedance'),
        ('CFV', 'haptic_only', True, 'vector_field'),
        ('CB', 'blending_only', False, 'impedance'),
        ('CFBI', 'haptic_and_blending', True, 'impedance'),
        ('CFBV', 'haptic_and_blending', True, 'vector_field'),
    ],
)
def test_experiment_condition_mapping_is_preserved(
    condition, guidance_mode, guidance_enabled, renderer,
):
    """The public condition selector must retain the canonical mapping.

    The renderer is resolved from the condition alone; with F off it is inert
    and keeps the launch default.
    """
    runtime = _resolve(teleop_device='haption', condition=condition)
    assert runtime['guidance_renderer'] == renderer
    assert runtime['strategy'] == 'haption_clutch'
    assert runtime['teleop_mode'] == 'shared'
    assert runtime['guidance_mode'] == guidance_mode
    assert runtime['guidance_enabled'] is guidance_enabled
    assert runtime['feedback_strategy'] == 'clutch_shared_autonomy'
    assert runtime['assistance_enabled'] is True


@pytest.mark.parametrize(
    ('condition', 'shown'),
    [('C', False), ('CFI', True), ('CFV', True), ('CB', True),
     ('CFBI', True), ('CFBV', True)],
)
def test_only_pure_teleoperation_hides_the_learned_trajectory(condition, shown):
    """Condition C draws just the reference marker and the grasp pose."""
    runtime = _resolve(teleop_device='haption', condition=condition)
    assert runtime['show_learned_trajectory'] is shown


def test_manual_launches_keep_the_learned_trajectory():
    assert _resolve(blending='true')['show_learned_trajectory'] is True


def test_feedback_is_rejected_without_haption():
    """Force-feedback modes must not be accepted for non-haptic devices."""
    with pytest.raises(RuntimeError, match='teleop_device:=haption'):
        _resolve(teleop_device='joypad', feedback_mode='shared_guidance')


def test_experiment_condition_requires_haption_clutch():
    """Canonical experiment trials require the commissioned device mode."""
    with pytest.raises(RuntimeError, match='haption_mode:=clutch'):
        _resolve(
            teleop_device='haption',
            haption_mode='direct',
            condition='CFBI',
        )


def test_condition_renderer_needs_no_guidance_renderer_argument():
    """condition:= alone picks the renderer; lowercase is accepted."""
    runtime = _resolve(teleop_device='haption', condition='cfbv')
    assert runtime['condition'] == 'CFBV'
    assert runtime['guidance_renderer'] == 'vector_field'


def test_matching_explicit_renderer_is_accepted():
    runtime = _resolve(
        teleop_device='haption', condition='CFV',
        guidance_renderer='vector_field')
    assert runtime['guidance_renderer'] == 'vector_field'


def test_contradicting_renderer_is_rejected():
    with pytest.raises(RuntimeError, match='part of the condition name'):
        _resolve(
            teleop_device='haption', condition='CFI',
            guidance_renderer='vector_field')


@pytest.mark.parametrize('legacy', ['CF', 'CFB'])
def test_legacy_condition_names_are_rejected_with_a_hint(legacy):
    """CF/CFB no longer identify a single condition (renderer is ambiguous)."""
    with pytest.raises(RuntimeError, match='no longer names a single condition'):
        _resolve(teleop_device='haption', condition=legacy)


def test_manual_workflow_keeps_guidance_renderer_argument():
    assert _resolve(guidance_renderer='vector_field')[
        'guidance_renderer'] == 'vector_field'
    assert _resolve()['guidance_renderer'] == 'impedance'
