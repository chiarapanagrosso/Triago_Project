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
    ('condition', 'guidance_mode', 'guidance_enabled'),
    [
        ('C', 'haptic_only', False),
        ('CF', 'haptic_only', True),
        ('CB', 'blending_only', False),
        ('CFB', 'haptic_and_blending', True),
    ],
)
def test_experiment_condition_mapping_is_preserved(
    condition, guidance_mode, guidance_enabled,
):
    """The public condition selector must retain the canonical mapping."""
    runtime = _resolve(teleop_device='haption', condition=condition)
    assert runtime['strategy'] == 'haption_clutch'
    assert runtime['teleop_mode'] == 'shared'
    assert runtime['guidance_mode'] == guidance_mode
    assert runtime['guidance_enabled'] is guidance_enabled
    assert runtime['feedback_strategy'] == 'clutch_shared_autonomy'
    assert runtime['assistance_enabled'] is True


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
            condition='CFB',
        )
