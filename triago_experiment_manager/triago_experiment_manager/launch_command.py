"""Build teleoperation launch commands shown by the experiment GUI."""

from __future__ import annotations


def build_teleop_launch_command(
    *,
    environment: str,
    task: str,
    world: str,
    condition: str,
    renderer: str | None,
) -> str:
    """Return the command matching the selected teleop launch interface."""
    if environment == 'simulation':
        parts = [
            'ros2',
            'launch',
            'triago_teleop_arms',
            'teleop_arms_sim.launch.py',
            'teleop_device:=haption',
            'haption_mode:=clutch',
            f'condition:={condition}',
        ]
        if renderer:
            parts.append(f'guidance_renderer:={renderer}')
        if world.strip():
            parts.append(f'world_name:={world.strip()}')
        return ' '.join(parts)

    if environment != 'robot':
        raise ValueError(
            "environment must be 'simulation' or 'robot', "
            f'got {environment!r}')

    # The real-robot launch keeps its existing public interface. Only the
    # simulation launch is being simplified in this change.
    parts = [
        'ros2',
        'launch',
        'triago_teleop_arms',
        'teleop_arms_robot.launch.py',
        'strategy:=haption_clutch',
        f'condition:={condition}',
    ]
    if 'handover' in task.strip().lower():
        parts.append('left_handover:=true')
    if renderer:
        parts.append(f'guidance_renderer:={renderer}')
    return ' '.join(parts)
