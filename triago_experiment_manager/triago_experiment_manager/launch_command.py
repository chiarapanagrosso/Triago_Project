"""Build teleoperation launch commands shown by the experiment GUI."""

from __future__ import annotations


def build_sim_launch_command(*, world: str) -> str:
    """Return the Gazebo/QP launch command that loads ``world``.

    The simulation must be restarted whenever the world changes, and its
    ``world_name`` must match the one passed to the teleop launch.
    """
    world = world.strip()
    if not world:
        raise ValueError('world must not be empty')
    return (
        'ros2 launch triago_qp_controller simulation.launch.py '
        f'world_name:={world}')


def build_teleop_launch_command(
    *,
    environment: str,
    task: str,
    world: str,
    condition: str,
) -> str:
    """Return the command matching the selected teleop launch interface.

    ``condition`` (C, CFI, CFV, CB, CFBI, CFBV) already determines blending,
    guidance and the guidance renderer, so no ``guidance_renderer`` is passed.
    """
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
    return ' '.join(parts)
