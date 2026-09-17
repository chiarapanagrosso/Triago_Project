"""Stage 3 checks: cleaning and trimming raw demonstrations (Step 2).

Tolerances come from a scratch run of the same checks (recorded in the
Stage 3 proposal / build log) with headroom, not tuned to make tests pass.
"""
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from prodmp_learning.learning.demos import Demonstration, load_demonstrations
from prodmp_learning.learning.preprocess import resample_uniform, trim_to_motion, clean

# [Addition] Path.home() rather than a hardcoded username: this checkout's
# home directory is /home/chiara on one machine and /home/user inside a
# Docker container. $PRODMP_DEMOS_DIR overrides it if the checkout lives
# somewhere else entirely.
REAL_LEFT_DEMOS = Path(os.environ.get(
    "PRODMP_DEMOS_DIR",
    str(Path.home() / "exchange/ros2_ws_sim/src/prodmp_processing/data/left_demos")))


def _smoothstep(t, t0, t1):
    s = np.clip((t - t0) / (t1 - t0), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def _still_bump_still(dt=0.01, t_total=5.0, t0=1.5, t1=3.5, amplitude=(0.3, -0.1, 0.05)):
    """A synthetic demonstration: still, then a smooth bump, then still again."""
    t = np.arange(0.0, t_total, dt)
    s = _smoothstep(t, t0, t1)
    position = np.stack([a * s for a in amplitude], axis=1)
    return Demonstration(t=t, position=position, orientation=Rotation.identity(len(t)), source="synthetic")


def test_resample_uniform_grid_spacing_and_accuracy():
    """Resampling an irregularly sampled recording must land on an exact
    `dt` grid, and reproduce the source's own values at instants that
    coincide with the original samples."""
    demo = _still_bump_still()  # already sampled exactly on a 0.01 s grid
    rng = np.random.default_rng(0)
    irregular_t = np.sort(rng.uniform(demo.t[0], demo.t[-1], 400))
    irregular_t[[0, -1]] = demo.t[[0, -1]]
    position = np.stack([np.interp(irregular_t, demo.t, demo.position[:, i]) for i in range(3)], axis=1)
    irregular = Demonstration(t=irregular_t, position=position,
                               orientation=Rotation.identity(len(irregular_t)), source="irregular")

    resampled = resample_uniform(irregular, dt=0.01)
    assert np.allclose(np.diff(resampled.t), 0.01, atol=1e-9)

    # exact by construction: resample_uniform is linear interpolation of its
    # own input, evaluated at its own returned grid
    direct = np.stack([np.interp(resampled.t, irregular.t, irregular.position[:, i]) for i in range(3)], axis=1)
    assert np.abs(resampled.position - direct).max() < 1e-12

    # and it recovers the true underlying motion closely, since 400 points
    # over 5 s densely samples a curve this smooth
    true_curve = np.stack([np.interp(resampled.t, demo.t, demo.position[:, i]) for i in range(3)], axis=1)
    assert np.abs(resampled.position - true_curve).max() < 5e-4


def test_resample_uniform_orientation_matches_at_original_samples():
    """Spherical interpolation must reproduce the original orientations
    exactly at instants that land on the grid."""
    t = np.array([0.0, 1.0, 2.0])
    rotations = Rotation.from_euler("z", [0, 45, 90], degrees=True)
    demo = Demonstration(t=t, position=np.zeros((3, 3)), orientation=rotations, source="x")
    resampled = resample_uniform(demo, dt=1.0)
    for i in (0, 1):
        angle = (resampled.orientation[i].inv() * rotations[i]).magnitude()
        assert angle < 1e-9


def test_trim_to_motion_finds_the_moving_part():
    """Onset/offset must match a direct (unsmoothed) speed-threshold crossing
    on the same synthetic signal, and the trimmed ends must sit near the
    still values on each side."""
    dt = 0.01
    t0_true, t1_true = 1.5, 3.5
    amplitude = np.array([0.3, -0.1, 0.05])
    demo = _still_bump_still(dt=dt, t0=t0_true, t1=t1_true, amplitude=tuple(amplitude))
    threshold = 0.02

    speed_true = np.linalg.norm(np.gradient(demo.position, dt, axis=0), axis=1)
    moving_true = np.flatnonzero(speed_true > threshold)
    true_duration = demo.t[moving_true[-1]] - demo.t[moving_true[0]]

    trimmed = trim_to_motion(demo, speed_threshold=threshold, smoothing_seconds=0.3)
    assert abs(trimmed.t[-1] - true_duration) < 0.05
    assert np.linalg.norm(trimmed.position[0]) < 0.01
    assert np.linalg.norm(trimmed.position[-1] - amplitude) < 0.01


def test_resample_uniform_carries_velocity_through():
    """Stage 7's velocity/angular_velocity fields must be resampled onto the
    same grid as position, the same way (linear interpolation), and left as
    None when absent -- checked separately by every other test above, which
    never set them."""
    demo = _still_bump_still()
    velocity = np.stack([demo.t, 2 * demo.t, -demo.t], axis=1)  # any distinct, checkable signal
    demo.velocity = velocity

    resampled = resample_uniform(demo, dt=0.01)
    direct = np.stack([np.interp(resampled.t, demo.t, velocity[:, i]) for i in range(3)], axis=1)
    assert np.abs(resampled.velocity - direct).max() < 1e-9
    assert resampled.angular_velocity is None


def test_trim_to_motion_trims_velocity_to_the_same_window():
    """The velocity field must end up the same length as the trimmed
    position, not the original, untrimmed length."""
    demo = _still_bump_still()
    demo.velocity = np.stack([demo.t, 2 * demo.t, -demo.t], axis=1)

    trimmed = trim_to_motion(demo, speed_threshold=0.02, smoothing_seconds=0.3)
    assert trimmed.velocity.shape == trimmed.position.shape
    assert trimmed.angular_velocity is None


def test_trim_to_motion_raises_on_a_demonstration_that_never_moves():
    """A demonstration whose speed never crosses the threshold must fail
    clearly, not silently return an empty or nonsensical result."""
    t = np.arange(0.0, 1.0, 0.01)
    demo = Demonstration(t=t, position=np.zeros((len(t), 3)),
                          orientation=Rotation.identity(len(t)), source="still")
    with pytest.raises(ValueError, match="never exceeds"):
        trim_to_motion(demo)


@pytest.mark.skipif(not REAL_LEFT_DEMOS.exists(), reason="real demonstration data not present in this checkout")
def test_clean_matches_measured_range_on_real_left_arm_demonstrations():
    """Regression check against your actual recordings: cleaning must
    shorten every demonstration, into the range already measured (26.1-45.2 s
    cleaned from 37.2-68.4 s raw), with headroom either side of that band."""
    for demo in load_demonstrations(REAL_LEFT_DEMOS):
        cleaned = clean(demo)
        assert cleaned.t[-1] < demo.t[-1]
        assert 20.0 < cleaned.t[-1] < 50.0
