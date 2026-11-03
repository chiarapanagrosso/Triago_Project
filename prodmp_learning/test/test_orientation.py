"""Stage 3 checks: orientation as rotation vectors relative to a reference
(Step 3), including the sign-robustness property that simplifies this stage.
"""
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from prodmp_learning.learning.demos import Demonstration, load_demonstrations
from prodmp_learning.learning.preprocess import clean
from prodmp_learning.learning.orientation import (
    reference_orientation, to_rotation_vectors, max_angle_from_reference,
)

# [Addition] Path.home() rather than a hardcoded username -- see
# test_preprocess.py for why.
REAL_LEFT_DEMOS = Path(os.environ.get(
    "PRODMP_DEMOS_DIR",
    str(Path.home() / "exchange/ros2_ws_sim/src/prodmp_processing/data/left_demos")))


def _demo_with_orientation(orientation, source="x"):
    n = len(orientation)
    return Demonstration(t=np.arange(n, dtype=float), position=np.zeros((n, 3)),
                          orientation=orientation, source=source)


def test_reference_orientation_of_identical_starts_is_that_orientation():
    r = Rotation.from_euler("xyz", [10, -20, 30], degrees=True)
    demos = [_demo_with_orientation(Rotation.concatenate([r, r])) for _ in range(3)]
    ref = reference_orientation(demos)
    assert (ref.inv() * r).magnitude() < 1e-9


def test_rotation_vector_of_a_known_rotation():
    """A 90 degree turn about z, relative to the identity, is (0, 0, pi/2)."""
    ref = Rotation.identity()
    orientation = Rotation.from_euler("z", 90, degrees=True)
    rotvec = to_rotation_vectors(orientation, ref)
    assert np.allclose(rotvec, [0.0, 0.0, np.pi / 2], atol=1e-9)


def test_rotation_vector_relative_to_itself_is_zero():
    r = Rotation.from_euler("xyz", [5, 15, -25], degrees=True)
    assert np.allclose(to_rotation_vectors(r, r), [0.0, 0.0, 0.0], atol=1e-9)


def test_max_angle_from_reference_matches_a_known_angle():
    ref = Rotation.identity()
    orientation = Rotation.concatenate([Rotation.from_euler("z", a, degrees=True) for a in (10, 40, 25)])
    assert np.degrees(max_angle_from_reference(orientation, ref)) == pytest.approx(40.0, abs=1e-6)


def test_quaternion_sign_does_not_affect_rotation_vectors():
    """q and -q represent the same rotation. Flipping the sign of some
    samples must not change the computed rotation vectors, because
    orientation is carried as Rotation objects throughout -- this is what
    lets this stage skip a separate quaternion-sign-continuity step."""
    rng = np.random.default_rng(1)
    n = 50
    orientation = Rotation.from_euler("xyz", rng.uniform(-30, 30, (n, 3)), degrees=True)
    ref = orientation[0]

    quat = orientation.as_quat()
    flipped = quat.copy()
    flip_mask = np.zeros(n, dtype=bool)
    flip_mask[::7] = True
    flipped[flip_mask] *= -1
    flipped_orientation = Rotation.from_quat(flipped)

    rv = to_rotation_vectors(orientation, ref)
    rv_flipped = to_rotation_vectors(flipped_orientation, ref)
    assert np.abs(rv - rv_flipped).max() < 1e-9


@pytest.mark.skipif(not REAL_LEFT_DEMOS.exists(), reason="real demonstration data not present in this checkout")
def test_max_angle_on_real_left_arm_demonstrations_matches_measured_range():
    """Regression check against your actual recordings: measured from the
    mid-path reference, the largest turn should stay well below the 112
    degrees a start-based reference gave, and far from the 180 degrees
    where a rotation vector's direction stops being well defined."""
    demos = [clean(d) for d in load_demonstrations(REAL_LEFT_DEMOS)]
    ref = reference_orientation(demos)
    angles = [np.degrees(max_angle_from_reference(d.orientation, ref)) for d in demos]
    assert max(angles) < 100.0


def _yaw_sweep(total_deg, n=200, wobble=0.0, seed=0):
    rng = np.random.default_rng(seed)
    yaw = np.linspace(0.0, total_deg, n) + wobble * rng.standard_normal(n)
    return Rotation.from_euler("z", yaw, degrees=True)


def test_a_180_degree_turn_has_a_continuous_rotation_vector():
    """The shield_world regression: a top-down grasp turns the hand by ~180
    degrees. Measured from the mid-path reference the
    rotation vector has no 2*pi jumps."""
    demos = [_demo_with_orientation(_yaw_sweep(-178.0 - 4.0 * k, wobble=0.5, seed=k))
             for k in range(5)]
    ref = reference_orientation(demos)
    for d in demos:
        smooth = np.linalg.norm(np.diff(to_rotation_vectors(d.orientation, ref), axis=0), axis=1).max()
        assert smooth < 0.2  # no jumps
        assert np.degrees(max_angle_from_reference(d.orientation, ref)) < 110.0


def test_a_turn_past_180_degrees_from_the_start_does_not_wrap():
    demos = [_demo_with_orientation(_yaw_sweep(-195.0)) for _ in range(3)]
    ref = reference_orientation(demos)
    rv = to_rotation_vectors(demos[0].orientation, ref)
    assert np.linalg.norm(np.diff(rv, axis=0), axis=1).max() < 0.1
    start_based = demos[0].orientation[0]
    assert np.linalg.norm(np.diff(to_rotation_vectors(demos[0].orientation, start_based), axis=0), axis=1).max() > 3.0


def test_reference_stays_on_the_demonstrated_side_of_a_180_degree_turn():
    """Start and end are 180 degrees apart, so 'the middle' is ambiguous
    (+90 or -90 about z); the demonstrated path decides."""
    demos = [_demo_with_orientation(_yaw_sweep(-180.0)) for _ in range(3)]
    ref = reference_orientation(demos)
    assert (ref.inv() * Rotation.from_euler("z", -90, degrees=True)).magnitude() < np.radians(2.0)
