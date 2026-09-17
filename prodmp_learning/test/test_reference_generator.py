"""Stage 8 checks, part 2: building a generalization specification from a
live position and a goal -- the ReferenceGenerator, no ROS involved."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from prodmp_learning.learning import model_io
from prodmp_learning.online.reference_generator import ReferenceGenerator


def _model(mean_duration=6.0):
    reference = Rotation.from_euler("xyz", [5, -10, 15], degrees=True)
    return model_io.Model(
        format_version=model_io.FORMAT_VERSION, mu=np.zeros(6 * 26), sigma=np.eye(6 * 26),
        reference=reference, mean_duration=mean_duration, alpha=25.0, alpha_x=3.0, n_basis=25,
        align_method="normalization", fit_method="position", dof_labels=model_io.DOF_LABELS,
        demo_sources=("a.csv",), y0_d=np.zeros(6), ridge=1e-8, shrinkage=1e-6)


def test_spec_carries_the_live_position_and_goal_through_unchanged():
    gen = ReferenceGenerator(_model())
    spec = gen.spec_for(live_position=[0.4, 0.2, 0.7], goal_position=[0.6, 0.1, 0.75])
    assert np.array_equal(spec.start_position, [0.4, 0.2, 0.7])
    assert np.array_equal(spec.goal_position, [0.6, 0.1, 0.75])
    assert spec.has_orientation is False
    assert np.array_equal(spec.goal_orientation_rotvec, np.zeros(3))


def test_spec_tau_is_the_models_own_mean_duration():
    gen = ReferenceGenerator(_model(mean_duration=8.3))
    spec = gen.spec_for(live_position=[0, 0, 0], goal_position=[1, 0, 0])
    assert spec.tau == pytest.approx(8.3)


def test_spec_generation_id_increments_on_every_call():
    gen = ReferenceGenerator(_model())
    ids = [gen.spec_for(live_position=[0, 0, 0], goal_position=[1, 0, 0]).generation_id
           for _ in range(3)]
    assert ids == [1, 2, 3]


def test_spec_orientation_goal_is_expressed_relative_to_the_models_reference():
    """A goal orientation exactly equal to the model's own reference must
    round-trip to a zero rotation vector -- "no turn needed" -- and any
    other orientation must come back as the turn relative to that
    reference, not relative to the identity."""
    reference = Rotation.from_euler("xyz", [5, -10, 15], degrees=True)
    model = model_io.Model(
        format_version=model_io.FORMAT_VERSION, mu=np.zeros(6 * 26), sigma=np.eye(6 * 26),
        reference=reference, mean_duration=6.0, alpha=25.0, alpha_x=3.0, n_basis=25,
        align_method="normalization", fit_method="position", dof_labels=model_io.DOF_LABELS,
        demo_sources=("a.csv",), y0_d=np.zeros(6), ridge=1e-8, shrinkage=1e-6)
    gen = ReferenceGenerator(model)

    spec_same = gen.spec_for(live_position=[0, 0, 0], goal_position=[1, 0, 0],
                              goal_orientation=reference)
    assert spec_same.has_orientation is True
    assert np.abs(spec_same.goal_orientation_rotvec).max() < 1e-9

    turned = reference * Rotation.from_euler("y", 20, degrees=True)
    spec_turned = gen.spec_for(live_position=[0, 0, 0], goal_position=[1, 0, 0],
                                goal_orientation=turned)
    assert np.linalg.norm(spec_turned.goal_orientation_rotvec) == pytest.approx(
        np.radians(20), abs=1e-6)
