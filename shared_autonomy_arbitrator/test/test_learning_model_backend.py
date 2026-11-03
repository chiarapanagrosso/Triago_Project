"""Stage 9: an arm configured with a prodmp_learning model gets its tables
from that model, through the arbitrator's unchanged install path."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from shared_autonomy_arbitrator.arbitrator_node import SharedAutonomyArbitrator

pytest.importorskip("prodmp_learning")
from prodmp_learning.learning import model_io  # noqa: E402

N_BASIS = 8


def _write_model(directory, arm="right"):
    rng = np.random.default_rng(0)
    block = N_BASIS + 1
    mu = np.zeros(6 * block)
    goals = np.array([0.6, 0.0, 0.9, -0.9, 0.1, 0.4])
    for d in range(6):
        mu[d * block:(d + 1) * block - 1] = rng.normal(0, 0.05, N_BASIS)
        mu[d * block + N_BASIS] = goals[d]
    a = rng.normal(0, 1, (6 * block, 6 * block))
    sigma = 1e-4 * (a @ a.T) / (6 * block)
    reference = Rotation.from_euler("z", -70, degrees=True)
    y0_d = np.array([0.36, -0.2, 0.74, 1.2, -0.3, 0.1])
    (directory / arm).mkdir()
    path = directory / arm / f"prodmp_learning_model_{arm}.npz"
    model_io.save_model(str(path), mu, sigma, reference, 3.0, 25.0, 3.0, N_BASIS,
                        "dba", "position", ["x.csv"], y0_d, ridge=1e-8, shrinkage=1e-6)
    return reference, goals


class _Node(SharedAutonomyArbitrator):
    def __init__(self, directory):
        self.learning_model_arms = ["right"]
        self.learning_model_dir = str(directory)
        self.learning_model_filename = "prodmp_learning_model"
        self.expected_trajectory_frame_by_arm = {"right": "base"}
        self._c_r_lin_min_default = self._c_r_ang_min_default = -10.0
        self._c_r_lin_max_default = self._c_r_ang_max_default = 10.0
        self.dt = 0.02
        self.settle_motion_tol_m = 1e-5
        self.alpha_s = 4.0
        self.core = MagicMock()  # must NOT be used for a learning model

    def __getattr__(self, name):
        mock = MagicMock()
        object.__setattr__(self, name, mock)
        return mock


def test_learning_arm_loads_with_the_reference_as_q0_nom(tmp_path):
    reference, goals = _write_model(tmp_path)
    node = _Node(tmp_path)

    ctx = node._load_model_for_arm("right")

    assert ctx.learning_model is not None and ctx.has_orientation
    np.testing.assert_allclose(Rotation.from_quat(ctx.q0_nom).as_matrix(), reference.as_matrix(), atol=1e-9)
    np.testing.assert_allclose(ctx.g_nom, goals[:3], atol=1e-9)
    np.testing.assert_allclose(ctx.g_ori_nom, goals[3:], atol=1e-9)
    np.testing.assert_allclose(ctx.y0_nom, [0.36, -0.2, 0.74], atol=1e-9)
    assert ctx.tau_avg == pytest.approx(3.0)


def test_missing_model_file_fails_loudly(tmp_path):
    node = _Node(tmp_path)
    with pytest.raises(FileNotFoundError):
        node._load_model_for_arm("right")


def test_tables_come_from_the_learning_model_not_the_old_core(tmp_path):
    _write_model(tmp_path)
    node = _Node(tmp_path)
    ctx = node._load_model_for_arm("right")
    msg = SimpleNamespace(
        start_position=[0.4, -0.15, 0.7], goal_position=[0.62, 0.04, 0.91],
        goal_orientation_rotvec=[-0.8, 0.2, 0.3], tau=3.0, has_orientation=True)

    tables = node._reconstruct_generalized_tables(ctx, msg)

    node.core.generalized_trajectory_distribution.assert_not_called()
    n = int(3.0 / 0.02) + 1
    assert tables.mu_pos.shape == (n, 3) and tables.sigma_pos.shape == (n, 3, 3)
    assert tables.mu_ori.shape == (n, 3) and tables.sigma_ori.shape == (n, 3, 3)
    np.testing.assert_allclose(tables.mu_pos[0], msg.start_position, atol=1e-9)
    np.testing.assert_array_equal(tables.mu_pos[-1], msg.goal_position)      # pinned exactly
    np.testing.assert_array_equal(tables.mu_ori[-1], msg.goal_orientation_rotvec)
    assert 2 <= tables.n_active <= n
    assert tables.tau == 3.0


def test_without_orientation_the_orientation_tables_are_absent(tmp_path):
    _write_model(tmp_path)
    node = _Node(tmp_path)
    ctx = node._load_model_for_arm("right")
    msg = SimpleNamespace(
        start_position=[0.4, -0.15, 0.7], goal_position=[0.62, 0.04, 0.91],
        goal_orientation_rotvec=[0.0, 0.0, 0.0], tau=3.0, has_orientation=False)
    tables = node._reconstruct_generalized_tables(ctx, msg)
    assert tables.mu_ori is None and tables.sigma_ori is None and not tables.has_orientation


def test_an_arm_not_listed_still_loads_the_old_format(tmp_path):
    node = _Node(tmp_path)
    node.learning_model_arms = []
    node.data_dir = str(tmp_path)
    node.output_filename = "prodmp_extracted_data"
    with pytest.raises(FileNotFoundError):   # goes down the old path, which looks for the old file
        node._load_model_for_arm("right")


@pytest.mark.parametrize("arm", ["left", "right"])  # shield_world receiver / rack_world receiver
def test_a_learning_receiver_arm_is_held_in_the_object_frame(tmp_path, arm):
    """The receiver's learned trajectory is generalized once and cached relative
    to the held object, so a moving object carries it along rigidly."""
    reference, _ = _write_model(tmp_path, arm=arm)
    node = _Node(tmp_path)
    node.learning_model_arms = [arm]
    node.expected_trajectory_frame_by_arm = {arm: "object"}
    node.auto_calibrate_cr_bounds = True
    node.cr_calibration_percentile = 0.0
    node.sigma_floor_m, node.sigma_floor_rad = 0.002, 0.0349
    node._publish_skill_ready = MagicMock()
    ctx = node._load_model_for_arm(arm)
    assert ctx.learning_model is not None and ctx.trajectory_frame == "object"

    anchor = Rotation.from_euler("z", 35, degrees=True)
    anchor_position = np.array([0.9, 0.1, 0.8])
    q = anchor.as_quat()
    msg = SimpleNamespace(
        start_position=[0.4, 0.2, 0.74], goal_position=[0.62, -0.08, 0.76],
        goal_orientation_rotvec=[-0.6, 0.1, 0.4], tau=3.0, has_orientation=True,
        anchor_id="blue_cylinder", candidate_id=2, generation_id=1,
        skill_name="left_handover_lateral_approach", preserve_arbitration_state=False,
        anchor_pose=SimpleNamespace(
            position=SimpleNamespace(x=anchor_position[0], y=anchor_position[1], z=anchor_position[2]),
            orientation=SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3])))
    tables = node._reconstruct_generalized_tables(ctx, msg)

    assert node._install_object_frame_tables(ctx, msg, tables)

    np.testing.assert_allclose(
        ctx.mu_t_object, anchor.inv().apply(tables.mu_pos - anchor_position), atol=1e-9)
    assert ctx.mu_t is None and ctx.sigma_t is None          # no base-frame copy is kept
    np.testing.assert_allclose(
        Rotation.from_quat(ctx.q0_object).as_matrix(),
        (anchor.inv() * reference).as_matrix(), atol=1e-9)
    np.testing.assert_allclose(ctx.mu_t_ori_object, tables.mu_ori)  # rotation vectors reused as is
    assert ctx.tables_ready and ctx.skill_ready and ctx.object_id == "blue_cylinder"
    assert ctx.c_r_lin_min < ctx.c_r_lin_max   # C_R calibrated from the object-frame covariance
    node._publish_skill_ready.assert_called_once_with(ctx)

    # The object moves 6 cm and turns 20 deg: the cached path follows without any rebuild.
    live = Rotation.from_euler("z", 55, degrees=True)
    live_position = anchor_position + np.array([0.06, 0.0, 0.0])
    path_now = live.apply(ctx.mu_t_object) + live_position
    np.testing.assert_allclose(path_now[0] - live_position, live.apply(ctx.mu_t_object[0]), atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(path_now, axis=0), axis=1),
        np.linalg.norm(np.diff(tables.mu_pos, axis=0), axis=1), atol=1e-9)  # rigid: shape unchanged
