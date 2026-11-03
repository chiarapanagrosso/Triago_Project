"""Stage 9: the reference generator can run on a prodmp_learning model."""
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("prodmp_learning")
from prodmp_learning.learning import model_io  # noqa: E402

from prodmp_processing.prodmp_reference_generator_with_arbitrator_phase import (  # noqa: E402
    ProDMPReferenceGeneratorWithArbitratorPhase)

N_BASIS = 8


def _write_model(path):
    rng = np.random.default_rng(1)
    block = N_BASIS + 1
    mu = np.zeros(6 * block)
    goals = np.array([0.6, 0.0, 0.9, -0.9, 0.1, 0.4])
    for d in range(6):
        mu[d * block:(d + 1) * block - 1] = rng.normal(0, 0.05, N_BASIS)
        mu[d * block + N_BASIS] = goals[d]
    a = rng.normal(0, 1, (6 * block, 6 * block))
    sigma = 1e-4 * (a @ a.T) / (6 * block)
    reference = Rotation.from_euler("z", -70, degrees=True)
    model_io.save_model(str(path), mu, sigma, reference, 3.0, 25.0, 3.0, N_BASIS, "dba", "position",
                        ["x.csv"], np.array([0.36, -0.2, 0.74, 1.2, -0.3, 0.1]),
                        ridge=1e-8, shrinkage=1e-6)
    return reference, goals


class _Generator(ProDMPReferenceGeneratorWithArbitratorPhase):
    def __init__(self):                          # no ROS: attributes set by the tests
        self.learning_model = None
        self._rgb = (1.0, 0.5, 0.1)
        self.rviz_sigma_scale = 2.0
        self.rviz_tube_samples = 10
        self.rviz_show_tube = True
        self.rviz_arrow_count = 6
        self.grasp_goal_source = 'scene_box'
        self._anchor_object_position = None
        self._anchor_object_orientation = None

    def get_clock(self):
        from builtin_interfaces.msg import Time
        clock = MagicMock()
        clock.now.return_value.to_msg.return_value = Time()
        return clock

    def __getattr__(self, name):
        mock = MagicMock()
        object.__setattr__(self, name, mock)
        return mock


def _ready(tmp_path):
    path = tmp_path / "prodmp_learning_model_right.npz"
    reference, goals = _write_model(path)
    node = _Generator()
    node.load_learning_model(str(path))
    node.start_pos = np.array([0.4, -0.15, 0.7])
    node.current_goal = np.array([0.62, 0.04, 0.91])
    node.current_g_ori = np.array([-0.8, 0.2, 0.3])
    node.tau = 3.0
    node.dt_val = 0.05
    node.settle_time = 0.0
    node.gamma = 1.0
    return node, reference, goals


def test_learning_model_is_exposed_through_the_old_attributes(tmp_path):
    node, reference, goals = _ready(tmp_path)
    assert node.learning_model is not None and node.has_orientation
    assert node.tau_avg == pytest.approx(3.0)
    np.testing.assert_allclose(node.g_nom, goals[:3])
    np.testing.assert_allclose(node.g_ori_nom, goals[3:])
    np.testing.assert_allclose(Rotation.from_quat(node.q0_nom).as_matrix(), reference.as_matrix(), atol=1e-9)


def test_missing_file_fails_loudly(tmp_path):
    node = _Generator()
    with pytest.raises(FileNotFoundError):
        node.load_learning_model(str(tmp_path / "nope.npz"))


def test_static_markers_are_built_from_the_learning_model_without_the_old_core(tmp_path):
    node, _, _ = _ready(tmp_path)
    node._build_static_markers()

    node.core.rollout.assert_not_called()
    node.core.trajectory_distribution.assert_not_called()
    assert len(node._static_markers) > 5
    np.testing.assert_allclose(node._rviz_pos_plan[0], node.start_pos, atol=1e-9)
    assert node._rviz_quat_plan.shape == (len(node._rviz_pos_plan), 4)


def test_tube_hidden_and_arrows_thinned(tmp_path):
    node, _, _ = _ready(tmp_path)
    node.rviz_show_tube = False
    made = []
    original = node._marker
    node._marker = lambda marker_id, *args, **kwargs: (
        made.append(marker_id), original(marker_id, *args, **kwargs))[1]
    node._build_static_markers()

    assert [i for i in made if 10 <= i < 100] == []     # no tube spheres
    assert node._plan_tube_idxs is None
    assert len([i for i in made if i >= 100]) <= 6      # arrows


def test_the_clock_driven_rollout_is_skipped_for_a_learning_model(tmp_path):
    node, _, _ = _ready(tmp_path)
    node.initialized = True
    node.publish_rviz = False
    node.timer_callback()
    node.core.basis.assert_not_called()


def test_the_rviz_plan_is_still_republished_for_a_learning_model(tmp_path):
    node, _, _ = _ready(tmp_path)
    node.initialized = True
    node.publish_rviz = True
    node.rviz_rate_hz = 20.0
    node._marker_tick = 0
    node._build_static_markers()
    node.rviz_pub = MagicMock()
    for _ in range(int(round((1.0 / 20.0) / node.dt_val))):
        node.timer_callback()
    assert node.rviz_pub.publish.call_count == 1
    published = node.rviz_pub.publish.call_args.args[0]
    assert len(published.markers) > 5


def test_a_learning_model_keeps_its_own_goal_orientation(tmp_path):
    node, _, _ = _ready(tmp_path)
    node.grasp_goal_use_orientation = True
    assert node._use_resolved_goal_orientation() is False
    node.learning_model = None            # the old backend still takes the solver's orientation
    assert node._use_resolved_goal_orientation() is True
    node.grasp_goal_use_orientation = False
    assert node._use_resolved_goal_orientation() is False


def test_the_goal_is_the_pose_where_grasp_ready_is_declared(tmp_path):
    node, _, _ = _ready(tmp_path)
    node.grasp_goal_pregrasp_height_offset = 0.05
    raised = node._raised_pregrasp(np.array([0.8, 0.0, 0.845]))
    np.testing.assert_allclose(raised, [0.8, 0.0, 0.895])
    node.grasp_goal_pregrasp_height_offset = 0.0     # parameter default: no lift
    np.testing.assert_allclose(node._raised_pregrasp(np.array([0.8, 0.0, 0.845])), [0.8, 0.0, 0.845])
