"""The reference generator on a learned model: loading, the RViz plan, and the
goal it resolves from a perceived pick."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from prodmp_processing.learning import model_io
from prodmp_processing.prodmp_reference_generator_with_arbitrator_phase import (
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
    model_io.save_model(str(path), mu, sigma, reference, 3.0, 25.0, 3.0, N_BASIS,
                        ["x.csv"], np.array([0.36, -0.2, 0.74, 1.2, -0.3, 0.1]),
                        ridge=1e-8, shrinkage=1e-6)
    return reference, goals


class _Generator(ProDMPReferenceGeneratorWithArbitratorPhase):
    def __init__(self):                          # no ROS: attributes set by the tests
        self.model = None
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
    path = tmp_path / "prodmp_model_right.npz"
    reference, goals = _write_model(path)
    node = _Generator()
    node.load_model(str(path))
    node.start_pos = np.array([0.4, -0.15, 0.7])
    node.current_goal = np.array([0.62, 0.04, 0.91])
    node.current_g_ori = np.array([-0.8, 0.2, 0.3])
    node.tau = 3.0
    node.dt_val = 0.05
    node.gamma = 1.0
    return node, reference, goals


def test_the_model_is_loaded_with_its_demonstrated_start_and_goal(tmp_path):
    node, reference, goals = _ready(tmp_path)
    assert node.model is not None and node.has_orientation
    assert node.tau_avg == pytest.approx(3.0)
    np.testing.assert_allclose(node.g_nom, goals[:3])
    np.testing.assert_allclose(node.g_ori_nom, goals[3:])
    np.testing.assert_allclose(Rotation.from_quat(node.q0_nom).as_matrix(), reference.as_matrix(), atol=1e-9)


def test_missing_file_fails_loudly(tmp_path):
    node = _Generator()
    with pytest.raises(FileNotFoundError):
        node.load_model(str(tmp_path / "nope.npz"))


def test_static_markers_are_built_from_the_model(tmp_path):
    node, _, _ = _ready(tmp_path)
    node._build_static_markers()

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


def test_the_rviz_plan_is_republished_by_the_timer(tmp_path):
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


def test_a_pick_goal_keeps_the_models_own_goal_orientation(tmp_path):
    """The solver's pre-grasp sets the goal POSITION only."""
    node, _, _ = _ready(tmp_path)
    node.initialized = False
    node.grasp_goal_enabled = True
    node.grasp_goal_object_id = 'black_box'
    node.use_nominal_goal = True
    node.goal_position_param = np.zeros(3)
    node.goal_orientation_param = np.zeros(4)
    node.temporal_scaling_with_gamma = False
    node.publish_rviz = False
    node._publish_generalization = MagicMock()
    node._ee_field = 'ee_pose_right'
    pregrasp_position = np.array([0.7, -0.1, 0.85])
    solver_orientation = Rotation.from_euler('x', 180, degrees=True).as_quat()
    node._resolve_grasp_goal_pose = lambda *_: (
        pregrasp_position, solver_orientation, pregrasp_position + [0.1, 0.0, 0.0], 0)
    pose = SimpleNamespace(position=SimpleNamespace(x=0.4, y=-0.15, z=0.7),
                           orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))

    node.ee_callback(SimpleNamespace(ee_pose_right=pose))

    assert node.initialized
    np.testing.assert_allclose(node.current_goal, pregrasp_position)
    np.testing.assert_allclose(node.current_g_ori, node.g_ori_nom)
    node._publish_generalization.assert_called_once()


def test_the_goal_is_the_pose_where_grasp_ready_is_declared(tmp_path):
    node, _, _ = _ready(tmp_path)
    node.grasp_goal_pregrasp_height_offset = 0.05
    raised = node._raised_pregrasp(np.array([0.8, 0.0, 0.845]))
    np.testing.assert_allclose(raised, [0.8, 0.0, 0.895])
    node.grasp_goal_pregrasp_height_offset = 0.0     # parameter default: no lift
    np.testing.assert_allclose(node._raised_pregrasp(np.array([0.8, 0.0, 0.845])), [0.8, 0.0, 0.845])
