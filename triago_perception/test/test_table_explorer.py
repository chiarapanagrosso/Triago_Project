from types import SimpleNamespace

import numpy as np

from triago_perception.next_best_view import TableBeliefEstimator, TableExplorerPlanner


def _surface(x=0.75, y=0.0, z=0.72, confidence=0.9, half_u=0.45, half_v=0.35):
    return SimpleNamespace(
        centroid=SimpleNamespace(x=x, y=y, z=z),
        surface_height_m=z,
        normal=SimpleNamespace(x=0.0, y=0.0, z=1.0),
        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        half_extent_u=half_u,
        half_extent_v=half_v,
        confidence=confidence,
    )


def test_table_belief_requires_repeated_consistent_observations():
    estimator = TableBeliefEstimator(minimum_observations=3)
    assert estimator.update([_surface()])
    assert not estimator.ready
    assert estimator.update([_surface(x=0.76)])
    assert not estimator.ready
    assert estimator.update([_surface(x=0.74)])
    assert estimator.ready
    belief = estimator.lock()
    assert np.linalg.norm(belief.center - np.array([0.75, 0.0, 0.72])) < 0.02


def test_table_belief_rejects_large_center_jump():
    estimator = TableBeliefEstimator(minimum_observations=2, maximum_center_jump_m=0.15)
    assert estimator.update([_surface()])
    assert not estimator.update([_surface(x=1.20)])
    assert not estimator.ready


def test_close_inspection_is_elevated_robot_side_and_looks_at_object_centroid():
    estimator = TableBeliefEstimator(minimum_observations=1)
    assert estimator.update([_surface()])
    table = estimator.lock()
    planner = TableExplorerPlanner(
        close_inspect_elevation_deg=35.0,
        close_inspect_min_standoff_m=0.45,
        close_inspect_max_standoff_m=0.70,
        close_inspect_overhang_margin_m=0.05,
        close_inspect_fov_margin_fraction=0.75,
    )
    centers = np.asarray(
        [[0.75, -0.20, 0.80], [0.80, 0.20, 0.82], [0.95, 0.05, 0.78]]
    )
    pose, focus, standoff = planner.close_inspect_view(
        centers,
        table.rotation[:, 2],
        camera_intrinsics=(600.0, 600.0, 1280, 720),
    )
    camera = pose[:3, 3]
    np.testing.assert_allclose(focus, np.mean(centers, axis=0))
    assert 0.45 <= standoff <= 0.70
    assert camera[0] < focus[0]
    assert camera[2] > focus[2]
    np.testing.assert_allclose(np.linalg.norm(camera - focus), standoff)
    target_direction = (focus - camera) / np.linalg.norm(focus - camera)
    assert np.dot(pose[:3, 2], target_direction) > 0.999


def test_close_inspection_uses_max_standoff_without_camera_info():
    planner = TableExplorerPlanner(
        close_inspect_min_standoff_m=0.45,
        close_inspect_max_standoff_m=0.70,
    )
    _, _, standoff = planner.close_inspect_view(
        [[0.8, -0.1, 0.8], [0.8, 0.1, 0.8]],
        [0.0, 0.0, 1.0],
    )
    assert standoff == 0.70


def test_close_inspection_accepts_one_object_as_cli_minimum():
    planner = TableExplorerPlanner()
    pose, focus, _ = planner.close_inspect_view(
        [[0.8, 0.1, 0.8]],
        [0.0, 0.0, 1.0],
    )
    np.testing.assert_allclose(focus, [0.8, 0.1, 0.8])
    assert pose[0, 3] < focus[0]


def test_ninety_degree_elevation_places_camera_directly_above_centroid():
    planner = TableExplorerPlanner(close_inspect_elevation_deg=90.0)
    pose, focus, _ = planner.close_inspect_view(
        [[0.7, -0.2, 0.8], [0.9, 0.2, 0.8]],
        [0.0, 0.0, 1.0],
    )
    np.testing.assert_allclose(pose[:2, 3], focus[:2], atol=1.0e-12)
    assert pose[2, 3] > focus[2]


def test_fixed_current_view_preserves_complete_reachable_transform():
    planner = TableExplorerPlanner()
    current = np.eye(4, dtype=float)
    current[:3, 3] = [0.42, -0.03, 1.18]
    current[:3, :3] = np.asarray(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )

    view = planner.fixed_current_view(current)

    np.testing.assert_allclose(view, current)
    assert view is not current
