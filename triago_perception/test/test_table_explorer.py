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


def test_table_views_stay_on_robot_side_and_clear_table_footprint():
    estimator = TableBeliefEstimator(minimum_observations=1)
    assert estimator.update([_surface()])
    table = estimator.lock()
    planner = TableExplorerPlanner(
        [0.0, 24.0, -24.0],
        table_edge_clearance_m=0.12,
        camera_standoff_m=0.30,
        camera_height_above_table_m=0.42,
        minimum_camera_table_distance_m=0.65,
        maximum_camera_table_distance_m=1.10,
    )
    views = planner.plan(table)
    assert len(views) == 3
    for pose in views:
        camera = pose[:3, 3]
        # The table is in front of the base, so robot-side cameras must remain
        # closer to the base than the table centre.
        assert camera[0] < table.center[0]
        assert camera[2] > table.center[2] + 0.35
        horizontal_distance = np.linalg.norm(camera[:2] - table.center[:2])
        assert 0.65 <= horizontal_distance <= 1.10
        optical_z = pose[:3, 2]
        target_direction = table.center + np.array([0.0, 0.0, 0.08]) - camera
        target_direction /= np.linalg.norm(target_direction)
        assert np.dot(optical_z, target_direction) > 0.999
