"""Unit tests for disconnected coplanar support-surface selection."""

import numpy as np
import pytest

from triago_perception.table_components import (
    connected_components_2d,
    point_inside_footprint,
    select_surface_component,
)


def _rectangular_patch(
    center_x: float,
    center_y: float,
    length: float,
    width: float,
    spacing: float = 0.02,
) -> np.ndarray:
    """Create a dense horizontal tabletop patch at z=0.75 m."""

    xs = np.arange(
        center_x - 0.5 * length,
        center_x + 0.5 * length + 1.0e-9,
        spacing,
    )
    ys = np.arange(
        center_y - 0.5 * width,
        center_y + 0.5 * width + 1.0e-9,
        spacing,
    )
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack(
        (
            grid_x.ravel(),
            grid_y.ravel(),
            np.full(grid_x.size, 0.75),
        )
    )


def test_connected_components_split_a_wide_coplanar_gap():
    main_table = _rectangular_patch(0.0, 0.0, 1.0, 0.6)
    side_table = _rectangular_patch(-1.5, 0.0, 0.8, 0.5)

    components = connected_components_2d(
        np.vstack((main_table, side_table))[:, :2],
        distance_threshold_m=0.05,
    )

    assert len(components) == 2
    assert sorted(component.size for component in components) == sorted(
        [main_table.shape[0], side_table.shape[0]]
    )


def test_initial_selection_uses_largest_valid_component():
    main_table = _rectangular_patch(0.0, 0.0, 1.0, 0.6)
    side_table = _rectangular_patch(-1.5, 0.0, 0.7, 0.4)

    result = select_surface_component(
        np.vstack((main_table, side_table)),
        plane_origin=(0.0, 0.0, 0.75),
        plane_normal=(0.0, 0.0, 1.0),
        reference_u=(1.0, 0.0, 0.0),
        cluster_tolerance_m=0.05,
        min_points=100,
        min_area_m2=0.08,
    )

    assert result.valid_component_count == 2
    assert result.selection_reason == "largest_valid_component"
    assert result.selected.point_count == main_table.shape[0]
    assert result.selected.center_xyz == pytest.approx((0.0, 0.0, 0.75), abs=0.02)


def test_temporal_selection_keeps_previous_component_even_when_smaller():
    main_table = _rectangular_patch(0.0, 0.0, 1.0, 0.6)
    side_table = _rectangular_patch(-1.5, 0.0, 0.7, 0.4)

    result = select_surface_component(
        np.vstack((main_table, side_table)),
        plane_origin=(0.0, 0.0, 0.75),
        plane_normal=(0.0, 0.0, 1.0),
        reference_u=(1.0, 0.0, 0.0),
        cluster_tolerance_m=0.05,
        min_points=100,
        min_area_m2=0.08,
        previous_center_xyz=(-1.5, 0.0, 0.75),
        max_center_jump_m=0.30,
    )

    assert result.selection_reason == "temporal_continuity"
    assert result.selected.center_xyz == pytest.approx((-1.5, 0.0, 0.75), abs=0.02)


def test_tiny_coplanar_patch_is_rejected_by_component_gates():
    main_table = _rectangular_patch(0.0, 0.0, 1.0, 0.6)
    tiny_patch = _rectangular_patch(-1.5, 0.0, 0.1, 0.1)

    result = select_surface_component(
        np.vstack((main_table, tiny_patch)),
        plane_origin=(0.0, 0.0, 0.75),
        plane_normal=(0.0, 0.0, 1.0),
        cluster_tolerance_m=0.05,
        min_points=100,
        min_area_m2=0.08,
    )

    assert result.valid_component_count == 1
    assert result.selected.point_count == main_table.shape[0]


def test_selected_component_does_not_include_neighbour_table_points():
    main_table = _rectangular_patch(0.0, 0.0, 1.0, 0.6)
    side_table = _rectangular_patch(-1.5, 0.0, 0.8, 0.5)

    result = select_surface_component(
        np.vstack((main_table, side_table)),
        plane_origin=(0.0, 0.0, 0.75),
        plane_normal=(0.0, 0.0, 1.0),
        cluster_tolerance_m=0.05,
        min_points=100,
        min_area_m2=0.08,
    )

    assert np.min(result.selected.points_xyz[:, 0]) > -0.6
    assert np.max(result.selected.points_xyz[:, 0]) < 0.6


def test_point_inside_oriented_footprint_respects_margin():
    assert point_inside_footprint(
        point_xyz=(0.51, 0.0, 0.90),
        center_xyz=(0.0, 0.0, 0.75),
        axis_u=(1.0, 0.0, 0.0),
        axis_v=(0.0, 1.0, 0.0),
        half_extent_u=0.50,
        half_extent_v=0.30,
        margin_m=0.02,
    )
    assert not point_inside_footprint(
        point_xyz=(1.5, 0.0, 0.90),
        center_xyz=(0.0, 0.0, 0.75),
        axis_u=(1.0, 0.0, 0.0),
        axis_v=(0.0, 1.0, 0.0),
        half_extent_u=0.50,
        half_extent_v=0.30,
        margin_m=0.02,
    )
