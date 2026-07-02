# Copyright 2024 TRIAGo.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for :class:`triago_teleop_arms.workspace_limiter.WorkspaceRegion`.

Covers the geometry of the shell-intersect-box reachable region -- containment,
nearest-point projection, outward normals, and the signed margin -- across
interior, exterior, box-only, shell-only (inner/outer) and combined-violation
cases, plus the three constructor validation errors required by Requirement 2.5.

Validates: Requirements 2.1, 2.5
"""

import numpy as np
import pytest

from triago_teleop_arms.workspace_limiter import WorkspaceRegion


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
def _shell_region():
    """Region where the box is huge, so the spherical shell is the only active
    constraint (center at origin, reach in [0.2, 1.0])."""
    return WorkspaceRegion(
        center=[0.0, 0.0, 0.0],
        reach_min_m=0.2,
        reach_max_m=1.0,
        box_min=[-5.0, -5.0, -5.0],
        box_max=[5.0, 5.0, 5.0],
    )


def _box_region():
    """Region where the shell is huge, so the axis-aligned box is the only
    active constraint (unit cube centred at origin)."""
    return WorkspaceRegion(
        center=[0.0, 0.0, 0.0],
        reach_min_m=0.0,
        reach_max_m=10.0,
        box_min=[-1.0, -1.0, -1.0],
        box_max=[1.0, 1.0, 1.0],
    )


def _combined_region():
    """Region where both the shell and the box can be active."""
    return WorkspaceRegion(
        center=[0.0, 0.0, 0.0],
        reach_min_m=0.2,
        reach_max_m=1.0,
        box_min=[-1.0, -1.0, -1.0],
        box_max=[1.0, 1.0, 1.0],
    )


# --------------------------------------------------------------------------- #
# Interior behaviour
# --------------------------------------------------------------------------- #
def test_interior_point_is_contained():
    region = _shell_region()
    p = np.array([0.5, 0.0, 0.0])
    assert region.contains(p)


def test_interior_point_unchanged_by_project():
    region = _combined_region()
    p = np.array([0.4, 0.3, 0.1])
    assert region.contains(p)
    projected = region.project(p)
    np.testing.assert_allclose(projected, p, atol=1e-12)


def test_interior_point_has_positive_signed_margin():
    region = _shell_region()
    p = np.array([0.5, 0.0, 0.0])
    assert region.signed_margin(p) > 0.0


# --------------------------------------------------------------------------- #
# Exterior points land inside after projection
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    'region_factory,point',
    [
        (_shell_region, np.array([2.0, 0.0, 0.0])),     # outer shell
        (_shell_region, np.array([0.05, 0.0, 0.0])),    # inner shell
        (_box_region, np.array([2.0, 0.0, 0.0])),       # box face
        (_combined_region, np.array([2.0, 2.0, 0.0])),  # box + shell corner
    ],
)
def test_exterior_point_projects_inside(region_factory, point):
    region = region_factory()
    assert not region.contains(point)
    projected = region.project(point)
    assert region.contains(projected)


# --------------------------------------------------------------------------- #
# Box-only violation
# --------------------------------------------------------------------------- #
def test_box_only_violation_projects_onto_face():
    region = _box_region()
    p = np.array([2.0, 0.0, 0.0])   # outside +x box face, well inside shell
    projected = region.project(p)
    np.testing.assert_allclose(projected, [1.0, 0.0, 0.0], atol=1e-9)
    assert region.contains(projected)


# --------------------------------------------------------------------------- #
# Shell-only violation (outer and inner)
# --------------------------------------------------------------------------- #
def test_shell_only_outer_violation_projects_onto_outer_shell():
    region = _shell_region()
    p = np.array([2.0, 0.0, 0.0])   # r = 2.0 > reach_max = 1.0
    projected = region.project(p)
    np.testing.assert_allclose(projected, [1.0, 0.0, 0.0], atol=1e-9)
    assert abs(np.linalg.norm(projected) - region.reach_max_m) < 1e-9


def test_shell_only_inner_violation_projects_onto_inner_shell():
    region = _shell_region()
    p = np.array([0.05, 0.0, 0.0])  # r = 0.05 < reach_min = 0.2
    projected = region.project(p)
    np.testing.assert_allclose(projected, [0.2, 0.0, 0.0], atol=1e-9)
    assert abs(np.linalg.norm(projected) - region.reach_min_m) < 1e-9


# --------------------------------------------------------------------------- #
# Combined violation (both box and shell active)
# --------------------------------------------------------------------------- #
def test_combined_violation_projects_inside_region():
    region = _combined_region()
    p = np.array([2.0, 2.0, 0.0])   # outside box AND outside outer shell
    projected = region.project(p)
    assert region.contains(projected)
    # After box clip to (1, 1, 0) the radius is sqrt(2) > reach_max, so the
    # radial pull dominates and the result sits on the outer shell.
    assert np.linalg.norm(projected) <= region.reach_max_m + 1e-9


# --------------------------------------------------------------------------- #
# Outward normal on each face / shell
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    'contact,expected',
    [
        (np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        (np.array([-1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, -1.0, 0.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, -1.0])),
    ],
)
def test_outward_normal_on_box_faces(contact, expected):
    region = _box_region()
    normal = region.outward_normal(contact)
    np.testing.assert_allclose(normal, expected, atol=1e-9)


def test_outward_normal_on_outer_shell_is_radial():
    region = _shell_region()
    contact = np.array([1.0, 0.0, 0.0])   # on the outer shell along +x
    normal = region.outward_normal(contact)
    np.testing.assert_allclose(normal, [1.0, 0.0, 0.0], atol=1e-9)


def test_outward_normal_on_inner_shell_points_toward_center():
    region = _shell_region()
    contact = np.array([0.2, 0.0, 0.0])   # on the inner shell along +x
    normal = region.outward_normal(contact)
    # The reachable set lies outside the inner sphere, so the outward normal of
    # the inner-shell constraint points inward (toward the shoulder centre).
    np.testing.assert_allclose(normal, [-1.0, 0.0, 0.0], atol=1e-9)


def test_outward_normal_is_unit_length():
    region = _combined_region()
    for contact in (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.2, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ):
        normal = region.outward_normal(contact)
        assert abs(np.linalg.norm(normal) - 1.0) < 1e-9


# --------------------------------------------------------------------------- #
# Signed margin sign
# --------------------------------------------------------------------------- #
def test_signed_margin_sign_interior_boundary_exterior():
    region = _shell_region()
    interior = np.array([0.5, 0.0, 0.0])
    boundary = np.array([1.0, 0.0, 0.0])   # on the outer shell
    exterior = np.array([2.0, 0.0, 0.0])   # outside the outer shell
    assert region.signed_margin(interior) > 0.0
    assert abs(region.signed_margin(boundary)) < 1e-9
    assert region.signed_margin(exterior) < 0.0


def test_signed_margin_negative_for_box_violation():
    region = _box_region()
    outside_box = np.array([1.5, 0.0, 0.0])
    assert region.signed_margin(outside_box) < 0.0


# --------------------------------------------------------------------------- #
# Constructor validation errors (Requirement 2.5)
# --------------------------------------------------------------------------- #
def test_constructor_rejects_reach_min_not_less_than_max():
    with pytest.raises(ValueError):
        WorkspaceRegion(
            center=[0.0, 0.0, 0.0],
            reach_min_m=1.0,
            reach_max_m=1.0,   # not strictly greater than reach_min_m
            box_min=[-1.0, -1.0, -1.0],
            box_max=[1.0, 1.0, 1.0],
        )


def test_constructor_rejects_no_positive_reach():
    with pytest.raises(ValueError):
        WorkspaceRegion(
            center=[0.0, 0.0, 0.0],
            reach_min_m=-2.0,
            reach_max_m=-1.0,   # min < max holds, but neither reach is positive
            box_min=[-1.0, -1.0, -1.0],
            box_max=[1.0, 1.0, 1.0],
        )


def test_constructor_rejects_box_min_exceeding_box_max():
    with pytest.raises(ValueError):
        WorkspaceRegion(
            center=[0.0, 0.0, 0.0],
            reach_min_m=0.2,
            reach_max_m=1.0,
            box_min=[0.0, 0.0, 0.0],
            box_max=[1.0, -1.0, 1.0],   # box_max[1] < box_min[1]
        )
