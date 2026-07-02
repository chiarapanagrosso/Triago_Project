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

"""Property-based tests for the ``WorkspaceRegion`` nearest-point projection.

These tests exercise the three geometric correctness properties from the design
document over randomly generated points:

* **P1 -- Containment.** ``region.contains(region.project(p))`` for every point
  ``p`` (design Correctness Property 1: every clamped reference is inside the
  region). Validates: Requirements 1.2, 1.3
* **P2 -- Identity inside.** ``region.project(p) == p`` for every point ``p`` that
  is strictly inside the region (design Correctness Property 2). Validates:
  Requirements 1.3
* **P3 -- Idempotence.** ``region.project(region.project(p)) == region.project(p)``
  within numeric tolerance (design Correctness Property 3). Validates:
  Requirements 1.2

The random points are drawn over a range wide enough to cover interior points,
exterior points, box-only violations, and shell-only (inner/outer) violations.

The regions under test satisfy the design's stated modelling assumption that the
trimming box is configured generously so that the spherical shell is the dominant
active constraint (or, conversely, a shell large enough that the box dominates).
The rare box-face-cuts-the-shell corner case documented in the design is handled
one layer up in ``WorkspaceLimiter`` (fallback to the last certified-interior
point) and is intentionally out of scope for the pure-geometry projection here.

Validates: Requirements 1.2, 1.3
"""

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from triago_teleop_arms.workspace_limiter import WorkspaceRegion


# --------------------------------------------------------------------------- #
# Regions under test
# --------------------------------------------------------------------------- #
# Each region keeps the box generous relative to the active shell (or the shell
# generous relative to the box) so the nearest-point projection is well-defined
# and the box never cuts the shell into the degenerate corner handled elsewhere.
def _regions():
    return [
        # Shell-only active (huge box): inner/outer shell violations dominate.
        WorkspaceRegion(
            center=[0.0, 0.0, 0.0],
            reach_min_m=0.2,
            reach_max_m=1.0,
            box_min=[-5.0, -5.0, -5.0],
            box_max=[5.0, 5.0, 5.0],
        ),
        # Box-only active (huge shell): axis-aligned box violations dominate.
        WorkspaceRegion(
            center=[0.0, 0.0, 0.0],
            reach_min_m=0.0,
            reach_max_m=10.0,
            box_min=[-1.0, -1.0, -1.0],
            box_max=[1.0, 1.0, 1.0],
        ),
        # Combined, origin-centred: both shell and box can be the active limit.
        WorkspaceRegion(
            center=[0.0, 0.0, 0.0],
            reach_min_m=0.2,
            reach_max_m=1.0,
            box_min=[-1.0, -1.0, -1.0],
            box_max=[1.0, 1.0, 1.0],
        ),
        # Combined, offset centre: guards against origin-only assumptions.
        WorkspaceRegion(
            center=[0.3, -0.2, 0.1],
            reach_min_m=0.2,
            reach_max_m=0.9,
            box_min=[-1.0, -1.0, -1.0],
            box_max=[1.0, 1.0, 1.0],
        ),
    ]


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #
# A finite coordinate spanning roughly [-3, 3] around the regions above, so the
# generated points cover interior, exterior, box-only and shell-only violations.
_coord = st.floats(
    min_value=-3.0,
    max_value=3.0,
    allow_nan=False,
    allow_infinity=False,
    width=64,
)

_points = st.builds(
    lambda x, y, z: np.array([x, y, z], dtype=float),
    _coord, _coord, _coord,
)

# A unit-ish direction plus a fraction, used to construct strictly-interior
# points for the identity property (see ``_interior_point``).
_directions = st.builds(
    lambda x, y, z: np.array([x, y, z], dtype=float),
    st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
    st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
    st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
)
_fractions = st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False)


def _interior_point(region, direction, frac):
    """Construct a strictly-interior point of ``region`` along ``direction``.

    Returns ``None`` when the chosen direction admits no strictly-interior
    radius (e.g. it exits the box before clearing the inner shell); the caller
    uses ``assume`` to discard those draws.
    """
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return None
    u = direction / norm

    # Distance from the centre to the first box face along +u (>0).
    t_box = np.inf
    for i in range(3):
        if u[i] > 1e-12:
            t_box = min(t_box, (region.box_max[i] - region.center[i]) / u[i])
        elif u[i] < -1e-12:
            t_box = min(t_box, (region.box_min[i] - region.center[i]) / u[i])
    if not np.isfinite(t_box) or t_box <= 0.0:
        return None

    # Keep a margin off every boundary so the point is *strictly* interior.
    margin = 10.0 * max(region.contains_tol, 1e-9)
    r_lo = region.reach_min_m + margin
    r_hi = min(region.reach_max_m, t_box) - margin
    if r_hi <= r_lo:
        return None

    r = r_lo + frac * (r_hi - r_lo)
    return region.center + r * u


# --------------------------------------------------------------------------- #
# P1 -- Containment: contains(project(p)) for all p
# --------------------------------------------------------------------------- #
@settings(max_examples=400)
@given(p=_points)
def test_property_p1_projection_is_contained(p):
    """P1: projecting any point yields a point inside the region.

    Validates: Requirements 1.2, 1.3
    """
    for region in _regions():
        projected = region.project(p)
        assert region.contains(projected), (
            f'project({p.tolist()}) -> {projected.tolist()} '
            f'is not contained in the region (center={region.center.tolist()}, '
            f'reach=[{region.reach_min_m}, {region.reach_max_m}])'
        )


# --------------------------------------------------------------------------- #
# P2 -- Identity inside: project(p) == p for interior p
# --------------------------------------------------------------------------- #
@settings(max_examples=400)
@given(direction=_directions, frac=_fractions, region_index=st.integers(0, 3))
def test_property_p2_identity_for_interior_points(direction, frac, region_index):
    """P2: strictly-interior points are returned unchanged by project.

    Validates: Requirements 1.3
    """
    region = _regions()[region_index]
    p = _interior_point(region, direction, frac)
    assume(p is not None)
    # Sanity: the constructed point really is inside the region.
    assume(region.contains(p))

    projected = region.project(p)
    np.testing.assert_allclose(
        projected, p, atol=max(region.contains_tol, 1e-9),
        err_msg=f'interior point {p.tolist()} was modified by project',
    )


# --------------------------------------------------------------------------- #
# P3 -- Idempotence: project(project(p)) == project(p)
# --------------------------------------------------------------------------- #
@settings(max_examples=400)
@given(p=_points)
def test_property_p3_idempotence(p):
    """P3: applying project twice equals applying it once (within tolerance).

    Validates: Requirements 1.2
    """
    for region in _regions():
        once = region.project(p)
        twice = region.project(once)
        np.testing.assert_allclose(
            twice, once, atol=max(region.contains_tol, 1e-9),
            err_msg=(
                f'project is not idempotent for p={p.tolist()}: '
                f'once={once.tolist()} twice={twice.tolist()}'
            ),
        )
