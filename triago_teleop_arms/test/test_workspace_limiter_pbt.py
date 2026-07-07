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

"""Property-based tests for the ``WorkspaceLimiter`` clamp behaviour.

These tests exercise two of the design document's clamp-level correctness
properties over randomly generated, ``p_last``-consistent candidate steps and
random velocities, across regions covering interior and exterior candidates:

* **P4 -- No added motion.**
  ``||project(p_candidate) - p_last|| <= ||p_candidate - p_last||``.
  Clamping the reference back into the workspace must never lengthen the step the
  operator actually commanded: the published (clamped) step is never longer than
  the free (unclamped) step. Validates: Requirements 3.1, 3.3

* **P5 -- Anti-windup.** After a clamp the published twist has a non-positive
  component along the outward boundary normal: ``dot(v_published, n) <= 0``. The
  reference therefore never keeps pushing "into" the boundary, so motion resumes
  immediately when the operator pulls back. Validates: Requirements 3.1, 3.3

Property-domain scope for P4 (convex boundaries only)
-----------------------------------------------------
P4 ("no added motion") is a *non-expansiveness* statement about the nearest-point
projection. Non-expansiveness is a theorem of convex analysis: it is guaranteed
**only when the target set is convex**. The workspace region is the intersection
of an axis-aligned box, an outer reach shell, and -- crucially -- a shoulder-centred
inner *keep-out* sphere (``reach_min_m``). That inner keep-out carves a spherical
hole out of the region, making the region **non-convex** near the inner shell.

At the concave inner shell the nearest reachable point is **not** a non-expansive
map: two candidates that straddle the torso keep-out sphere can be projected onto
inner-shell points that are farther apart than the candidates themselves, so
``||project(p) - p_last||`` can legitimately exceed ``||p - p_last||``. This is a
**mathematical property-domain limitation of P4 on a non-convex set, not a code
defect** -- ``WorkspaceRegion.project`` still returns the true nearest reachable
point, which is exactly what we want for clamping the reference. For that reason
P4 is deliberately scoped, per the approved design decision, to the **convex
boundaries only**: the outer reach shell and the axis-aligned box, where
non-expansiveness is guaranteed and where anti-windup actually matters. The P4
inequality itself is left completely unweakened; only the *set of boundaries it is
asserted against* is restricted, by generating over regions with
``reach_min_m == 0`` (no inner keep-out hole -> the region is a convex
ball-cap-∩-box) so the inner shell is never the active clamped boundary.

P5 ("anti-windup") holds on **every** boundary -- convex or concave, interior or
exterior -- because removing the outward-normal velocity component is a pointwise
operation that does not depend on the set being convex. P5 is therefore left
**unrestricted** and continues to exercise the full region set, inner keep-out
shell included.

Methodology
-----------
Each example seeds a :class:`WorkspaceLimiter` with a strictly-interior
``p_last`` and then drives it exactly as the control loop does, forming the
candidate as ``p_candidate = p_last + v * dt`` (design Algorithm 1 precondition).
The limiter is given a deterministic injectable ``FakeClock`` so no wall-clock
timing enters the properties.

The candidate step magnitude is bounded by the choice of ``dt`` and the velocity
range so that a single tick cannot leap across the workspace in one step. This
mirrors the physical reality of a 100 Hz reference integrator driven by bounded
operator velocity: per-tick steps are at most a few centimetres. The
degenerate box-face-cuts-the-shell corner is handled by the limiter's
last-interior fallback (covered in the unit tests).

Validates: Requirements 3.1, 3.3
"""

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from triago_teleop_arms.workspace_limiter import WorkspaceLimiter, WorkspaceRegion


# --------------------------------------------------------------------------- #
# Test doubles
# --------------------------------------------------------------------------- #
class FakeClock:
    """Deterministic monotonic clock (seconds) for the debounce state machine."""

    def __init__(self, t0: float = 0.0) -> None:
        self.t = float(t0)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)


# Tuning shared by every limiter under test.
_PARAMS = {
    'enter_speed_threshold': 0.005,
    'min_interval_s': 0.30,
    'hysteresis_m': 0.01,
}

# Control-loop step: 50 Hz-ish tick used only to size the candidate step.
_DT = 0.02

# Numerical slack for the floating-point comparisons.
_TOL = 1e-6


# --------------------------------------------------------------------------- #
# Regions under test (interior/exterior coverage across shell + box)
# --------------------------------------------------------------------------- #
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
        # Box-only active (huge shell, no inner hole -> fully convex).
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
# Convex regions under test -- used ONLY by P4 (no inner keep-out shell)
# --------------------------------------------------------------------------- #
def _convex_regions():
    """Regions whose active boundaries are all convex (``reach_min_m == 0``).

    Dropping the inner keep-out shell removes the only non-convex feature of the
    workspace, so each region below is a convex set (a ball-cap intersected with
    an axis-aligned box). The nearest-point projection onto a convex set is
    non-expansive, so P4 ("no added motion") is guaranteed to hold and the only
    active clamped boundaries are the outer reach shell and the box faces. This
    realises the approved scoping decision for P4 without weakening the P4
    inequality itself -- it merely restricts the *set of boundaries* P4 is
    asserted against to the convex ones.
    """
    return [
        # Outer-shell-only active (huge box, no inner hole -> convex ball).
        WorkspaceRegion(
            center=[0.0, 0.0, 0.0],
            reach_min_m=0.0,
            reach_max_m=1.0,
            box_min=[-5.0, -5.0, -5.0],
            box_max=[5.0, 5.0, 5.0],
        ),
        # Box-only active (huge shell, no inner hole -> convex box).
        WorkspaceRegion(
            center=[0.0, 0.0, 0.0],
            reach_min_m=0.0,
            reach_max_m=10.0,
            box_min=[-1.0, -1.0, -1.0],
            box_max=[1.0, 1.0, 1.0],
        ),
        # Combined convex, origin-centred: outer shell and box can both clamp.
        WorkspaceRegion(
            center=[0.0, 0.0, 0.0],
            reach_min_m=0.0,
            reach_max_m=1.0,
            box_min=[-1.0, -1.0, -1.0],
            box_max=[1.0, 1.0, 1.0],
        ),
        # Combined convex, offset centre: guards against origin-only assumptions.
        WorkspaceRegion(
            center=[0.3, -0.2, 0.1],
            reach_min_m=0.0,
            reach_max_m=0.9,
            box_min=[-1.0, -1.0, -1.0],
            box_max=[1.0, 1.0, 1.0],
        ),
    ]
# --------------------------------------------------------------------------- #
# Velocity components bounded so |v| * _DT stays well below the smallest
# reach_min_m (0.2 m): max |v| ~= 6.93 m/s -> max step ~= 0.139 m < 0.2 m.
_vel_coord = st.floats(
    min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False, width=64,
)
_velocities = st.builds(
    lambda x, y, z: np.array([x, y, z], dtype=float),
    _vel_coord, _vel_coord, _vel_coord,
)

_directions = st.builds(
    lambda x, y, z: np.array([x, y, z], dtype=float),
    st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
    st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
    st.floats(-1.0, 1.0, allow_nan=False, allow_infinity=False),
)
_fractions = st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False)
_region_index = st.integers(min_value=0, max_value=3)
# P4 draws from the convex region set (same cardinality, all reach_min_m == 0).
_convex_region_index = st.integers(min_value=0, max_value=3)


def _interior_point(region, direction, frac):
    """Return a strictly-interior point of ``region`` along ``direction``.

    Returns ``None`` when the direction admits no strictly-interior radius; the
    caller discards those draws with ``assume``.
    """
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        return None
    u = direction / norm

    t_box = np.inf
    for i in range(3):
        if u[i] > 1e-12:
            t_box = min(t_box, (region.box_max[i] - region.center[i]) / u[i])
        elif u[i] < -1e-12:
            t_box = min(t_box, (region.box_min[i] - region.center[i]) / u[i])
    if not np.isfinite(t_box) or t_box <= 0.0:
        return None

    margin = 10.0 * max(region.contains_tol, 1e-9)
    r_lo = region.reach_min_m + margin
    r_hi = min(region.reach_max_m, t_box) - margin
    if r_hi <= r_lo:
        return None

    r = r_lo + frac * (r_hi - r_lo)
    return region.center + r * u


def _seeded_limiter(region, p_last, clock):
    """Build a limiter whose last-certified-interior point is ``p_last``."""
    limiter = WorkspaceLimiter('left', region, _PARAMS, clock=clock)
    limiter.seed(p_last)
    return limiter


# --------------------------------------------------------------------------- #
# P4 -- No added motion: clamped step is never longer than the free step
# --------------------------------------------------------------------------- #
@settings(max_examples=400, deadline=None)
@given(direction=_directions, frac=_fractions, v=_velocities,
       region_index=_convex_region_index)
def test_property_p4_clamp_never_adds_motion(direction, frac, v, region_index):
    """P4: ``||clamped - p_last|| <= ||candidate - p_last||`` for every step.

    Scoped to the **convex** boundaries (outer reach shell + axis-aligned box)
    by drawing from :func:`_convex_regions` (``reach_min_m == 0``, no inner
    keep-out hole). Non-expansiveness of the nearest-point projection -- and
    hence P4 -- is a theorem only for convex sets; the concave inner keep-out
    shell is intentionally excluded (see the module docstring). The P4
    inequality below is asserted verbatim and unweakened.

    Validates: Requirements 3.1, 3.3
    """
    region = _convex_regions()[region_index]
    p_last = _interior_point(region, direction, frac)
    assume(p_last is not None)
    assume(region.contains(p_last))

    clock = FakeClock(0.0)
    limiter = _seeded_limiter(region, p_last, clock)

    # Drive the limiter exactly as the control loop does (Algorithm 1 precond).
    p_last_before = limiter.p_last.copy()
    p_candidate = p_last_before + v * _DT
    result = limiter.project(p_candidate, v)

    free_len = float(np.linalg.norm(p_candidate - p_last_before))
    clamped_len = float(np.linalg.norm(result.position - p_last_before))

    assert clamped_len <= free_len + _TOL, (
        f'clamp added motion: clamped_len={clamped_len} > free_len={free_len} '
        f'(region center={region.center.tolist()}, '
        f'reach=[{region.reach_min_m}, {region.reach_max_m}]; '
        f'p_last={p_last_before.tolist()}, candidate={p_candidate.tolist()}, '
        f'clamped={result.position.tolist()})'
    )
    # The clamped position must remain inside the region (P1 spill-over check).
    assert region.contains(result.position)


# --------------------------------------------------------------------------- #
# P5 -- Anti-windup: published twist has non-positive outward-normal component
# --------------------------------------------------------------------------- #
@settings(max_examples=400, deadline=None)
@given(direction=_directions, frac=_fractions, v=_velocities, region_index=_region_index)
def test_property_p5_antiwindup_outward_velocity_removed(direction, frac, v, region_index):
    """P5: after any clamp ``dot(v_published, n) <= 0``.

    Validates: Requirements 3.1, 3.3
    """
    region = _regions()[region_index]
    p_last = _interior_point(region, direction, frac)
    assume(p_last is not None)
    assume(region.contains(p_last))

    clock = FakeClock(0.0)
    limiter = _seeded_limiter(region, p_last, clock)

    p_candidate = limiter.p_last.copy() + v * _DT
    result = limiter.project(p_candidate, v)

    # The property is about clamped ticks; interior ticks report a zero normal
    # (so the dot product is trivially zero and the assertion still holds).
    outward = float(np.dot(result.velocity, result.normal))
    assert outward <= _TOL, (
        f'anti-windup violated: dot(v_published, n)={outward} > 0 '
        f'(clamped={result.clamped}, velocity={result.velocity.tolist()}, '
        f'normal={result.normal.tolist()})'
    )


# --------------------------------------------------------------------------- #
# Directed coverage: ensure the generators actually exercise clamped exteriors.
# --------------------------------------------------------------------------- #
def test_generators_reach_the_boundary_at_least_once():
    """Sanity check that a boundary-crossing step is representable and clamps.

    Guards against a regression where step sizing quietly stops producing any
    exterior candidates, which would make the properties vacuously true.
    """
    region = _regions()[0]
    clock = FakeClock(0.0)
    limiter = _seeded_limiter(region, np.array([0.95, 0.0, 0.0]), clock)

    # A modest outward step from just inside the outer shell must clamp.
    result = limiter.project(np.array([0.95, 0.0, 0.0]) + np.array([4.0, 0.0, 0.0]) * _DT,
                             np.array([4.0, 0.0, 0.0]))
    assert result.clamped
    assert region.contains(result.position)
    assert float(np.dot(result.velocity, result.normal)) <= _TOL
