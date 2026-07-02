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

"""Unit tests for :class:`triago_teleop_arms.workspace_limiter.WorkspaceLimiter`.

These tests exercise the clamp/event state machine that turns per-tick
projections into a rising-edge, debounced boundary signal:

* rising-edge detection -- ``boundary_hit`` fires once on the first clamp of a
  contact and stays low on consecutive clamped ticks (the ``in_contact`` latch);
* hysteresis re-arm -- after the reference returns inside by more than
  ``hysteresis_m`` a subsequent clamp fires a new hit;
* debounce -- a second hit within ``min_interval_s`` is suppressed even after a
  re-arm, verified deterministically through the injected fake clock;
* degenerate-geometry fallback -- when a projection cannot be certified inside,
  the clamped position falls back to the last certified-interior point;
* outward-velocity removal -- after a clamp ``dot(velocity, normal) <= 0`` while
  the tangential component is preserved, and inward velocity is passed through.

The limiter accepts an injectable ``clock`` callable, so all timing-dependent
behaviour is tested with a controllable fake clock rather than wall-clock time.

Validates: Requirements 1.5, 3.1, 3.2, 4.1, 4.3, 4.4
"""

import numpy as np
import pytest

from triago_teleop_arms.workspace_limiter import WorkspaceLimiter, WorkspaceRegion


# --------------------------------------------------------------------------- #
# Test doubles / helpers
# --------------------------------------------------------------------------- #
class FakeClock:
    """Deterministic monotonic clock for exercising the debounce logic."""

    def __init__(self, t0: float = 0.0) -> None:
        self.t = float(t0)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        """Advance the clock by ``dt`` seconds."""
        self.t += float(dt)


# Tuning shared by most tests; small thresholds keep the arithmetic obvious.
_PARAMS = {
    'enter_speed_threshold': 0.005,
    'min_interval_s': 0.30,
    'hysteresis_m': 0.01,
}


def _shell_region():
    """Shell-dominated region (huge box) centred at the origin.

    The outer shell sits at r = 1.0, so a point on the +x axis at radius 1.0 has
    a purely radial outward normal of [1, 0, 0], which makes the outward-velocity
    arithmetic easy to reason about.
    """
    return WorkspaceRegion(
        center=[0.0, 0.0, 0.0],
        reach_min_m=0.2,
        reach_max_m=1.0,
        box_min=[-5.0, -5.0, -5.0],
        box_max=[5.0, 5.0, 5.0],
    )


def _degenerate_region():
    """Non-empty region whose box face cuts the inner shell.

    ``box_max`` on x (0.3) is below ``reach_min_m`` (0.5), so projecting a point
    that clips onto that face lands inside the inner-shell hole and cannot be
    certified inside -- the corner case the limiter resolves by falling back to
    the last certified-interior point. The region is still non-empty (e.g.
    [0, 0, 0.7] is inside).
    """
    return WorkspaceRegion(
        center=[0.0, 0.0, 0.0],
        reach_min_m=0.5,
        reach_max_m=1.0,
        box_min=[-1.0, -1.0, -1.0],
        box_max=[0.3, 1.0, 1.0],
    )


def _limiter(region=None, clock=None):
    return WorkspaceLimiter(
        'left',
        region if region is not None else _shell_region(),
        _PARAMS,
        clock=clock if clock is not None else FakeClock(),
    )


# --------------------------------------------------------------------------- #
# Rising-edge detection (Requirement 4.1, 4.3)
# --------------------------------------------------------------------------- #
def test_rising_edge_hit_fires_once_on_first_clamp():
    limiter = _limiter()
    result = limiter.project([1.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert result.clamped
    assert result.boundary_hit
    # boundary_hit implies clamped (ClampResult invariant).
    assert result.boundary_hit and result.clamped


def test_no_new_hit_on_consecutive_clamped_ticks():
    limiter = _limiter()
    first = limiter.project([1.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    second = limiter.project([1.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert first.boundary_hit
    # The in_contact latch suppresses a second hit without an intervening re-arm.
    assert second.clamped
    assert not second.boundary_hit


def test_below_enter_speed_threshold_clamps_without_hit():
    limiter = _limiter()
    # Outward speed 0.001 m/s < enter_speed_threshold (0.005) -> clamp, no event.
    result = limiter.project([1.5, 0.0, 0.0], [0.001, 0.0, 0.0])
    assert result.clamped
    assert not result.boundary_hit


# --------------------------------------------------------------------------- #
# Hysteresis re-arm (Requirement 4.4)
# --------------------------------------------------------------------------- #
def test_hysteresis_rearm_allows_a_new_hit():
    clock = FakeClock(0.0)
    limiter = _limiter(clock=clock)

    first = limiter.project([1.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert first.boundary_hit

    # Return well inside (signed margin >> hysteresis_m) to re-arm the latch.
    inside = limiter.project([0.5, 0.0, 0.0], [-1.0, 0.0, 0.0])
    assert not inside.clamped
    assert not inside.boundary_hit

    # Advance past the debounce window so only the re-arm gates the next hit.
    clock.advance(0.5)
    again = limiter.project([1.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert again.boundary_hit


def test_small_inward_step_does_not_rearm_within_hysteresis_band():
    clock = FakeClock(0.0)
    limiter = _limiter(clock=clock)

    limiter.project([1.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    # A point only just inside the outer shell (margin < hysteresis_m = 0.01)
    # must NOT re-arm the contact latch.
    near_surface = limiter.project([0.995, 0.0, 0.0], [-0.01, 0.0, 0.0])
    assert not near_surface.clamped
    assert near_surface.velocity is not None

    clock.advance(0.5)
    # Latch still armed -> pushing back out yields no new hit.
    again = limiter.project([1.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert not again.boundary_hit


# --------------------------------------------------------------------------- #
# Debounce (Requirement 4.3)
# --------------------------------------------------------------------------- #
def test_debounce_suppresses_second_hit_within_min_interval():
    clock = FakeClock(0.0)
    limiter = _limiter(clock=clock)

    first = limiter.project([1.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert first.boundary_hit

    # Re-arm the latch by returning inside...
    limiter.project([0.5, 0.0, 0.0], [-1.0, 0.0, 0.0])

    # ...but only advance the clock by less than min_interval_s (0.30).
    clock.advance(0.1)
    suppressed = limiter.project([1.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    assert suppressed.clamped
    # Even though the latch re-armed, debounce blocks the event.
    assert not suppressed.boundary_hit


# --------------------------------------------------------------------------- #
# Degenerate-geometry fallback (Requirement 1.5)
# --------------------------------------------------------------------------- #
def test_degenerate_projection_falls_back_to_last_interior_point():
    region = _degenerate_region()
    limiter = _limiter(region=region)

    # Seed the last-certified-interior point with a genuinely interior pose.
    seed = np.array([0.0, 0.0, 0.7])
    assert region.contains(seed)
    limiter.seed(seed)

    # This candidate clips onto the x = 0.3 box face, which lies inside the
    # inner-shell hole, so region.project() returns a non-contained point.
    candidate = np.array([2.0, 0.0, 0.0])
    projected = region.project(candidate)
    assert not region.contains(projected)   # precondition: projection is degenerate

    result = limiter.project(candidate, [1.0, 0.0, 0.0])
    assert result.clamped
    # Falls back to the last certified-interior point rather than a bad point.
    np.testing.assert_allclose(result.position, seed, atol=1e-12)
    assert region.contains(result.position)


# --------------------------------------------------------------------------- #
# Outward-velocity removal / tangent preservation (Requirement 3.1, 3.2)
# --------------------------------------------------------------------------- #
def test_outward_component_removed_and_tangent_preserved():
    limiter = _limiter()
    # Candidate outside the outer shell along +x -> normal is [1, 0, 0].
    result = limiter.project([1.5, 0.0, 0.0], [2.0, 1.0, 0.0])
    assert result.clamped

    n = result.normal
    np.testing.assert_allclose(n, [1.0, 0.0, 0.0], atol=1e-9)

    # The escaping (outward) component is removed...
    assert float(np.dot(result.velocity, n)) <= 1e-9
    # ...and the tangential component (the +y slide) is preserved untouched.
    np.testing.assert_allclose(result.velocity, [0.0, 1.0, 0.0], atol=1e-9)
    assert result.outward_speed == pytest.approx(2.0, abs=1e-9)


def test_inward_velocity_is_passed_through_when_clamped():
    limiter = _limiter()
    # Position is outside (clamped) but the commanded velocity points inward.
    v_inward = np.array([-3.0, 1.0, 0.0])
    result = limiter.project([1.5, 0.0, 0.0], v_inward)
    assert result.clamped

    n = result.normal
    # Inward velocity already satisfies dot(v, n) <= 0, so it is preserved whole.
    assert float(np.dot(result.velocity, n)) <= 1e-9
    np.testing.assert_allclose(result.velocity, v_inward, atol=1e-9)
    assert result.outward_speed == pytest.approx(0.0, abs=1e-9)


def test_interior_tick_passes_velocity_through_unchanged():
    limiter = _limiter()
    v = np.array([0.3, -0.2, 0.1])
    result = limiter.project([0.5, 0.0, 0.0], v)
    assert not result.clamped
    assert not result.boundary_hit
    np.testing.assert_allclose(result.velocity, v, atol=1e-12)
    np.testing.assert_allclose(result.normal, [0.0, 0.0, 0.0], atol=1e-12)


# --------------------------------------------------------------------------- #
# ClampResult invariant: boundary_hit implies clamped
# --------------------------------------------------------------------------- #
def test_boundary_hit_always_implies_clamped():
    clock = FakeClock(0.0)
    limiter = _limiter(clock=clock)
    steps = [
        ([1.5, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.5, 0.0, 0.0], [-1.0, 0.0, 0.0]),
        ([1.5, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.5, 0.0, 0.0], [-1.0, 0.0, 0.0]),
    ]
    for i, (p, v) in enumerate(steps):
        clock.advance(0.5)
        result = limiter.project(p, v)
        if result.boundary_hit:
            assert result.clamped, f'boundary_hit without clamp at step {i}'
