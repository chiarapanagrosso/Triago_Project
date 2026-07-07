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

"""Integration-style test for the teleop workspace clamp + event pipeline.

This test exercises the same clamp/event pipeline that
:meth:`triago_teleop_arms.target_manager.TargetManager._update_arm` drives each
control tick, but at the ROS-free logic level so it can run in a sandbox without
an ``rclpy`` toolchain. Each tick reproduces the node's TELEOP integration
exactly::

    p_next = p_curr + v_curr * dt          # forward-integrate the reference
    result = limiter.project(p_next, v_curr)
    p_curr = result.position               # published QpTarget position
    v_curr = result.velocity               # published QpTarget twist (tangent)

The reference is driven straight into the outer-shell wall for many ticks and
then pulled back, repeated several times to produce multiple *distinct*
contacts. From the collected trace the test asserts:

* **Reference containment (Requirement 1.2)** -- every published reference
  position lies inside the workspace region.
* **One rising-edge event per contact (Requirements 4.1, 4.3)** -- exactly one
  ``boundary_hit`` fires per approach (on the rising edge), none on the
  sustained-contact ticks, and a new hit only fires on a later approach after
  the reference has re-armed (left the surface) and the debounce interval has
  elapsed.

An injectable :class:`FakeClock` advances in lock-step with the simulated ``dt``
so the ``min_interval_s`` debounce is exercised deterministically.

A ``bonus`` node-level test that requires ``rclpy`` is guarded with
``pytest.importorskip`` and is skipped when the ROS 2 toolchain is unavailable
(as it is in this sandbox); the core assertions above run without it.

Validates: Requirements 1.2, 4.1, 4.3
"""

import numpy as np
import pytest

from triago_teleop_arms.workspace_limiter import WorkspaceLimiter, WorkspaceRegion


# --------------------------------------------------------------------------- #
# Test doubles / helpers
# --------------------------------------------------------------------------- #
class FakeClock:
    """Deterministic monotonic clock advanced in lock-step with the sim dt."""

    def __init__(self, t0: float = 0.0) -> None:
        self.t = float(t0)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        """Advance the clock by ``dt`` seconds."""
        self.t += float(dt)


# Event tuning mirrors the WorkspaceLimiter defaults / node parameter contract.
_EVENT_PARAMS = {
    'enter_speed_threshold_mps': 0.005,
    'min_interval_s': 0.30,
    'hysteresis_m': 0.01,
}

_DT = 0.01                       # 100 Hz control tick, matching control.rate_hz.
_REACH_MAX = 1.0                 # Outer-shell wall radius (the wall we drive at).


def _wall_region():
    """Shell-dominated region centred at the origin with a huge trimming box.

    The outer shell sits at ``r = reach_max`` so a reference pushed along +x
    contacts the wall with a purely radial outward normal ``[1, 0, 0]``, which
    keeps the geometry easy to reason about while still being a genuine
    shell-and-box intersection.
    """
    return WorkspaceRegion(
        center=[0.0, 0.0, 0.0],
        reach_min_m=0.2,
        reach_max_m=_REACH_MAX,
        box_min=[-5.0, -5.0, -5.0],
        box_max=[5.0, 5.0, 5.0],
    )


class _IntegrationHarness:
    """Reproduce the node's TELEOP integration loop around a WorkspaceLimiter.

    Mirrors ``TargetManager._update_arm``: it owns the running reference
    position ``p_curr`` and, each tick, forward-integrates a candidate, projects
    it through the limiter, adopts the clamped position/velocity, and records
    both the published position and any rising-edge boundary event -- exactly the
    quantities the node would place in the ``QpTarget`` and
    ``WorkspaceBoundaryEvent`` messages.
    """

    def __init__(self, limiter: WorkspaceLimiter, clock: FakeClock,
                 p_start, dt: float = _DT) -> None:
        self.limiter = limiter
        self.clock = clock
        self.dt = float(dt)
        # Seed the reference the same way real_pose_callback does (clamp once).
        self.p_curr = limiter.seed(np.asarray(p_start, dtype=float))
        self.positions = [self.p_curr.copy()]
        self.events = []            # (tick_index, ClampResult) per rising edge.
        self._tick = 0

    def step(self, v_curr):
        """Advance one control tick with commanded velocity ``v_curr``."""
        v_curr = np.asarray(v_curr, dtype=float)
        # ROS time advances one dt per tick so the debounce sees real intervals.
        self.clock.advance(self.dt)
        p_next = self.p_curr + v_curr * self.dt
        result = self.limiter.project(p_next, v_curr)
        self.p_curr = result.position
        self.positions.append(self.p_curr.copy())
        if result.boundary_hit:
            self.events.append((self._tick, result))
        self._tick += 1
        return result

    def drive(self, v_curr, ticks):
        """Run ``ticks`` steps at a constant commanded velocity.

        Returns the number of rising-edge boundary hits observed during this
        segment, so callers can assert one-per-contact behaviour locally.
        """
        hits_before = len(self.events)
        for _ in range(int(ticks)):
            self.step(v_curr)
        return len(self.events) - hits_before


# --------------------------------------------------------------------------- #
# Core integration assertions (run without rclpy)
# --------------------------------------------------------------------------- #
def test_every_published_reference_stays_inside_region():
    """Requirement 1.2: every published reference position is inside W_arm.

    Drive hard into the wall and pull back repeatedly; the running reference
    (what the node publishes as ``QpTarget.pose.position``) must never leave the
    region on any tick, including the many sustained-contact ticks.
    """
    region = _wall_region()
    clock = FakeClock(0.0)
    limiter = WorkspaceLimiter('left', region, _EVENT_PARAMS, clock=clock)
    harness = _IntegrationHarness(limiter, clock, p_start=[0.8, 0.0, 0.0])

    push_out = np.array([1.0, 0.0, 0.0])    # +x, well past the wall over a tick.
    pull_in = np.array([-1.0, 0.0, 0.0])    # back toward the interior.

    for _ in range(4):
        harness.drive(push_out, ticks=40)   # 20 free + ~20 sustained-contact.
        harness.drive(pull_in, ticks=40)    # retreat well clear of the surface.

    # Every recorded position (including the seed) must be inside the region.
    for i, p in enumerate(harness.positions):
        assert region.contains(p), f'reference left the region at sample {i}: {p}'
    # The radius must never exceed the outer shell beyond containment tolerance.
    radii = [float(np.linalg.norm(p - region.center)) for p in harness.positions]
    assert max(radii) <= _REACH_MAX + region.contains_tol


def test_exactly_one_event_per_contact_across_repeated_approaches():
    """Requirements 4.1 & 4.3: one rising-edge hit per contact, debounced.

    Four approach / retreat / dwell cycles must yield exactly four boundary
    events -- one per contact -- with none on the sustained-contact ticks, none
    while moving inward, and a fresh event only after the reference re-arms
    (leaves the surface) and the debounce interval has elapsed. The zero-velocity
    dwell advances the injected clock past ``min_interval_s`` between contacts.
    """
    region = _wall_region()
    clock = FakeClock(0.0)
    limiter = WorkspaceLimiter('left', region, _EVENT_PARAMS, clock=clock)
    harness = _IntegrationHarness(limiter, clock, p_start=[0.5, 0.0, 0.0])

    push_out = np.array([5.0, 0.0, 0.0])     # 0.05 m/tick: reaches + holds wall.
    pull_in = np.array([-5.0, 0.0, 0.0])     # retreats clear of the surface.
    park = np.array([0.0, 0.0, 0.0])         # dwell to burn the debounce window.

    num_contacts = 4
    for _ in range(num_contacts):
        # Each approach drives into and holds the wall; one rising edge expected
        # even though many of the 20 ticks are sustained-contact clamps.
        hits_this_approach = harness.drive(push_out, ticks=20)
        assert hits_this_approach == 1, (
            f'expected one event per contact, got {hits_this_approach}')
        # Retreat to ~0.6 m (re-arms; stays clear of the inner shell) then dwell.
        assert harness.drive(pull_in, ticks=8) == 0, \
            'moving inward must not raise a boundary event'
        assert harness.drive(park, ticks=10) == 0, \
            'holding still inside the region must not raise an event'

    assert len(harness.events) == num_contacts

    # Each event fired on a genuine clamp with a sane outward normal/speed and a
    # positive penetration -- the intensity fields the WorkspaceBoundaryEvent
    # carries downstream.
    for _tick, result in harness.events:
        assert result.clamped
        assert result.boundary_hit
        np.testing.assert_allclose(result.normal, [1.0, 0.0, 0.0], atol=1e-6)
        assert result.outward_speed >= _EVENT_PARAMS['enter_speed_threshold_mps']
        assert result.penetration >= 0.0


def test_sustained_contact_without_retreat_fires_single_event():
    """Requirement 4.1: holding against the wall fires exactly one event.

    Pushing continuously into the wall for many ticks (no retreat) is a single
    contact: only the first clamped tick is a rising edge; every subsequent
    sustained-contact tick is latched and emits no event.
    """
    region = _wall_region()
    clock = FakeClock(0.0)
    limiter = WorkspaceLimiter('right', region, _EVENT_PARAMS, clock=clock)
    harness = _IntegrationHarness(limiter, clock, p_start=[0.8, 0.0, 0.0])

    hits = harness.drive(np.array([1.0, 0.0, 0.0]), ticks=100)
    assert hits == 1
    # And the single event happened on the first tick that actually clamped.
    event_tick, _result = harness.events[0]
    # Ticks before the event were free (interior) ticks; confirm the reference
    # was still inside the shell just before contact.
    pre_contact = harness.positions[event_tick]      # position entering the tick.
    assert float(np.linalg.norm(pre_contact - region.center)) <= _REACH_MAX + \
        region.contains_tol


def test_debounce_blocks_immediate_recontact():
    """Requirement 4.3: a re-contact within min_interval_s is suppressed.

    Re-arm the latch with a brief dip inside, then re-approach before the
    debounce window elapses: no second event fires. After dwelling past the
    window a subsequent approach does fire, confirming the debounce -- not a
    stuck latch -- was responsible. Seeding from just outside the wall makes the
    first contact land on the very first tick, pinning the event timeline.
    """
    region = _wall_region()
    clock = FakeClock(0.0)
    limiter = WorkspaceLimiter('left', region, _EVENT_PARAMS, clock=clock)
    # Seed outside; seed() clamps it onto the wall so the first outward push
    # clamps immediately and the first event lands at t = dt.
    harness = _IntegrationHarness(limiter, clock, p_start=[1.5, 0.0, 0.0])

    push_out = np.array([5.0, 0.0, 0.0])     # 0.05 m/tick.
    pull_in = np.array([-5.0, 0.0, 0.0])
    park = np.array([0.0, 0.0, 0.0])

    # First contact -> one event, ~t = 0.01 s.
    assert harness.drive(push_out, ticks=3) == 1

    # Re-arm with a brief dip, then re-approach -- the whole round-trip stays
    # within min_interval_s (0.30 s), so the debounce must suppress the event.
    assert harness.drive(pull_in, ticks=3) == 0        # ~0.06 s elapsed, re-armed.
    assert harness.drive(push_out, ticks=5) == 0       # recontact ~0.10 s: blocked.

    # Re-arm again, dwell well past the debounce window, then approach: a fresh
    # contact now fires exactly one event.
    assert harness.drive(pull_in, ticks=3) == 0        # re-arm.
    harness.drive(park, ticks=20)                      # advance clock past 0.30 s.
    assert harness.drive(push_out, ticks=5) == 1


# --------------------------------------------------------------------------- #
# Bonus: true rclpy node test, skipped when the ROS 2 toolchain is unavailable
# --------------------------------------------------------------------------- #
def test_rclpy_node_integration_surface_if_available():
    """Bonus node-level smoke test, skipped without an ``rclpy`` toolchain.

    When ROS 2 is present this confirms the node actually wires the clamp/event
    pipeline the logic-level tests above simulate: ``TargetManager`` exposes the
    integration surface (``_update_arm``, ``_publish_boundary_event``,
    ``_setup_workspace_limiters``) and builds ``WorkspaceLimiter`` instances. In
    this sandbox ``rclpy`` is unavailable, so the test is skipped and the core
    containment/event assertions above provide the coverage.
    """
    pytest.importorskip('rclpy', reason='ROS 2 / rclpy toolchain not available')
    from triago_teleop_arms import target_manager as tm

    for attr in ('_update_arm', '_publish_boundary_event',
                 '_setup_workspace_limiters'):
        assert hasattr(tm.TargetManager, attr), f'missing node hook: {attr}'
    # The node integrates through the same WorkspaceLimiter the tests drive.
    assert tm.WorkspaceLimiter is WorkspaceLimiter
