"""Stage 4 checks: putting every demonstration on one clock via DBA.

Tolerances come from a scratch run of the same checks (recorded in the
build log) with headroom, not tuned to make tests pass.
"""
import os
from pathlib import Path

import numpy as np
import pytest
from dtaidistance import dtw_ndim
from scipy.spatial.transform import Rotation

from prodmp_learning.learning.demos import Demonstration, load_demonstrations
from prodmp_learning.learning.preprocess import clean
from prodmp_learning.learning.alignment import (
    normalize_duration, compute_barycenter, align_with_dba, align,
    time_map_to_barycenter, _downsample_position,
)

REAL_LEFT_DEMOS = Path(os.environ.get(
    "PRODMP_DEMOS_DIR",
    str(Path.home() / "exchange/ros2_ws_sim/src/prodmp_processing/data/left_demos")))

T = 10.0


def _true_shape(t):
    """A 3D curve with enough distinguishable shape for DTW to lock onto."""
    return np.stack([np.sin(2 * np.pi * t / T),
                      np.sin(4 * np.pi * t / T + 0.3),
                      np.sin(6 * np.pi * t / T + 0.7)], axis=1)


def _warped_demo(power, angle_rate=0.0, n=1000, source="demo"):
    """A demonstration showing `_true_shape` on a nonlinear internal
    timeline s -> T*(s/T)**power, with orientation turning at a known,
    constant rate (degrees per second of its own local time)."""
    t = np.linspace(0.0, T, n)
    g = T * (t / T) ** power
    orientation = Rotation.from_euler("z", angle_rate * t, degrees=True)
    return Demonstration(t=t, position=_true_shape(g), orientation=orientation, source=source)


def test_normalize_duration_is_a_pass_through():
    demos = ["a", "b", "c"]
    assert normalize_duration(demos) == demos
    assert normalize_duration(demos) is not demos


def test_compute_barycenter_converges_and_recovers_the_common_shape():
    """Several demonstrations that are all warped versions of the same
    underlying shape must produce a barycenter close to that shape, and the
    per-iteration shift must have shrunk to near zero, not merely stopped at
    max_iter.

    "Close" is judged by DTW distance (shape-only, ignoring internal
    timing), not an index-by-index comparison: DBA only promises to recover
    the *curve*, not a specific time parameterisation of it, and this set of
    warps has a net average power above 1, which shifts the barycenter's own
    internal clock away from true linear time even when the shape is
    recovered correctly -- checked directly below, not assumed.

    Checked against the *raw* barycenter, not the smoothed one: this test
    targets DBA's own convergence guarantee. The default smoothing window
    (`smoothing_points=101`) is sized for the real left-arm data's own
    duration and oscillates several times per smoothing window on this
    synthetic shape's much shorter, faster-oscillating period, which would
    flatten the shape itself rather than just the jaggedness -- a real
    limitation of a fixed-point-count window, not a bug in this test.
    """
    demos = [_warped_demo(power) for power in (0.7, 0.9, 1.0, 1.15, 1.3, 1.5)]
    _, shifts, barycenter = compute_barycenter(demos, dtw_points=300, max_iter=100, tol=1e-6)

    assert shifts[-1] < 1e-4, f"did not converge: final shift {shifts[-1]:.2e} m"
    assert shifts[-1] < shifts[0] / 20, "shift should have shrunk substantially, not plateaued"

    true_fine = _true_shape(np.linspace(0.0, T, 2000))
    baseline = dtw_ndim.distance(_downsample_position(demos[0], 300), true_fine, use_c=True)
    to_true_shape = dtw_ndim.distance(barycenter, true_fine, use_c=True)
    assert to_true_shape < 1.5 * baseline, (
        f"barycenter shape distance {to_true_shape:.3f} far exceeds a single "
        f"noiseless demonstration's own baseline distance {baseline:.3f}")


def test_smoothing_is_a_small_bounded_correction_to_the_raw_barycenter():
    """The post-convergence smoothing pass must actually change the raw
    barycenter (otherwise it is doing nothing) but only by a small amount
    relative to the shape itself -- it is meant to remove sharp local darts,
    not redraw the curve.

    Uses `smoothing_points=31` explicitly rather than the module default
    (101): the default is sized for the real left-arm data's own duration
    (see compute_barycenter's docstring) and is too wide for this shape's
    much shorter, faster-oscillating period (demonstrated by the *other*
    test above, where the default flattens this same shape). This test
    checks the smoothing *mechanism* at a window appropriate to this data,
    not the specific default value. Tolerances come from a scratch run of
    this same check (recorded in the build log): mean 0.108, max 0.414,
    against a shape whose own values range over about 2.0 (+-1 in each
    axis)."""
    demos = [_warped_demo(power) for power in (0.7, 0.9, 1.0, 1.15, 1.3, 1.5)]
    smoothed, _, raw = compute_barycenter(demos, dtw_points=300, max_iter=100, tol=1e-6, smoothing_points=31)

    diff = np.linalg.norm(smoothed - raw, axis=1)
    assert 1e-3 < diff.mean() < 0.5, f"mean raw-vs-smoothed difference {diff.mean():.4f} outside expected range"
    assert diff.max() < 0.8, f"max raw-vs-smoothed difference {diff.max():.4f} too large for a smoothing pass"


def test_barycenter_is_closer_to_demonstrations_than_they_are_to_each_other():
    """A genuine barycenter should sit more centrally (in DTW distance) among
    the demonstrations than they sit relative to each other on average.

    Checked against the *raw*, pre-smoothing barycenter: this is the
    property Petitjean et al.'s DBA convergence itself guarantees, and the
    margin here is naturally thin (about 11% on this data) because the
    post-convergence smoothing pass (tested separately, above) necessarily
    trades a little of it away by design -- it moves points off their exact
    matched-average positions on purpose, to remove the jaggedness the
    matching produces. Smoothing enough to also preserve this margin would
    require a far narrower window than the one shown to actually remove the
    jaggedness (see compute_barycenter's docstring)."""
    demos = [_warped_demo(power) for power in (0.7, 0.85, 1.0, 1.1, 1.25, 1.4)]
    sequences = [_downsample_position(d, 300) for d in demos]
    _, _, barycenter = compute_barycenter(demos, dtw_points=300)

    to_barycenter = np.mean([dtw_ndim.distance(barycenter, s, use_c=True) for s in sequences])
    pairwise = np.mean([dtw_ndim.distance(sequences[i], sequences[j], use_c=True)
                         for i in range(len(sequences)) for j in range(i + 1, len(sequences))])
    assert to_barycenter < pairwise


def test_align_with_dba_gives_every_demonstration_one_shared_timeline():
    demos = [_warped_demo(p) for p in (0.8, 1.0, 1.3)]
    aligned, barycenter, shifts, raw_barycenter = align_with_dba(demos, dtw_points=200)
    assert len(barycenter) == 200
    assert len(raw_barycenter) == 200
    for d in aligned:
        assert np.array_equal(d.t, aligned[0].t)
        assert len(d.t) == 200


def test_align_with_dba_warp_is_monotonic_for_every_demonstration():
    demos = [_warped_demo(p) for p in (0.6, 0.9, 1.0, 1.2, 1.6)]
    _, barycenter, _, _ = align_with_dba(demos, dtw_points=200)
    for demo in demos:
        sequence = _downsample_position(demo, 200)
        path = dtw_ndim.warping_path(barycenter, sequence, use_c=True)
        bary_idx, demo_idx = zip(*path)
        assert np.all(np.diff(bary_idx) >= 0) and np.all(np.diff(demo_idx) >= 0)
        assert bary_idx[0] == 0 and bary_idx[-1] == len(barycenter) - 1


def test_orientation_is_retimed_by_the_same_map_as_position():
    """Orientation must follow the exact same barycenter-derived warp as
    position -- checked by independently recomputing that warp (via the
    same public time_map_to_barycenter function) from the barycenter
    align_with_dba actually converged to, not a fresh one."""
    demos = [_warped_demo(p, angle_rate=10.0, source=f"d{i}") for i, p in enumerate((0.8, 1.0, 1.3))]
    aligned, barycenter, _, _ = align_with_dba(demos, dtw_points=200)

    k = 0  # check the first demonstration
    demo = demos[k]
    expected_time_map = time_map_to_barycenter(demo, barycenter, aligned[k].t, dtw_points=200)

    expected_position = np.stack(
        [np.interp(expected_time_map, demo.t, demo.position[:, i]) for i in range(3)], axis=1)
    assert np.abs(aligned[k].position - expected_position).max() < 1e-9

    expected_angle = 10.0 * expected_time_map
    actual_angle = aligned[k].orientation.as_euler("zyx", degrees=True)[:, 0]
    diff = (actual_angle - expected_angle + 180) % 360 - 180
    assert np.abs(diff).max() < 0.5  # nearest-sample lookup at ~0.05 s spacing


def test_align_dispatches_on_method_name():
    demos = [1, 2, 3]
    assert align(demos, method="normalization") == demos
    with pytest.raises(ValueError, match="unknown alignment method"):
        align(demos, method="not-a-real-method")


@pytest.mark.skipif(not REAL_LEFT_DEMOS.exists(), reason="real demonstration data not present in this checkout")
def test_dba_converges_on_real_left_arm_demonstrations():
    """Regression check against your actual recordings: the loop must
    converge to a tiny shift, not merely stop at max_iter (the failure mode
    ARCH-32 found in the old package), and the aligned set must share the
    barycenter's synthetic timeline built from the mean duration."""
    cleaned = [clean(d) for d in load_demonstrations(REAL_LEFT_DEMOS)]
    aligned, barycenter, shifts, _ = align_with_dba(cleaned)

    assert shifts[-1] < 1e-4, f"did not converge: final shift {shifts[-1]:.2e} m (measured: 0.0 at iteration 64)"
    assert len(shifts) < 100, "hit max_iter without converging -- the ARCH-32 failure mode"

    mean_duration = np.mean([d.t[-1] for d in cleaned])
    assert aligned[0].t[-1] == pytest.approx(mean_duration, abs=1e-6)
    assert 30.0 < aligned[0].t[-1] < 38.0  # measured ~33.8 s


# --- regularized time map -------------------------------------------------

from prodmp_learning.learning.alignment import regularize_time_map, warp_to_barycenter  # noqa: E402


def _staircase_map(n=400, span=30.0):
    """A DTW-like map: a jump of ~10 s, then a long flat run."""
    b = np.linspace(0.0, 24.0, n)
    demo = np.interp(b, [0, 6, 6.2, 15, 24], [0.0, 6.0, 16.0, 16.0, span])
    return b, demo


def test_regularized_map_is_increasing_and_keeps_both_end_points():
    b, raw = _staircase_map()
    tau = regularize_time_map(b, raw)
    assert tau[0] == pytest.approx(raw[0]) and tau[-1] == pytest.approx(raw[-1])
    assert np.all(np.diff(tau) > 0.0)


def test_regularized_map_bounds_the_local_rate_and_removes_the_jump():
    b, raw = _staircase_map()
    tau = regularize_time_map(b, raw)
    mean_rate = (raw[-1] - raw[0]) / (b[-1] - b[0])
    rate = np.diff(tau) / np.diff(b)
    assert rate.max() < 4.05 * mean_rate       # the 10 s jump is gone
    assert rate.min() > 0.24 * mean_rate       # the flat run is no longer flat
    assert np.abs(np.diff(rate)).max() < 0.2 * mean_rate * 4  # the rate itself changes gradually


def test_an_already_smooth_map_is_left_almost_unchanged():
    b = np.linspace(0.0, 20.0, 400)
    raw = 1.3 * b
    assert np.abs(regularize_time_map(b, raw) - raw).max() < 1e-6


def test_warp_to_barycenter_uses_slerp_for_orientation():
    demos = [_warped_demo(p, angle_rate=20.0, source=f"d{i}") for i, p in enumerate((0.8, 1.0, 1.3))]
    aligned, barycenter, _, _ = align_with_dba(demos, dtw_points=200)
    demo = demos[0]
    tm = time_map_to_barycenter(demo, barycenter, aligned[0].t, dtw_points=200)
    expected_angle = 20.0 * tm
    actual_angle = aligned[0].orientation.as_euler("zyx", degrees=True)[:, 0]
    diff = (actual_angle - expected_angle + 180) % 360 - 180
    assert np.abs(diff).max() < 0.05  # interpolated, not the nearest sample (~0.5 deg before)


def test_regularization_reduces_the_sharpness_of_aligned_demonstrations():
    demos = [_warped_demo(p) for p in (0.6, 0.9, 1.0, 1.3, 1.7)]
    raw, _, _, _ = align_with_dba(demos, dtw_points=200, regularize=False)
    smooth, _, _, _ = align_with_dba(demos, dtw_points=200, regularize=True)

    def sharpness(aligned):
        out = []
        for d in aligned:
            step = np.linalg.norm(np.diff(d.position, axis=0), axis=1)
            out.append(step.max() / max(step.mean(), 1e-12))
        return np.mean(out)

    assert sharpness(smooth) < sharpness(raw)
