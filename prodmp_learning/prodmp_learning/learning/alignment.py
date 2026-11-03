"""Putting every demonstration on one clock. Step 4 of the offline pipeline.

[Addition]: not part of any of the three trusted sources. Two methods are
built side by side behind a config switch (Chiara's authorised comparison):
plain duration normalisation, which needs no code beyond what Stage 1's
phase clock and Stage 3's cleaning already provide, and DTW Barycenter
Averaging (DBA), built here with dtaidistance's C-accelerated DTW.

DBA computes an *average shape* -- not present in any single recording --
and aligns every demonstration to it, rather than picking one recording as
an arbitrary reference (an earlier version of this module did the latter).
Revised to DBA on Chiara's instruction. `prodmp_processing`'s own audit
(ARCH-32) found DBA "never converges" there, but traced that specifically
to smoothing applied *inside* the convergence loop, which perpetually
perturbs the very barycenter the loop is trying to settle on -- not to a
fundamental flaw in DBA itself. This module's loop applies no smoothing
between iterations, and converges to a shift of exactly 0.0 m within 64
iterations on the real left-arm demonstrations (see test_alignment.py and
the build log for the measurement).

Reference: F. Petitjean, A. Ketterlin, P. Gancarski, "A global averaging
method for dynamic time warping, with applications to clustering", Pattern
Recognition 44(3), 2011.

Requires the `dtaidistance` package (pip install dtaidistance) -- not
available as a rosdep/apt package, so it is not declared in package.xml as
an exec_depend; see the package README.
"""
import numpy as np
from dtaidistance import dtw_ndim
from dtaidistance.dtw_barycenter import dba
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Slerp

from .demos import Demonstration
from .preprocess import smooth_position


def normalize_duration(demonstrations):
    """The "do nothing extra" branch. Each demonstration keeps its own
    duration as tau; the phase clock (core/phase.py) already expresses every
    demonstration's progress as a fraction of its own tau, so no resampling
    is needed here. Returned unchanged, for symmetry with align_with_dba.
    """
    return list(demonstrations)


def _downsample_position(demo, n_points):
    """[Addition] Position only (consistent units, metres), on n_points
    evenly spaced in time. DBA recomputes a DTW alignment against every
    demonstration on every iteration, so working at full recording
    resolution (thousands of samples) would be needlessly slow for what is
    a timing correction, not a shape correction.
    """
    t = np.linspace(demo.t[0], demo.t[-1], n_points)
    return np.ascontiguousarray(
        np.stack([np.interp(t, demo.t, demo.position[:, k]) for k in range(3)], axis=1))


def _dba_loop(sequences, max_iter, tol):
    """The convergence loop itself, with no smoothing between iterations --
    the specific omission that lets this converge where the old package's
    version did not (see the module docstring). Returns the raw converged
    barycenter, exactly as DBA leaves it, and the list of per-iteration
    shifts (metres moved between iterations).
    """
    barycenter = np.mean(sequences, axis=0)
    shifts = []
    for _ in range(max_iter):
        updated = dba(sequences, barycenter, use_c=True)
        shift = float(np.mean(np.linalg.norm(updated - barycenter, axis=1)))
        shifts.append(shift)
        barycenter = updated
        if shift < tol:
            break
    return barycenter, shifts


def compute_barycenter(demonstrations, dtw_points=400, max_iter=100, tol=1e-6, smoothing_points=101):
    """DTW Barycenter Averaging: the position shape minimising total DTW
    distance to every demonstration (Petitjean et al. 2011), computed with
    dtaidistance's C-accelerated implementation.

    Starts from the plain (duration-normalised) average -- the paper
    recommends starting from an informed point rather than a single
    recording. Each iteration re-aligns every demonstration to the current
    barycenter and updates it to the average of what aligned to each point.

    [Addition, not in Petitjean et al.]: raw DBA output has a known rough
    edge -- each point of the barycenter is a plain average of "whichever
    instant of each demonstration currently matches it", and which instant
    that is can jump abruptly from one point to the next wherever
    demonstrations disagree about pacing. That produces sharp, physically
    implausible darts in the averaged shape (see 12_dba_barycenter_smoothing
    in the validation plotter). This is fixed with one Savitzky-Golay
    smoothing pass, applied once, after the loop above has already
    converged -- never between iterations, which is the specific bug
    (ARCH-32) that stopped the old package's DBA from converging at all.

    Uses `smooth_position`, the same function Step 2 uses to clean the raw
    recordings, but sized in *sample count* (`smoothing_points`), not
    seconds: an earlier version of this function reused Step 2's 0.3 s
    window directly, which on the raw recordings (one sample every 0.01 s)
    spans about 30 points, but on this barycenter -- only `dtw_points`
    samples spread over the whole movement, a much coarser grid -- 0.3 s
    spans just 3-4 points, too few for the smoother to see a spike and
    average it away. Working in points instead of seconds makes the window
    portable across `dtw_points` and duration, but *not* across how fast
    the underlying motion itself changes: `smoothing_points=101` was tuned
    on the real left-arm data (removes small residual ripples left by a
    31-point window, down to a 0.33 cm worst point-to-point jump, moving
    the curve by 0.78 cm on average and 10.4 cm at its single
    most-affected point -- exactly where the worst raw spike was), and
    that data's slowest genuine features are several seconds long, well
    outside a ~8.5 s window. A very different recording -- much shorter, or
    with genuine motion changing within a couple of seconds -- would need
    this retuned; test_alignment.py's own synthetic-shape test demonstrates
    the failure mode directly (this default flattens a fast, 3.3 s-period
    synthetic oscillation, so that test deliberately checks the raw,
    pre-smoothing barycenter instead).

    Returns (smoothed_barycenter, shifts, raw_barycenter): `shifts` is the
    convergence trace from before smoothing, so convergence can be checked
    directly rather than assumed; `raw_barycenter` is exposed so validation
    can show what the smoothing pass actually changed.
    """
    sequences = [_downsample_position(d, dtw_points) for d in demonstrations]
    raw_barycenter, shifts = _dba_loop(sequences, max_iter, tol)

    mean_duration = float(np.mean([d.t[-1] - d.t[0] for d in demonstrations]))
    dt = mean_duration / (dtw_points - 1)
    smoothed_barycenter = smooth_position(raw_barycenter, dt, smoothing_points * dt)
    return smoothed_barycenter, shifts, raw_barycenter


# How far a demonstration's pace may differ from the barycenter's, locally, in
# the regularized warp: it may be traversed between 0.25x and 4x as fast as
# the average pace, and the pace changes smoothly (Gaussian of 3% of the
# timeline). [Addition]
WARP_MIN_RATE = 0.25
WARP_MAX_RATE = 4.0
WARP_SMOOTH_FRACTION = 0.03


def regularize_time_map(barycenter_t, demo_time, min_rate=WARP_MIN_RATE, max_rate=WARP_MAX_RATE,
                        smooth_fraction=WARP_SMOOTH_FRACTION, iterations=8):
    """Turn the staircase DTW produces into a well-behaved time map.

    `demo_time[k]` is the demonstration's own time matched to barycenter
    instant `barycenter_t[k]`. Raw DTW output has vertical jumps (a stretch
    of the demonstration skipped in an instant) and flat runs (the
    demonstration frozen while the barycenter advances) -- exactly where the
    demonstrations disagree about pacing, e.g. a hover of different length
    before the grasp. Signals re-timed through such a map are full of
    plateaus and sudden jumps that a smooth basis cannot follow.

    The map is made strictly increasing, its local rate (demo seconds per
    barycenter second) is smoothed and kept within [min_rate, max_rate]
    times the demonstration's average rate, and its two end points are kept
    exactly. Where a demonstration truly paces differently by more than the
    bound, the residual mismatch is left as spatial variance instead of
    being hidden behind a jump. [Addition]
    """
    barycenter_t = np.asarray(barycenter_t, dtype=float)
    demo_time = np.maximum.accumulate(np.asarray(demo_time, dtype=float))
    t0, t1 = demo_time[0], demo_time[-1]
    span = t1 - t0
    db = np.diff(barycenter_t)
    mean_rate = span / (barycenter_t[-1] - barycenter_t[0])
    lo, hi = mean_rate * min_rate, mean_rate * max_rate
    rate = np.diff(demo_time) / db
    sigma = max(1.0, smooth_fraction * len(rate))
    for _ in range(iterations):
        rate = np.clip(gaussian_filter1d(rate, sigma, mode="nearest"), lo, hi)
        rate *= span / np.sum(rate * db)  # keep both end points exactly
    return t0 + np.concatenate([[0.0], np.cumsum(rate * db)])


def time_map_to_barycenter(demo, barycenter, barycenter_t, dtw_points, regularize=True):
    """One warp for a single demonstration onto `barycenter_t`, the
    barycenter's own timeline: for every instant of that timeline, which
    instant of `demo`'s own timeline shows the same point of the movement.
    [Addition]. Exposed as its own function so validation code can show the
    warp directly, not just its effect.

    A DTW path pairs barycenter samples with demonstration samples many-to-
    one in both directions. Where several demonstration samples match one
    barycenter sample, their MEAN time is used (as the old package's
    averaging of matches did), instead of only the first -- which silently
    dropped the rest and made the result jumpy. The map is then regularized
    (`regularize_time_map`); pass regularize=False for the raw DTW map.
    """
    t_demo_ds = np.linspace(demo.t[0], demo.t[-1], dtw_points)
    sequence = _downsample_position(demo, dtw_points)
    path = dtw_ndim.warping_path(barycenter, sequence, use_c=True)
    bary_idx, demo_idx = (np.array(x) for x in zip(*path))
    # a DTW path advances each index by at most 1 per step, so it visits
    # every barycenter index at least once
    n = len(barycenter_t)
    matched = np.bincount(bary_idx, weights=t_demo_ds[demo_idx], minlength=n)
    counts = np.bincount(bary_idx, minlength=n)
    raw = matched / np.maximum(counts, 1)
    if not regularize:
        return np.maximum.accumulate(raw)
    return regularize_time_map(barycenter_t, raw)


def warp_to_barycenter(demo, barycenter, barycenter_t, dtw_points, regularize=True):
    """Re-time one demonstration onto the barycenter's timeline: the same
    warp applied to position and to orientation, so both keep describing
    the same instant of the movement. Orientation is interpolated along the
    shortest rotation (slerp) at the warped times, as position is
    interpolated linearly, instead of taking the nearest sample. [Addition]."""
    time_map = time_map_to_barycenter(demo, barycenter, barycenter_t, dtw_points, regularize)
    position = np.stack([np.interp(time_map, demo.t, demo.position[:, k]) for k in range(3)], axis=1)
    orientation = Slerp(demo.t, demo.orientation)(np.clip(time_map, demo.t[0], demo.t[-1]))
    return Demonstration(t=barycenter_t.copy(), position=position, orientation=orientation, source=demo.source)


def align_with_dba(demonstrations, dtw_points=400, max_iter=100, tol=1e-6, regularize=True):
    """Re-time every demonstration onto one shared clock built from a DBA
    barycenter. One warp per demonstration, computed from position and
    reused for orientation -- the same "one warp for every degree of
    freedom" principle as before, only the timing target has changed from
    one chosen recording to an averaged shape.

    The barycenter has no real recording's clock, so [Addition] its
    timeline is synthetic: evenly spaced over the mean duration of the
    input demonstrations, on `dtw_points` samples.

    Every demonstration is warped onto the smoothed barycenter (not the raw
    one), so the smoothing pass in compute_barycenter is not just cosmetic
    for the figures -- it is the timing target actually used.

    Returns (aligned_demonstrations, barycenter, shifts, raw_barycenter);
    `shifts` is compute_barycenter's convergence trace and `raw_barycenter`
    its pre-smoothing output, both exposed for validation.
    """
    barycenter, shifts, raw_barycenter = compute_barycenter(demonstrations, dtw_points, max_iter, tol)
    mean_duration = float(np.mean([d.t[-1] for d in demonstrations]))
    barycenter_t = np.linspace(0.0, mean_duration, dtw_points)
    aligned = [warp_to_barycenter(d, barycenter, barycenter_t, dtw_points, regularize) for d in demonstrations]
    return aligned, barycenter, shifts, raw_barycenter


def align(demonstrations, method="normalization", **kwargs):
    """The config-switch entry point Stage 5's pipeline will call."""
    if method == "normalization":
        return normalize_duration(demonstrations)
    if method == "dba":
        aligned, _, _, _ = align_with_dba(demonstrations, **kwargs)
        return aligned
    raise ValueError(f"unknown alignment method {method!r}; use 'normalization' or 'dba'")
