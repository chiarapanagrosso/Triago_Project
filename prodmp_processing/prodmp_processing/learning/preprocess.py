"""Cleaning and trimming raw demonstrations.

Step 2 of the offline pipeline. [Addition]: none of the three trusted
sources specify preprocessing; they assume clean data. Every choice here is
documented as such, not derived from a paper.
"""
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Slerp

from .demos import Demonstration


def _resample_optional(field, t_src, t_grid):
    """[Addition] Linear-interpolate a demo's optional (n, 3) field (velocity,
    angular_velocity) onto `t_grid`, or pass None through unchanged."""
    if field is None:
        return None
    return np.stack([np.interp(t_grid, t_src, field[:, i]) for i in range(3)], axis=1)


def resample_uniform(demo, dt):
    """Put one demonstration on an evenly spaced time grid at spacing `dt`:
    linear interpolation for position (and, when present, the Stage 7
    velocity/angular_velocity fields), spherical interpolation for
    orientation. [Addition].
    """
    t_grid = np.arange(demo.t[0], demo.t[-1], dt)
    position = np.stack([np.interp(t_grid, demo.t, demo.position[:, i]) for i in range(3)], axis=1)
    orientation = Slerp(demo.t, demo.orientation)(t_grid)
    velocity = _resample_optional(demo.velocity, demo.t, t_grid)
    angular_velocity = _resample_optional(demo.angular_velocity, demo.t, t_grid)
    return Demonstration(t=t_grid, position=position, orientation=orientation, source=demo.source,
                          velocity=velocity, angular_velocity=angular_velocity)


def smooth_position(position, dt, window_seconds, polyorder=3):
    """Savitzky-Golay smoothing over `window_seconds` of data. [Addition]:
    removes sensor jitter before speed is estimated for trimming, without
    the lag a moving average would add. Exposed publicly so the validation
    plotter can show the same speed trace `trim_to_motion` acts on.
    """
    window = int(round(window_seconds / dt))
    window += 1 - window % 2  # savgol needs an odd window
    window = max(window, polyorder + 2 + (polyorder % 2 == 0))
    return savgol_filter(position, window, polyorder, axis=0)


def trim_to_motion(demo, speed_threshold=0.02, smoothing_seconds=0.3, polyorder=3):
    """Cut the still periods before and after the motion.

    [Addition]: onset and offset are the first and last instants the
    smoothed speed exceeds `speed_threshold` (m/s, default 2 cm/s). The
    returned demonstration's position is the smoothed position, not the raw
    one, so downstream steps do not see the sensor jitter this step exists
    to remove. The Stage 7 velocity/angular_velocity fields, when present,
    get the same smoothing pass for the same reason (they are sensor
    measurements too) and are trimmed to the same window as everything
    else.
    """
    dt = demo.t[1] - demo.t[0]
    smoothed = smooth_position(demo.position, dt, smoothing_seconds, polyorder)
    speed = np.linalg.norm(np.gradient(smoothed, dt, axis=0), axis=1)
    moving = np.flatnonzero(speed > speed_threshold)
    if moving.size == 0:
        raise ValueError(f"{demo.source}: never exceeds {speed_threshold} m/s; check the threshold")
    i0, i1 = moving[0], moving[-1] + 1

    def _smooth_and_trim(field):
        if field is None:
            return None
        return smooth_position(field, dt, smoothing_seconds, polyorder)[i0:i1]

    return Demonstration(t=demo.t[i0:i1] - demo.t[i0], position=smoothed[i0:i1],
                          orientation=demo.orientation[i0:i1], source=demo.source,
                          velocity=_smooth_and_trim(demo.velocity),
                          angular_velocity=_smooth_and_trim(demo.angular_velocity))


def clean(demo, dt=0.01, speed_threshold=0.02, smoothing_seconds=0.3):
    """Steps 1->2 combined: resample onto a uniform grid, then trim to the
    moving part. This is the function the rest of the pipeline calls."""
    return trim_to_motion(resample_uniform(demo, dt), speed_threshold, smoothing_seconds)
