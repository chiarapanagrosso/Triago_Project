import numpy as np

from prodmp_processing.prodmp_extractor import detect_motion_onset, trim_leading_dwell


def _reach(rate_hz: float, dwell_s: float = 5.0, sample_hold: int = 1):
    dt = 1.0 / rate_hz
    t = np.arange(0.0, 10.0, dt)
    x = np.maximum(t - dwell_s, 0.0) * 0.05
    if sample_hold > 1:
        held = x.copy()
        for i in range(0, len(x), sample_hold):
            held[i:i + sample_hold] = x[i]
        x = held
    y = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    return t, y


def test_motion_onset_is_consistent_between_10hz_and_100hz_sample_hold():
    t_10, y_10 = _reach(10.0)
    t_100, y_100 = _reach(100.0, sample_hold=4)

    onset_10 = detect_motion_onset(t_10, y_10)
    onset_100 = detect_motion_onset(t_100, y_100)

    onset_time_10 = t_10[onset_10]
    onset_time_100 = t_100[onset_100]

    assert abs(onset_time_10 - 5.0) <= 0.15
    assert abs(onset_time_100 - 5.0) <= 0.15
    assert abs(onset_time_10 - onset_time_100) <= 0.15


def test_trim_report_distinguishes_detection_failure_from_sample_zero_onset():
    t = np.arange(0.0, 2.0, 0.01)
    y = np.zeros((len(t), 3))

    trimmed, taus, report = trim_leading_dwell([(t, y)], [float(t[-1])], verbose=False)

    assert report[0]["onset_index"] == 0
    assert report[0]["onset_detected"] is False
    assert report[0]["onset_reason"] == "no_sustained_motion"
    assert len(trimmed[0][0]) == len(t)
    assert taus[0] == t[-1]
