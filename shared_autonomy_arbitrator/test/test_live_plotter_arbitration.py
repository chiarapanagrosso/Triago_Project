"""The arbitration dashboard draws from synthetic data without ROS."""
import matplotlib

matplotlib.use('Agg')

import numpy as np

from shared_autonomy_arbitrator import reference_debug_layout as layout
from shared_autonomy_arbitrator.live_plotter_arbitration import Buffers, Dashboard


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _feed(buffers, clock, seconds=20.0, rate=100.0):
    """Operator drifts 8 cm off a straight path mid-run; the blend pulls back."""
    x_user = np.zeros(3)
    x_ref = np.zeros(3)
    for k in range(int(seconds * rate)):
        clock.t += 1.0 / rate
        t = k / rate
        active = 3.0 < t < 17.0
        lateral = 0.02 if 6.0 < t < 11.0 else 0.0
        v_user = np.array([0.04, lateral, 0.0]) if active else np.zeros(3)
        alpha = 0.15 + 0.35 * (6.0 < t < 12.0) if active else 0.0
        v_assist = np.array([0.04, -0.4 * x_ref[1], 0.0]) if active else np.zeros(3)
        v_blend = (1 - alpha) * v_user + alpha * v_assist
        x_user = x_user + v_user / rate
        x_ref = x_ref + v_blend / rate
        near = np.array([x_ref[0], 0.0, 0.0])
        buffers.add_reference(layout.pack(
            x_ref=x_ref, x_user=x_user, x_near=near, sigma_near=[0.03, 0.03, 0.03], v_user=v_user,
            v_blend=v_blend, v_assist=v_assist, human_active=float(active)))
        buffers.add_scalar('alpha_lin', alpha)
        buffers.add_scalar('alpha_ang', 0.5 * alpha)
        buffers.add_scalar('c_rs', -6.0 + 0.5 * t)
        buffers.add_scalar('c_hs', max(0.0, alpha - 0.5 / (1 + np.exp(6.0 - 0.5 * t))))
        buffers.add_scalar('c_r', 5.0 + 0.2 * t)
        buffers.add_scalar('c_h', 1.0 - alpha)
        buffers.add_scalar('m_d', 2.0 * alpha)
        buffers.add_scalar('m_da', 1.5 * alpha)


def test_layout_round_trip():
    vals = dict(x_ref=[1, 2, 3], x_user=[4, 5, 6], x_near=[7, 8, 9], sigma_near=[.01, .02, .03],
                v_user=[.1, .2, .3], v_blend=[.4, .5, .6], v_assist=[.7, .8, .9],
                human_active=1.0)
    data = layout.pack(**vals)
    assert len(data) == layout.SIZE == 22
    back = layout.unpack(data)
    for k, v in vals.items():
        np.testing.assert_allclose(back[k], np.atleast_1d(v))


def test_dashboard_renders_synthetic_run(tmp_path):
    clock = _Clock()
    buffers = Buffers(window_s=15.0, clock=clock)
    board = Dashboard('lin', 15.0, 0.8, title='right')
    board.update(buffers)                           # empty buffers must not raise
    _feed(buffers, clock)
    board.update(buffers)
    board.fig.savefig(tmp_path / 'arbitration.png', dpi=60)
    assert (tmp_path / 'arbitration.png').stat().st_size > 10_000
    # the blended reference is closer to the path than the operator alone
    _, ref, _ = buffers.snapshot()
    y_ref = np.abs(ref[:, 1 + 1]).max()
    y_user = np.abs(ref[:, 1 + 4]).max()
    assert y_ref < y_user


def test_bars_follow_the_latest_alpha_and_views_report_deviation():
    clock = _Clock()
    buffers = Buffers(window_s=15.0, clock=clock)
    board = Dashboard('lin', 15.0, 0.8, title='right')
    _feed(buffers, clock)
    clock.t += 0.01
    buffers.add_scalar('alpha_lin', 0.62)
    buffers.add_scalar('alpha_ang', 0.31)
    board.update(buffers)
    assert abs(board.bars[0].get_height() - 0.62) < 1e-12
    assert abs(board.bars[1].get_height() - 0.31) < 1e-12
    titles = [v[0].get_title() for v in board.views]
    assert [t[0] for t in titles] == ['X', 'Y', 'Z']
    # Y: the operator alone strays 10 cm, the blended reference far less
    rms = [float(t.split('rms')[-2].split('cm')[0]) for t in titles]
    assert titles[1].count('rms') == 2 and rms[1] > 0.0
