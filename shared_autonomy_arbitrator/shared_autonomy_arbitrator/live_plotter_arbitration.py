#!/usr/bin/env python3
"""Live view of the shared-autonomy arbitration for one arm.

Answers, while you teleoperate: how much authority does the robot hold, where
does that number come from, and is the blending actually keeping the reference
on the learned path?

Left, bars: live authority alpha, linear and angular. Height = current alpha,
colour on the same green (teleoperation) -> red (autonomy) scale as the RViz
gripper, dotted line = alpha_max, tick = peak over the window.

Middle, last ``window_s`` seconds (shaded = operator commanding motion):
  * where alpha comes from: robot term 0.5*sigmoid(C_Rs) + human term C_Hs;
  * robot confidence C_R = -log(trace Sigma);
  * human confidence C_H = exp(-M_Da/q) with the Mahalanobis distance M_Da
    that feeds it (the row to watch while sweeping q).

Right, one view per task axis X, Y, Z: the learned mean at the phase j* of the
blended reference (black, +-2 sigma tube shaded) against x_ref (coloured by
alpha) and against the operator's command integrated alone (blue dashed,
"plain teleoperation"). The title gives the RMS distance to the mean of each
over the window: if the blending helps, x_ref hugs the mean more closely than
the dashed line. The dashed line is compared with the mean at x_ref's phase, so
a difference in progress along the path also shows up in it.

Topics (arm A, channel C in {lin, ang}):
  /arbitrator/A/alpha_lin, /arbitrator/A/alpha_ang
  /arbitrator/A/reference_debug           (see reference_debug_layout.py)
  /arbitrator/C_R_C, C_H_C, C_Rs_C, C_Hs_C, confidence_debug_C
    (unqualified diagnostics: they mirror whichever arm is arbitrating)

Usage:
  ros2 run shared_autonomy_arbitrator live_plotter_arbitration
  ros2 run shared_autonomy_arbitrator live_plotter_arbitration --ros-args \\
      -p arm:=left -p channel:=ang -p window_s:=60.0 -p alpha_max:=1.0

Change q on the fly and watch the bars and the C_H row react:
  ros2 param set /shared_autonomy_arbitrator q_lin 1.0
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Dict, Optional

import numpy as np

from shared_autonomy_arbitrator import reference_debug_layout as layout

# Same green -> yellow -> red scale as the RViz x_ref gripper
# (arbitrator_node._authority_rgb), a little darker for a white background.
AUTHORITY_STOPS = ((0.0, (0.10, 0.70, 0.15)), (0.5, (0.95, 0.80, 0.05)),
                   (1.0, (0.85, 0.10, 0.10)))

# Bundle published on /arbitrator/confidence_debug_{lin,ang}
# (arbitrator_node._build_confidence_diag).
IDX_M_D = 1
IDX_M_DA = 2

_SCALARS = ('alpha_lin', 'alpha_ang', 'c_r', 'c_rs', 'c_h', 'c_hs', 'm_d', 'm_da')


class Buffers:
    """Thread-safe rolling storage; ROS callbacks write, the plot thread reads.

    Every stream keeps its own timestamps (topics arrive independently) on a
    common axis of seconds since the buffer was created.
    """

    def __init__(self, window_s: float = 30.0, max_rate_hz: float = 250.0,
                 clock=time.monotonic):
        self.window_s = float(window_s)
        self._clock = clock
        self._t0 = clock()
        self._lock = threading.Lock()
        maxlen = max(200, int(self.window_s * max_rate_hz * 1.2))
        self._scalar: Dict[str, deque] = {k: deque(maxlen=maxlen) for k in _SCALARS}
        self._ref: deque = deque(maxlen=maxlen)
        self._path: list = []           # learned-mean points visited (x_near)

    def now(self) -> float:
        return self._clock() - self._t0

    def add_scalar(self, name: str, value: float, t: Optional[float] = None):
        with self._lock:
            self._scalar[name].append((self.now() if t is None else t, float(value)))

    def add_reference(self, data, t: Optional[float] = None):
        fields = layout.unpack(data)
        t = self.now() if t is None else t
        row = np.concatenate([[t], *(fields[name] for name, _ in layout.FIELDS)])
        with self._lock:
            self._ref.append(row)
            near = fields['x_near']
            if not self._path or float(np.linalg.norm(near - self._path[-1])) > 2e-3:
                self._path.append(near.copy())

    def snapshot(self):
        with self._lock:
            scalars = {k: np.array(v, dtype=float).reshape(-1, 2)
                       for k, v in self._scalar.items()}
            ref = np.array(self._ref, dtype=float).reshape(-1, 1 + layout.SIZE)
            path = np.array(self._path, dtype=float).reshape(-1, 3)
        return scalars, ref, path


def _col(name: str) -> slice:
    """Column slice of ``name`` inside a reference row (column 0 is time)."""
    i = 1
    for field, width in layout.FIELDS:
        if field == name:
            return slice(i, i + width)
        i += width
    raise KeyError(name)


def _thin(t: np.ndarray, *series, limit: int = 1500):
    """Stride the samples down to about ``limit`` points for drawing."""
    if len(t) <= limit:
        return (t, *series)
    k = int(np.ceil(len(t) / limit))
    return (t[::k], *(s[::k] for s in series))


def _stream(scalars, name, lo: float):
    """(t, v) of a scalar stream restricted to t >= lo."""
    a = scalars[name]
    if len(a) == 0:
        return np.empty(0), np.empty(0)
    keep = a[:, 0] >= lo
    return a[keep, 0], a[keep, 1]


class Dashboard:
    """Figure plus the code that redraws it from a :class:`Buffers` snapshot."""

    AXES = ('X', 'Y', 'Z')

    def __init__(self, channel: str = 'lin', window_s: float = 30.0,
                 alpha_max: float = 1.0, title: str = 'arbitration'):
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.gridspec import GridSpec

        self.channel = channel
        self.window_s = float(window_s)
        self.alpha_max = float(alpha_max)
        self.cmap = LinearSegmentedColormap.from_list('authority', list(AUTHORITY_STOPS))
        self._norm = Normalize(0.0, 1.0)
        self._shade = []
        self._stack = []
        self._bands = [None] * 3

        fig = plt.figure(figsize=(18, 9), constrained_layout=True)
        self.fig = fig
        try:
            fig.canvas.manager.set_window_title(f'Arbitration ({title}, {channel})')
        except Exception:  # headless backends have no window manager
            pass
        gs = GridSpec(3, 3, figure=fig, width_ratios=[0.9, 3.0, 3.4])

        # -- column 0: alpha bars ------------------------------------------
        self.ax_bar = fig.add_subplot(gs[:, 0])
        self.ax_bar.set_ylim(0.0, 1.0)
        self.ax_bar.set_xlim(-0.6, 1.6)
        self.ax_bar.set_xticks([0, 1], ['linear', 'angular'])
        self.ax_bar.set_ylabel('alpha')
        self.ax_bar.grid(True, axis='y', linestyle='--', alpha=0.35)
        self.ax_bar.axhline(self.alpha_max, color='0.4', ls=':', lw=1.2)
        self.ax_bar.text(1.58, self.alpha_max, 'alpha_max', ha='right', va='bottom',
                         fontsize=8, color='0.35')
        self.bars = self.ax_bar.bar([0, 1], [0.0, 0.0], width=0.62, edgecolor='k',
                                    linewidth=0.8)
        self.bar_text = [self.ax_bar.text(x, 0.0, '', ha='center', va='bottom',
                                          fontsize=13, fontweight='bold')
                         for x in (0, 1)]
        self.bar_peak = [self.ax_bar.plot([x - 0.36, x + 0.36], [0, 0], color='k',
                                          lw=2.0)[0] for x in (0, 1)]
        self.ax_bar.set_title('authority (tick = peak in window)', fontsize=10)

        # -- column 1: alpha terms, C_R, C_H --------------------------------
        def series_axis(row, col, sharex=None):
            ax = fig.add_subplot(gs[row, col], sharex=sharex)
            ax.grid(True, linestyle='--', alpha=0.35)
            return ax

        self.ax_terms = series_axis(0, 1)
        self.ax_terms.set_ylim(0.0, 1.02)
        self.ax_terms.set_ylabel('alpha terms')

        self.ax_cr = series_axis(1, 1, self.ax_terms)
        (self.l_cr,) = self.ax_cr.plot([], [], lw=2.0, color='tab:blue', label='C_R')
        self.ax_cr.set_ylabel('C_R')

        self.ax_ch = series_axis(2, 1, self.ax_terms)
        self.ax_ch.set_ylim(-0.02, 1.02)
        self.ax_ch.set_ylabel('C_H')
        self.ax_ch.set_xlabel('time (s)')
        (self.l_ch,) = self.ax_ch.plot([], [], lw=2.2, color='tab:green', label='C_H')
        self.ax_md = self.ax_ch.twinx()
        self.ax_md.set_ylabel('M_D / M_Da', color='tab:orange')
        (self.l_md,) = self.ax_md.plot([], [], lw=0.9, color='tab:orange', alpha=0.45,
                                       label='M_D (raw)')
        (self.l_mda,) = self.ax_md.plot([], [], lw=1.8, color='tab:orange',
                                        label='M_Da (T_f average)')
        self.ax_ch.legend(handles=[self.l_ch, self.l_md, self.l_mda], loc='upper left',
                          fontsize=8, ncol=3)
        for ax in (self.ax_terms, self.ax_cr):
            plt.setp(ax.get_xticklabels(), visible=False)

        # -- column 2: one view per task axis --------------------------------
        self.views = []
        for i, name in enumerate(self.AXES):
            ax = series_axis(i, 2, self.ax_terms)
            ax.set_ylabel(f'{name.lower()} (m)')
            (l_mean,) = ax.plot([], [], color='k', lw=1.8, label='learned mean  (+-2 sigma)')
            (l_user,) = ax.plot([], [], color='tab:blue', lw=1.2, ls='--',
                                label='operator alone (x_user)')
            lc = LineCollection([], cmap=self.cmap, norm=self._norm, linewidths=2.6)
            ax.add_collection(lc)
            ax.plot([], [], color=self.cmap(0.5), lw=2.6, label='x_ref  (colour = alpha)')
            self.views.append((ax, l_mean, l_user, lc))
            if i < 2:
                plt.setp(ax.get_xticklabels(), visible=False)
        self.views[0][0].legend(loc='upper left', fontsize=8, ncol=3)
        self.views[2][0].set_xlabel('time (s)')
        sm = plt.cm.ScalarMappable(norm=self._norm, cmap=self.cmap)
        cbar = fig.colorbar(sm, ax=[v[0] for v in self.views], fraction=0.03, pad=0.01)
        cbar.set_label('alpha  (green = teleoperation, red = autonomy)')

    # ------------------------------------------------------------------
    def update(self, buffers: Buffers):
        scalars, ref, _path = buffers.snapshot()
        t_now = buffers.now()
        lo = t_now - self.window_s
        self.ax_terms.set_xlim(lo, t_now + 0.03 * self.window_s)

        # alpha bars
        for i, key in enumerate(('alpha_lin', 'alpha_ang')):
            t, v = _stream(scalars, key, lo)
            value = float(v[-1]) if len(v) else 0.0
            self.bars[i].set_height(value)
            self.bars[i].set_facecolor(self.cmap(min(1.0, max(0.0, value))))
            self.bar_text[i].set_position((i, min(value, 0.93) + 0.01))
            self.bar_text[i].set_text(f'{value:.2f}')
            peak = float(v.max()) if len(v) else 0.0
            self.bar_peak[i].set_ydata([peak, peak])

        # operator-active shading (on the terms row)
        for artist in self._shade:
            artist.remove()
        self._shade = []
        r = ref[ref[:, 0] >= lo] if len(ref) else ref
        if len(r):
            act = r[:, _col('human_active')][:, 0] > 0.5
            for ax in [self.ax_terms] + [v[0] for v in self.views]:
                self._shade.append(ax.fill_between(
                    r[:, 0], 0, 1, where=act, step='post', color='0.5', alpha=0.10,
                    transform=ax.get_xaxis_transform(), linewidth=0))

        # alpha decomposition (stacked): robot term + human term
        for artist in self._stack:
            artist.remove()
        self._stack = []
        t_hs, hs = _stream(scalars, 'c_hs', lo)
        t_rs, rs = _stream(scalars, 'c_rs', lo)
        robot_now = human_now = np.nan
        if len(t_hs) > 1 and len(t_rs) > 1:
            t_hs, hs = _thin(t_hs, hs)
            robot = 0.5 / (1.0 + np.exp(-np.interp(t_hs, t_rs, rs)))
            self._stack = self.ax_terms.stackplot(
                t_hs, robot, hs, colors=['tab:blue', 'tab:green'], alpha=0.55,
                labels=['robot term 0.5*sigmoid(C_Rs)', 'human term C_Hs'])
            self.ax_terms.legend(loc='upper left', fontsize=8, ncol=2)
            robot_now, human_now = float(robot[-1]), float(hs[-1])

        t, v = _stream(scalars, 'c_r', lo)
        self.l_cr.set_data(*_thin(t, v))
        self._rescale(self.ax_cr)
        t, v = _stream(scalars, 'c_h', lo)
        self.l_ch.set_data(*_thin(t, v))
        t, v = _stream(scalars, 'm_d', lo)
        self.l_md.set_data(*_thin(t, v))
        t, v = _stream(scalars, 'm_da', lo)
        self.l_mda.set_data(*_thin(t, v))
        self._rescale(self.ax_md, floor=0.0, min_span=1.0)

        if len(r):
            self._update_views(scalars, r)
        self._retitle(scalars, robot_now, human_now)

    # ------------------------------------------------------------------
    def _update_views(self, scalars, r):
        t = r[:, 0]
        x_ref, x_user = r[:, _col('x_ref')], r[:, _col('x_user')]
        mean, std = r[:, _col('x_near')], r[:, _col('sigma_near')]
        ta, alpha = scalars['alpha_lin'][:, 0], scalars['alpha_lin'][:, 1]
        colour = np.clip(np.interp(t, ta, alpha), 0.0, 1.0) if len(ta) else np.zeros(len(t))
        for i, (ax, l_mean, l_user, lc) in enumerate(self.views):
            tt, ref_i, user_i, mean_i, std_i, col_i = _thin(
                t, x_ref[:, i], x_user[:, i], mean[:, i], std[:, i], colour)
            l_mean.set_data(tt, mean_i)
            l_user.set_data(tt, user_i)
            if len(tt) > 1:
                pts = np.column_stack([tt, ref_i])
                lc.set_segments(np.stack([pts[:-1], pts[1:]], axis=1))
                lc.set_array(col_i[:-1])
            if self._bands[i] is not None:
                self._bands[i].remove()
            self._bands[i] = ax.fill_between(tt, mean_i - 2 * std_i, mean_i + 2 * std_i,
                                             color='0.5', alpha=0.22, linewidth=0)
            stack = np.concatenate([mean_i - 2 * std_i, mean_i + 2 * std_i, ref_i, user_i])
            lo_y, hi_y = float(stack.min()), float(stack.max())
            pad = max(0.02, 0.08 * (hi_y - lo_y))
            ax.set_ylim(lo_y - pad, hi_y + pad)
            dev_ref = x_ref[:, i] - mean[:, i]
            dev_user = x_user[:, i] - mean[:, i]
            rms = lambda d: 100.0 * float(np.sqrt(np.mean(d ** 2)))
            ax.set_title(
                f"{self.AXES[i]}  |x_ref - mean|:  now {100 * abs(dev_ref[-1]):.1f} cm, "
                f"rms {rms(dev_ref):.1f} cm      operator alone: rms {rms(dev_user):.1f} cm",
                fontsize=10)

    @staticmethod
    def _rescale(ax, floor: Optional[float] = None, min_span: float = 0.0):
        """Autoscale y over the visible lines with a little headroom."""
        ys = [ln.get_ydata() for ln in ax.get_lines() if len(ln.get_ydata())]
        if not ys:
            return
        y = np.concatenate(ys)
        y = y[np.isfinite(y)]
        if not len(y):
            return
        lo, hi = float(y.min()), float(y.max())
        if floor is not None:
            lo = floor
        span = max(hi - lo, min_span)
        if floor is None:
            lo -= 0.05 * span
        ax.set_ylim(lo, lo + 1.12 * span)

    def _retitle(self, scalars, robot_term, human_term):
        def last(name):
            a = scalars[name]
            return float(a[-1, 1]) if len(a) else float('nan')
        total = robot_term + human_term
        cap = '  (capped)' if total > self.alpha_max else ''
        self.ax_terms.set_title(
            f"alpha = robot term {robot_term:.2f} + human term {human_term:.2f} = "
            f"{total:.2f}{cap}", fontsize=10)
        self.ax_cr.set_title(f"robot confidence C_R = {last('c_r'):.2f}   "
                             f"(C_Rs = {last('c_rs'):+.1f})", fontsize=10)
        self.ax_ch.set_title(f"human confidence C_H = {last('c_h'):.2f}   "
                             f"M_D = {last('m_d'):.2f}   M_Da = {last('m_da'):.2f}",
                             fontsize=10)


# ----------------------------------------------------------------------
# ROS glue
# ----------------------------------------------------------------------
def make_node(buffers_factory=Buffers):
    """Build the subscriber node (imports rclpy lazily so the dashboard and the
    buffers stay importable, and testable, without a ROS environment)."""
    from rclpy.node import Node
    from std_msgs.msg import Float64, Float64MultiArray

    class ArbitrationPlotterNode(Node):
        def __init__(self):
            super().__init__('live_plotter_arbitration')
            self.declare_parameter('arm', 'auto')
            self.declare_parameter('channel', 'lin')
            self.declare_parameter('window_s', 30.0)
            self.declare_parameter('alpha_max', 1.0)
            gp = self.get_parameter
            self.arm = str(gp('arm').get_parameter_value().string_value).strip().lower()
            self.channel = str(gp('channel').get_parameter_value().string_value).strip().lower()
            if self.channel not in ('lin', 'ang'):
                self.get_logger().warn(f"Unknown channel '{self.channel}'; using 'lin'.")
                self.channel = 'lin'
            self.window_s = max(2.0, gp('window_s').get_parameter_value().double_value)
            self.alpha_max = gp('alpha_max').get_parameter_value().double_value
            self.buffers = buffers_factory(window_s=self.window_s)

            b, ch = self.buffers, self.channel

            def scalar(topic, key):
                self.create_subscription(
                    Float64, topic, lambda m, k=key: b.add_scalar(k, m.data), 10)

            # 'auto': follow whichever arm is arbitrating. Only an arbitrating
            # arm publishes its reference_debug, so the first one heard wins;
            # the unqualified C_R/C_H streams below mirror that same arm.
            self.followed = None if self.arm == 'auto' else self.arm
            arms = ('left', 'right') if self.arm == 'auto' else (self.arm,)

            def follow(arm):
                if self.followed is None:
                    self.followed = arm
                    self.get_logger().info(f"Following the {arm} arm.")
                return self.followed == arm

            for arm in arms:
                for key in ('alpha_lin', 'alpha_ang'):
                    self.create_subscription(
                        Float64, f'/arbitrator/{arm}/{key}',
                        lambda m, a=arm, k=key: b.add_scalar(k, m.data) if self.followed == a else None,
                        10)
            scalar(f'/arbitrator/C_R_{ch}', 'c_r')
            scalar(f'/arbitrator/C_Rs_{ch}', 'c_rs')
            scalar(f'/arbitrator/C_H_{ch}', 'c_h')
            scalar(f'/arbitrator/C_Hs_{ch}', 'c_hs')

            def confidence(msg):
                if len(msg.data) > IDX_M_DA:
                    b.add_scalar('m_d', msg.data[IDX_M_D])
                    b.add_scalar('m_da', msg.data[IDX_M_DA])

            self.create_subscription(
                Float64MultiArray, f'/arbitrator/confidence_debug_{ch}', confidence, 10)
            for arm in arms:
                self.create_subscription(
                    Float64MultiArray, layout.topic(arm),
                    lambda m, a=arm: (b.add_reference(m.data)
                                      if len(m.data) >= layout.SIZE and follow(a) else None),
                    10)
            self.get_logger().info(
                f"Arbitration plotter: arm={self.arm} channel={ch} window={self.window_s:g}s")

    return ArbitrationPlotterNode()


def main(args=None):
    import rclpy
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    rclpy.init(args=args)
    node = make_node()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    board = Dashboard(node.channel, node.window_s, node.alpha_max, title=node.arm)
    _ani = FuncAnimation(  # noqa: F841 - keep the reference alive
        board.fig, lambda _f: board.update(node.buffers), interval=100,
        blit=False, cache_frame_data=False)
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
