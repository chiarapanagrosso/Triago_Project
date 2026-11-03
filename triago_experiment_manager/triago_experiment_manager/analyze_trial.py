#!/usr/bin/env python3
"""Data-sanity check of recorded trial(s): PNG dashboards + a pass/warn/fail report.

Run it after a trial to verify that the experiment manager recorded what the
analysis will need. It deliberately computes NO study metrics (path length,
SPARC, forces statistics, ...): those belong to the offline analysis. For each
trial folder (``bag/`` + ``trial.yaml`` + ``events.jsonl`` written by the
experiment manager) it writes, IN THAT FOLDER:

    plots/plot_health.png    every requested topic: message raster over time
                             (dropouts show as white gaps) + mean rate vs the
                             expected minimum, with the verdict and the issues
    plots/plot_triago_right.png   robot-side telemetry, RIGHT arm   (4x3 panels)
    plots/plot_triago_left.png    robot-side telemetry, LEFT  arm
    plots/plot_haption.png        device-side telemetry (one handle for the whole
                             trial; shading shows which arm is assisted)

    data_check.txt / data_check.json   the same verdict in text / machine form

A panel whose topic is missing shows "no data": that is the check. BOTH arms
are always drawn (the assisted spans are tinted, every arm switch is marked) and the
Haption figure is
CASE-ADAPTIVE from trial.yaml: the device force/torque rows are always shown,
the sync/guidance rows only with haptic feedback and the alpha/blend rows
only with blending.

Time axis: recorder receive time (wall clock) since the first message, shared
by all topics and by the manager events (dashed vertical lines).

Usage (sourced ROS 2 environment; bag reading needs rosbag2). The trial is
selected by participant ID, condition and world (all three required):
  ros2 run triago_experiment_manager analyze_trial --participant P0001 --condition C --world shield_world
Optional: --session <session_dir_name> (when the participant has several sessions),
--root <dataset_root> (default: the study's output root). If several attempts of that
condition/world exist, each one is analyzed. Exit status is 1 if no trial matches or
any trial FAILS the check.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from triago_experiment_manager import trial_data as td  # noqa: E402

CHECK_JSON = "data_check.json"
CHECK_TXT = "data_check.txt"
PLOTS_DIR = "plots"                  # subfolder of the trial folder that receives every PNG

# ---------------------------------------------------------------- what to check (EDIT ME)
# (topic template, kind, min mean rate [Hz], required only with "F"eedback / "B"lending / None)
#   stream  : must flow all trial long       -> FAIL if missing, WARN if slow / with gaps
#   soft    : normally flows, may be absent  -> WARN
#   event   : sparse / on change / gated     -> never judged, only shown
#   expected_event : sparse, but a successful trial must have some -> WARN if empty
#   latched : published once and latched     -> FAIL if missing
# requires: None | "F" only with haptic feedback | "B" only with blending |
#   "P" per-arm topic judged only for the task's PRIMARY arm (PRIMARY_ARMS_BY_TASK)
# Rates are wall-clock minimums, deliberately low: tune them after a few real trials.
TOPIC_SPEC: list[tuple] = [
    ("/clock", "stream", 10, None),
    ("/joint_states", "stream", 10, None),
    ("/qp_debug/ee_real", "stream", 10, None),
    ("/qp/target_state/{arm}", "stream", 10, None),
    ("/teleop/target_state/{arm}", "stream", 5, None),
    ("/arm_{arm}_joint_space_controller_vel/joint_velocity_cmd", "stream", 10, None),
    ("/arbitrator/{arm}/reference_debug", "stream", 10, "P"),
    ("/arbitrator/{arm}/alpha_lin", "stream", 10, "P"),
    ("/arbitrator/{arm}/alpha_ang", "stream", 10, "P"),
    ("/arbitrator/{arm}/j_star", "stream", 10, "P"),
    ("/arbitrator/guidance_geometry/{arm}", "soft", 10, "P"),
    ("/virtuose/pose", "stream", 50, None),
    ("/virtuose/velocity", "stream", 50, None),
    ("/virtuose/force_cmd", "stream", 50, None),
    ("/haption_force_manager/debug/sync_wrench", "event", None, None),   # only while the clutch tether is active
    ("/haption_force_manager/debug/guidance_wrench", "stream", 50, "F"),
    ("/virtuose/deadman", "event", None, None),
    ("/virtuose/buttons", "event", None, None),
    ("/virtuose/feedback_enabled", "event", None, None),
    ("/teleop/active_arm", "event", None, None),
    ("/grasp_module/grasp_state", "expected_event", None, None),
    ("/experiment/events", "event", None, None),
    ("/handover/assistance_arm", "latched", None, None),
    ("/prodmp/generalization/{arm}", "latched", None, "P"),
    ("/perception/world_snapshot", "latched", None, None),
    ("/tf_static", "latched", None, None),
    ("/triago/cbf_val", "soft", 5, None),
    ("/qp_debug/slack_scalar", "soft", 0.5, None),     # debug group, ~2 Hz in practice
    ("/qp_debug/freq_qp", "soft", 0.1, None),
    ("/triago/freq_cbf", "soft", 0.1, None),
    ("/tf", "soft", 2, None),
]
# Both arms are ALWAYS plotted and checked; which one is assisted is shown on the
# figures (tint + switch markers). Only the arbitrator/ProDMP topics ("P") are
# judged on the task's primary arm.
DEFAULT_ARMS = ("right", "left")
# Arm assisted from the start; the other arm of right_arm_handover (left) only
# gets arbitrator/ProDMP topics once the handover skill is armed.
PRIMARY_ARMS_BY_TASK = {"right_arm_handover": ("right",), "left_arm_pick": ("left",)}
MAX_GAP_S = 1.0                      # longest silence tolerated on a stream topic
DURATION_TOLERANCE = (0.9, 60.0)     # bag >= 0.9*trial duration, <= trial duration + 60 s

# Topics decoded for the dashboards (everything else is only counted/time-stamped).
PLOT_TOPICS = {
    "/qp_debug/ee_real", "/virtuose/pose", "/virtuose/velocity", "/virtuose/force_cmd",
    "/virtuose/buttons", "/virtuose/deadman", "/grasp_module/grasp_state",
    "/handover/assistance_arm", "/teleop/active_arm", "/virtuose/active_arm",
    "/triago/cbf_val", "/qp_debug/slack_scalar", "/qp_debug/freq_qp", "/triago/freq_cbf",
    "/haption_force_manager/debug/sync_wrench", "/haption_force_manager/debug/guidance_wrench",
    "/qp_debug/lagrange_joints_multipliers", "/qp_debug/lagrange_cbf_multipliers",
    "/qp_debug/clf_gamma", "/qp_debug/manip_info",
} | {t.format(arm=a) for a in ("right", "left") for t in (
    "/qp/target_state/{arm}", "/teleop/target_state/{arm}",
    "/arm_{arm}_joint_space_controller_vel/joint_velocity_cmd",
    "/arbitrator/{arm}/reference_debug", "/arbitrator/{arm}/alpha_lin",
    "/arbitrator/{arm}/alpha_ang", "/arbitrator/{arm}/j_star")}
FIRST_LAST_TOPICS = {"/clock"}       # only the first/last message (simulation time span)

# Layout of /arbitrator/<arm>/reference_debug (shared_autonomy_arbitrator/reference_debug_layout.py).
REF_FIELDS = (("x_ref", 3), ("x_user", 3), ("x_near", 3), ("sigma_near", 3),
              ("v_user", 3), ("v_blend", 3), ("v_assist", 3), ("human_active", 1))
GRASP_HELD = (2, 4)                  # GraspStateUpdate.ATTACHED, HOLDING

# Per-arm colour convention (matches the original plotter).
ARM_COLOR = {"right": "#d62728", "left": "#1f77b4"}   # red / blue
ARM_BAND = {"right": "#ffd5d5", "left": "#d5e6ff"}
JOINT_COLORS = plt.cm.jet(np.linspace(0, 1, 7))
XYZ_COLORS = ("#d62728", "#2ca02c", "#1f77b4")        # x, y, z
STATUS_COLOR = {"OK": "#2ca02c", "LOW": "#ff7f0e", "GAPS": "#ff7f0e", "MISSING": "#d62728",
                "EXPECTED": "#ff7f0e",
                "EMPTY": "#bbbbbb", "NOT_REQUESTED": "#9467bd"}
# Haption Desktop wrench limits (see haption_force_manager configs); dashed on the force plots.
MAX_DEVICE_FORCE = 10.0     # N
MAX_DEVICE_TORQUE = 0.8     # Nm


def _apply_style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.titlesize": 14,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
        "lines.linewidth": 1.2, "axes.linewidth": 0.8,
        "savefig.dpi": 150, "savefig.bbox": "tight",
    })


# ---------------------------------------------------------------- discovery
def default_root() -> str:
    """<default_output_root>/<study name> from the packaged study_config.yaml."""
    try:
        import yaml
        from ament_index_python.packages import get_package_share_directory
        share = Path(get_package_share_directory("triago_experiment_manager"))
        study = yaml.safe_load((share / "config" / "study_config.yaml").read_text())["study"]
        return str(Path(study["default_output_root"]).expanduser() / study["name"])
    except Exception:                                # noqa: BLE001
        return os.getcwd()


def find_trials(path: str) -> list[str]:
    """Trial folders (those holding ``bag/metadata.yaml``) under ``path``."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(os.path.join(path, "bag", "metadata.yaml")):
        return [path]
    if os.path.isfile(os.path.join(path, "metadata.yaml")):      # a bare bag directory
        return [path]
    trials = []
    for root, dirs, files in os.walk(path):
        if os.path.isfile(os.path.join(root, "bag", "metadata.yaml")):
            trials.append(root)
            dirs[:] = []
    return sorted(trials)


def select_trials(root: str, participant: str, condition: str, world: str,
                  session: str | None = None) -> list[str]:
    """Trial folders of `participant` whose trial.yaml has this condition and world
    (several attempts of the same condition/world are all returned)."""
    base = Path(os.path.expanduser(root)) / participant
    if session:
        base = base / session
    if not base.is_dir():
        return []
    found = []
    for trial_dir in find_trials(str(base)):
        try:
            trial = td.load_trial(Path(trial_dir))
        except Exception:                            # noqa: BLE001
            continue
        cond = str(trial.get("condition", trial.get("label", ""))).strip().lower()
        if cond == condition.strip().lower() and str(trial.get("world", "")) == world:
            found.append(trial_dir)
    return found


def _bag_dir(trial_dir: str) -> str:
    inner = os.path.join(trial_dir, "bag")
    return inner if os.path.isfile(os.path.join(inner, "metadata.yaml")) else trial_dir


# ---------------------------------------------------------------- plot utils
def _no_data(ax, title=""):
    ax.text(0.5, 0.5, "no data", ha="center", va="center",
            transform=ax.transAxes, color="#999")
    if title:
        ax.set_title(title)


def _shade_true(ax, t, mask, color, label, alpha=0.25):
    t = np.asarray(t); mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return
    edges = np.diff(mask.astype(int))
    starts = list(np.where(edges == 1)[0] + 1)
    ends = list(np.where(edges == -1)[0] + 1)
    if mask[0]:
        starts = [0] + starts
    if mask[-1]:
        ends = ends + [len(mask) - 1]
    first = True
    for s, e in zip(starts, ends):
        ax.axvspan(t[s], t[e], color=color, alpha=alpha, lw=0,
                   label=label if first else None)
        first = False


def _shade_grasp(ax, series, arm):
    """Band while THIS arm holds the object (grasp phase ATTACHED/HOLDING)."""
    gs = series.get("/grasp_module/grasp_state")
    if gs is None or not len(gs) or gs.col("grasp_phase") is None or gs.col("arm") is None:
        return
    mine = np.array([str(a) == arm for a in gs.col("arm")])
    if not mine.any():
        return
    held = np.isin(np.asarray(gs.col("grasp_phase"))[mine], GRASP_HELD)
    _shade_true(ax, gs.t[mine], held, "#cce5ff", "object held")


def _mark_switches(ax, t_act, right_active):
    """Solid black line + arrow label at every change of the assisted arm."""
    if t_act is None or len(t_act) < 2:
        return
    for i in np.where(np.diff(right_active.astype(int)) != 0)[0] + 1:
        ax.axvline(t_act[i], color="black", lw=1.4, alpha=0.85, zorder=5)
        ax.text(t_act[i], 1.0, "→ right" if right_active[i] else "→ left", rotation=90,
                transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=7,
                fontweight="bold", zorder=6)


def _shade_active(ax, t_act, right_active, arm):
    """Tint the spans where THIS arm is the assisted one (t_act must already be
    extended to the trial end, see _extend_active) and mark every arm switch."""
    if t_act is None:
        return
    is_this = right_active if arm == "right" else ~right_active
    _shade_true(ax, t_act, is_this, ARM_COLOR[arm], f"{arm} arm assisted", alpha=0.10)
    _mark_switches(ax, t_act, right_active)


def _shade_arms(ax, t_act, right_active):
    """Both arms' assisted spans, one colour per arm (device figure)."""
    if t_act is None:
        return
    for arm in ("right", "left"):
        _shade_true(ax, t_act, right_active if arm == "right" else ~right_active,
                    ARM_COLOR[arm], f"{arm} arm assisted", alpha=0.12)
    _mark_switches(ax, t_act, right_active)


def _extend_active(t_act, right_active, t_end):
    """Hold the last arm selection until `t_end`: the topic is latched / on-change,
    so a single message means "this arm for the whole trial"."""
    if t_act is None or len(t_act) == 0 or t_end <= t_act[-1]:
        return t_act, right_active
    return np.append(t_act, t_end), np.append(right_active, right_active[-1])


def _assist_summary(t_act, right_active):
    """One line for the figure title: which arm was assisted when, and the switches."""
    if t_act is None or len(t_act) == 0:
        return "assisted arm: unknown (no arm-selection topic recorded)"
    spans, start = [], 0
    for i in range(1, len(t_act)):
        if right_active[i] != right_active[start] or i == len(t_act) - 1:
            spans.append(f"{'RIGHT' if right_active[start] else 'LEFT'} "
                         f"{t_act[start]:.1f}-{t_act[i]:.1f}s")
            start = i
    switches = int(np.count_nonzero(np.diff(right_active.astype(int))))
    return "assisted arm: " + " → ".join(spans) + f"   |   switches: {switches}"


def _mark_events(ax, events):
    for name, t in events:
        if name in ("TRIAL_START", "TRIAL_END", "TASK_SUCCESS", "TASK_FAILURE", "TRIAL_ABORT"):
            ax.axvline(t, color="#555", ls="--", lw=0.8, alpha=0.6)


def _zoh_cols(t_target, t_src, M):
    """Zero-order-hold resample of an (N, k) step signal onto t_target."""
    if t_src is None or len(t_src) == 0:
        return None
    idx = np.searchsorted(np.asarray(t_src), np.asarray(t_target), side="right") - 1
    idx = np.clip(idx, 0, len(M) - 1)
    return np.asarray(M)[idx]


def _legend(ax, **kw):
    if ax.get_legend_handles_labels()[1]:
        ax.legend(**{"loc": "best", "fontsize": 7, **kw})


def _active_mask_on(t_target, t_act, right_active, arm):
    """Boolean mask on t_target that is True while THIS arm is the assisted one.
    Returns None if no arm-selection signal is available."""
    if t_act is None or right_active is None:
        return None
    is_this = right_active if arm == "right" else ~right_active
    m = _zoh_cols(t_target, t_act, np.asarray(is_this).reshape(-1, 1))
    return None if m is None else m[:, 0].astype(bool)


def _ref_field(ref, name):
    """Columns of one reference_debug field as (N, width) or None."""
    if ref is None or not len(ref):
        return None
    start = 0
    for field, width in REF_FIELDS:
        if field == name:
            return td.stack(ref, [f"data[{start + k}]" for k in range(width)])
        start += width
    return None


def _kv(series, topic, col="data"):
    s = series.get(topic)
    c = None if s is None else s.col(col)
    return (s, np.asarray(c, dtype=float)) if c is not None and len(s) else (None, None)


# ---------------------------------------------------------------- health dashboard
def make_health_dashboard(report, trial, events, stamps, out_path):
    """Message raster (dropouts) + mean rate vs expected minimum, one row per topic."""
    rows = [r for r in report["topics"] if r["status"] != "NOT_REQUESTED" or r["count"]]
    n = max(len(rows), 1)
    dur = max(report["bag_duration_s"], 1.0)
    bins = int(np.ceil(dur))
    raster = np.zeros((n, bins))
    for i, r in enumerate(rows):
        t = stamps.get(r["topic"])
        if t is not None and len(t):
            raster[i] = np.histogram(t, bins=bins, range=(0, bins))[0] > 0

    header, row_h = 2.4, 0.2                         # inches
    body = max(n * row_h, 2.0)
    height = header + body + 1.6
    fig = plt.figure(figsize=(16, height))
    gs = fig.add_gridspec(2, 2, height_ratios=[header, body], width_ratios=[3, 1.4],
                          hspace=0.06, wspace=0.05, top=1 - 0.7 / height, bottom=0.8 / height)
    fig.suptitle(_title(trial, None, f"Data check: {report['verdict']}"),
                 fontsize=14, fontweight="bold")

    ax = fig.add_subplot(gs[0, :])
    ax.axis("off")
    lines = [f"bag {report['bag_duration_s']:.1f}s | trial {report['trial_duration_s']}s | "
             f"sim/wall {report['rtf'] if report['rtf'] is None else round(report['rtf'], 2)} | "
             f"rosbag exit {trial.get('rosbag_returncode')} | outcome {trial.get('outcome')}"]
    shown = [f"[{lv}] {m}" for lv, m in report["issues"] if lv != "INFO"][:9]
    lines += shown or ["no FAIL / WARN issues"]
    if sum(lv != "INFO" for lv, _ in report["issues"]) > len(shown):
        lines.append("... see data_check.txt")
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=9,
            color={"OK": "#1a7f1a", "WARN": "#b36b00", "FAIL": "#b00020"}[report["verdict"]])

    axr = fig.add_subplot(gs[1, 0])
    axr.imshow(raster, aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest",
               extent=(0, bins, n - 0.5, -0.5))
    axr.set_yticks(range(n)); axr.set_yticklabels([r["topic"] for r in rows], fontsize=6)
    for tick, r in zip(axr.get_yticklabels(), rows):
        tick.set_color(STATUS_COLOR.get(r["status"], "#000"))
    axr.set_xlabel("t [s]  (black = at least one message in that second)")
    axr.grid(False)
    _mark_events(axr, events)

    axb = fig.add_subplot(gs[1, 1], sharey=axr)
    rates = np.array([max(r["rate_hz"], 1e-2) for r in rows])
    axb.barh(range(n), rates, color=[STATUS_COLOR.get(r["status"], "#888") for r in rows])
    for i, r in enumerate(rows):
        if r["min_hz"]:
            axb.plot([r["min_hz"]] * 2, [i - 0.4, i + 0.4], color="k", lw=1.2)
    axb.set_xscale("log"); axb.set_xlabel("mean rate [Hz]   (| = expected minimum)")
    plt.setp(axb.get_yticklabels(), visible=False)
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------- TRIAGO (robot) dashboard
def _quat_cols(series, prefix):
    """(N, 4) xyzw array of a quaternion flattened under `prefix`, or None."""
    return td.stack(series, [f"{prefix}.{c}" for c in "xyzw"]) if series else None


def _unit_quats(Q):
    """Row-normalised quaternions; rows with (near-)zero norm become NaN."""
    n = np.linalg.norm(Q, axis=1, keepdims=True)
    return np.where(n > 1e-6, Q / np.where(n > 1e-6, n, 1.0), np.nan)


def _quat_rpy_deg(Q):
    """Unwrapped roll/pitch/yaw [deg] from (N, 4) xyzw quaternions."""
    x, y, z, w = _unit_quats(Q).T
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.degrees(np.column_stack([np.unwrap(roll), np.unwrap(pitch), np.unwrap(yaw)]))


def _quat_angle_deg(Qa, Qb):
    """Geodesic angle [deg] between two (N, 4) xyzw quaternion series."""
    d = np.abs(np.sum(_unit_quats(Qa) * _unit_quats(Qb), axis=1))
    return np.degrees(2 * np.arccos(np.clip(d, 0.0, 1.0)))


def _plot_assisted(ax, t, y, mask, color, label, lw=1.1, **kw):
    """Colour while THIS arm is assisted, thin grey otherwise (a stale/idle
    arm's signal stays visible instead of vanishing)."""
    if mask is None:
        ax.plot(t, y, color=color, lw=lw, label=label, **kw)
        return
    ax.plot(t, y, color="#bbbbbb", lw=0.7, label="not assisted" if (~mask).any() else None)
    ax.plot(t, np.where(mask, y, np.nan), color=color, lw=lw, label=label, **kw)


def _arm_cols(arr, arm, per_arm):
    """Columns of `arr` that belong to `arm` for layouts [left..., right...]."""
    return None if arr is None else arr[:, (0 if arm == "left" else per_arm):][:, :per_arm]


def make_triago_dashboard(series, trial, arm, events, t_act, right_active, out_path):
    """Robot-side telemetry for ONE arm, 4x3. Always drawn for BOTH arms; the
    assisted spans of this arm are tinted and every arm switch is marked."""
    col = ARM_COLOR[arm]
    fig = plt.figure(figsize=(16, 16))
    gs = fig.add_gridspec(4, 3, hspace=0.48, wspace=0.28)
    fig.suptitle(_title(trial, arm, "TRIAGo (robot)") + "\n" + _assist_summary(t_act, right_active),
                 fontsize=13, fontweight="bold")

    ee = series.get("/qp_debug/ee_real")
    P = td.stack(ee, [f"ee_pose_{arm}.position.{c}" for c in "xyz"]) if ee else None
    Qe = _quat_cols(ee, f"ee_pose_{arm}.orientation")
    amask = None if ee is None else _active_mask_on(ee.t, t_act, right_active, arm)

    # (0,0) EE path -- top view (x-y)
    ax = fig.add_subplot(gs[0, 0])
    if P is not None and len(P) > 1:
        ax.plot(P[:, 0], P[:, 1], "-", color=col, lw=1.2)
        ax.plot(P[0, 0], P[0, 1], "o", color="green", ms=6, label="start")
        ax.plot(P[-1, 0], P[-1, 1], "X", color="black", ms=7, label="end")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title("EE path (top)")
        _legend(ax)
    else:
        _no_data(ax, "EE path (top)")

    # (0,1) EE position x/y/z vs time (+ assisted-arm / grasp shading)
    ax = fig.add_subplot(gs[0, 1])
    if P is not None and len(P) > 1:
        for k, lab in enumerate(("x", "y", "z")):
            ax.plot(ee.t, P[:, k], lw=1.0, color=XYZ_COLORS[k], label=lab)
        _shade_active(ax, t_act, right_active, arm)
        _shade_grasp(ax, series, arm)
        _mark_events(ax, events)
        ax.set_xlabel("t [s]"); ax.set_ylabel("pos [m]"); ax.set_title("EE position")
        _legend(ax, ncol=3)
    else:
        _no_data(ax, "EE position")

    # (0,2) EE orientation as unwrapped roll/pitch/yaw
    ax = fig.add_subplot(gs[0, 2])
    if Qe is not None and len(Qe) > 1 and np.isfinite(Qe).any():
        rpy = _quat_rpy_deg(Qe)
        for k, lab in enumerate(("roll", "pitch", "yaw")):
            ax.plot(ee.t, rpy[:, k], lw=1.0, color=XYZ_COLORS[k], label=lab)
        _shade_active(ax, t_act, right_active, arm)
        _shade_grasp(ax, series, arm)
        _mark_events(ax, events)
        ax.set_xlabel("t [s]"); ax.set_ylabel("angle [deg]"); ax.set_title("EE orientation (RPY)")
        _legend(ax, ncol=3)
    else:
        _no_data(ax, "EE orientation (RPY)")

    # (1,0)/(1,1) Tracking errors against the EE actually reached:
    #   QP target   = /qp/target_state  (what the QP is asked to track, i.e. the
    #                 arbitrated reference x_ref when assistance is on)
    #   operator    = /teleop/target_state (the raw user command, before arbitration)
    tgt = series.get(f"/qp/target_state/{arm}")
    usr = series.get(f"/teleop/target_state/{arm}")
    for c, kind in ((0, "pos"), (1, "rot")):
        ax = fig.add_subplot(gs[1, c])
        title = "Position error to real EE" if kind == "pos" else "Orientation error to real EE"
        drew = False
        for src, color, label, ls in ((tgt, col, "QP target", "-"),
                                      (usr, "#555555", "operator command", "--")):
            if ee is None or src is None or len(ee) < 2:
                continue
            if kind == "pos":
                A, B = td.stack(src, [f"pose.position.{k}" for k in "xyz"]), P
            else:
                A, B = _quat_cols(src, "pose.orientation"), Qe
            if A is None or B is None:
                continue
            A = _zoh_cols(ee.t, src.t, A)
            err = np.linalg.norm(A - B, axis=1) if kind == "pos" else _quat_angle_deg(A, B)
            if label == "QP target":
                _plot_assisted(ax, ee.t, err, amask, color, label)
            else:
                ax.plot(ee.t, np.where(amask, err, np.nan) if amask is not None else err,
                        color=color, lw=0.9, ls=ls, label=label)
            drew = True
        if drew:
            _shade_active(ax, t_act, right_active, arm)
            _shade_grasp(ax, series, arm)
            ax.set_xlabel("t [s]"); ax.set_ylabel("[m]" if kind == "pos" else "[deg]")
            ax.set_title(title)
            _legend(ax)
        else:
            _no_data(ax, title)

    # (1,2) Joint velocity commanded to the arm controller (7 joints)
    ax = fig.add_subplot(gs[1, 2])
    jv = series.get(f"/arm_{arm}_joint_space_controller_vel/joint_velocity_cmd")
    Q = td.stack(jv, [f"data[{j}]" for j in range(7)]) if jv else None
    if Q is not None and len(Q):
        for j in range(Q.shape[1]):
            ax.plot(jv.t, Q[:, j], lw=0.8, color=JOINT_COLORS[j], label=f"J{j+1}")
        _shade_active(ax, t_act, right_active, arm)
        ax.set_xlabel("t [s]"); ax.set_ylabel(r"$\dot{q}$ [rad/s]")
        ax.set_title("Joint velocity command")
        ax.legend(loc="best", fontsize=6, ncol=2)
    else:
        _no_data(ax, "Joint velocity command")

    # (2,0) Arbitration: authority alpha (lin/ang) and phase j*
    ax = fig.add_subplot(gs[2, 0])
    sl, al = _kv(series, f"/arbitrator/{arm}/alpha_lin")
    sa, aa = _kv(series, f"/arbitrator/{arm}/alpha_ang")
    sj, js = _kv(series, f"/arbitrator/{arm}/j_star")
    if al is not None or aa is not None or js is not None:
        if al is not None:
            ax.plot(sl.t, al, color="#ff7f0e", lw=1.1, label=r"$\alpha_{lin}$")
        if aa is not None:
            ax.plot(sa.t, aa, color="#9467bd", lw=1.1, label=r"$\alpha_{ang}$")
        ax.set_ylim(-0.05, 1.05); ax.set_ylabel(r"$\alpha$")
        if js is not None:
            ax2 = ax.twinx()
            ax2.plot(sj.t, js, color="#2ca02c", lw=1.0, label="j* (phase)")
            ax2.set_ylabel("j*", color="#2ca02c"); ax2.grid(False)
        _shade_active(ax, t_act, right_active, arm)
        ax.set_xlabel("t [s]"); ax.set_title("Authority α and phase j*")
        _legend(ax)
    else:
        _no_data(ax, "Authority and phase")

    # (2,1) reference_debug: operator-only reference x_user, blended x_ref and the
    # learned mean x_near, as distances; human_active shaded.
    ax = fig.add_subplot(gs[2, 1])
    ref = series.get(f"/arbitrator/{arm}/reference_debug")
    xr, xu, xn = (_ref_field(ref, k) for k in ("x_ref", "x_user", "x_near"))
    if xr is not None and xu is not None and xn is not None:
        sg = _ref_field(ref, "sigma_near")
        ax.plot(ref.t, np.linalg.norm(xr - xu, axis=1), color="#ff7f0e", lw=1.1,
                label=r"$\|x_{ref}-x_{user}\|$ (assistance offset)")
        ax.plot(ref.t, np.linalg.norm(xr - xn, axis=1), color=col, lw=1.1,
                label=r"$\|x_{ref}-x_{near}\|$ (to learned mean)")
        if sg is not None:
            ax.plot(ref.t, np.linalg.norm(sg, axis=1), color="#888", ls="--", lw=0.9,
                    label=r"$\|\sigma_{near}\|$ (tube)")
        ha = _ref_field(ref, "human_active")
        if ha is not None:
            _shade_true(ax, ref.t, ha[:, 0] > 0.5, "#e0f2e0", "human active")
        _shade_active(ax, t_act, right_active, arm)
        _mark_events(ax, events)
        ax.set_xlabel("t [s]"); ax.set_ylabel("[m]"); ax.set_title("Reference vs learned trajectory")
        _legend(ax)
    else:
        _no_data(ax, "Reference vs learned trajectory")
        ax.text(0.5, 0.40, f"/arbitrator/{arm}/reference_debug\nnot in the recorded bag",
                ha="center", va="center", transform=ax.transAxes, color="#999", fontsize=8)

    # (2,2) CBF value (/triago/cbf_val: minimum barrier value over the constraints)
    ax = fig.add_subplot(gs[2, 2])
    sc, cbf = _kv(series, "/triago/cbf_val")
    if cbf is not None:
        ax.plot(sc.t, cbf, color="#2ca02c", lw=1.0, label="CBF value")
        _shade_active(ax, t_act, right_active, arm)
        ax.set_xlabel("t [s]"); ax.set_ylabel("h"); ax.set_title("QP safety: CBF value")
        _legend(ax)
    else:
        _no_data(ax, "QP safety: CBF value")

    # (3,0) Lagrange multipliers of the QP (|lambda|): joint-limit constraints
    # (max over joints) and the CBF constraints, when published.
    ax = fig.add_subplot(gs[3, 0])
    lj = series.get("/qp_debug/lagrange_joints_multipliers")
    lc = series.get("/qp_debug/lagrange_cbf_multipliers")
    drew = False
    for s, label, color in ((lj, "joint limits (max over joints)", "#9467bd"),
                            (lc, "CBF (max over constraints)", "#2ca02c")):
        names = [n for n in (s.names() if s else []) if n.startswith("data[")]
        if names:
            ax.plot(s.t, np.max([s.col(n) for n in names], axis=0), color=color, lw=1.0, label=label)
            drew = True
    if drew:
        ax.set_yscale("symlog", linthresh=1e-3)
        _shade_active(ax, t_act, right_active, arm)
        ax.set_xlabel("t [s]"); ax.set_ylabel(r"$|\lambda|$"); ax.set_title("QP Lagrange multipliers")
        _legend(ax)
    else:
        _no_data(ax, "QP Lagrange multipliers")

    # (3,1) CLF slack of THIS arm (the QP relaxes the tracking constraint by this much).
    # /qp_debug/slack_scalar = [pos_left, rot_left, pos_right, rot_right]. The CLF
    # decay rate gamma(V)/V (/qp_debug/clf_gamma[4:8], same order) goes on a twin
    # axis only when it varies; a constant rate is quoted in the title instead.
    ax = fig.add_subplot(gs[3, 1])
    ss = series.get("/qp_debug/slack_scalar")
    SL = _arm_cols(td.stack(ss, [f"data[{k}]" for k in range(4)]) if ss else None, arm, 2)
    if SL is not None and len(SL):
        ax.plot(ss.t, SL[:, 0], color="#1f77b4", lw=1.0, label="slack pos")
        ax.plot(ss.t, SL[:, 1], color="#d62728", lw=1.0, label="slack rot")
        title = "CLF slack"
        sg = series.get("/qp_debug/clf_gamma")
        G = td.stack(sg, [f"data[{k}]" for k in range(8)]) if sg else None
        if G is not None and len(G):
            R = _arm_cols(G[:, 4:], arm, 2)
            if np.ptp(R) > 1e-6:
                ax2 = ax.twinx(); ax2.grid(False)
                ax2.plot(sg.t, R[:, 0], color="#1f77b4", ls=":", lw=0.9, label=r"$\gamma/V$ pos")
                ax2.plot(sg.t, R[:, 1], color="#d62728", ls=":", lw=0.9, label=r"$\gamma/V$ rot")
                ax2.set_ylabel(r"$\gamma(V)/V$ [1/s]"); ax2.legend(loc="upper right", fontsize=6)
            else:
                title += f" (CLF rate γ/V constant = {R[0, 0]:.1f} 1/s)"
        _shade_active(ax, t_act, right_active, arm)
        ax.set_xlabel("t [s]"); ax.set_ylabel("slack"); ax.set_title(title, fontsize=10)
        _legend(ax, loc="upper left")
    else:
        _no_data(ax, "CLF slack")

    # (3,2) Manipulability of this arm (/qp_debug/manip_info = [left, right]).
    ax = fig.add_subplot(gs[3, 2])
    sm = series.get("/qp_debug/manip_info")
    M = td.stack(sm, ["data[0]", "data[1]"]) if sm else None
    if M is not None and len(M):
        ax.plot(sm.t, M[:, 0 if arm == "left" else 1], color=col, lw=1.0, label="w")
        _shade_active(ax, t_act, right_active, arm)
        ax.set_xlabel("t [s]"); ax.set_ylabel("w"); ax.set_title("Manipulability")
        _legend(ax)
    else:
        _no_data(ax, "Manipulability")

    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------- HAPTION (device) dashboard
def make_haption_dashboard(series, trial, arms, events, t_act, right_active, out_path):
    """Device-side telemetry, CASE-ADAPTIVE: rows follow the trial's feedback/blending."""
    fb, bl = trial["feedback_on"], trial["blending_on"]
    rows = ["handle_pos", "handle_speed", "buttons", "force", "torque"]
    if fb:
        rows.append("haptic_sources")
    if bl:
        rows += ["alpha", "blend_share"]

    n = len(rows)
    fig, axs = plt.subplots(n, 1, figsize=(13, 2.7 * n), squeeze=False)
    axs = axs[:, 0]
    fig.suptitle(_title(trial, None, "Haption (device)"), fontsize=14, fontweight="bold")
    pose = series.get("/virtuose/pose")
    fr = series.get("/virtuose/force_cmd")

    for ax, key in zip(axs, rows):
        if key == "handle_pos":
            P = td.stack(pose, [f"position.{c}" for c in "xyz"]) if pose else None
            if P is not None and len(P):
                for k, lab in enumerate("xyz"):
                    ax.plot(pose.t, P[:, k], lw=1.0, color=XYZ_COLORS[k], label=lab)
                _shade_arms(ax, t_act, right_active)
                ax.set_ylabel("pos [m]"); ax.set_title("Handle position (Haption base frame)")
                _legend(ax, ncol=3)
            else:
                _no_data(ax, "Handle position")

        elif key == "handle_speed":
            vel = series.get("/virtuose/velocity")
            lin = td.stack(vel, [f"linear.{c}" for c in "xyz"]) if vel else None
            ang = td.stack(vel, [f"angular.{c}" for c in "xyz"]) if vel else None
            if lin is not None and ang is not None and len(vel):
                ax2 = ax.twinx(); ax2.grid(False)
                l1, = ax.plot(vel.t, np.linalg.norm(lin, axis=1), color="#1f77b4", lw=1.0,
                              label="|v| lin [m/s]")
                l2, = ax2.plot(vel.t, np.linalg.norm(ang, axis=1), color="#ff7f0e", lw=1.0,
                               label="|ω| ang [rad/s]")
                ax.tick_params(axis="y", labelcolor="#1f77b4")
                ax2.tick_params(axis="y", labelcolor="#ff7f0e")
                _shade_arms(ax, t_act, right_active)
                ax.set_ylabel("|v| [m/s]", color="#1f77b4")
                ax2.set_ylabel("|ω| [rad/s]", color="#ff7f0e")
                ax.set_title("Handle speed")
                ax.legend(handles=[l1, l2], loc="best", fontsize=7)
            else:
                _no_data(ax, "Handle speed")

        elif key == "buttons":
            drew = False
            bt = series.get("/virtuose/buttons")
            for name in [n for n in (bt.names() if bt else []) if n.startswith('data[')][:4]:
                ax.plot(bt.t, np.asarray(bt.col(name), dtype=float) > 0.5, drawstyle="steps-post",
                        lw=1.2, label=f"button {name}")
                drew = True
            dm, dv = _kv(series, "/virtuose/deadman")
            if dv is not None:
                ax.plot(dm.t, dv > 0.5, drawstyle="steps-post", color="#8c564b", lw=1.4,
                        label="deadman")
                drew = True
            if drew:
                _shade_arms(ax, t_act, right_active)
                ax.set_ylim(-0.1, 1.1); ax.set_yticks([0, 1])
                ax.set_ylabel("pressed"); ax.set_title("Buttons / deadman")
                _legend(ax, ncol=3)
            else:
                _no_data(ax, "Buttons / deadman")

        elif key in ("force", "torque"):
            kind = "force" if key == "force" else "torque"
            M = td.stack(fr, [f"{kind}.{c}" for c in "xyz"]) if fr else None
            limit, unit = ((MAX_DEVICE_FORCE, "N") if key == "force" else (MAX_DEVICE_TORQUE, "Nm"))
            if M is not None and len(M):
                for k, lab in enumerate("xyz"):
                    ax.plot(fr.t, M[:, k], lw=1.0, color=XYZ_COLORS[k], label=f"{kind[0].upper()}{lab}")
                ax.axhline(limit, color="#333", ls="--", lw=1.0, alpha=0.7, label=f"±{limit:g} {unit} limit")
                ax.axhline(-limit, color="#333", ls="--", lw=1.0, alpha=0.7)
                _shade_arms(ax, t_act, right_active)
                ax.set_ylabel(f"{kind} [{unit}]")
                ax.set_title(f"Device {kind} on the handle (virtuose/force_cmd)")
                _legend(ax, ncol=4)
            else:
                _no_data(ax, f"Device {kind}")

        elif key == "haptic_sources":
            drew = False
            for topic, color, label in (
                    ("/haption_force_manager/debug/sync_wrench", "#1f77b4", "sync |F|"),
                    ("/haption_force_manager/debug/guidance_wrench", "#ff7f0e", "guidance |F|")):
                s = series.get(topic)
                F = td.stack(s, [f"wrench.force.{c}" for c in "xyz"]) if s else None
                if F is not None and len(F):
                    ax.plot(s.t, np.linalg.norm(F, axis=1), color=color, lw=1.0, label=label)
                    drew = True
            M = td.stack(fr, [f"force.{c}" for c in "xyz"]) if fr else None
            if M is not None and len(M):
                ax.plot(fr.t, np.linalg.norm(M, axis=1), color="#333", lw=0.9, alpha=0.7,
                        label="final |F| (force_cmd)")
                drew = True
            if drew:
                _shade_arms(ax, t_act, right_active)
                ax.set_ylabel("|F| [N]")
                ax.set_title("Haptic sources: synchronisation + guidance vs final command")
                _legend(ax, ncol=3)
            else:
                _no_data(ax, "Haptic sources")

        elif key == "alpha":
            drew = False
            for arm in arms:
                s, a = _kv(series, f"/arbitrator/{arm}/alpha_lin")
                if a is not None:
                    ax.plot(s.t, a, color=ARM_COLOR[arm], lw=1.2, label=f"{arm} α lin")
                    drew = True
            if drew:
                ax.axhline(0.5, color="#888", ls=":", lw=0.8)
                _shade_arms(ax, t_act, right_active)
                ax.set_ylim(-0.05, 1.05); ax.set_ylabel("α")
                ax.set_title("Blending authority (0 = user, 1 = policy)")
                _legend(ax)
            else:
                _no_data(ax, "Blending authority")

        elif key == "blend_share":
            # v_blend = (1-alpha) v_user + alpha v_assist: share of the policy term.
            drew = False
            for arm in arms:
                ref = series.get(f"/arbitrator/{arm}/reference_debug")
                s, a = _kv(series, f"/arbitrator/{arm}/alpha_lin")
                vu, va = _ref_field(ref, "v_user"), _ref_field(ref, "v_assist")
                if vu is None or va is None or a is None:
                    continue
                al = _zoh_cols(ref.t, s.t, a.reshape(-1, 1))[:, 0]
                u = (1.0 - al) * np.linalg.norm(vu, axis=1)
                p = al * np.linalg.norm(va, axis=1)
                tot = u + p
                share = np.zeros_like(tot)
                good = tot > 1e-9
                share[good] = 100.0 * p[good] / tot[good]   # idle ticks = flat 0 %, not a gap
                ax.plot(ref.t, share, color=ARM_COLOR[arm], lw=1.1, label=f"{arm} policy %")
                drew = True
            if drew:
                _shade_arms(ax, t_act, right_active)
                ax.set_ylim(-5, 105); ax.set_ylabel("share [%]")
                ax.set_title("Policy share of the blended action: α·v_assist / ((1-α)·v_user + α·v_assist)")
                _legend(ax, ncol=2)
            else:
                _no_data(ax, "Blended-action share")

        _mark_events(ax, events)
        ax.set_xlabel("t [s]")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path)
    plt.close(fig)


def _title(trial, arm, side):
    """`arm=None` omits the "· ARM arm" suffix (figures covering the whole trial)."""
    suffix = f" · {arm.upper()} arm" if arm else ""
    return (f"{trial.get('participant_id', '?')} | {trial.get('trial_id', '?')} | "
            f"{trial.get('label', '?')} | {trial.get('world', '?')} | "
            f"outcome={trial.get('outcome', '?')}  —  {side}{suffix}")


# ---------------------------------------------------------------- driver
def _sim_wall_ratio(series, info):
    clk = series.get("/clock")
    sec, nsec = (None, None) if clk is None else (clk.col("clock.sec"), clk.col("clock.nanosec"))
    if sec is None or len(clk) < 2:
        return None
    sim = (sec[-1] + 1e-9 * nsec[-1]) - (sec[0] + 1e-9 * nsec[0])
    wall = clk.t[-1] - clk.t[0]
    return float(sim / wall) if wall > 1e-6 else None


def analyze_one(trial_dir: str) -> bool:
    """Returns False only if the trial could not be read or FAILS the data check."""
    name = os.path.basename(trial_dir.rstrip("/"))
    print(f"\n[analyze_trial] {name}")
    bag_dir = _bag_dir(trial_dir)
    try:
        info = td.bag_info(Path(bag_dir))
        requested = td.requested_topics(Path(trial_dir))
        stamps, series, info = td.read_bag(Path(bag_dir), PLOT_TOPICS, FIRST_LAST_TOPICS)
    except Exception as exc:                         # noqa: BLE001
        print(f"  ! failed to read bag: {type(exc).__name__}: {exc}")
        return False
    trial = td.load_trial(Path(trial_dir))
    events = td.load_events(Path(trial_dir), info["start_ns"])
    arms = DEFAULT_ARMS                              # always report BOTH arms
    t_act, right_active, src = td.resolve_active_arm(series)
    t_end = max((float(v[-1]) for v in stamps.values() if len(v)), default=0.0)
    t_act, right_active = _extend_active(t_act, right_active, t_end)

    report = td.check_trial(
        trial=trial, info=info, stamps=stamps, events=events, requested=requested,
        spec=TOPIC_SPEC, arms=arms,
        primary_arms=PRIMARY_ARMS_BY_TASK.get(str(trial.get("task")), DEFAULT_ARMS), rtf=_sim_wall_ratio(series, info),
        max_gap_s=MAX_GAP_S, duration_tolerance_s=DURATION_TOLERANCE)
    text = td.format_report(report, trial)
    with open(os.path.join(trial_dir, CHECK_TXT), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(trial_dir, CHECK_JSON), "w") as fh:
        json.dump({k: v for k, v in report.items()}, fh, indent=2, default=str)

    def _try(label, fn, *args):
        try:
            fn(*args)
        except Exception as exc:                     # noqa: BLE001
            print(f"  ! {label} plot failed: {type(exc).__name__}: {exc}")

    plots_dir = os.path.join(trial_dir, PLOTS_DIR)
    os.makedirs(plots_dir, exist_ok=True)
    _try("health", make_health_dashboard, report, trial, events, stamps,
         os.path.join(plots_dir, "plot_health.png"))
    for arm in arms:
        _try(f"triago {arm}", make_triago_dashboard, series, trial, arm, events, t_act,
             right_active, os.path.join(plots_dir, f"plot_triago_{arm}.png"))
    _try("haption", make_haption_dashboard, series, trial, arms, events, t_act, right_active,
         os.path.join(plots_dir, "plot_haption.png"))

    print(f"  data check: {report['verdict']} | arm-selection source: {src} | arms: {', '.join(arms)}")
    for level, message in report["issues"]:
        if level != "INFO":
            print(f"  [{level}] {message}")
    print(f"  -> wrote {PLOTS_DIR}/plot_health.png, plot_triago_(arm).png, plot_haption.png "
          f"in {trial_dir}, plus {CHECK_TXT}, {CHECK_JSON}")
    return report["verdict"] != "FAIL"


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        prog="analyze_trial",
        description="Data-sanity check + plots of one recorded trial, selected by "
                    "participant, condition and world.")
    parser.add_argument("--participant", required=True, help="participant ID, e.g. P0001")
    parser.add_argument("--condition", required=True, help="condition label, e.g. C, CFI, CB")
    parser.add_argument("--world", required=True, help="world name, e.g. shield_world")
    parser.add_argument("--session", default=None, help="session folder name (optional)")
    parser.add_argument("--root", default=None, help="dataset root (default: the study output root)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    _apply_style()
    root = args.root or default_root()
    trials = select_trials(root, args.participant, args.condition, args.world, args.session)
    if not trials:
        print(f"[analyze_trial] no trial found for participant={args.participant} "
              f"condition={args.condition} world={args.world} under {root}")
        sys.exit(1)
    ok = sum(analyze_one(t) for t in trials)
    print(f"\n[analyze_trial] done: {ok}/{len(trials)} trial(s) passed the data check.")
    sys.exit(0 if ok == len(trials) else 1)


if __name__ == "__main__":
    main()
