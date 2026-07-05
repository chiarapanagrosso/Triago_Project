#!/usr/bin/env python3
"""
evaluator_node.py -- run ONE tuning evaluation (both scenarios) and score it.

This is the only ROS node the tuning framework needs at run time. For a single
launched simulation it:

  1. waits until the QP controller is up (first ``/qp_debug/ee_real``),
  2. for each scenario (``free`` then ``collide``): captures the current EE pose,
     builds the multi-waypoint quintic reference (:mod:`tuning.scenarios`),
     publishes it on ``/qp/target_state/{left,right}`` at 100 Hz while recording
     every relevant debug topic, and holds at the goal for the settle window,
  3. slices the recording per phase, computes the metrics
     (:mod:`tuning.metrics`), and writes ``<out>/runs/<run_id>.json`` +
     ``<out>/runs/<run_id>_trace.npz`` (schema-compatible with the old
     framework), then shuts down.

Doing the trajectory + recording + metrics in a single node makes the whole
evaluation deterministic and free of inter-process synchronisation.

Usage:
  ros2 run ... (or) python3 evaluator_node.py \
      --scenario-file scen.json --out /path/run_dir --run-id run_007 \
      --ready-timeout 150 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

# make the sibling ``tuning`` package importable regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tuning import scenarios as SC          # noqa: E402
from tuning import metrics as MT            # noqa: E402

import rclpy                                 # noqa: E402
from rclpy.node import Node                  # noqa: E402
from rclpy.parameter import Parameter        # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy  # noqa: E402
from std_msgs.msg import Float64, Float64MultiArray                 # noqa: E402

try:
    from triago_qp_msgs.msg import QpTarget, QpState
except Exception as e:  # pragma: no cover
    print(f"[evaluator] FATAL: cannot import triago_qp_msgs ({e}). "
          f"Source your workspace.", file=sys.stderr)
    raise


def _q_wxyz(o) -> np.ndarray:
    return np.array([o.w, o.x, o.y, o.z], dtype=float)


class Evaluator(Node):
    PHASES = ("free", "collide")

    def __init__(self, args):
        # Use SIM time so all phase timing, reference publishing and recorded
        # timestamps are synchronised with the (use_sim_time) controller. This is
        # essential when Gazebo's real-time factor is < 1, otherwise the wall clock
        # would advance the trajectory faster than the simulation can follow.
        super().__init__("qp_tuning_evaluator",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.args = args
        with open(args.scenario_file) as f:
            self.scen_spec = json.load(f)
        self.rate_hz = float(self.scen_spec.get("rate_hz", 100.0))
        self.ready_timeout = float(args.ready_timeout)
        self.mcfg = MT.MetricConfig(
            pos_tol=float(self.scen_spec.get("pos_tol", 0.02)),
            ori_tol=float(self.scen_spec.get("ori_tol", 0.05)),
            settle_hold=float(self.scen_spec.get("settle_hold", 1.0)))

        # latest measured values (updated by callbacks)
        self.ee = None            # QpState
        self.cbf = None
        self.slack = None
        self.u_l = None
        self.u_r = None
        self.cbf_mult = None
        self.joint_mult = None
        self.freq = None

        # per-phase buffers
        self.buf = {ph: self._new_buffer() for ph in self.PHASES}
        self.phase_meta = {}      # ph -> {"t0","t1","traj_done_t"}

        # pubs / subs
        self.pub_l = self.create_publisher(QpTarget, "/qp/target_state/left", 10)
        self.pub_r = self.create_publisher(QpTarget, "/qp/target_state/right", 10)
        sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                                history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(QpState, "/qp_debug/ee_real", self._on_ee, sensor_qos)
        self.create_subscription(Float64, "/triago/cbf_val", self._on_cbf, 10)
        self.create_subscription(Float64MultiArray, "/qp_debug/slack_scalar", self._on_slack, 10)
        self.create_subscription(Float64MultiArray,
                                 "/arm_left_joint_space_controller_vel/joint_velocity_cmd",
                                 self._on_ul, 10)
        self.create_subscription(Float64MultiArray,
                                 "/arm_right_joint_space_controller_vel/joint_velocity_cmd",
                                 self._on_ur, 10)
        self.create_subscription(Float64MultiArray, "/qp_debug/lagrange_cbf_multipliers",
                                 self._on_cbf_mult, 10)
        self.create_subscription(Float64MultiArray, "/qp_debug/lagrange_joints_multipliers",
                                 self._on_joint_mult, 10)
        self.create_subscription(Float64, "/qp_debug/freq_qp", self._on_freq, 10)

        # state machine
        self.state = "WAIT_READY"
        self.phase_idx = 0
        self.timelines = None
        self.phase_start = None
        self.t_boot = self.now_s()
        self.timer = self.create_timer(1.0 / self.rate_hz, self._tick)
        self.get_logger().info("evaluator: waiting for controller (/qp_debug/ee_real)...")

    # -- helpers --------------------------------------------------------------
    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def _new_buffer():
        return {k: [] for k in ("t", "pl", "ql", "pr", "qr",
                                "tl_p", "tl_q", "tr_p", "tr_q",
                                "cbf", "slack", "ul", "ur",
                                "cbf_mult", "joint_mult", "freq")}

    # -- callbacks ------------------------------------------------------------
    def _on_ee(self, m): self.ee = m
    def _on_cbf(self, m): self.cbf = float(m.data)
    def _on_slack(self, m): self.slack = list(m.data)
    def _on_ul(self, m): self.u_l = list(m.data)
    def _on_ur(self, m): self.u_r = list(m.data)
    def _on_cbf_mult(self, m): self.cbf_mult = list(m.data)
    def _on_joint_mult(self, m): self.joint_mult = list(m.data)
    def _on_freq(self, m): self.freq = float(m.data)

    # -- main loop ------------------------------------------------------------
    def _tick(self):
        if self.state == "WAIT_READY":
            if self.ee is not None and self.cbf is not None:
                self.get_logger().info("controller ready -> starting scenarios")
                self._begin_phase(0)
            elif self.now_s() - self.t_boot > self.ready_timeout:
                self.get_logger().error("ready timeout -> aborting")
                self._finish(status="no_ready")
            return

        if self.state == "RUN":
            self._run_phase_tick()
            return

    def _begin_phase(self, idx: int):
        ph = self.PHASES[idx]
        spec = SC.scenario_from_dict(ph, self.scen_spec["scenarios"][ph])
        # capture current pose as trajectory start
        pl = np.array([self.ee.ee_pose_left.position.x,
                       self.ee.ee_pose_left.position.y,
                       self.ee.ee_pose_left.position.z])
        ql = _q_wxyz(self.ee.ee_pose_left.orientation)
        pr = np.array([self.ee.ee_pose_right.position.x,
                       self.ee.ee_pose_right.position.y,
                       self.ee.ee_pose_right.position.z])
        qr = _q_wxyz(self.ee.ee_pose_right.orientation)
        tl_l = SC.build_arm_timeline(pl, ql, spec.left, spec.v_max, spec.w_max,
                                     spec.min_seg_duration, spec.settle_time, self.rate_hz)
        tl_r = SC.build_arm_timeline(pr, qr, spec.right, spec.v_max, spec.w_max,
                                     spec.min_seg_duration, spec.settle_time, self.rate_hz)
        self.timelines = (tl_l, tl_r)
        self.phase_idx = idx
        self.phase_start = self.now_s()
        traj_done = max(tl_l.duration - spec.settle_time, tl_r.duration - spec.settle_time)
        self.phase_meta[ph] = {"t0": self.phase_start, "traj_done_t": traj_done,
                               "duration": max(tl_l.duration, tl_r.duration)}
        self.state = "RUN"
        self.get_logger().info(
            f"phase '{ph}': dur={self.phase_meta[ph]['duration']:.1f}s "
            f"(traj {traj_done:.1f}s + settle)")

    def _sample_at(self, tl, t):
        idx = min(int(round(t * self.rate_hz)), len(tl.t) - 1)
        return tl.pos[idx], tl.quat[idx], tl.lin_vel[idx], tl.ang_vel[idx]

    def _run_phase_tick(self):
        ph = self.PHASES[self.phase_idx]
        tl_l, tl_r = self.timelines
        t = self.now_s() - self.phase_start
        dur = self.phase_meta[ph]["duration"]

        pdl, qdl, vdl, wdl = self._sample_at(tl_l, t)
        pdr, qdr, vdr, wdr = self._sample_at(tl_r, t)
        self._publish(self.pub_l, pdl, qdl, vdl, wdl, dur)
        self._publish(self.pub_r, pdr, qdr, vdr, wdr, dur)

        if self.ee is not None:
            b = self.buf[ph]
            b["t"].append(t)
            b["pl"].append([self.ee.ee_pose_left.position.x,
                            self.ee.ee_pose_left.position.y,
                            self.ee.ee_pose_left.position.z])
            b["ql"].append(_q_wxyz(self.ee.ee_pose_left.orientation).tolist())
            b["pr"].append([self.ee.ee_pose_right.position.x,
                            self.ee.ee_pose_right.position.y,
                            self.ee.ee_pose_right.position.z])
            b["qr"].append(_q_wxyz(self.ee.ee_pose_right.orientation).tolist())
            b["tl_p"].append(pdl.tolist()); b["tl_q"].append(qdl.tolist())
            b["tr_p"].append(pdr.tolist()); b["tr_q"].append(qdr.tolist())
            b["cbf"].append(self.cbf if self.cbf is not None else np.nan)
            b["slack"].append(list(self.slack) if self.slack else [np.nan] * 4)
            b["ul"].append(list(self.u_l) if self.u_l else [])
            b["ur"].append(list(self.u_r) if self.u_r else [])
            b["cbf_mult"].append(list(self.cbf_mult) if self.cbf_mult else [])
            b["joint_mult"].append(list(self.joint_mult) if self.joint_mult else [])
            b["freq"].append(self.freq if self.freq is not None else np.nan)

        if t >= dur:
            self.get_logger().info(f"phase '{ph}' done")
            if self.phase_idx + 1 < len(self.PHASES):
                self._begin_phase(self.phase_idx + 1)
            else:
                self._finish(status="ok")

    def _publish(self, pub, p, q, v, w, dur):
        msg = QpTarget()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, p)
        msg.pose.orientation.w = float(q[0]); msg.pose.orientation.x = float(q[1])
        msg.pose.orientation.y = float(q[2]); msg.pose.orientation.z = float(q[3])
        msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z = map(float, v)
        msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z = map(float, w)
        try:
            msg.duration = float(dur)
        except Exception:
            pass
        pub.publish(msg)

    # -- finalise -------------------------------------------------------------
    def _finish(self, status: str):
        self.timer.cancel()
        run = {"run_id": self.args.run_id, "status": status, "seed": self.args.seed}
        try:
            if status == "ok":
                for ph in self.PHASES:
                    phase_dict, npz = self._phase_arrays(ph)
                    run[ph] = MT.compute_phase_metrics(
                        phase_dict, self.mcfg, self.phase_meta[ph]["traj_done_t"])
                    run.setdefault("_npz", {}).update({f"{ph}__{k}": v for k, v in npz.items()})
            self._write(run)
        except Exception as e:  # never crash the campaign
            self.get_logger().error(f"metrics/writing failed: {e}")
            run["status"] = "metrics_error"
            run["error"] = str(e)
            self._write(run)
        rclpy.shutdown()
        sys.exit(0)

    def _phase_arrays(self, ph):
        b = self.buf[ph]
        t = np.asarray(b["t"], float)
        pl = np.asarray(b["pl"], float); ql = np.asarray(b["ql"], float)
        pr = np.asarray(b["pr"], float); qr = np.asarray(b["qr"], float)
        tlp = np.asarray(b["tl_p"], float); tlq = np.asarray(b["tl_q"], float)
        trp = np.asarray(b["tr_p"], float); trq = np.asarray(b["tr_q"], float)
        ep_l = pl - tlp
        ep_r = pr - trp
        eo_l = np.array([SC.quat_to_rotvec(SC.quat_mul(ql[i], SC.quat_conj(tlq[i])))
                         for i in range(len(t))]) if len(t) else np.empty((0, 3))
        eo_r = np.array([SC.quat_to_rotvec(SC.quat_mul(qr[i], SC.quat_conj(trq[i])))
                         for i in range(len(t))]) if len(t) else np.empty((0, 3))
        u_l = _ragged(b["ul"]); u_r = _ragged(b["ur"])
        cbf_mult = _ragged(b["cbf_mult"]); joint_mult = _ragged(b["joint_mult"])
        slack = np.asarray(b["slack"], float)
        cbf = np.asarray(b["cbf"], float)
        freq = np.asarray(b["freq"], float)

        # Distance to the FINAL goal (last target sample = goal held during settle),
        # used for progress/stall (slide-vs-stall), independent of tracking lag.
        if len(t):
            dgoal_l = np.linalg.norm(pl - tlp[-1], axis=1)
            dgoal_r = np.linalg.norm(pr - trp[-1], axis=1)
        else:
            dgoal_l = np.array([]); dgoal_r = np.array([])

        phase = dict(tp_l=t, ep_l=ep_l, eo_l=eo_l, tp_r=t, ep_r=ep_r, eo_r=eo_r,
                     dgoal_l=dgoal_l, dgoal_r=dgoal_r,
                     tu_l=t, u_l=u_l, tu_r=t, u_r=u_r, tc=t, cbf=cbf,
                     ts=t, slack=slack, tm=t, cbf_mult=cbf_mult,
                     tj=t, joint_mult=joint_mult, tf=t, freq=freq)
        # compact trace for plotting (norms), schema echoes the old framework
        npz = dict(
            t=t,
            ep_l=np.linalg.norm(ep_l, axis=1) if len(t) else np.array([]),
            eo_l=np.linalg.norm(eo_l, axis=1) if len(t) else np.array([]),
            ep_r=np.linalg.norm(ep_r, axis=1) if len(t) else np.array([]),
            eo_r=np.linalg.norm(eo_r, axis=1) if len(t) else np.array([]),
            dgoal_l=dgoal_l, dgoal_r=dgoal_r,
            cbf=cbf, slack=(np.linalg.norm(slack, axis=1) if slack.size else np.array([])),
            traj_done_t=np.array([self.phase_meta[ph]["traj_done_t"]]))
        return phase, npz

    def _write(self, run):
        out_runs = os.path.join(self.args.out, "runs")
        os.makedirs(out_runs, exist_ok=True)
        npz = run.pop("_npz", {})
        # dump metrics json (NaN -> null-safe via allow_nan)
        with open(os.path.join(out_runs, f"{self.args.run_id}.json"), "w") as f:
            json.dump(run, f, indent=2, default=float)
        if npz:
            np.savez_compressed(os.path.join(out_runs, f"{self.args.run_id}_trace.npz"), **npz)
        self.get_logger().info(f"wrote {self.args.run_id}.json (status={run['status']})")


def _ragged(list_of_lists):
    lens = {len(x) for x in list_of_lists if x is not None}
    lens.discard(0)
    if not lens:
        return np.empty((0, 0))
    width = max(lens)
    out = []
    for x in list_of_lists:
        if x is None or len(x) != width:
            out.append([np.nan] * width)
        else:
            out.append(list(x))
    return np.asarray(out, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--ready-timeout", default=150.0, type=float)
    ap.add_argument("--seed", default=0, type=int)
    args, _ = ap.parse_known_args()
    rclpy.init()
    node = Evaluator(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
