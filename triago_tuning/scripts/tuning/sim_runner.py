"""
sim_runner.py -- evaluate ONE configuration by running the Gazebo simulation.

Responsibilities (per configuration):
  * write a per-run QP-controller YAML  (base config + the sampled ``qp`` overrides),
  * write a per-run CBF-node YAML        (the sampled ``cbf`` overrides),
  * write the scenario spec JSON         (free + collide trajectories + tolerances),
  * for each repeated seed:
      - launch ``simulation_tuning.launch.py`` headless with those YAMLs, on its
        own ``ROS_DOMAIN_ID`` (see below),
      - run ``evaluator_node.py`` (waits for the controller, drives both
        scenarios, records, computes metrics, writes ``runs/<run_id>.json``),
      - tear the whole launch down with an escalating SIGINT -> SIGTERM -> SIGKILL
        sequence, then run a broad verified sweep for stragglers,
  * aggregate the per-seed runs (median metrics, worst-case safety).

Reliability notes (learned from real campaign logs)
-----------------------------------------------------
The TRIAGo bring-up is heavy: Gazebo, TSID controllers, MoveIt's ``move_group``,
a gripper service, twist relays/mux, a base stabilizer, plus the CBF and QP
nodes. Several of these third-party nodes have their own shutdown quirks
(``move_group`` in particular can segfault in ``moveit_cpp``'s destructor on a
normal SIGINT -- a known upstream issue, not something this script can prevent).
None of that indicates a QP/CBF problem *if it happens strictly during
teardown, after the evaluator has already written its run JSON* -- but if
teardown does not fully clear every process before the next launch starts,
lingering nodes/discovery state can make the *next* run silently fail to see
its own controller (looking like it "gets stuck"). Two defenses:

1. **Escalating, polled shutdown** (SIGINT -> wait -> SIGTERM -> wait -> SIGKILL)
   of the whole launch process group, instead of a fixed 3s sleep, so heavy
   processes get a real chance to exit cleanly before being force-killed.
2. **A broad, verified sweep** for every known node in the bring-up (Gazebo,
   MoveIt, gripper service, twist relay/mux, base stabilizer, CBF/QP nodes,
   controller spawners, ...), followed by a check that logs a clear WARNING if
   anything is still alive -- so failures are visible in the log instead of
   silently corrupting the next run.
3. **Per-run ``ROS_DOMAIN_ID`` rotation**: even if a straggler somehow survives
   teardown, the next run uses a different DDS domain and cannot collide with
   it (duplicate node names, stale discovery state, etc.).

Every failure mode (launch crash, timeout, missing output) degrades gracefully
to a ``status != 'ok'`` run rather than aborting the campaign.

``dry_run=True`` skips launching entirely (writes the files and returns a stub);
used for off-line testing of the plumbing.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import yaml

from . import params as P
from . import scoring as S

# Every process name/pattern this stack is known to spawn (from real campaign
# logs: Gazebo, TSID/ros2_control, MoveIt, gripper service, twist relay/mux,
# base stabilizer, and our own CBF/QP/evaluator nodes). Used both for the
# graceful-shutdown target and the post-teardown verification sweep.
KNOWN_NODE_PATTERNS: Tuple[str, ...] = (
    "gzserver", "gzclient", "ruby.*gz",
    "robot_state_publisher",
    "move_group", "moveit",
    "gripper_grasper_srv",
    "twist_mux", "relay_field", "twist_relay",
    "add_analyzer", "joystick_relay.py",
    "twist_marker",
    "play_motion2_node",
    "base_stabilizer_node.py",
    "test1_cbf",
    "qp_controller_node",
    "visualizer_node.py",
    "spawner",              # ros2_control controller spawners
    "controller_manager",
    "evaluator_node.py",
    "ros2 launch",
    "ros2 control",
)


@dataclass
class RunnerConfig:
    output_dir: str
    base_qp_config: str                      # path to qp_controller_sim.yaml
    scripts_dir: str                         # dir containing evaluator_node.py
    launch_pkg: str = "triago_qp_controller"
    launch_file: str = "simulation_tuning.launch.py"
    world_name: str = "tutorial"
    gui: bool = False
    ros_setup: str = ""                      # optional: sourced before ros2 cmds
    repeats: int = 3                         # seeds per configuration
    ready_timeout: float = 150.0             # controller must appear within this
    eval_timeout_margin: float = 90.0        # extra wall-time beyond scenario dur
    # Heavy bring-up (Gazebo + TSID + MoveIt + CBF + QP): give it real time to
    # come up before the evaluator starts polling for readiness.
    startup_grace: float = 12.0              # wait after launch before evaluator
    inter_run_sleep: float = 6.0             # settle between runs (after teardown)
    # Escalating shutdown timeouts for the main launch process group.
    graceful_sigint_timeout: float = 15.0    # time to exit after SIGINT before SIGTERM
    sigterm_timeout: float = 8.0             # time to exit after SIGTERM before SIGKILL
    # Per-run DDS domain isolation (defence-in-depth against imperfect teardown).
    domain_id_enabled: bool = True
    domain_id_min: int = 30
    domain_id_max: int = 59
    scenarios: Dict[str, Any] = field(default_factory=dict)   # free/collide specs
    rate_hz: float = 100.0
    pos_tol: float = 0.02
    ori_tol: float = 0.05
    settle_hold: float = 1.0
    dry_run: bool = False


class SimRunner:
    def __init__(self, cfg: RunnerConfig, scoring_cfg: S.ScoringConfig):
        self.cfg = cfg
        self.scoring = scoring_cfg
        self._domain_counter = 0
        # Fail fast on a mis-configured ros_setup: otherwise `source <bad> && cmd`
        # silently short-circuits and EVERY trial no-ops (NaN metrics, ~seconds each).
        if cfg.ros_setup:
            cfg.ros_setup = os.path.expanduser(cfg.ros_setup)
            if not os.path.isfile(cfg.ros_setup):
                raise FileNotFoundError(
                    f"ros_setup file not found: '{cfg.ros_setup}'. Fix 'ros_setup' in your "
                    f"campaign YAML (point it at your workspace's install/setup.bash), or set "
                    f"it to \"\" and source the workspace before running run_tuning.py.")
        elif not cfg.dry_run and not shutil.which("ros2"):
            raise EnvironmentError(
                "'ros2' is not on PATH and no 'ros_setup' is configured. Source your ROS 2 "
                "workspace before running, or set 'ros_setup' in the campaign YAML.")
        os.makedirs(os.path.join(cfg.output_dir, "configs"), exist_ok=True)
        os.makedirs(os.path.join(cfg.output_dir, "runs"), exist_ok=True)
        os.makedirs(os.path.join(cfg.output_dir, "logs"), exist_ok=True)
        with open(cfg.base_qp_config) as f:
            self._base_qp = yaml.safe_load(f)

    # -- public: evaluate a configuration ------------------------------------
    def evaluate(self, full_params: Dict[str, Any], tag: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        overrides = P.split_overrides(full_params)
        qp_cfg_path = self._write_qp_config(overrides["qp"], tag)
        cbf_cfg_path = self._write_cbf_config(overrides["cbf"], tag)
        scen_path = self._write_scenario_spec(tag)

        raw: List[Dict[str, Any]] = []
        for seed in range(self.cfg.repeats):
            run_id = f"{tag}_s{seed}"
            if self.cfg.dry_run:
                raw.append({"run_id": run_id, "status": "dry_run"})
                continue
            run = self._run_once(qp_cfg_path, cbf_cfg_path, scen_path, run_id, seed)
            raw.append(run)
            if seed + 1 < self.cfg.repeats:
                time.sleep(self.cfg.inter_run_sleep)

        agg = S.aggregate_runs(raw, self.scoring) if not self.cfg.dry_run else {"status": "dry_run"}
        return agg, raw

    # -- per-run file writers -------------------------------------------------
    def _write_qp_config(self, qp_overrides: Dict[str, Any], tag: str) -> str:
        doc = copy.deepcopy(self._base_qp)
        node = doc.setdefault("qp_controller_node", {}).setdefault("ros__parameters", {})
        node.update(qp_overrides)
        path = os.path.join(self.cfg.output_dir, "configs", f"{tag}_qp.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(doc, f, default_flow_style=False, sort_keys=False)
        return path

    def _write_cbf_config(self, cbf_overrides: Dict[str, Any], tag: str) -> str:
        params = {"use_sim_time": True}
        params.update(cbf_overrides)
        doc = {"cbf_constructor_node": {"ros__parameters": params}}
        path = os.path.join(self.cfg.output_dir, "configs", f"{tag}_cbf.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(doc, f, default_flow_style=False, sort_keys=False)
        return path

    def _write_scenario_spec(self, tag: str) -> str:
        spec = {
            "rate_hz": self.cfg.rate_hz,
            "pos_tol": self.cfg.pos_tol,
            "ori_tol": self.cfg.ori_tol,
            "settle_hold": self.cfg.settle_hold,
            "scenarios": self.cfg.scenarios,
        }
        path = os.path.join(self.cfg.output_dir, "configs", f"{tag}_scenario.json")
        with open(path, "w") as f:
            json.dump(spec, f, indent=2)
        return path

    def _scenario_wall_budget(self) -> float:
        """Rough upper bound on evaluation wall time from the scenario durations."""
        total = 0.0
        for ph, s in self.cfg.scenarios.items():
            # crude: (#waypoints * min_seg) + settle, per phase, x safety factor
            nwp = max(len(s.get("left", [])), len(s.get("right", [])), 1)
            total += nwp * float(s.get("min_seg_duration", 4.0)) + float(s.get("settle_time", 6.0))
        return total

    def _next_domain_id(self) -> Optional[int]:
        if not self.cfg.domain_id_enabled:
            return None
        lo, hi = self.cfg.domain_id_min, self.cfg.domain_id_max
        span = max(1, hi - lo + 1)
        domain = lo + (self._domain_counter % span)
        self._domain_counter += 1
        return domain

    # -- run one simulation ---------------------------------------------------
    def _run_once(self, qp_cfg: str, cbf_cfg: str, scen: str, run_id: str, seed: int) -> Dict[str, Any]:
        log_path = os.path.join(self.cfg.output_dir, "logs", f"{run_id}_sim.log")
        run_json = os.path.join(self.cfg.output_dir, "runs", f"{run_id}.json")
        if os.path.exists(run_json):
            os.remove(run_json)

        domain_id = self._next_domain_id()
        env = dict(os.environ)
        if domain_id is not None:
            env["ROS_DOMAIN_ID"] = str(domain_id)

        launch_cmd = (
            f"ros2 launch {self.cfg.launch_pkg} {self.cfg.launch_file} "
            f"gui:={'true' if self.cfg.gui else 'false'} "
            f"world_name:={self.cfg.world_name} "
            f"qp_config:={qp_cfg} cbf_params_file:={cbf_cfg}"
        )
        eval_cmd = (
            f"python3 {os.path.join(self.cfg.scripts_dir, 'evaluator_node.py')} "
            f"--scenario-file {scen} --out {self.cfg.output_dir} "
            f"--run-id {run_id} --ready-timeout {self.cfg.ready_timeout} --seed {seed}"
        )

        eval_timeout = (self.cfg.ready_timeout + self._scenario_wall_budget()
                        + self.cfg.eval_timeout_margin)

        t_start = time.time()
        launch_p = None
        status = "ok"
        with open(log_path, "w") as log:
            self._write_header(log, run_id, seed, domain_id, qp_cfg, cbf_cfg, scen,
                               launch_cmd, eval_cmd, eval_timeout)
            try:
                launch_p = self._popen(launch_cmd, log, env)
                log.write(f"[sim_runner] launch pid={launch_p.pid} "
                         f"(waiting {self.cfg.startup_grace:.0f}s startup grace)\n")
                log.flush()
                time.sleep(self.cfg.startup_grace)
                try:
                    ev = self._popen(eval_cmd, log, env)
                    log.write(f"[sim_runner] evaluator pid={ev.pid}\n"); log.flush()
                    ev_rc = self._wait(ev, eval_timeout)
                    if ev_rc is None:
                        status = "eval_timeout"
                        log.write(f"[sim_runner] evaluator exceeded {eval_timeout:.0f}s "
                                 f"-> terminating it\n")
                        self._terminate_process_group(ev, log, "evaluator",
                                                      self.cfg.graceful_sigint_timeout,
                                                      self.cfg.sigterm_timeout)
                    else:
                        log.write(f"[sim_runner] evaluator exited rc={ev_rc}\n")
                except Exception as e:  # noqa
                    status = "eval_error"
                    log.write(f"\n[sim_runner] evaluator error: {e}\n")
            except Exception as e:  # noqa
                status = "launch_error"
                log.write(f"\n[sim_runner] launch error: {e}\n")
            finally:
                log.write("\n=== TEARDOWN START ===\n"); log.flush()
                self._terminate_process_group(launch_p, log, "launch",
                                              self.cfg.graceful_sigint_timeout,
                                              self.cfg.sigterm_timeout)
                self._sweep_teardown(log)
                log.write("=== TEARDOWN END ===\n"); log.flush()

            elapsed = time.time() - t_start
            log.write(f"\n=== RUN SUMMARY: run_id={run_id} seed={seed} "
                     f"domain_id={domain_id} status={status} elapsed={elapsed:.1f}s ===\n")
            log.flush()

        run = self._read_run(run_json, run_id, status)
        return run

    @staticmethod
    def _write_header(log, run_id, seed, domain_id, qp_cfg, cbf_cfg, scen,
                      launch_cmd, eval_cmd, eval_timeout):
        log.write(
            "======================================================================\n"
            f" RUN {run_id}  (seed={seed}, ROS_DOMAIN_ID={domain_id})\n"
            f" started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f" qp_config:  {qp_cfg}\n"
            f" cbf_config: {cbf_cfg}\n"
            f" scenario:   {scen}\n"
            f" eval_timeout: {eval_timeout:.0f}s\n"
            "----------------------------------------------------------------------\n"
            f" launch cmd: {launch_cmd}\n"
            f" eval cmd:   {eval_cmd}\n"
            "======================================================================\n\n")
        log.flush()

    def _read_run(self, run_json: str, run_id: str, status: str) -> Dict[str, Any]:
        if os.path.exists(run_json):
            try:
                with open(run_json) as f:
                    r = json.load(f)
                # if evaluator succeeded, trust its status; else annotate
                if r.get("status") == "ok" and status != "ok":
                    r["status"] = status
                return r
            except Exception:
                pass
        return {"run_id": run_id, "status": status if status != "ok" else "no_output"}

    # -- process helpers ------------------------------------------------------
    def _wrap(self, cmd: str) -> List[str]:
        if self.cfg.ros_setup:
            return ["bash", "-lc", f"source '{self.cfg.ros_setup}' && exec {cmd}"]
        return ["bash", "-lc", f"exec {cmd}"]

    def _popen(self, cmd: str, log, env: Optional[Dict[str, str]] = None) -> subprocess.Popen:
        log.write(f"\n[sim_runner] $ {cmd}\n"); log.flush()
        return subprocess.Popen(self._wrap(cmd), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)

    @staticmethod
    def _wait(p: subprocess.Popen, timeout: float) -> Optional[int]:
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    @staticmethod
    def _group_alive(pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)  # signal 0: existence check only, no-op if alive
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return False

    @staticmethod
    def _reap(p: Optional[subprocess.Popen]) -> None:
        """Non-blocking reap of the tracked leader process. Without this, a leader
        with no forked children becomes a zombie after it exits, and POSIX still
        reports `kill(pgid, 0)` as successful ("alive") for an unreaped zombie --
        which would make the polling loop below wait out the full timeout even
        though the process is actually done."""
        if p is not None:
            try:
                p.poll()
            except Exception:
                pass

    def _poll_group_dead(self, p: Optional[subprocess.Popen], pgid: int, timeout: float) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            self._reap(p)
            if not self._group_alive(pgid):
                return True
            time.sleep(0.5)
        self._reap(p)
        return not self._group_alive(pgid)

    def _terminate_process_group(self, p: Optional[subprocess.Popen], log,
                                 label: str, graceful_timeout: float,
                                 term_timeout: float) -> None:
        """
        Escalating shutdown of a whole process group: SIGINT (let nodes shut down
        cleanly) -> poll -> SIGTERM -> poll -> SIGKILL. Every step is polled for
        actual exit rather than a fixed sleep, so heavy processes (Gazebo, MoveIt)
        get real time to close but a hung one is still force-killed promptly.
        """
        if p is None:
            return
        try:
            pgid = os.getpgid(p.pid)
        except ProcessLookupError:
            log.write(f"[teardown] {label}: already gone\n"); log.flush()
            return

        self._reap(p)
        if not self._group_alive(pgid):
            log.write(f"[teardown] {label} (pgid={pgid}): already gone\n"); log.flush()
            return

        log.write(f"[teardown] {label} (pgid={pgid}): SIGINT, waiting up to "
                 f"{graceful_timeout:.0f}s\n"); log.flush()
        try:
            os.killpg(pgid, signal.SIGINT)
        except ProcessLookupError:
            return
        if self._poll_group_dead(p, pgid, graceful_timeout):
            log.write(f"[teardown] {label}: exited cleanly after SIGINT\n"); log.flush()
            return

        log.write(f"[teardown] {label}: still alive after {graceful_timeout:.0f}s -> "
                 f"SIGTERM, waiting up to {term_timeout:.0f}s\n"); log.flush()
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        if self._poll_group_dead(p, pgid, term_timeout):
            log.write(f"[teardown] {label}: exited after SIGTERM\n"); log.flush()
            return

        log.write(f"[teardown] {label}: still alive after SIGTERM -> SIGKILL\n")
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        else:
            self._poll_group_dead(p, pgid, 3.0)
        log.flush()

    def _sweep_teardown(self, log) -> None:
        """
        Backstop cleanup: force-kill every known node pattern of this bring-up
        (some ExecuteProcess actions / controller spawners can end up outside the
        main launch's process group), then verify nothing survived. Any survivor
        is logged as a clear WARNING so a broken next run is diagnosable instead
        of silently mysterious.
        """
        log.write(f"[teardown] sweeping {len(KNOWN_NODE_PATTERNS)} known node "
                 f"patterns...\n"); log.flush()
        for pat in KNOWN_NODE_PATTERNS:
            try:
                subprocess.run(["pkill", "-9", "-f", pat], stdout=log,
                               stderr=subprocess.STDOUT, timeout=10)
            except Exception as e:
                log.write(f"[teardown] pkill '{pat}' error: {e}\n")
        time.sleep(2.0)

        survivors = []
        for pat in KNOWN_NODE_PATTERNS:
            try:
                r = subprocess.run(["pgrep", "-f", pat], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, timeout=5)
                if r.returncode == 0 and r.stdout.strip():
                    pids = r.stdout.decode().split()
                    survivors.append((pat, pids))
            except Exception:
                pass
        if survivors:
            log.write("[teardown] WARNING: processes still alive after the sweep "
                     "(may affect the NEXT run):\n")
            for pat, pids in survivors:
                log.write(f"           - '{pat}': pids {pids}\n")
        else:
            log.write("[teardown] clean: no known node patterns remain.\n")
        log.flush()
