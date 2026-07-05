"""
sim_runner.py -- evaluate ONE configuration by running the Gazebo simulation.

Responsibilities (per configuration):
  * write a per-run QP-controller YAML  (base config + the sampled ``qp`` overrides),
  * write a per-run CBF-node YAML        (the sampled ``cbf`` overrides),
  * write the scenario spec JSON         (free + collide trajectories + tolerances),
  * for each repeated seed:
      - launch the project's **own** ``simulation.launch.py`` (unchanged bring-up:
        Gazebo + TSID controllers + CBF + QP), pointing it at the per-run YAMLs via
        environment variables,
      - run ``evaluator_node.py`` (waits for the controller, drives both
        scenarios, records, computes metrics, writes ``runs/<run_id>.json``),
      - tear the simulation down: SIGINT the whole launch process group, poll for
        exit, SIGKILL if it doesn't, then sweep-kill any known leftover process by
        name,
  * aggregate the per-seed runs (median metrics, worst-case safety).

Launch mechanism
-----------------
This mirrors the proven approach used by this project's own tuning sweeps
(``run_sweep.py``): rather than a parallel/alternate launch file, the **existing**
``simulation.launch.py`` reads three environment variables so a normal,
un-instrumented launch is completely unaffected when they are unset:

  - ``TRIAGO_QP_CONFIG``   -- path to the per-run QP controller parameter YAML.
  - ``TRIAGO_CBF_PARAMS``  -- path to the per-run CBF-node parameter YAML.
  - ``TRIAGO_RUN_RVIZ``    -- ``"0"`` skips RViz/the image visualiser for fast,
                              headless batch runs (default unset -> RViz runs).

The Gazebo **client** (GUI) window is suppressed the same way you'd do it by
hand: ``gzclient:=False`` is passed straight on the ``ros2 launch`` command
line (``show_gzclient: false`` in the campaign YAML, the default). This is a
normal launch argument of the nested ``triago_gazebo.launch.py``, not an env
var, and needs no change to ``simulation.launch.py`` itself -- ROS 2's launch
CLI threads a top-level ``key:=value`` down to any matching
``DeclareLaunchArgument`` anywhere in the included launch tree. ``gzserver``
(the physics) always runs; only the GUI is toggled, which is what actually
speeds up back-to-back batch runs.

Teardown is a single escalation (SIGINT -> poll -> SIGKILL) of the whole launch
process group, plus a broad ``pkill`` sweep over every process name this bring-up
is known to spawn (Gazebo, MoveIt, the gripper service, twist relay/mux, the CBF
and QP nodes, ...). This keeps the reliable, previously-validated behaviour:
teardown does not depend on how cleanly any single third-party node (e.g.
MoveIt's ``move_group``, which can raise on shutdown) exits -- the sweep clears
it regardless, so it cannot leak into the next run.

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

# Every process name/pattern this stack is known to spawn: Gazebo, ros2_control /
# TSID, MoveIt, the gripper service, twist relay/mux, the base stabilizer, and our
# own CBF/QP/evaluator nodes. Used for the post-teardown sweep so a slow or
# misbehaving third-party node (e.g. MoveIt's move_group, which can raise on
# shutdown) can never leak into the next run.
KILL_PATTERNS: Tuple[str, ...] = (
    "gzserver", "gzclient", "gazebo",
    "simulation.launch",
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
    "send_target",
    "spawner", "controller_manager",
    "evaluator_node.py",
)


@dataclass
class RunnerConfig:
    output_dir: str
    base_qp_config: str                      # path to qp_controller_sim.yaml
    scripts_dir: str                         # dir containing evaluator_node.py
    launch_pkg: str = "triago_qp_controller"
    launch_file: str = "simulation.launch.py"
    world_name: str = "tutorial"
    run_rviz: bool = False                   # False -> fast headless batch runs
    # Gazebo CLIENT (GUI) window. This is the SAME 'gzclient' launch argument you
    # use manually (`ros2 launch triago_qp_controller simulation.launch.py
    # gzclient:=False`) -- simulation.launch.py doesn't need to declare it itself;
    # it propagates straight through to the nested triago_gazebo.launch.py, which
    # requires the CAPITALISED strings 'True'/'False' (not lowercase). gzserver
    # (the physics engine) always runs; only the visualisation window is toggled.
    show_gzclient: bool = False              # False -> no Gazebo GUI window
    disable_camera: bool = True              # True -> pass camera_model:=no-camera (faster RTF)
    ros_setup: str = ""                      # optional: sourced before ros2 cmds
    repeats: int = 3                         # seeds per configuration
    ready_timeout: float = 150.0             # controller must appear within this
    eval_timeout_margin: float = 90.0        # extra wall-time beyond scenario dur
    startup_grace: float = 8.0               # wait after launch before evaluator
    inter_run_sleep: float = 6.0             # settle between runs (after teardown)
    graceful_sigint_timeout: float = 8.0     # time to exit after SIGINT before SIGKILL
    kill_patterns: Tuple[str, ...] = KILL_PATTERNS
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

    # -- run one simulation ---------------------------------------------------
    def _run_once(self, qp_cfg: str, cbf_cfg: str, scen: str, run_id: str, seed: int) -> Dict[str, Any]:
        log_path = os.path.join(self.cfg.output_dir, "logs", f"{run_id}_sim.log")
        run_json = os.path.join(self.cfg.output_dir, "runs", f"{run_id}.json")
        if os.path.exists(run_json):
            os.remove(run_json)

        # Environment variables read by simulation.launch.py to inject this run's
        # QP/CBF config and to skip RViz for fast headless batch execution.
        env = dict(os.environ)
        env["TRIAGO_QP_CONFIG"] = qp_cfg
        env["TRIAGO_CBF_PARAMS"] = cbf_cfg
        env["TRIAGO_RUN_RVIZ"] = "1" if self.cfg.run_rviz else "0"

        # 'gzclient' is declared by the nested triago_gazebo.launch.py and is set
        # here exactly as you'd set it by hand
        # (`ros2 launch triago_qp_controller simulation.launch.py gzclient:=False`)
        # -- ROS 2's launch CLI threads a top-level key:=value straight down to any
        # DeclareLaunchArgument of that name anywhere in the included launch tree,
        # so simulation.launch.py itself needs no changes. Must be capitalised
        # 'True'/'False' (triago_gazebo.launch.py validates against exactly that).
        gzclient_value = "True" if self.cfg.show_gzclient else "False"
        launch_cmd = (
            f"ros2 launch {self.cfg.launch_pkg} {self.cfg.launch_file} "
            f"world_name:={self.cfg.world_name} gzclient:={gzclient_value}"
        )
        if self.cfg.disable_camera:
            launch_cmd += " camera_model:=no-camera"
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
            self._write_header(log, run_id, seed, qp_cfg, cbf_cfg, scen,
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
                    ev_rc = self._wait_for_completion(
                        ev, run_json, eval_timeout, log)
                    if ev_rc is None:
                        status = "eval_timeout"
                        log.write(f"[sim_runner] evaluator exceeded {eval_timeout:.0f}s "
                                 f"-> terminating it\n")
                        self._terminate_process_group(ev, log, "evaluator")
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
                self._terminate_process_group(launch_p, log, "launch")
                self._sweep_teardown(log)
                log.write("=== TEARDOWN END ===\n"); log.flush()

            elapsed = time.time() - t_start
            log.write(f"\n=== RUN SUMMARY: run_id={run_id} seed={seed} "
                     f"status={status} elapsed={elapsed:.1f}s ===\n")
            log.flush()

        run = self._read_run(run_json, run_id, status)
        return run

    @staticmethod
    def _write_header(log, run_id, seed, qp_cfg, cbf_cfg, scen,
                      launch_cmd, eval_cmd, eval_timeout):
        log.write(
            "======================================================================\n"
            f" RUN {run_id}  (seed={seed})\n"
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

    def _wait_for_completion(self, p: subprocess.Popen, run_json: str,
                             timeout: float, log) -> Optional[int]:
        """Poll for evaluator completion by checking both process exit and
        output JSON file existence. Once the JSON file appears (evaluator has
        written its results), give a short grace period for a clean exit, then
        terminate the process if it is still running. This avoids blocking for
        the full timeout when the evaluator has already finished its work."""
        deadline = time.time() + timeout
        poll_interval = 1.0  # seconds between checks
        while time.time() < deadline:
            rc = p.poll()
            if rc is not None:
                return rc
            if os.path.exists(run_json):
                # Output file exists: evaluator wrote results. Give it a short
                # grace period to exit cleanly on its own.
                log.write(f"[sim_runner] output JSON detected, waiting up to 3s "
                         f"for evaluator to exit cleanly\n")
                log.flush()
                try:
                    return p.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    # Evaluator did not exit within grace period; terminate it.
                    log.write("[sim_runner] evaluator did not exit within grace "
                             "period -> terminating\n")
                    log.flush()
                    self._terminate_process_group(p, log, "evaluator (post-json)")
                    # Return 0 since the evaluation completed successfully
                    # (output was written).
                    return 0
            time.sleep(poll_interval)
        # Full timeout expired without process exit or output file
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
            time.sleep(0.3)
        self._reap(p)
        return not self._group_alive(pgid)

    def _terminate_process_group(self, p: Optional[subprocess.Popen], log, label: str) -> None:
        """
        SIGINT the whole process group (let nodes shut down cleanly), poll for up
        to ``graceful_sigint_timeout``, then SIGKILL if it's still alive. This is
        the same two-step shutdown validated in this project's own tuning runs;
        the broad ``pkill`` sweep afterwards (see ``_sweep_teardown``) is what
        actually guarantees nothing leaks into the next run, so this step does not
        need to be more elaborate than a single escalation.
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
                 f"{self.cfg.graceful_sigint_timeout:.0f}s\n"); log.flush()
        try:
            os.killpg(pgid, signal.SIGINT)
        except ProcessLookupError:
            return
        if self._poll_group_dead(p, pgid, self.cfg.graceful_sigint_timeout):
            log.write(f"[teardown] {label}: exited cleanly after SIGINT\n"); log.flush()
            return

        log.write(f"[teardown] {label}: still alive after "
                 f"{self.cfg.graceful_sigint_timeout:.0f}s -> SIGKILL\n")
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
        main launch's process group, and third-party nodes like MoveIt's
        ``move_group`` can misbehave on shutdown), then verify nothing survived.
        Any survivor is logged as a WARNING so a broken next run is diagnosable.
        """
        log.write(f"[teardown] sweeping {len(self.cfg.kill_patterns)} known node "
                 f"patterns...\n"); log.flush()
        for pat in self.cfg.kill_patterns:
            try:
                subprocess.run(["pkill", "-9", "-f", pat], stdout=log,
                               stderr=subprocess.STDOUT, timeout=10)
            except Exception as e:
                log.write(f"[teardown] pkill '{pat}' error: {e}\n")
        time.sleep(2.0)  # let the OS finish reaping before we verify below

        survivors = []
        for pat in self.cfg.kill_patterns:
            try:
                r = subprocess.run(["pgrep", "-f", pat], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, timeout=5)
                if r.returncode == 0 and r.stdout.strip():
                    survivors.append((pat, r.stdout.decode().split()))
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
