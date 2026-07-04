"""
sim_runner.py -- evaluate ONE configuration by running the Gazebo simulation.

Responsibilities (per configuration):
  * write a per-run QP-controller YAML  (base config + the sampled ``qp`` overrides),
  * write a per-run CBF-node YAML        (the sampled ``cbf`` overrides),
  * write the scenario spec JSON         (free + collide trajectories + tolerances),
  * for each repeated seed:
      - launch ``simulation_tuning.launch.py`` headless with those YAMLs,
      - run ``evaluator_node.py`` (waits for the controller, drives both
        scenarios, records, computes metrics, writes ``runs/<run_id>.json``),
      - tear the whole launch down cleanly,
  * aggregate the per-seed runs (median metrics, worst-case safety).

Process handling uses new sessions + process-group kills so Gazebo and all ROS
nodes are reliably torn down between runs. Every failure mode (launch crash,
timeout, missing output) degrades gracefully to a ``status != 'ok'`` run rather
than aborting the campaign.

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
    startup_grace: float = 8.0               # wait after launch before evaluator
    inter_run_sleep: float = 6.0             # settle between runs (teardown)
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

        launch_p = None
        status = "ok"
        with open(log_path, "w") as log:
            try:
                launch_p = self._popen(launch_cmd, log)
                time.sleep(self.cfg.startup_grace)
                # run evaluator (blocks until it writes the json and shuts down)
                try:
                    ev = self._popen(eval_cmd, log)
                    ev_rc = self._wait(ev, eval_timeout)
                    if ev_rc is None:
                        status = "eval_timeout"
                        self._kill(ev)
                except Exception as e:  # noqa
                    status = "eval_error"
                    log.write(f"\n[sim_runner] evaluator error: {e}\n")
            except Exception as e:  # noqa
                status = "launch_error"
                log.write(f"\n[sim_runner] launch error: {e}\n")
            finally:
                self._kill(launch_p)
                self._sweep_teardown(log)

        run = self._read_run(run_json, run_id, status)
        return run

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

    def _popen(self, cmd: str, log) -> subprocess.Popen:
        log.write(f"\n[sim_runner] $ {cmd}\n"); log.flush()
        return subprocess.Popen(self._wrap(cmd), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)

    @staticmethod
    def _wait(p: subprocess.Popen, timeout: float) -> Optional[int]:
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    @staticmethod
    def _kill(p: Optional[subprocess.Popen]):
        if p is None:
            return
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGINT)
            time.sleep(3.0)
        except Exception:
            pass
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            pass

    def _sweep_teardown(self, log):
        """Best-effort cleanup of lingering Gazebo processes between runs."""
        for pat in ("gzserver", "gzclient", "ruby.*gz", "robot_state_publisher"):
            try:
                subprocess.run(["pkill", "-f", pat], stdout=log, stderr=subprocess.STDOUT,
                               timeout=10)
            except Exception:
                pass
        time.sleep(2.0)
