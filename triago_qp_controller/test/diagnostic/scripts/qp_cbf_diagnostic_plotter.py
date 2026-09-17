#!/usr/bin/env python3
"""Lossless recorder and static report generator for QP/CBF diagnostics.

During acquisition every message is streamed to a JSONL file and no figure is
created or refreshed. On shutdown, the recorded run is loaded and rendered into
five semantic figures. The JSONL files retain every original diagnostic value.
"""

from collections import deque
from datetime import datetime
import json
from pathlib import Path
import re

import matplotlib

# This node is intentionally static/headless. Never create a GUI window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters, ListParameters
from std_msgs.msg import Float64MultiArray, String


NUMERIC_TOPICS = {
    "qp_state": "/qp_diagnostic/state",
    "qp_decision": "/qp_diagnostic/decision",
    "qp_cost": "/qp_diagnostic/cost",
    "qp_cost_by_group": "/qp_diagnostic/cost_by_group",
    "qp_command_gate": "/qp_diagnostic/command_gate",
    "qp_applied_command_for_open_loop_state":
        "/qp_diagnostic/applied_command_for_open_loop_state",
    "open_loop_state": "/qp_open_loop/state",
    "qp_joint_limits": "/qp_diagnostic/joint_limits",
    "qp_clf": "/qp_diagnostic/clf",
    "qp_collision_cbf": "/qp_diagnostic/collision_cbf",
    "qp_aux_constraints": "/qp_diagnostic/aux_constraints",
    "qp_references": "/qp_diagnostic/references",
    "qp_selected_velocity_for_cbf": "/qp_diagnostic/selected_velocity_for_cbf",
    "qp_solver": "/qp_diagnostic/solver",
    "qp_velocity_sources": "/qp_diagnostic/velocity_sources",
    "qp_ee_twist": "/qp_diagnostic/ee_twist",
    "qp_vision_velocity": "/qp_diagnostic/vision_velocity",
    "cbf_summary": "/cbf_diagnostic/summary",
    "cbf_velocity": "/cbf_diagnostic/velocity",
    "cbf_pairs": "/cbf_diagnostic/pairs",
    "cbf_constraint_ids": "/cbf_diagnostic/constraint_ids",
}

STRING_TOPICS = {
    "qp_metadata": "/qp_diagnostic/metadata",
    "qp_solver_status": "/qp_diagnostic/solver_status",
    "cbf_metadata": "/cbf_diagnostic/metadata",
    "cbf_pair_identities": "/cbf_diagnostic/pair_identities",
    "open_loop_metadata": "/qp_open_loop/metadata",
}

SEMANTIC_REPORTS = (
    (
        "01_global_state_summary.png",
        "Global state and velocity-alignment summary",
        (0, 1, 2, 3, 10, 11),
        (3, 2),
        (17, 13),
    ),
    (
        "02_qp_optimization.png",
        "QP decision, objective, solver, and internal references",
        (4, 5, 14, 19),
        (2, 2),
        (17, 10),
    ),
    (
        "03_global_constraint_summary.png",
        "Global constraint triage summary (use reports 09/10 for arm diagnosis)",
        (6, 7, 8, 9, 15),
        (3, 2),
        (17, 13),
    ),
    (
        "04_global_cbf_summary.png",
        "Global CBF triage summary (use reports 11-14 for pair diagnosis)",
        (12, 13, 18),
        (2, 2),
        (17, 10),
    ),
    (
        "05_global_task_summary.png",
        "Global task-space summary (use reports 15/16 for arm diagnosis)",
        (16, 17),
        (1, 2),
        (17, 6),
    ),
)

DETAILED_REPORT_FILENAMES = (
    "06_head_state_and_commands.png",
    "07_left_state_and_commands.png",
    "08_right_state_and_commands.png",
    "09_left_constraints.png",
    "10_right_constraints.png",
    "11_left_cbf_geometry.png",
    "12_right_cbf_geometry.png",
    "13_cross_arm_cbf_geometry.png",
    "14_head_cbf_geometry.png",
    "15_left_task_space.png",
    "16_right_task_space.png",
    "17_cost_by_head_left_right.png",
    "18_qp_cbf_pipeline_alignment.png",
    "19_zero_command_causal_test.png",
    "20_open_loop_internal_state_drift.png",
)


def _safe_label(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "run"


def _matrix(rows):
    """NaN-pad variable-width diagnostic rows for vectorized plotting."""
    if not rows:
        return np.empty((0, 0), dtype=float)
    width = max(len(row) for row in rows)
    result = np.full((len(rows), width), np.nan, dtype=float)
    for index, row in enumerate(rows):
        result[index, : len(row)] = row
    return result


class QPCBFDiagnosticPlotter(Node):
    """Record every field and create semantic figures when acquisition stops."""

    def __init__(self):
        super().__init__("qp_cbf_diagnostic_plotter")
        self.declare_parameter("velocity_source", "position_derivative")
        self.declare_parameter("run_label", "aligned")
        self.declare_parameter("output_root", "~/exchange/qp_cbf_diagnostics")
        self.declare_parameter("flush_period_seconds", 10.0)
        self.declare_parameter("max_plot_samples_per_topic", 20000)

        self.velocity_source = str(self.get_parameter("velocity_source").value)
        self.run_label = str(self.get_parameter("run_label").value)
        self.max_plot_samples = max(
            int(self.get_parameter("max_plot_samples_per_topic").value), 100
        )
        flush_period = max(
            float(self.get_parameter("flush_period_seconds").value), 1.0
        )

        root = Path(str(self.get_parameter("output_root").value)).expanduser()
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        dirname = _safe_label(f"{stamp}_{self.run_label}_{self.velocity_source}")
        self.output_dir = root / dirname
        self.output_dir.mkdir(parents=True, exist_ok=False)

        self.started_wall = datetime.now().astimezone().isoformat()
        self.recent = {name: deque() for name in NUMERIC_TOPICS}
        self.latest_strings = {}
        self.remote_parameters = {}
        self.parameter_queries_started = set()
        self.message_counts = {
            name: 0 for name in (*NUMERIC_TOPICS.keys(), *STRING_TOPICS.keys())
        }
        self.files = {}
        self.finalized = False

        numeric_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1000,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        metadata_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        for name, topic in NUMERIC_TOPICS.items():
            self.create_subscription(
                Float64MultiArray,
                topic,
                lambda msg, key=name: self._numeric_callback(key, msg),
                numeric_qos,
            )
        for name, topic in STRING_TOPICS.items():
            qos = metadata_qos if "metadata" in name or "identities" in name else numeric_qos
            self.create_subscription(
                String,
                topic,
                lambda msg, key=name: self._string_callback(key, msg),
                qos,
            )

        self.axes = []
        self.semantic_figures = {}
        self.create_timer(flush_period, self._periodic_flush)
        self.parameter_clients = {
            "qp_controller_node": {
                "list": self.create_client(
                    ListParameters, "/qp_controller_node/list_parameters"),
                "get": self.create_client(
                    GetParameters, "/qp_controller_node/get_parameters"),
            },
            "cbf_constructor_node": {
                "list": self.create_client(
                    ListParameters, "/cbf_constructor_node/list_parameters"),
                "get": self.create_client(
                    GetParameters, "/cbf_constructor_node/get_parameters"),
            },
            # DIAGNOSTIC OPEN-LOOP TEST ONLY -- REMOVE FOR FINAL ARCHITECTURE.
            "qp_open_loop_state_authority": {
                "list": self.create_client(
                    ListParameters,
                    "/qp_open_loop_state_authority/list_parameters"),
                "get": self.create_client(
                    GetParameters,
                    "/qp_open_loop_state_authority/get_parameters"),
            },
        }
        self.create_timer(1.0, self._query_remote_parameters)
        self._write_manifest(final=False)
        self.get_logger().info(
            f"Recording lossless QP/CBF diagnostics in {self.output_dir}. "
            "Static semantic figures will be generated on shutdown."
        )

    def _stream(self, name, payload):
        handle = self.files.get(name)
        if handle is None:
            handle = (self.output_dir / f"{name}.jsonl").open(
                "a", encoding="utf-8", buffering=1
            )
            self.files[name] = handle
        handle.write(json.dumps(payload, separators=(",", ":"), allow_nan=True) + "\n")

    def _numeric_callback(self, name, msg):
        data = [float(value) for value in msg.data]
        receipt_ns = self.get_clock().now().nanoseconds
        self._stream(name, {"receipt_time_ns": receipt_ns, "data": data})
        self.message_counts[name] += 1

    def _string_callback(self, name, msg):
        receipt_ns = self.get_clock().now().nanoseconds
        self._stream(name, {"receipt_time_ns": receipt_ns, "data": msg.data})
        self.message_counts[name] += 1
        self.latest_strings[name] = msg.data
        if "metadata" in name:
            self._write_manifest(final=False)

    @staticmethod
    def _parameter_value(value):
        value_type = value.type
        fields = {
            ParameterType.PARAMETER_BOOL: "bool_value",
            ParameterType.PARAMETER_INTEGER: "integer_value",
            ParameterType.PARAMETER_DOUBLE: "double_value",
            ParameterType.PARAMETER_STRING: "string_value",
            ParameterType.PARAMETER_BYTE_ARRAY: "byte_array_value",
            ParameterType.PARAMETER_BOOL_ARRAY: "bool_array_value",
            ParameterType.PARAMETER_INTEGER_ARRAY: "integer_array_value",
            ParameterType.PARAMETER_DOUBLE_ARRAY: "double_array_value",
            ParameterType.PARAMETER_STRING_ARRAY: "string_array_value",
        }
        if value_type == ParameterType.PARAMETER_NOT_SET:
            return None
        field = fields.get(value_type)
        if field is None:
            return f"unsupported_parameter_type_{value_type}"
        result = getattr(value, field)
        return list(result) if value_type >= ParameterType.PARAMETER_BYTE_ARRAY else result

    def _query_remote_parameters(self):
        for node_name, clients in self.parameter_clients.items():
            if (node_name in self.parameter_queries_started or
                    not clients["list"].service_is_ready() or
                    not clients["get"].service_is_ready()):
                continue
            self.parameter_queries_started.add(node_name)
            request = ListParameters.Request()
            request.prefixes = []
            request.depth = 100
            future = clients["list"].call_async(request)
            future.add_done_callback(
                lambda completed, key=node_name, get_client=clients["get"]:
                self._listed_parameters(key, get_client, completed)
            )

    def _listed_parameters(self, node_name, client, future):
        try:
            names = list(future.result().result.names)
            request = GetParameters.Request()
            request.names = names
            values_future = client.call_async(request)
            values_future.add_done_callback(
                lambda completed, key=node_name, keys=names:
                self._received_parameters(key, keys, completed)
            )
        except Exception as error:  # service failures are retried
            self.get_logger().warn(f"Could not list parameters for {node_name}: {error}")
            self.parameter_queries_started.discard(node_name)

    def _received_parameters(self, node_name, names, future):
        try:
            values = future.result().values
            self.remote_parameters[node_name] = {
                name: self._parameter_value(value)
                for name, value in zip(names, values)
            }
            self._write_manifest(final=False)
            self.get_logger().info(
                f"Captured {len(names)} parameters from {node_name}."
            )
        except Exception as error:
            self.get_logger().warn(f"Could not read parameters for {node_name}: {error}")
            self.parameter_queries_started.discard(node_name)

    @staticmethod
    def _time(matrix):
        if matrix.shape[1] < 2:
            return np.empty(0)
        values = matrix[:, 1]
        finite = values[np.isfinite(values)]
        return values - finite[0] if finite.size else values

    @staticmethod
    def _legend(axis, max_columns=4):
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(fontsize=6, ncol=min(max_columns, len(handles)), loc="best")

    def _plot_vectors(self, axis, matrix, start, count, prefix):
        if matrix.size == 0 or matrix.shape[1] < start + count:
            return
        times = self._time(matrix)
        for index in range(count):
            axis.plot(times, matrix[:, start + index], linewidth=0.8, label=f"{prefix}{index + 1}")

    def _load_static_data(self):
        """Load a uniformly sampled view of the complete on-disk run."""
        self.recent = {name: deque() for name in NUMERIC_TOPICS}
        for name in NUMERIC_TOPICS:
            path = self.output_dir / f"{name}.jsonl"
            if not path.exists():
                continue
            total = self.message_counts[name]
            stride = max(1, (total + self.max_plot_samples - 1) // self.max_plot_samples)
            last_data = None
            last_index = -1
            with path.open("r", encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    try:
                        data = json.loads(line)["data"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        continue
                    last_data = data
                    last_index = index
                    if index % stride == 0:
                        self.recent[name].append(data)
            if (last_data is not None and last_index % stride != 0 and
                    (not self.recent[name] or self.recent[name][-1] != last_data)):
                self.recent[name].append(last_data)

    def _create_static_figures(self):
        """Create five headless figures and map the original 20 panels to them."""
        self.axes = [None] * 20
        self.semantic_figures = {}
        for filename, title, panel_indices, shape, size in SEMANTIC_REPORTS:
            figure, grid = plt.subplots(
                shape[0], shape[1], figsize=size, constrained_layout=True,
                squeeze=False,
            )
            flat_axes = grid.ravel()
            for panel_index, axis in zip(panel_indices, flat_axes):
                self.axes[panel_index] = axis
            for axis in flat_axes[len(panel_indices):]:
                axis.set_visible(False)
            self.semantic_figures[filename] = (figure, title)

    def _render_static_plots(self):
        for axis in self.axes:
            axis.clear()
            axis.grid(True, alpha=0.25)

        state = _matrix(self.recent["qp_state"])
        if state.shape[1] >= 3:
            n = int(state[-1, 2])
            self._plot_vectors(self.axes[0], state, 3, n, "q")
            self._plot_vectors(self.axes[1], state, 3 + n, n, "v")
            self._plot_vectors(self.axes[2], state, 3 + 2 * n, n, "u")
            self._plot_vectors(self.axes[3], state, 3 + 4 * n, n, "du")
        self.axes[0].set_title("QP q_local [rad]")
        self.axes[1].set_title("QP v_local [rad/s]")
        self.axes[2].set_title("QP computed decision velocity u* [rad/s]")
        self.axes[3].set_title("Computed u* - previous applied command")

        decision = _matrix(self.recent["qp_decision"])
        if decision.shape[1] >= 4:
            nx = int(decision[-1, 2])
            n = max(nx - 8, 0)
            times = self._time(decision)
            slack_labels = ["Lpos", "Lrot", "Rpos", "Rrot", "visL", "visR", "Hpos", "Hrot"]
            for index, label in enumerate(slack_labels):
                column = 3 + n + index
                if column < decision.shape[1]:
                    self.axes[4].plot(times, decision[:, column], label=label)
        self.axes[4].set_title("All optimized slacks")

        cost = _matrix(self.recent["qp_cost"])
        if cost.shape[1] >= 12:
            times = self._time(cost)
            labels = ["vel", "posture", "arm-pos", "arm-rot", "vision", "damping", "head-pos", "head-rot"]
            for column, label in zip(range(4, 12), labels):
                self.axes[5].semilogy(times, np.maximum(cost[:, column], 1e-16), label=label)
            mismatch = np.abs(cost[:, 2] - cost[:, 3])
            self.axes[5].semilogy(times, np.maximum(mismatch, 1e-16), "k--", label="reconstruction error")
        self.axes[5].set_title("Exact objective decomposition")

        collision = list(self.recent["qp_collision_cbf"])
        if collision:
            times, worst_residual, max_lambda, row_counts = [], [], [], []
            for row in collision:
                if len(row) < 3:
                    continue
                count = int(row[2])
                # Legacy rows are width 4; full-row telemetry is width n+4.
                width = (len(row) - 3) // count if count else 0
                residual_offset = width - 2
                lambda_offset = width - 1
                residuals = [row[3 + i * width + residual_offset] for i in range(count)] if width else []
                lambdas = [row[3 + i * width + lambda_offset] for i in range(count)] if width else []
                times.append(row[1])
                worst_residual.append(max(residuals, default=np.nan))
                max_lambda.append(max((abs(v) for v in lambdas), default=0.0))
                row_counts.append(count)
            if times:
                times = np.asarray(times) - times[0]
                self.axes[6].plot(times, worst_residual, label="max(Hu-d)")
                self.axes[6].axhline(0.0, color="k", linewidth=0.8)
                self.axes[7].plot(times, max_lambda, label="max |lambda|")
                self.axes[7].plot(times, row_counts, label="QP CBF rows")
        self.axes[6].set_title("Hard collision feasibility (<=0)")
        self.axes[7].set_title("Collision activity / multiplier")

        clf = list(self.recent["qp_clf"])
        if clf:
            labels = ["Lpos", "Lrot", "Rpos", "Rrot"]
            for task, label in enumerate(labels):
                times, residuals, slacks = [], [], []
                for row in clf:
                    if len(row) >= 3 + 6 * (task + 1):
                        base = 3 + 6 * task
                        times.append(row[1]); slacks.append(row[base + 3]); residuals.append(row[base + 4])
                if times:
                    times = np.asarray(times) - times[0]
                    self.axes[8].plot(times, residuals, label=f"r {label}")
                    self.axes[8].plot(times, slacks, "--", label=f"s {label}")
        self.axes[8].axhline(0.0, color="k", linewidth=0.8)
        self.axes[8].set_title("Arm CLF residuals / slacks")

        limits = list(self.recent["qp_joint_limits"])
        if limits:
            times, min_margin, worst_residual = [], [], []
            for row in limits:
                if len(row) < 3:
                    continue
                n = int(row[2]); blocks = [row[3 + 6 * i: 3 + 6 * (i + 1)] for i in range(n)]
                blocks = [block for block in blocks if len(block) == 6]
                if not blocks:
                    continue
                times.append(row[1])
                min_margin.append(min(min(block[0], block[1]) for block in blocks))
                worst_residual.append(max(block[4] for block in blocks))
            if times:
                times = np.asarray(times) - times[0]
                self.axes[9].plot(times, min_margin, label="min q margin [rad]")
                self.axes[9].plot(times, worst_residual, label="max residual")
        self.axes[9].axhline(0.0, color="k", linewidth=0.8)
        self.axes[9].set_title("Joint-limit safety")

        sources = _matrix(self.recent["qp_velocity_sources"])
        if sources.shape[1] >= 8:
            times = self._time(sources)
            self.axes[10].plot(times, sources[:, 7], label="message-vs-derivative RMS")
            self.axes[10].step(times, sources[:, 3], where="post", label="QP source code")
            self.axes[10].plot(times, sources[:, 6], label="estimator dt")
        self.axes[10].set_title("QP velocity provider")

        cbf_velocity = _matrix(self.recent["cbf_velocity"])
        if cbf_velocity.shape[1] >= 12:
            n = int(cbf_velocity[-1, 2])
            # CBF schema: header(12), q[n], selected[n], then four candidates.
            cbf_times = self._time(cbf_velocity)
            if cbf_velocity.shape[1] >= 12 + n:
                for index in range(n):
                    self.axes[0].plot(
                        cbf_times, cbf_velocity[:, 12 + index], ":",
                        linewidth=0.55, alpha=0.65,
                        label=f"cbf-q{index + 1}")
            self._plot_vectors(self.axes[11], cbf_velocity, 12 + n, n, "cbf-v")
            if state.shape[1] >= 3 and int(state[-1, 2]) == n:
                # Show norms because QP and CBF clocks are independent.
                qpt = self._time(state)
                qp_norm = np.linalg.norm(state[:, 3 + n:3 + 2 * n], axis=1)
                self.axes[11].plot(qpt, qp_norm, "k--", linewidth=1.2, label="||QP v_local||")
        self.axes[11].set_title("CBF-consumed shared QP velocity and QP norm")

        summary = _matrix(self.recent["cbf_summary"])
        if summary.shape[1] >= 10:
            times = self._time(summary)
            self.axes[12].plot(times, summary[:, 6], label="min distance")
            self.axes[12].plot(times, summary[:, 7], label="min d")
            self.axes[12].plot(times, summary[:, 4], label="candidates")
            self.axes[12].plot(times, summary[:, 5], label="valid rows")
        self.axes[12].set_title("CBF geometry / row count")

        pairs = list(self.recent["cbf_pairs"])
        if pairs:
            times, min_distance, max_approach, max_margin, min_gradient = [], [], [], [], []
            for row in pairs:
                if len(row) < 6:
                    continue
                count, width = int(row[3]), int(row[5])
                blocks = [row[6 + width * i:6 + width * (i + 1)] for i in range(count)]
                blocks = [block for block in blocks if len(block) >= 8]
                if not blocks:
                    continue
                times.append(row[1]); min_distance.append(min(b[2] for b in blocks))
                max_approach.append(max(b[4] for b in blocks)); max_margin.append(max(b[5] for b in blocks))
                min_gradient.append(min(b[6] for b in blocks))
            if times:
                times = np.asarray(times) - times[0]
                self.axes[13].plot(times, min_distance, label="distance")
                self.axes[13].plot(times, max_margin, label="dynamic margin")
                self.axes[13].plot(times, max_approach, label="max approach speed")
                self.axes[13].plot(times, min_gradient, label="min ||gradient||")
        self.axes[13].set_title("CBF term decomposition across pairs")

        solver = _matrix(self.recent["qp_solver"])
        if solver.shape[1] >= 6:
            times = self._time(solver)
            self.axes[14].plot(times, solver[:, 3], label="solve ms")
            self.axes[14].plot(times, solver[:, 4], label="iterations")
            self.axes[14].step(times, solver[:, 5], where="post", label="status")
            if solver.shape[1] > 13:
                self.axes[14].plot(times, solver[:, 12], label="CBF source age")
                self.axes[14].plot(times, solver[:, 13], label="CBF receipt age")
        self.axes[14].set_title("Solver timing, status, CBF age")

        aux = list(self.recent["qp_aux_constraints"])
        if aux:
            labels = ["vision-L", "vision-R", "head-pos", "head-rot"]
            traces = {label: ([], [], [], []) for label in labels}
            for row in aux:
                if len(row) < 3:
                    continue
                # vision: header 3 + 2*5, then count; head: 2*7
                for index in range(2):
                    base = 3 + 5 * index
                    if len(row) > base + 4:
                        traces[labels[index]][0].append(row[1])
                        traces[labels[index]][1].append(row[base + 3])
                        traces[labels[index]][2].append(row[base + 2])
                        traces[labels[index]][3].append(row[base + 4])
                head_start = 3 + 10 + 1
                for index in range(2):
                    base = head_start + 7 * index
                    if len(row) > base + 6:
                        traces[labels[index + 2]][0].append(row[1])
                        traces[labels[index + 2]][1].append(row[base + 5])
                        traces[labels[index + 2]][2].append(row[base + 4])
                        traces[labels[index + 2]][3].append(row[base + 6])
            for label, (times, residuals, slacks, lambdas) in traces.items():
                if times:
                    local_t = np.asarray(times) - times[0]
                    self.axes[15].plot(local_t, residuals, label=f"r {label}")
                    self.axes[15].plot(local_t, slacks, "--", label=f"s {label}")
                    self.axes[15].plot(local_t, np.abs(lambdas), ":", label=f"|lam| {label}")
        self.axes[15].axhline(0.0, color="k", linewidth=0.8)
        self.axes[15].set_title("Vision/head constraints")

        twists = _matrix(self.recent["qp_ee_twist"])
        if twists.shape[1] >= 26:
            times = self._time(twists)
            measured_left = np.linalg.norm(twists[:, 2:8], axis=1)
            measured_right = np.linalg.norm(twists[:, 8:14], axis=1)
            predicted_left = np.linalg.norm(twists[:, 14:20], axis=1)
            predicted_right = np.linalg.norm(twists[:, 20:26], axis=1)
            self.axes[16].plot(times, measured_left, label="measured L")
            self.axes[16].plot(times, predicted_left, "--", label="QP predicted L")
            self.axes[16].plot(times, measured_right, label="measured R")
            self.axes[16].plot(times, predicted_right, "--", label="QP predicted R")
        self.axes[16].set_title("End-effector twist norms")

        vision = _matrix(self.recent["qp_vision_velocity"])
        if vision.shape[1] >= 10:
            times = self._time(vision)
            labels = ["uncertainty", "dist L", "dist R", "margin L", "margin R", "b L", "b R"]
            for column, label in zip(range(3, 10), labels):
                self.axes[17].plot(times, vision[:, column], label=label)
        self.axes[17].set_title("Vision-CBF velocity terms")

        if cbf_velocity.shape[1] >= 12:
            times = self._time(cbf_velocity)
            self.axes[18].step(times, cbf_velocity[:, 4], where="post", label="joint-state valid")
            self.axes[18].step(times, cbf_velocity[:, 5], where="post", label="derivative valid")
            self.axes[18].step(times, cbf_velocity[:, 7], where="post", label="QP-selected fresh")
            self.axes[18].plot(times, cbf_velocity[:, 3], label="estimator dt")
            self.axes[18].plot(times, cbf_velocity[:, 9], label="QP-selected age")
        if summary.shape[1] >= 10:
            times = self._time(summary)
            self.axes[18].step(times, summary[:, 8], where="post", label="selected code")
            self.axes[18].step(times, summary[:, 9], where="post", label="selected valid")
        self.axes[18].set_title("CBF shared-QP velocity freshness/validity")

        references = _matrix(self.recent["qp_references"])
        if references.shape[1] >= 3:
            n = int(references[-1, 2])
            needed = 3 + n + 12 + 12 + 6 + 1
            if references.shape[1] >= needed:
                times = self._time(references)
                start = 3
                self.axes[19].plot(
                    times, np.linalg.norm(references[:, start:start + n], axis=1),
                    label="||posture reference||")
                start += n
                self.axes[19].plot(
                    times, np.linalg.norm(references[:, start:start + 6], axis=1),
                    label="||left error||")
                self.axes[19].plot(
                    times, np.linalg.norm(references[:, start + 6:start + 12], axis=1),
                    label="||right error||")
                start += 24
                self.axes[19].plot(
                    times, np.linalg.norm(references[:, start:start + 6], axis=1),
                    label="||head error||")
                self.axes[19].step(
                    times, references[:, start + 6], where="post",
                    label="head activation")
        self.axes[19].set_title("Internal QP references / errors")

        for axis in self.axes:
            axis.set_xlabel("run time from first topic sample [s]")
            self._legend(axis)
        for figure, title in self.semantic_figures.values():
            figure.suptitle(
                f"{title}\nrun={self.run_label} | source={self.velocity_source}",
                fontsize=14,
            )

    def _new_report(self, filename, title, rows, columns, size):
        figure, grid = plt.subplots(
            rows, columns, figsize=size, constrained_layout=True, squeeze=False)
        axes = grid.ravel()
        self.semantic_figures[filename] = (figure, title)
        for axis in axes:
            axis.grid(True, alpha=0.25)
            axis.set_xlabel("run time from first topic sample [s]")
        return figure, axes

    def _metadata_joint_names(self, metadata_key, field, fallback):
        metadata = self.latest_strings.get(metadata_key, "")
        match = re.search(rf"{re.escape(field)}=\[([^\]]*)\]", metadata)
        if not match:
            return list(fallback)
        names = [name.strip() for name in match.group(1).split(",") if name.strip()]
        return names or list(fallback)

    @staticmethod
    def _side_indices(names, side):
        marker = f"arm_{side}_"
        return [index for index, name in enumerate(names) if marker in name]

    @staticmethod
    def _short_joint(name):
        match = re.search(r"arm_(head|left|right)_(\d+)_joint", name)
        return f"j{match.group(2)}" if match else name

    def _render_arm_state_reports(self):
        fallback = [
            f"arm_{side}_{joint}_joint"
            for side in ("head", "left", "right") for joint in range(1, 8)
        ]
        qp_names = self._metadata_joint_names("qp_metadata", "joint_names", fallback)
        cbf_names = self._metadata_joint_names(
            "cbf_metadata", "controlled_joints", fallback)
        cbf_lookup = {name: index for index, name in enumerate(cbf_names)}
        state = _matrix(self.recent["qp_state"])
        sources = _matrix(self.recent["qp_velocity_sources"])
        cbf_velocity = _matrix(self.recent["cbf_velocity"])

        if state.shape[1] < 3:
            return
        n = int(state[-1, 2])
        time_origin = state[0, 1]
        qp_times = state[:, 1] - time_origin
        source_times = sources[:, 1] - time_origin if sources.shape[1] >= 2 else np.empty(0)
        cbf_times = cbf_velocity[:, 1] - time_origin if cbf_velocity.shape[1] >= 2 else np.empty(0)

        for file_number, side in enumerate(("head", "left", "right"), start=6):
            filename = f"{file_number:02d}_{side}_state_and_commands.png"
            figure, axes = self._new_report(
                filename, f"{side.capitalize()} state, sources, and commands",
                3, 2, (18, 13))
            qp_indices = self._side_indices(qp_names, side)
            for qp_index in qp_indices:
                label = self._short_joint(qp_names[qp_index])
                axes[0].plot(qp_times, state[:, 3 + qp_index], label=f"QP {label}")
                cbf_index = cbf_lookup.get(qp_names[qp_index])
                if cbf_index is not None and cbf_velocity.shape[1] >= 12 + n:
                    axes[0].plot(
                        cbf_times, cbf_velocity[:, 12 + cbf_index], ":",
                        linewidth=1.0, label=f"CBF {label}")
                axes[1].plot(qp_times, state[:, 3 + n + qp_index], label=label)
                axes[2].plot(qp_times, state[:, 3 + 2 * n + qp_index], label=label)
                axes[3].plot(qp_times, state[:, 3 + 4 * n + qp_index], label=label)

                if sources.shape[1] >= 8 + 3 * n:
                    axes[4].plot(
                        source_times, sources[:, 8 + qp_index],
                        linewidth=0.8, label=f"msg {label}")
                    axes[4].plot(
                        source_times, sources[:, 8 + n + qp_index], "--",
                        linewidth=0.8, label=f"dpos {label}")

                cbf_index = cbf_lookup.get(qp_names[qp_index])
                if (cbf_index is not None and
                        cbf_velocity.shape[1] >= 12 + 6 * n):
                    cbf_selected = cbf_velocity[:, 12 + n + cbf_index]
                    qp_shared = cbf_velocity[:, 12 + 5 * n + cbf_index]
                    axes[5].plot(
                        cbf_times, cbf_selected - qp_shared,
                        label=f"CBF-QP {label}")

            if cbf_velocity.shape[1] >= 12:
                axes[5].plot(cbf_times, cbf_velocity[:, 9], "k--", label="shared age [s]")
            axes[0].set_title("q_local: QP solid, CBF dotted")
            axes[1].set_title("QP-selected state velocity")
            axes[2].set_title("QP computed command u*")
            axes[3].set_title("Computed u* - previous applied command")
            axes[4].set_title("Raw JointState velocity vs position derivative")
            axes[5].set_title("CBF consumed velocity - QP selected velocity")
            axes[5].axhline(0.0, color="k", linewidth=0.7)
            for axis in axes:
                self._legend(axis)
            figure.suptitle(
                f"{side.capitalize()} arm diagnostic\n"
                f"run={self.run_label} | QP source={self.velocity_source}", fontsize=14)

    def _load_pair_names(self):
        pair_names = {}
        path = self.output_dir / "cbf_pair_identities.jsonl"
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        identity = json.loads(line)["data"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        continue
                    for pair_id, first, second in re.findall(
                            r"(\d+):([^,\]]+)\|([^,\]]+)", identity):
                        pair_names[int(pair_id)] = (first, second)
        return pair_names

    @staticmethod
    def _pair_category(names):
        text = "|".join(names).lower()
        has_left = "left" in text
        has_right = "right" in text
        has_head = "head" in text
        if has_left and has_right:
            return "cross_arm"
        if has_left:
            return "left"
        if has_right:
            return "right"
        if has_head:
            return "head"
        return "other"

    @staticmethod
    def _short_pair(pair_id, pair_names):
        names = pair_names.get(pair_id)
        if not names:
            return f"pair {pair_id}"
        return f"{pair_id}:{names[0]}|{names[1]}"

    def _collision_rows_by_category(self, pair_names):
        id_rows = sorted(self.recent["cbf_constraint_ids"], key=lambda row: row[1])
        qp_rows = sorted(self.recent["qp_collision_cbf"], key=lambda row: row[1])
        result = {category: [] for category in ("head", "left", "right", "cross_arm", "other")}
        id_index = -1
        for row in qp_rows:
            if len(row) < 3:
                continue
            while id_index + 1 < len(id_rows) and id_rows[id_index + 1][1] <= row[1]:
                id_index += 1
            count = int(row[2])
            width = (len(row) - 3) // count if count else 0
            ids = []
            if id_index >= 0 and len(id_rows[id_index]) >= 3:
                id_count = int(id_rows[id_index][2])
                ids = [int(value) for value in id_rows[id_index][3:3 + id_count]]
            for local_index in range(count):
                base = 3 + local_index * width
                if width < 4 or base + width > len(row):
                    continue
                pair_id = ids[local_index] if local_index < len(ids) else -1 - local_index
                category = self._pair_category(pair_names.get(pair_id, ("other", "")))
                result[category].append({
                    "time": row[1], "pair_id": pair_id,
                    "Hu": row[base + width - 4],
                    "d": row[base + width - 3],
                    "residual": row[base + width - 2],
                    "lambda": row[base + width - 1],
                })
        return result

    def _render_side_constraint_reports(self, pair_names):
        clf = _matrix(self.recent["qp_clf"])
        limits = list(self.recent["qp_joint_limits"])
        collision = self._collision_rows_by_category(pair_names)
        fallback = [
            f"arm_{side}_{joint}_joint"
            for side in ("head", "left", "right") for joint in range(1, 8)
        ]
        names = self._metadata_joint_names("qp_metadata", "joint_names", fallback)

        for file_number, side, task_base in ((9, "left", 0), (10, "right", 2)):
            filename = f"{file_number:02d}_{side}_constraints.png"
            figure, axes = self._new_report(
                filename, f"{side.capitalize()} constraint decomposition",
                3, 3, (22, 15))
            origins = []
            if clf.shape[1] >= 2:
                origins.append(clf[0, 1])
            if limits and len(limits[0]) >= 2:
                origins.append(limits[0][1])
            if collision[side]:
                origins.append(collision[side][0]["time"])
            constraint_time_origin = min(origins, default=0.0)
            if clf.shape[1] >= 27:
                times = clf[:, 1] - constraint_time_origin
                for column, label in ((0, "V"), (1, "Vdot"), (2, "gamma")):
                    axes[0].plot(times, clf[:, 3 + 6 * task_base + column], label=label)
                    axes[2].plot(times, clf[:, 3 + 6 * (task_base + 1) + column], label=label)
                for column, label in ((3, "slack"), (4, "residual"), (5, "lambda")):
                    axes[1].plot(times, clf[:, 3 + 6 * task_base + column], label=label)
                    axes[3].plot(times, clf[:, 3 + 6 * (task_base + 1) + column], label=label)
            axes[0].set_title("Position CLF: V, Vdot, gamma")
            axes[1].set_title("Position CLF: slack, residual, lambda")
            axes[2].set_title("Rotation CLF: V, Vdot, gamma")
            axes[3].set_title("Rotation CLF: slack, residual, lambda")
            axes[1].axhline(0.0, color="k", linewidth=0.7)
            axes[3].axhline(0.0, color="k", linewidth=0.7)

            joint_indices = self._side_indices(names, side)
            joint_traces = {
                index: {"time": [], "margin": [], "residual": [], "lambda": []}
                for index in joint_indices
            }
            for row in limits:
                if len(row) < 3:
                    continue
                n = int(row[2])
                for joint_index in joint_indices:
                    base = 3 + 6 * joint_index
                    if joint_index >= n or base + 5 >= len(row):
                        continue
                    trace = joint_traces[joint_index]
                    trace["time"].append(row[1])
                    trace["margin"].append(min(row[base], row[base + 1]))
                    trace["residual"].append(row[base + 4])
                    trace["lambda"].append(row[base + 5])
            for joint_index, trace in joint_traces.items():
                if not trace["time"]:
                    continue
                times = np.asarray(trace["time"]) - constraint_time_origin
                label = self._short_joint(names[joint_index])
                axes[4].plot(times, trace["margin"], label=label)
                axes[5].plot(times, trace["residual"], label=label)
                axes[6].plot(times, trace["lambda"], label=label)
            axes[4].set_title("Joint-limit minimum position margin")
            axes[5].set_title("Joint-limit residual (feasible <= 0)")
            axes[6].set_title("Joint-limit signed multiplier")
            axes[5].axhline(0.0, color="k", linewidth=0.7)

            grouped = {}
            for sample in collision[side]:
                grouped.setdefault(sample["pair_id"], []).append(sample)
            ranked = sorted(
                grouped, key=lambda pair_id: max(
                    abs(sample["lambda"]) for sample in grouped[pair_id]), reverse=True)[:8]
            for pair_id in ranked:
                samples = grouped[pair_id]
                times = np.asarray(
                    [sample["time"] for sample in samples]) - constraint_time_origin
                label = self._short_pair(pair_id, pair_names)
                axes[7].plot(times, [sample["Hu"] for sample in samples], label=f"Hu {label}")
                axes[7].plot(times, [sample["d"] for sample in samples], "--", label=f"d {label}")
                axes[8].plot(times, [sample["residual"] for sample in samples], label=f"r {label}")
                axes[8].plot(times, [abs(sample["lambda"]) for sample in samples], ":", label=f"|lam| {label}")
            axes[7].set_title("Collision inequality sides: Hu must stay <= d")
            axes[8].set_title("Collision residual r=Hu-d and |lambda|")
            axes[8].axhline(0.0, color="k", linewidth=0.7)
            for axis in axes:
                self._legend(axis)
            figure.suptitle(
                f"{side.capitalize()} constraints\n"
                "A collision row is binding when r≈0 and |lambda|>0", fontsize=14)

    def _pair_samples_by_category(self, pair_names):
        result = {category: {} for category in ("head", "left", "right", "cross_arm", "other")}
        for row in self.recent["cbf_pairs"]:
            if len(row) < 6:
                continue
            count, width, n = int(row[3]), int(row[5]), int(row[2])
            for local_index in range(count):
                block = row[6 + width * local_index:6 + width * (local_index + 1)]
                if len(block) < 8 + n:
                    continue
                pair_id = int(block[0])
                category = self._pair_category(pair_names.get(pair_id, ("other", "")))
                result[category].setdefault(pair_id, []).append({
                    "time": row[1], "included": block[1], "distance": block[2],
                    "hdot": block[3], "approach": block[4], "margin": block[5],
                    "gradient": block[6], "d": block[7], "H": block[8:8 + n],
                })
        return result

    def _render_pair_geometry_reports(self, pair_names):
        pair_data = self._pair_samples_by_category(pair_names)
        fallback = [
            f"arm_{side}_{joint}_joint"
            for side in ("head", "left", "right") for joint in range(1, 8)
        ]
        cbf_names = self._metadata_joint_names("cbf_metadata", "controlled_joints", fallback)
        for file_number, category in ((11, "left"), (12, "right"), (13, "cross_arm"), (14, "head")):
            filename = f"{file_number:02d}_{category}_cbf_geometry.png"
            figure, axes = self._new_report(
                filename, f"{category.replace('_', ' ').title()} CBF pair geometry",
                3, 2, (19, 14))
            grouped = pair_data[category]
            geometry_time_origin = min(
                (sample["time"] for samples in grouped.values() for sample in samples),
                default=0.0)
            ranked = sorted(
                grouped, key=lambda pair_id: min(
                    sample["distance"] for sample in grouped[pair_id]))[:8]
            side = category if category in ("head", "left", "right") else None
            h_indices = self._side_indices(cbf_names, side) if side else range(len(cbf_names))
            for pair_id in ranked:
                samples = grouped[pair_id]
                times = np.asarray([sample["time"] for sample in samples])
                times -= geometry_time_origin
                label = self._short_pair(pair_id, pair_names)
                axes[0].plot(times, [sample["distance"] for sample in samples], label=f"h {label}")
                axes[0].plot(times, [sample["margin"] for sample in samples], "--", label=f"m {label}")
                axes[1].plot(times, [sample["hdot"] for sample in samples], label=label)
                axes[2].plot(times, [sample["approach"] for sample in samples], label=label)
                axes[3].plot(times, [sample["d"] for sample in samples], label=label)
                axes[4].plot(times, [sample["gradient"] for sample in samples], label=label)
                axes[5].plot(
                    times,
                    [np.linalg.norm(np.asarray(sample["H"])[list(h_indices)]) for sample in samples],
                    label=f"||H_side|| {label}")
                axes[5].step(
                    times, [sample["included"] for sample in samples], where="post",
                    linestyle=":", label=f"included {label}")
            axes[0].set_title("Distance h and dynamic margin m_dyn")
            axes[1].set_title("h_dot = gradient(q)^T v_QP-selected")
            axes[2].set_title("Approach speed max(0,-h_dot)")
            axes[3].set_title("QP bound d=alpha(h-m_dyn)")
            axes[4].set_title("Full collision-gradient norm ||H||")
            axes[5].set_title("Arm-specific ||H|| and row inclusion")
            axes[1].axhline(0.0, color="k", linewidth=0.7)
            axes[3].axhline(0.0, color="k", linewidth=0.7)
            for axis in axes:
                self._legend(axis)
            figure.suptitle(
                f"{category.replace('_', ' ').title()} collision-pair construction\n"
                "Fast alternation in h, hdot, m_dyn, d, or inclusion identifies CBF-side switching",
                fontsize=14)

    def _render_side_task_reports(self):
        twists = _matrix(self.recent["qp_ee_twist"])
        vision = _matrix(self.recent["qp_vision_velocity"])
        clf = _matrix(self.recent["qp_clf"])
        for file_number, side, twist_offset, predicted_offset, task_base, vision_offset in (
                (15, "left", 2, 14, 0, 0), (16, "right", 8, 20, 2, 1)):
            filename = f"{file_number:02d}_{side}_task_space.png"
            figure, axes = self._new_report(
                filename, f"{side.capitalize()} task-space response", 2, 2, (18, 10))
            origins = [matrix[0, 1] for matrix in (twists, vision, clf) if matrix.shape[1] >= 2]
            time_origin = min(origins, default=0.0)
            if twists.shape[1] >= 26:
                times = twists[:, 1] - time_origin
                axes[0].plot(times, np.linalg.norm(twists[:, twist_offset:twist_offset + 3], axis=1), label="measured linear")
                axes[0].plot(times, np.linalg.norm(twists[:, predicted_offset:predicted_offset + 3], axis=1), "--", label="QP predicted linear")
                axes[1].plot(times, np.linalg.norm(twists[:, twist_offset + 3:twist_offset + 6], axis=1), label="measured angular")
                axes[1].plot(times, np.linalg.norm(twists[:, predicted_offset + 3:predicted_offset + 6], axis=1), "--", label="QP predicted angular")
            if clf.shape[1] >= 27:
                times = clf[:, 1] - time_origin
                axes[2].plot(times, clf[:, 3 + 6 * task_base], label="V position")
                axes[2].plot(times, clf[:, 3 + 6 * (task_base + 1)], label="V rotation")
            if vision.shape[1] >= 10:
                times = vision[:, 1] - time_origin
                axes[3].plot(times, vision[:, 4 + vision_offset], label="velocity disturbance")
                axes[3].plot(times, vision[:, 6 + vision_offset], label="robust margin")
                axes[3].plot(times, vision[:, 8 + vision_offset], label="constraint b")
            axes[0].set_title("Linear twist norm")
            axes[1].set_title("Angular twist norm")
            axes[2].set_title("Position/rotation Lyapunov values")
            axes[3].set_title("Vision-CBF velocity terms")
            for axis in axes:
                self._legend(axis)
            figure.suptitle(f"{side.capitalize()} task-space response", fontsize=14)

    def _render_group_cost_report(self):
        costs = _matrix(self.recent["qp_cost_by_group"])
        filename = "17_cost_by_head_left_right.png"
        figure, axes = self._new_report(
            filename, "QP objective separated by head, left arm, and right arm",
            2, 2, (18, 10))
        if costs.shape[1] >= 19:
            times = self._time(costs)
            for group, axis in enumerate(axes[:3]):
                start = 2 + 3 * group
                for column, label in zip(range(start, start + 3), ("velocity", "posture", "damping")):
                    axis.semilogy(times, np.maximum(costs[:, column], 1e-16), label=label)
            slack_labels = (
                "left pos", "left rot", "right pos", "right rot",
                "vision left", "vision right", "head pos", "head rot")
            for column, label in zip(range(11, 19), slack_labels):
                axes[3].semilogy(times, np.maximum(costs[:, column], 1e-16), label=label)
        axes[0].set_title("Head velocity/posture/damping costs")
        axes[1].set_title("Left velocity/posture/damping costs")
        axes[2].set_title("Right velocity/posture/damping costs")
        axes[3].set_title("Individual task-slack costs")
        for axis in axes:
            self._legend(axis)
        figure.suptitle(
            "Objective contributions separated by controlled body\n"
            "A term growing before command reversal identifies the objective-side driver",
            fontsize=14)

    def _render_pipeline_alignment_report(self):
        qp_shared = _matrix(self.recent["qp_selected_velocity_for_cbf"])
        cbf_velocity = _matrix(self.recent["cbf_velocity"])
        solver = _matrix(self.recent["qp_solver"])
        summary = _matrix(self.recent["cbf_summary"])
        filename = "18_qp_cbf_pipeline_alignment.png"
        figure, axes = self._new_report(
            filename, "QP-to-CBF velocity and constraint pipeline alignment",
            2, 2, (18, 10))
        origins = [
            matrix[0, 1] for matrix in (qp_shared, cbf_velocity, solver, summary)
            if matrix.shape[1] >= 2
        ]
        origin = min(origins, default=0.0)
        if qp_shared.shape[1] >= 4:
            times = qp_shared[:, 1] - origin
            axes[0].step(times, qp_shared[:, 0], where="post", label="QP published sequence")
            axes[3].step(times, qp_shared[:, 2], where="post", label="QP source code")
        if cbf_velocity.shape[1] >= 12:
            times = cbf_velocity[:, 1] - origin
            axes[0].step(times, cbf_velocity[:, 10], where="post", label="CBF consumed sequence")
            axes[2].plot(times, cbf_velocity[:, 9], label="CBF shared-vector source age")
            axes[3].step(times, cbf_velocity[:, 8], where="post", label="CBF underlying source code")
            n = int(cbf_velocity[-1, 2])
            if cbf_velocity.shape[1] >= 12 + 6 * n:
                difference = (
                    cbf_velocity[:, 12 + n:12 + 2 * n] -
                    cbf_velocity[:, 12 + 5 * n:12 + 6 * n]
                )
                axes[1].semilogy(
                    times, np.maximum(np.sqrt(np.mean(difference**2, axis=1)), 1e-18),
                    label="RMS(CBF consumed - QP selected)")
                axes[1].semilogy(
                    times, np.maximum(np.max(np.abs(difference), axis=1), 1e-18),
                    "--", label="max abs difference")
        if solver.shape[1] >= 15:
            times = solver[:, 1] - origin
            axes[0].step(times, solver[:, 14], where="post", label="QP solve joint sequence")
            axes[2].plot(times, solver[:, 12], label="constraint source age at QP")
            axes[2].plot(times, solver[:, 13], label="constraint receipt age at QP")
        if summary.shape[1] >= 10:
            times = summary[:, 1] - origin
            axes[3].step(times, summary[:, 8], where="post", label="CBF provider code")
            axes[3].step(times, summary[:, 9], where="post", label="CBF provider valid")
        axes[0].set_title("Sequence alignment through QP -> CBF -> QP")
        axes[1].set_title("Numerical shared-velocity equality")
        axes[2].set_title("Shared velocity and returned-constraint ages")
        axes[3].set_title("Source codes and validity")
        for axis in axes:
            self._legend(axis)
        figure.suptitle(
            "Pipeline alignment\nThe velocity difference must be zero; sequence/age expose causal delay",
            fontsize=14)

    def _render_command_gate_report(self):
        gate = _matrix(self.recent["qp_command_gate"])
        state = _matrix(self.recent["qp_state"])
        filename = "19_zero_command_causal_test.png"
        figure, axes = self._new_report(
            filename, "Computed-versus-applied zero-command causal test",
            4, 2, (20, 18))
        if gate.shape[1] < 9:
            figure.suptitle(
                "Zero-command causal test\nNo command-gate samples were recorded",
                fontsize=14)
            return

        n = int(gate[-1, 6])
        required_width = 9 + 3 * n
        if gate.shape[1] < required_width:
            figure.suptitle(
                "Zero-command causal test\nCommand-gate rows have an invalid width",
                fontsize=14)
            return

        origin = gate[0, 1]
        times = gate[:, 1] - origin
        computed = gate[:, 7:7 + n]
        applied = gate[:, 7 + n:7 + 2 * n]
        difference = gate[:, 7 + 2 * n:7 + 3 * n]
        computed_residual = gate[:, 7 + 3 * n]
        applied_residual = gate[:, 8 + 3 * n]

        axes[0].step(times, gate[:, 2], where="post", label="gate enabled")
        axes[0].step(times, gate[:, 3], where="post", label="zero applied")
        axes[0].set_ylim(-0.05, 1.05)
        axes[0].set_title("Causal-test phase")
        axes[1].plot(times, computed_residual, label="computed max(Hu-d)")
        axes[1].plot(times, applied_residual, label="applied max(Hu-d)")
        axes[1].axhline(0.0, color="k", linewidth=0.8)
        axes[1].set_title("Computed and actually applied CBF residual")
        axes[2].semilogy(
            times, np.maximum(np.linalg.norm(computed, axis=1), 1e-18),
            label="||computed u*||")
        axes[2].semilogy(
            times, np.maximum(np.linalg.norm(applied, axis=1), 1e-18),
            label="||applied u||")
        axes[2].set_title("Computed versus applied command norm")
        axes[3].semilogy(
            times, np.maximum(np.linalg.norm(difference, axis=1), 1e-18),
            label="||computed-applied||")
        axes[3].set_title("Command removed by the diagnostic gate")

        fallback = [
            f"arm_{side}_{joint}_joint"
            for side in ("head", "left", "right") for joint in range(1, 8)
        ]
        names = self._metadata_joint_names("qp_metadata", "joint_names", fallback)
        state_times = state[:, 1] - origin if state.shape[1] >= 3 else np.empty(0)
        transition_indices = np.flatnonzero(gate[:, 3] > 0.5)
        transition_time = (
            times[transition_indices[0]] if transition_indices.size else None)

        for side, q_axis, command_axis in (
                ("left", axes[4], axes[6]),
                ("right", axes[5], axes[7])):
            indices = self._side_indices(names, side)
            for index in indices:
                label = self._short_joint(names[index])
                if state.shape[1] >= 3 + n:
                    q_axis.plot(
                        state_times, state[:, 3 + index], linewidth=0.8,
                        label=label)
                line, = command_axis.plot(
                    times, computed[:, index], linewidth=0.8,
                    label=f"computed {label}")
                command_axis.plot(
                    times, applied[:, index], "--", linewidth=0.8,
                    color=line.get_color(), label=f"applied {label}")
            q_axis.set_title(f"{side.capitalize()} measured joint positions")
            command_axis.set_title(
                f"{side.capitalize()} computed solid / applied dashed commands")

        for axis in axes:
            if transition_time is not None:
                axis.axvline(
                    transition_time, color="tab:red", linestyle=":",
                    linewidth=1.2, label="zero gate engaged")
            self._legend(axis)
        figure.suptitle(
            "Zero-command causal test\n"
            "If q continues alternating to the right of the red line while applied u is zero, "
            "the downstream loop is self-sustaining",
            fontsize=14)

    def _render_open_loop_state_report(self):
        """Render test-only internal-vs-physical state divergence."""
        state = _matrix(self.recent["open_loop_state"])
        applied = _matrix(
            self.recent["qp_applied_command_for_open_loop_state"])
        filename = "20_open_loop_internal_state_drift.png"
        figure, axes = self._new_report(
            filename, "Diagnostic open-loop internal-state drift",
            2, 2, (18, 10))
        if state.shape[1] < 4:
            figure.suptitle(
                "Diagnostic open-loop internal-state drift\n"
                "No open-loop state samples were recorded", fontsize=14)
            return

        n = int(state[-1, 3])
        required = 4 + 4 * n
        if n <= 0 or state.shape[1] < required:
            figure.suptitle(
                "Diagnostic open-loop internal-state drift\nInvalid state schema",
                fontsize=14)
            return
        times = self._time(state)
        q_hat = state[:, 4:4 + n]
        v_hat = state[:, 4 + n:4 + 2 * n]
        error = state[:, 4 + 3 * n:4 + 4 * n]
        fallback = [
            f"arm_{side}_{joint}_joint"
            for side in ("head", "left", "right") for joint in range(1, 8)
        ]
        names = self._metadata_joint_names(
            "open_loop_metadata", "joint_names", fallback)
        for index in range(n):
            label = names[index] if index < len(names) else f"j{index + 1}"
            axes[0].plot(times, error[:, index], linewidth=0.7, label=label)
        axes[0].set_title("Physical q - internal q_hat per joint")
        for side in ("head", "left", "right"):
            indices = self._side_indices(names, side)
            if indices:
                axes[1].plot(
                    times, np.linalg.norm(error[:, indices], axis=1),
                    label=f"||error {side}||")
                axes[2].plot(
                    times, np.linalg.norm(v_hat[:, indices], axis=1),
                    label=f"||v_hat {side}||")
        axes[1].set_title("Open-loop configuration drift by body")
        axes[2].set_title("Internally propagated velocity by body")
        axes[3].step(times, state[:, 0], where="post", label="state sequence")
        if applied.shape[1] >= 6:
            applied_times = self._time(applied)
            axes[3].step(
                applied_times, applied[:, 2], where="post",
                label="QP joint-state sequence")
            axes[3].step(
                applied_times, applied[:, 5], where="post",
                label="applied-command reason")
        axes[3].set_title("State/command transaction alignment")
        for axis in axes:
            self._legend(axis)
        figure.suptitle(
            "DIAGNOSTIC OPEN-LOOP TEST ONLY — REMOVE FOR FINAL ARCHITECTURE\n"
            "Physical state is observation-only after q_hat initialization",
            fontsize=14)

    def _write_manifest(self, final):
        manifest = {
            "format_version": 2,
            "started_wall_time": self.started_wall,
            "updated_wall_time": datetime.now().astimezone().isoformat(),
            "final": bool(final),
            "run_label": self.run_label,
            "velocity_source": self.velocity_source,
            "plotter_parameters": {
                name: self.get_parameter(name).value
                for name in (
                    "velocity_source", "run_label", "output_root",
                    "flush_period_seconds", "max_plot_samples_per_topic"
                )
            },
            "static_figures": (
                list(self.semantic_figures.keys()) if self.semantic_figures else
                [report[0] for report in SEMANTIC_REPORTS] +
                list(DETAILED_REPORT_FILENAMES)
            ),
            "topics": {**NUMERIC_TOPICS, **STRING_TOPICS},
            "message_counts": self.message_counts,
            "latest_metadata": self.latest_strings,
            "remote_node_parameters": self.remote_parameters,
            "raw_format": "one JSON object per line: receipt_time_ns plus exact ROS data",
        }
        path = self.output_dir / "manifest.json"
        temporary = self.output_dir / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=True), encoding="utf-8")
        temporary.replace(path)

    def _periodic_flush(self):
        self._write_manifest(final=False)
        for handle in self.files.values():
            handle.flush()

    def finalize(self):
        if self.finalized:
            return
        self.finalized = True
        for handle in self.files.values():
            handle.flush()
            handle.close()
        self._load_static_data()
        self._create_static_figures()
        self._render_static_plots()
        pair_names = self._load_pair_names()
        self._render_arm_state_reports()
        self._render_side_constraint_reports(pair_names)
        self._render_pair_geometry_reports(pair_names)
        self._render_side_task_reports()
        self._render_group_cost_report()
        self._render_pipeline_alignment_report()
        self._render_command_gate_report()
        self._render_open_loop_state_report()
        for filename, (figure, _) in self.semantic_figures.items():
            figure.savefig(self.output_dir / filename, dpi=160)
            plt.close(figure)
        self._write_manifest(final=True)
        if rclpy.ok():
            self.get_logger().info(f"Final diagnostic files saved to {self.output_dir}")


def main(args=None):
    rclpy.init(args=args)
    node = QPCBFDiagnosticPlotter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.finalize()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
