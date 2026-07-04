"""
triago_tuning.tuning
====================

Rigorous, multi-objective auto-tuning framework for the TRIAGo CLF-CBF QP
controller (``triago_qp_controller``) and its safety layer
(``triago_cbf_constructor``).

The package is split so that the *pure-logic* modules (parameter space, metric
computation, scoring, reporting, optimizer bookkeeping) import **only** numpy /
matplotlib / optuna and can be unit-tested and run off-line, while the two ROS 2
nodes (trajectory sender, metrics recorder) import ``rclpy`` lazily and are only
needed on the machine that actually runs Gazebo.

Modules
-------
- ``params``     : the single source of truth for every tunable ROS parameter
                   (name, owning package, bounds, scale, default, conditions).
- ``scenarios``  : reproducible free-space & arm-vs-arm collision trajectories
                   that excite all 6 task-error components.
- ``metrics``    : pure functions turning recorded traces into per-phase metrics.
- ``scoring``    : metric normalisation, the hard safety gate, the composite
                   score and the multi-objective vector.
- ``report``     : CSV + Pareto / effect / importance plots + GOLDEN_PARAMS.
- ``optimizer``  : Optuna study wrapper (NSGA-II / TPE) with checkpoint/resume.

The ROS-only modules live next to this package as ``*_node.py`` executables and
``sim_runner.py``.
"""

from __future__ import annotations

__all__ = [
    "params",
    "scenarios",
    "metrics",
    "scoring",
    "report",
    "optimizer",
]

__version__ = "1.0.0"
