"""
prodmp_core.py

Single source of truth for the Probabilistic Dynamic Movement Primitives (ProDMP)
mathematics used across the package (offline extraction, real-time reference
generation, and offline validation).

The formulation follows:

    Cai, C. and Liu, S. (2023). "A Probabilistic Dynamic Movement Primitives
    Framework on Human Hand Motion Prediction for an Object Transfer Scenario",
    IFAC PapersOnLine 56-2, 8327-8332.

Key equations implemented (numbers refer to the paper):

  * Canonical system (Eq. 3):        tau * s_dot = -alpha_s * s,   s(0) = 1
  * Forcing term basis (Eq. 2/8):    Psi_i(s) = psi_i(s) * s / sum_j psi_j(s)
                                     psi_i(s) = exp( -(s - c_i)^2 / (2 h_i) )
        NOTE: the phase multiplier `s` (Eq. 8) is part of the basis. It makes the
        forcing term vanish as s -> 0 so the system settles on the goal attractor.
  * Transformation system (Eq. 4):   tau^2 y_ddot = K (g - y) - D tau y_dot + gamma R f(s)
        with K = alpha_z * beta_z, D = alpha_z, beta_z = alpha_z / 4 (critical damping).
  * Spatial scaling (Eq. 5/6):       f(s) = gamma R f_d(s)
        n_d = (g_d - x0_d)/||.||,  n = (g - x0)/||.||,  gamma = ||g - x0|| / ||g_d - x0_d||
        R rotates n_d ONTO n (nominal direction -> new direction).
  * Rodrigues rotation (Eq. 7):      R = -I for theta = pi, else I + sin(t) S + (1-cos t) S^2

IMPORTANT CONSISTENCY RULES (previously violated and now centralised here):
  1. The exact same basis (centres c_i, widths h_i, AND the phase multiplier s) is
     used for encoding (training) and for evaluation (rollout). No stage may use a
     different RBF definition.
  2. The mean weights mu_w encode the NOMINAL forcing term f_d directly (no division
     by the nominal displacement). Spatial generalisation is applied ONLY at rollout
     time through the relative scalar gamma and the rotation R (paper convention).
  3. Per-demonstration weights used for the covariance are expressed in the SAME
     nominal frame by undoing each demo's own (gamma_i, R_i): f_d_i = (1/gamma_i) R_i^T f_i.

This module is pure NumPy and has no ROS dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def required_settle_time(alpha_s: float, tau: float, s_floor: float = 1e-4) -> float:
    """Extra time (beyond tau) needed so the canonical phase decays below ``s_floor``.

    s(t) = exp(-(alpha_s/tau) * t)  =>  s(tau + T) = exp(-alpha_s) * exp(-(alpha_s/tau) * T)
    Solve for the smallest T >= 0 such that s(tau + T) <= s_floor:
        T = tau/alpha_s * ln( exp(-alpha_s) / s_floor )   (clamped to >= 0)

    At t = tau the phase is exp(-alpha_s), not exactly 0 (e.g. ~0.018 for alpha_s=4),
    so the forcing term - and therefore the position/velocity covariance driven by
    the uncertain forcing weights - has not fully vanished yet. Because the basis
    includes the explicit phase multiplier (Psi(s) = psi(s)*s/sum(psi)), waiting
    until s <= s_floor drives the forcing-term variance below (s_floor)^2 relative
    to its value at t=tau, which is what actually guarantees a tight goal-side
    pinch of the covariance tube (see ProDMP.basis / Eq. 8). This is the principled
    replacement for a hand-picked, dataset-independent "settle_time" constant.
    """
    if alpha_s <= 0.0 or s_floor <= 0.0 or s_floor >= np.exp(-alpha_s):
        return 0.0
    return max(0.0, (tau / alpha_s) * np.log(np.exp(-alpha_s) / s_floor))


def compute_rotation_matrix(n_d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Minimal-angle rotation matrix that rotates unit vector ``n_d`` onto ``n``.

    Implements the Rodrigues formula of paper Eq. (7). For the degenerate
    anti-parallel case (theta = pi) the paper prescribes R = -I.
    """
    n_d = np.asarray(n_d, dtype=float)
    n = np.asarray(n, dtype=float)
    dot = float(np.clip(np.dot(n_d, n), -1.0, 1.0))
    theta = np.arccos(dot)

    if np.isclose(theta, 0.0):
        return np.eye(3)
    if np.isclose(theta, np.pi):
        # Paper Eq. (7): R = -I for an exact 180 degree direction reversal.
        return -np.eye(3)

    k = np.cross(n_d, n)
    k_norm = np.linalg.norm(k)
    if k_norm < 1e-9:
        return np.eye(3)
    k = k / k_norm
    skew = np.array([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ])
    return np.eye(3) + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)


@dataclass
class ProDMPConfig:
    """Dynamical and basis hyper-parameters shared by every stage."""

    alpha_z: float = 25.0          # transformation-system gain (K = alpha_z*beta_z, D = alpha_z)
    alpha_s: float = 5.0           # canonical-system decay rate
    num_basis: int = 30            # number of RBF kernels per dimension
    basis_width: float = 1.0       # overlap factor scaling the kernel widths
    dt: float = 0.01               # nominal integration timestep

    @property
    def beta_z(self) -> float:
        return self.alpha_z / 4.0  # critical damping


class ProDMP:
    """Paper-faithful ProDMP math: basis, encoding (LWR), and rollout.

    A single instance fixes the RBF centres/widths so that encoding and rollout
    are guaranteed to use the identical basis.
    """

    def __init__(self, config: Optional[ProDMPConfig] = None, **kwargs) -> None:
        if config is None:
            config = ProDMPConfig(**kwargs)
        self.cfg = config

        # RBF centres in phase space: exponentially spaced to mirror the phase decay.
        idx = np.linspace(0.0, 1.0, config.num_basis)
        self.centers = np.exp(-config.alpha_s * idx)               # c_i, shape (K,)

        # RBF widths (variances h_i). Derived from neighbour spacing so the kernels
        # overlap consistently regardless of num_basis. This SAME width is used at
        # encoding and rollout time (the previous code used two different widths).
        spacing = np.abs(np.diff(self.centers))
        sigma = np.append(spacing, spacing[-1]) * config.basis_width  # std-dev sigma_i
        self.sigma = sigma
        self.widths = sigma ** 2 + 1e-12                            # h_i = sigma_i^2

    # ------------------------------------------------------------------ basis ---
    @property
    def num_basis(self) -> int:
        return self.cfg.num_basis

    def phase(self, t: np.ndarray, tau: float) -> np.ndarray:
        """Canonical phase s(t) = exp(-(alpha_s/tau) t), paper Eq. (3)."""
        return np.exp(-(self.cfg.alpha_s / tau) * np.asarray(t, dtype=float))

    def psi(self, s: np.ndarray) -> np.ndarray:
        """Unnormalised Gaussian activations psi_i(s), shape (..., K)."""
        s_col = np.atleast_1d(np.asarray(s, dtype=float))[:, None]    # (N, 1)
        return np.exp(-0.5 * ((s_col - self.centers[None, :]) ** 2) / self.widths[None, :])

    def basis(self, s: np.ndarray) -> np.ndarray:
        """Phase-multiplied, normalised basis Psi(s), paper Eq. (8). Shape (N, K).

        Psi_i(s) = psi_i(s) * s / sum_j psi_j(s)
        """
        s_arr = np.atleast_1d(np.asarray(s, dtype=float))
        psi = self.psi(s_arr)                                         # (N, K)
        denom = np.sum(psi, axis=1, keepdims=True)
        denom = np.where(denom < 1e-12, 1e-12, denom)
        return (psi / denom) * s_arr[:, None]

    # --------------------------------------------------------------- encoding ---
    def inverse_dynamics(self, y: np.ndarray, ydot: np.ndarray, yddot: np.ndarray,
                         tau: float, goal: Optional[np.ndarray] = None) -> np.ndarray:
        """Isolate the forcing term from a demonstrated trajectory (rearranged Eq. 4).

        f(t) = tau^2 y_ddot - K (g - y) + D tau y_dot,   with K = alpha_z beta_z, D = alpha_z.
        No spatial (gamma, R) normalisation is applied here: this returns the forcing
        term in the trajectory's own frame.
        """
        g = y[-1, :] if goal is None else np.asarray(goal, dtype=float)
        K = self.cfg.alpha_z * self.cfg.beta_z
        D = self.cfg.alpha_z
        return (tau ** 2) * yddot - K * (g - y) + D * tau * ydot

    def fit_weights(self, f_target: np.ndarray, s_phase: np.ndarray,
                    solver: str = "lwr", reg: float = 1e-2) -> np.ndarray:
        """Fit RBF weights so that basis(s) @ w.T reproduces ``f_target``.

        Args:
            f_target: forcing term, shape (N, D).
            s_phase:  canonical phase per sample, shape (N,).
            solver:   "lwr" (paper, per-kernel locally weighted regression) or
                      "ridge" (regularised least squares on the full basis).
        Returns:
            weights of shape (D, K).
        """
        f_target = np.asarray(f_target, dtype=float)
        s_phase = np.asarray(s_phase, dtype=float)
        D = f_target.shape[1]
        K = self.cfg.num_basis
        weights = np.zeros((D, K))

        if solver == "lwr":
            # Classic Ijspeert/Schaal LWR with the phase `s` as the regressor:
            #   w_i = sum_k psi_i(s_k) s_k f_k / sum_k psi_i(s_k) s_k^2
            psi = self.psi(s_phase)                                   # (N, K)
            s2 = s_phase ** 2
            for i in range(K):
                num = psi[:, i] * s_phase                             # (N,)
                den = float(np.sum(psi[:, i] * s2))
                if den > 1e-9:
                    weights[:, i] = (num @ f_target) / den
        elif solver == "ridge":
            Psi = self.basis(s_phase)                                 # (N, K)
            gram = Psi.T @ Psi + reg * np.eye(K)
            pinv = np.linalg.solve(gram, Psi.T)                       # (K, N)
            weights = (pinv @ f_target).T                             # (D, K)
        else:
            raise ValueError(f"Unknown solver '{solver}' (expected 'lwr' or 'ridge').")

        return weights

    def encode(self, t: np.ndarray, y: np.ndarray, tau: float,
               ydot: np.ndarray, yddot: np.ndarray,
               solver: str = "lwr", reg: float = 1e-2) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience: phase + inverse dynamics + weight fit. Returns (weights, s_phase)."""
        s_phase = self.phase(t, tau)
        f_target = self.inverse_dynamics(y, ydot, yddot, tau)
        weights = self.fit_weights(f_target, s_phase, solver=solver, reg=reg)
        return weights, s_phase

    def forcing(self, s_phase: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Reconstruct the (nominal-frame) forcing term f_d(s) = Psi(s) @ w.T. Shape (N, D)."""
        return self.basis(s_phase) @ np.asarray(weights, dtype=float).T

    # ---------------------------------------------------------------- rollout ---
    @staticmethod
    def spatial_scaling(y0: np.ndarray, g: np.ndarray,
                        y0_d: np.ndarray, g_d: np.ndarray) -> Tuple[float, np.ndarray]:
        """Relative magnitude scalar gamma and rotation R for goal generalisation (Eq. 5/6).

        gamma = ||g - y0|| / ||g_d - y0_d||  (RATIO, so the nominal case gives gamma = 1)
        R rotates the nominal direction n_d ONTO the new direction n.
        """
        dir_d = np.asarray(g_d, dtype=float) - np.asarray(y0_d, dtype=float)
        dir_n = np.asarray(g, dtype=float) - np.asarray(y0, dtype=float)
        norm_d = np.linalg.norm(dir_d)
        norm_n = np.linalg.norm(dir_n)
        if norm_d < 1e-9 or norm_n < 1e-9:
            return 1.0, np.eye(3)
        gamma = norm_n / norm_d
        R = compute_rotation_matrix(dir_d / norm_d, dir_n / norm_n)
        return gamma, R

    def rollout(self, weights: np.ndarray, tau: float, y0: np.ndarray, g: np.ndarray,
                y0_d: Optional[np.ndarray] = None, g_d: Optional[np.ndarray] = None,
                n_steps: Optional[int] = None, settle: float = 1.0
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate the transformation system forward (paper Eq. 4/9).

        Args:
            weights: nominal forcing weights mu_w, shape (D, K).
            tau:     temporal scaling (use the trained duration to reproduce the nominal).
            y0, g:   start and goal of the trajectory to generate.
            y0_d, g_d: nominal start/goal the weights were trained on. If omitted, the
                       requested (y0, g) are treated as nominal (gamma = 1, R = I).
            n_steps: number of integration steps; defaults to (tau + settle)/dt + 1.
            settle:  extra seconds integrated after tau so the attractor converges.
        Returns:
            (time, position[N,3], velocity[N,3]).
        """
        weights = np.asarray(weights, dtype=float)
        y0 = np.asarray(y0, dtype=float)
        g = np.asarray(g, dtype=float)
        if y0_d is None or g_d is None:
            gamma, R = 1.0, np.eye(3)
        else:
            gamma, R = self.spatial_scaling(y0, g, y0_d, g_d)

        dt = self.cfg.dt
        if n_steps is None:
            n_steps = int((tau + settle) / dt) + 1

        K_gain = self.cfg.alpha_z * self.cfg.beta_z
        D_gain = self.cfg.alpha_z

        y = y0.copy()
        ydot = np.zeros(3)
        pos = np.zeros((n_steps, 3))
        vel = np.zeros((n_steps, 3))
        time = np.zeros(n_steps)

        for k in range(n_steps):
            pos[k] = y
            vel[k] = ydot
            t = k * dt
            time[k] = t
            s = float(np.exp(-(self.cfg.alpha_s / tau) * t))
            f_d = (self.basis(np.array([s]))[0] @ weights.T)          # (3,) nominal forcing
            f_real = gamma * (R @ f_d)                                # spatial generalisation
            yddot = (K_gain * (g - y) - D_gain * tau * ydot + f_real) / (tau ** 2)
            ydot = ydot + yddot * dt
            y = y + ydot * dt

        return time, pos, vel
