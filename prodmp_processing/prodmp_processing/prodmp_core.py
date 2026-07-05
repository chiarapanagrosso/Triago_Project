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

IMPORTANT CONSISTENCY RULES:
  1. Rollout, forcing reconstruction, and uncertainty propagation use the normalised,
     phase-multiplied basis Psi_i(s)=psi_i(s)s/sum_j psi_j(s).
  2. The default solver='lwr' intentionally keeps the classic DMP locally weighted
     regression formula. The alternative solver='normalized_lwr' is available only
     as an explicit diagnostic; it is a diagonal approximation in the normalised
     rollout basis and can strongly underfit when bases overlap.
  3. The mean weights mu_w encode the NOMINAL forcing term f_d directly. Spatial
     generalisation is applied ONLY at rollout time through gamma and R.
  4. Per-demonstration covariance weights are expressed in the nominal frame by
     undoing each demo's own (gamma_i, R_i): f_d_i = (1/gamma_i) R_i^T f_i.

This module is pure NumPy and has no ROS dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def required_settle_time(alpha_s: float, tau: float, s_floor: float = 1e-4) -> float:
    """Extra time beyond tau needed so canonical phase decays below ``s_floor``."""
    if alpha_s <= 0.0 or s_floor <= 0.0 or s_floor >= np.exp(-alpha_s):
        return 0.0
    return max(0.0, (tau / alpha_s) * np.log(np.exp(-alpha_s) / s_floor))


def compute_rotation_matrix(n_d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Minimal-angle rotation matrix that rotates unit vector ``n_d`` onto ``n``."""
    n_d = np.asarray(n_d, dtype=float)
    n = np.asarray(n, dtype=float)
    dot = float(np.clip(np.dot(n_d, n), -1.0, 1.0))
    theta = np.arccos(dot)

    if np.isclose(theta, 0.0):
        return np.eye(3)
    if np.isclose(theta, np.pi):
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

    alpha_z: float = 25.0
    alpha_s: float = 5.0
    num_basis: int = 500
    basis_width: float = 1.0
    dt: float = 0.01

    @property
    def beta_z(self) -> float:
        return self.alpha_z / 4.0


class ProDMP:
    """Paper-faithful ProDMP math: basis, encoding, and rollout."""

    def __init__(self, config: Optional[ProDMPConfig] = None, **kwargs) -> None:
        if config is None:
            config = ProDMPConfig(**kwargs)
        self.cfg = config

        N = config.num_basis
        idx = np.arange(N, dtype=float)
        self.centers = np.exp(-config.alpha_s * idx / max(N - 1, 1))

        diffs = np.diff(self.centers)
        h = np.zeros(N)
        h[:N - 1] = 1.0 / (diffs ** 2 + 1e-20)
        h[N - 1] = h[N - 2] if N > 1 else 1.0
        self.widths = h
        self.sigma = 1.0 / np.sqrt(h + 1e-20)

    @property
    def num_basis(self) -> int:
        return self.cfg.num_basis

    def phase(self, t: np.ndarray, tau: float) -> np.ndarray:
        """Canonical phase s(t) = exp(-(alpha_s/tau)t), paper Eq. (3)."""
        return np.exp(-(self.cfg.alpha_s / tau) * np.asarray(t, dtype=float))

    def psi(self, s: np.ndarray) -> np.ndarray:
        """Unnormalised Gaussian activations psi_i(s), shape (..., K)."""
        s_col = np.atleast_1d(np.asarray(s, dtype=float))[:, None]
        return np.exp(-self.widths[None, :] * (s_col - self.centers[None, :]) ** 2)

    def basis(self, s: np.ndarray) -> np.ndarray:
        """Phase-multiplied, normalised rollout basis Psi(s). Shape (N, K)."""
        s_arr = np.atleast_1d(np.asarray(s, dtype=float))
        psi = self.psi(s_arr)
        denom = np.sum(psi, axis=1, keepdims=True)
        denom = np.where(denom < 1e-12, 1e-12, denom)
        return (psi / denom) * s_arr[:, None]

    def inverse_dynamics(self, y: np.ndarray, ydot: np.ndarray, yddot: np.ndarray,
                         tau: float, goal: Optional[np.ndarray] = None) -> np.ndarray:
        """Isolate forcing term from a demonstrated trajectory (rearranged Eq. 4)."""
        g = y[-1, :] if goal is None else np.asarray(goal, dtype=float)
        K = self.cfg.alpha_z * self.cfg.beta_z
        D = self.cfg.alpha_z
        return (tau ** 2) * yddot - K * (g - y) + D * tau * ydot

    def fit_weights(self, f_target: np.ndarray, s_phase: np.ndarray,
                    solver: str = "lwr", reg: float = 1e-2,
                    lwr_floor: float = 1e-3) -> np.ndarray:
        """Fit weights for the forcing term.

        Args:
            f_target: forcing term, shape (N, D).
            s_phase: canonical phase per sample, shape (N,).
            solver:
                "lwr" -> classic DMP locally weighted regression:
                    w_i = sum_t psi_i(s_t) s_t f_t /
                          (sum_t psi_i(s_t) s_t^2 + eps).
                    This is the default because the diagonal normalised-basis fit
                    can severely underfit overlapping RBFs.
                "normalized_lwr" -> experimental diagonal LS in rollout basis:
                    w_i = sum_t Psi_i(s_t) f_t /
                          (sum_t Psi_i(s_t)^2 + eps).
                    Use only for diagnostics.
                "ridge" -> full-basis regularised least-squares in the rollout basis.
            reg: ridge L2 penalty for solver='ridge'.
            lwr_floor: relative denominator floor for LWR-style solvers.
        Returns:
            weights of shape (D, K).
        """
        f_target = np.asarray(f_target, dtype=float)
        s_phase = np.asarray(s_phase, dtype=float)
        D = f_target.shape[1]
        K = self.cfg.num_basis
        weights = np.zeros((D, K))

        if solver == "lwr":
            psi = self.psi(s_phase)
            s2 = s_phase ** 2
            dens = psi.T @ s2
            eps = float(lwr_floor) * (float(np.max(dens)) + 1e-12)
            for i in range(K):
                num = psi[:, i] * s_phase
                den = float(dens[i]) + eps
                weights[:, i] = (num @ f_target) / den
        elif solver == "normalized_lwr":
            Psi = self.basis(s_phase)
            dens = np.sum(Psi ** 2, axis=0)
            eps = float(lwr_floor) * (float(np.max(dens)) + 1e-12)
            for i in range(K):
                den = float(dens[i]) + eps
                weights[:, i] = (Psi[:, i] @ f_target) / den
        elif solver == "ridge":
            Psi = self.basis(s_phase)
            scaled_reg = reg * max(1.0, K / 30.0)
            gram = Psi.T @ Psi + scaled_reg * np.eye(K)
            pinv = np.linalg.solve(gram, Psi.T)
            weights = (pinv @ f_target).T
        else:
            raise ValueError("Unknown solver '%s' (expected 'lwr', 'normalized_lwr', or 'ridge')." % solver)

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
        """Reconstruct the nominal-frame forcing term f_d(s) = Psi(s) @ w.T."""
        return self.basis(s_phase) @ np.asarray(weights, dtype=float).T

    @staticmethod
    def spatial_scaling(y0: np.ndarray, g: np.ndarray,
                        y0_d: np.ndarray, g_d: np.ndarray) -> Tuple[float, np.ndarray]:
        """Relative magnitude scalar gamma and rotation R for goal generalisation."""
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
        """Integrate the transformation system forward."""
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
            f_d = (self.basis(np.array([s]))[0] @ weights.T)
            f_real = gamma * (R @ f_d)
            yddot = (K_gain * (g - y) - D_gain * tau * ydot + f_real) / (tau ** 2)
            ydot = ydot + yddot * dt
            y = y + ydot * dt

        return time, pos, vel

    def position_basis(self, tau: float, n_steps: Optional[int] = None,
                       settle: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(time, P)`` with ``P`` of shape ``(n_steps, K)."""
        dt = self.cfg.dt
        if n_steps is None:
            n_steps = int((tau + settle) / dt) + 1
        t = np.arange(n_steps) * dt
        s = np.exp(-(self.cfg.alpha_s / tau) * t)
        Psi = self.basis(s)

        K_gain = self.cfg.alpha_z * self.cfg.beta_z
        D_gain = self.cfg.alpha_z
        Kb = self.cfg.num_basis
        P = np.zeros((n_steps, Kb))
        y = np.zeros(Kb)
        yd = np.zeros(Kb)
        for k in range(n_steps):
            P[k] = y
            f = Psi[k]
            ydd = (K_gain * (0.0 - y) - D_gain * tau * yd + f) / (tau ** 2)
            yd = yd + ydd * dt
            y = y + yd * dt
        return t, P

    def trajectory_distribution(self, mu_w: np.ndarray, sigma_w: np.ndarray,
                                y0: np.ndarray, g: np.ndarray, tau: float,
                                n_steps: Optional[int] = None,
                                settle: float = 0.0
                                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closed-form Gaussian position tube in the nominal frame."""
        mu_w = np.asarray(mu_w, dtype=float)
        sigma_w = np.asarray(sigma_w, dtype=float)
        dt = self.cfg.dt
        if n_steps is None:
            n_steps = int((tau + settle) / dt) + 1
        t, P = self.position_basis(tau, n_steps=n_steps)
        _, y_base, _ = self.rollout(np.zeros_like(mu_w), tau, y0, g,
                                    y0_d=y0, g_d=g, n_steps=n_steps)
        N = len(t)
        mu_t = np.zeros((N, 3))
        sigma_t = np.zeros((N, 3, 3))
        for d in range(3):
            mu_t[:, d] = y_base[:, d] + P @ mu_w[d]
            var = np.einsum("ni,ij,nj->n", P, sigma_w[d], P)
            sigma_t[:, d, d] = np.clip(var, 0.0, None)
        return t, mu_t, sigma_t

    def condition_via_point(self, mu_w: np.ndarray, sigma_w: np.ndarray,
                            t_star: float, y_star: np.ndarray,
                            tau: float, y0: np.ndarray, g: np.ndarray,
                            obs_sigma: float = 1e-3
                            ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact ProMP-style via-point conditioning of ``(mu_w, sigma_w)``."""
        mu_w = np.array(mu_w, dtype=float)
        sigma_w = np.array(sigma_w, dtype=float)
        dt = self.cfg.dt
        n_steps = int(tau / dt) + 1
        t, P = self.position_basis(tau, n_steps=n_steps)
        _, y_base, _ = self.rollout(np.zeros_like(mu_w), tau, y0, g,
                                    y0_d=y0, g_d=g, n_steps=n_steps)
        idx = int(np.clip(round(t_star / dt), 0, len(t) - 1))
        phi = P[idx]
        var_obs = obs_sigma ** 2

        mu_new = mu_w.copy()
        sig_new = sigma_w.copy()
        for d in range(3):
            Sig = sig_new[d]
            Sig_phi = Sig @ phi
            denom = var_obs + float(phi @ Sig_phi)
            L = Sig_phi / denom
            resid = float(y_star[d]) - (y_base[idx, d] + float(phi @ mu_new[d]))
            mu_new[d] = mu_new[d] + L * resid
            sig_new[d] = Sig - np.outer(L, Sig_phi)
            sig_new[d] = 0.5 * (sig_new[d] + sig_new[d].T)
        return mu_new, sig_new
