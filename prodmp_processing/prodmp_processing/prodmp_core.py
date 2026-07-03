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

        # RBF widths (variances h_i). Well-conditioned Ijspeert/pydmps scheme:
        #   inverse-variance   h_inv_i = K^1.5 / (c_i * alpha_s * basis_width)
        #   variance           h_i     = 1 / (2 h_inv_i)
        # so that psi_i(s) = exp(-0.5 (s-c_i)^2 / h_i) = exp(-h_inv_i (s-c_i)^2).
        #
        # The previous scheme set the width from the raw neighbour spacing
        # (sigma_i = |c_{i+1}-c_i| * basis_width). Because the centres are packed
        # exponentially tightly near the goal, that made the goal-side kernels
        # astronomically narrow (h ~ 1e-5), so the basis Gram matrix Psi^T Psi was
        # severely ill-conditioned. That is the actual cause of the "forcing-term
        # ringing / checkerboard Sigma_w" that was being worked around by forcing
        # num_basis down to ~12. With this scheme the kernels overlap consistently
        # and num_basis can grow to 30+ without ringing (larger basis_width =>
        # wider kernels => more overlap).
        h_inv = (config.num_basis ** 1.5) / (
            self.centers * config.alpha_s * max(config.basis_width, 1e-6))
        self.widths = 1.0 / (2.0 * h_inv) + 1e-12                  # h_i = variance
        self.sigma = np.sqrt(self.widths)                          # std-dev sigma_i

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
                    solver: str = "lwr", reg: float = 1e-2,
                    lwr_floor: float = 1e-3) -> np.ndarray:
        """Fit RBF weights so that basis(s) @ w.T reproduces ``f_target``.

        Args:
            f_target: forcing term, shape (N, D).
            s_phase:  canonical phase per sample, shape (N,).
            solver:   "lwr" (paper, per-kernel locally weighted regression) or
                      "ridge" (regularised least squares on the full basis).
            reg:      ridge L2 penalty (solver='ridge').
            lwr_floor: relative Tikhonov floor added to each kernel's LWR
                      denominator (solver='lwr'). Without it, goal-side kernels -
                      whose support samples all have s -> 0, so sum psi_i s^2 -> 0 -
                      get wildly large, noisy weights that inflate the covariance.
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
            #   w_i = sum_k psi_i(s_k) s_k f_k / (sum_k psi_i(s_k) s_k^2 + eps_i)
            psi = self.psi(s_phase)                                   # (N, K)
            s2 = s_phase ** 2
            dens = psi.T @ s2                                         # (K,) per-kernel denom
            eps = lwr_floor * (float(np.max(dens)) + 1e-12)          # relative floor
            for i in range(K):
                num = psi[:, i] * s_phase                             # (N,)
                den = float(dens[i]) + eps
                weights[:, i] = (num @ f_target) / den
        elif solver == "ridge":
            Psi = self.basis(s_phase)                                 # (N, K)
            # Scale the ridge penalty with the number of basis functions so the
            # Gram matrix conditioning stays bounded as num_basis grows. Without
            # this, the exponentially-spaced, normalised basis becomes near-singular
            # for large K (adjacent kernels are nearly collinear after normalisation)
            # and the fit produces ringing / huge weights. This is equivalent to
            # choosing a prior precision proportional to K (more parameters -> more
            # regularisation per parameter).
            scaled_reg = reg * max(1.0, K / 30.0)
            gram = Psi.T @ Psi + scaled_reg * np.eye(K)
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


    # ------------------------------------------------ linear-in-weights map ---
    # The transformation system (Eq. 4) is a LINEAR time-varying ODE driven by a
    # forcing term that is linear in the weights, so - for a fixed (y0, g, tau) in
    # the nominal frame (gamma=1, R=I, where the Cartesian axes decouple) - the
    # reproduced trajectory is an exact affine function of the weights:
    #
    #     y[:, d] = y_base[:, d] + P @ w[d]
    #
    # This gives a closed-form Gaussian position tube and exact ProMP-style
    # via-point conditioning WITHOUT Monte-Carlo. (The MC path in
    # validate_bimanual_prodmp.py remains valid for the fully generalised,
    # rotation-coupled case; these methods are the fast/exact nominal-frame twin.)

    def position_basis(self, tau: float, n_steps: Optional[int] = None,
                       settle: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(time, P)`` with ``P`` of shape ``(n_steps, K)``.

        ``P`` is the per-dimension linear response of the transformation system
        (integrated with the SAME semi-implicit Euler scheme as :meth:`rollout`)
        to a unit weight on each basis function, with ``y0 = g = 0`` so the
        homogeneous part is zero and ``P`` isolates the forcing response.
        """
        dt = self.cfg.dt
        if n_steps is None:
            n_steps = int((tau + settle) / dt) + 1
        t = np.arange(n_steps) * dt
        s = np.exp(-(self.cfg.alpha_s / tau) * t)
        Psi = self.basis(s)                                        # (n_steps, K)

        K_gain = self.cfg.alpha_z * self.cfg.beta_z
        D_gain = self.cfg.alpha_z
        Kb = self.cfg.num_basis
        P = np.zeros((n_steps, Kb))
        y = np.zeros(Kb)
        yd = np.zeros(Kb)
        for k in range(n_steps):
            P[k] = y
            f = Psi[k]                                             # unit-weight forcing
            ydd = (K_gain * (0.0 - y) - D_gain * tau * yd + f) / (tau ** 2)
            yd = yd + ydd * dt
            y = y + yd * dt
        return t, P

    def trajectory_distribution(self, mu_w: np.ndarray, sigma_w: np.ndarray,
                                y0: np.ndarray, g: np.ndarray, tau: float,
                                n_steps: Optional[int] = None,
                                settle: float = 0.0
                                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closed-form Gaussian position tube in the nominal frame.

        Returns ``(time, mu_t[N,3], sigma_t[N,3,3])`` where ``sigma_t`` is
        diagonal (the axes decouple in the nominal frame). Equivalent to the
        Monte-Carlo tube but exact and ~100x faster.
        """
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
        """Exact ProMP-style via-point conditioning of ``(mu_w, sigma_w)``.

        Conditions the weight Gaussian so the mean trajectory passes through
        ``y_star`` at time ``t_star`` (nominal frame). Returns the conditioned
        ``(mu_w, sigma_w)``. Smaller ``obs_sigma`` => harder constraint.
        """
        mu_w = np.array(mu_w, dtype=float)
        sigma_w = np.array(sigma_w, dtype=float)
        dt = self.cfg.dt
        n_steps = int(tau / dt) + 1
        t, P = self.position_basis(tau, n_steps=n_steps)
        _, y_base, _ = self.rollout(np.zeros_like(mu_w), tau, y0, g,
                                    y0_d=y0, g_d=g, n_steps=n_steps)
        idx = int(np.clip(round(t_star / dt), 0, len(t) - 1))
        phi = P[idx]                                               # (K,)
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
