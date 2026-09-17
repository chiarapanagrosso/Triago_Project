from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def required_settle_time(alpha_s: float, tau: float, s_floor: float = 2e-2) -> float:
    """Extra time beyond tau needed so canonical phase decays below ``s_floor``.

    THE DEFAULT IS THE SINGLE CANONICAL VALUE for the whole workspace. Call this
    with two arguments; do not pass a literal at the call site. Three call sites
    used to hardcode 1e-4 while prodmp_params.yaml also carried 1e-4, so editing
    the YAML would silently desynchronise the reference generator from the
    arbitrator and they would build trajectories of DIFFERENT LENGTHS from the
    same model -- which makes the arbitrator's phase index j* meaningless as a
    shared quantity between them.

    Why 2e-2 and not 1e-4. The canonical phase is an exponential decay, so it
    never reaches zero and "wait until the phase is zero" has no answer. What
    actually has to be true before integration stops is that the MOTION has
    arrived. Measured on the trained right-arm model (alpha_s=4, tau=31.771 s):
    at t=tau the phase reads exp(-4)=0.0183 and the rollout is already 0.46 mm
    from the goal, moving at 0.6 mm/s -- below the model's own 2.1 mm
    reconstruction error and far below the 34.7 mm covariance tube. Demanding
    1e-4 instead appended 41.38 s of a stationary robot, so the arbitrator built
    7316 samples of which ~42% lay beyond the settle-tail bound that
    _rebuild_tables derives from settle_motion_tol_m and are unreachable by the
    j* look-ahead.

    ONE SAMPLE OF THAT TAIL IS NOT UNREACHABLE, and shortening the rollout moves
    it. arbitrator_node._select_command_target_index implements a terminal target
    lock that, once the reference is inside terminal_target_lock_radius_m, latches
    the commanded pose to trajectory[len-1] -- the LAST sample of the full
    rollout, deliberately bypassing the n_active bound. The long tail was
    therefore doing one real job: it let that final sample converge onto the
    learned goal exactly. Ending at tau instead leaves it 0.281 mm / 0.085 deg
    short on the right arm and 0.353 mm / 0.012 deg on the left (measured on the
    deployed models). Both are far below the model's own 2.1 mm reconstruction
    error, but they are not zero -- if the terminal command must be exact,
    target the known goal_position directly rather than buying accuracy with
    thousands of settle samples.

    2e-2 sits just above exp(-4), so at the standard alpha_s=4 this
    returns exactly 0.0 -- and it still returns a real settle time for a
    slower-decaying phase (alpha_s < ~3.9), where the forcing genuinely has not
    died out by tau. The criterion adapts; only the wasteful margin is gone.
    """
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
    alpha_z: float = 25.0
    alpha_s: float = 5.0
    num_basis: int = 500
    basis_width: float = 1.0
    dt: float = 0.01

    @property
    def beta_z(self) -> float:
        return self.alpha_z / 4.0



def _quadratic_form_rows(B: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Row-wise quadratic form: [b_n^T S b_n for each row b_n of B].

    Mathematically identical to np.einsum("ni,ij,nj->n", B, S, B), but routes
    the work through one BLAS matrix product instead of einsum's own loops.
    With B (n_steps, num_basis) and S (num_basis, num_basis) this dominates
    the cost of building a trajectory distribution: at num_basis=700 and a
    0.01 s rollout it is ~14 s as an einsum versus ~5 s this way. That matters
    because the arbitrator rebuilds its tables synchronously in the
    generalization callback, so the whole node is unresponsive for that long.
    Agreement with the einsum verified to ~1e-18 absolute.
    """
    return np.sum((B @ S) * B, axis=1)


class ProDMP:
    """Core ProDMP math shared by extraction, validation, and rollout.

    Weights are fitted in POSITION space (see fit_weights_position); it is the
    only fitting method. The classical inverse-dynamics route -- differentiate
    the demonstration twice, scale by tau^2, read off the forcing, fit it by
    locally weighted regression -- was removed: see fit_weights_position_deviation
    for the measurements that condemned it. Rollout and covariance propagation
    use the normalised forcing basis.
    """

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
        return np.exp(-(self.cfg.alpha_s / tau) * np.asarray(t, dtype=float))

    def psi(self, s: np.ndarray) -> np.ndarray:
        s_col = np.atleast_1d(np.asarray(s, dtype=float))[:, None]
        return np.exp(-self.widths[None, :] * (s_col - self.centers[None, :]) ** 2)

    def basis(self, s: np.ndarray) -> np.ndarray:
        """Normalised, phase-multiplied rollout basis."""
        s_arr = np.atleast_1d(np.asarray(s, dtype=float))
        psi = self.psi(s_arr)
        denom = np.sum(psi, axis=1, keepdims=True)
        denom = np.where(denom < 1e-12, 1e-12, denom)
        return (psi / denom) * s_arr[:, None]

    def fit_weights_position_deviation(self, deviation: np.ndarray, tau: float,
                                       n_steps: Optional[int] = None,
                                       ridge: float = 1e-2) -> np.ndarray:
        """Fit forcing weights to a recorded PATH DEVIATION -- no derivatives.

        position(t) = y_base(t) + P(t) @ w is exact (see position_basis), so the
        weights follow from a regularised least squares against position itself.
        This replaces the classical route -- differentiate the recording twice,
        multiply the acceleration by tau^2, and invert the transformation system
        to read off the forcing.

        That route was the dominant error source in this pipeline. tau^2 is ~1200
        for these ~35 s reaches, so hand-tremor in a teleoperated recording reached
        the forcing amplified a thousandfold. Measured on the right arm: across the
        seven demonstrations the spring term K(g-y) stayed in 88..106 (as it must,
        every demo spans the same displacement) while tau^2*yddot ranged 80..2495.
        Since Sigma_w is estimated from how much the per-demo weights differ, that
        30x manufactured spread WAS the tube, which is why the tube was miscalibrated
        by 3-5x while the mean stayed accurate (averaging removes the tremor before
        differentiation; measuring disagreement does not).

        ``ridge`` is the tie-breaker, and it is not optional. The basis is
        over-complete -- at num_basis=700 the columns of P are numerically
        indistinguishable (condition number ~1e23 at 100 basis functions alone), so
        infinitely many w reproduce a given path equally well and each demo receives
        an arbitrary one. Weight covariance across arbitrary representatives is
        meaningless: unregularised, the tube came out 100-800x too wide. Preferring
        the smallest w makes the representative unique and comparable across demos.
        The penalty is scaled PER BASIS FUNCTION, by that column's own diag(P^T P),
        so every basis function is shrunk by the same factor 1/(1+ridge) whatever its
        scale, and one value serves position (metres) and orientation (radians) alike.
        An ISOTROPIC penalty is wrong here: the columns of P span a 2712:1 range of
        norms (a late basis function barely displaces anything -- the phase has decayed
        and no time remains for its response to accumulate), so a single absolute value
        attenuated basis 70-80 by 0.096 while leaving basis 0-10 at 0.998. That deleted
        the end of the learned motion: reconstruction error was 6.72 mm over the last
        10% of the reach against 1.10 mm over the second half, visible as the terminal
        curve being cut in tube_pos_active_time. It is the same pathology as the old
        global lwr_reg floor, in a different guise.

        See prodmp_params.yaml (num_basis, ridge_reg) for the values in use.
        """
        dev = np.asarray(deviation, dtype=float)
        if n_steps is None:
            n_steps = len(dev)
        _, P, _ = self.position_basis(tau, n_steps=n_steps)
        n = min(len(P), len(dev))
        A = P[:n]
        G = A.T @ A
        G = G + float(ridge) * np.diag(np.diag(G))
        At = A.T
        return np.stack([np.linalg.solve(G, At @ dev[:n, d]) for d in range(dev.shape[1])])

    def fit_weights_position(self, y_target: np.ndarray, tau: float,
                             y0: np.ndarray, g: np.ndarray,
                             n_steps: Optional[int] = None,
                             ridge: float = 1e-2) -> np.ndarray:
        """fit_weights_position_deviation against an absolute recorded path.

        Subtracts the zero-weight rollout for this (y0, g, tau) -- what the
        transformation system does with no forcing at all -- and fits the remainder.
        """
        y_target = np.asarray(y_target, dtype=float)
        if n_steps is None:
            n_steps = len(y_target)
        _, y_base, _ = self.rollout(np.zeros((3, self.num_basis)), tau, y0, g,
                                    y0_d=y0, g_d=g, n_steps=n_steps)
        n = min(len(y_base), len(y_target))
        return self.fit_weights_position_deviation(y_target[:n] - y_base[:n], tau,
                                                   n_steps=n, ridge=ridge)

    def forcing(self, s_phase: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return self.basis(s_phase) @ np.asarray(weights, dtype=float).T

    @staticmethod
    def spatial_scaling(y0: np.ndarray, g: np.ndarray,
                        y0_d: np.ndarray, g_d: np.ndarray) -> Tuple[float, np.ndarray]:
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
                       settle: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Linear response bases P(t), Pdot(t) for the zero-initial-condition,
        zero-goal transformation system driven by the forcing basis alone.

        For ANY fixed tau/y0/g, position(t) and velocity(t) are each an affine
        function of the weight vector w: position(t) = y_base(t) + P(t) @ w and
        velocity(t) = ydot_base(t) + Pdot(t) @ w, where y_base/ydot_base is the
        zero-weight rollout (see rollout(np.zeros_like(w), ...)). This affine
        property is what makes Gaussian covariance propagation through P/Pdot
        exact in closed form (see trajectory_distribution/velocity_distribution)
        rather than an approximation requiring Monte Carlo sampling.
        """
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
        Pdot = np.zeros((n_steps, Kb))
        y = np.zeros(Kb)
        yd = np.zeros(Kb)
        for k in range(n_steps):
            P[k] = y
            Pdot[k] = yd
            f = Psi[k]
            ydd = (K_gain * (0.0 - y) - D_gain * tau * yd + f) / (tau ** 2)
            yd = yd + ydd * dt
            y = y + yd * dt
        return t, P, Pdot

    def trajectory_distribution(self, mu_w: np.ndarray, sigma_w: np.ndarray,
                                y0: np.ndarray, g: np.ndarray, tau: float,
                                n_steps: Optional[int] = None,
                                settle: float = 0.0
                                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu_w = np.asarray(mu_w, dtype=float)
        sigma_w = np.asarray(sigma_w, dtype=float)
        dt = self.cfg.dt
        if n_steps is None:
            n_steps = int((tau + settle) / dt) + 1
        t, P, _ = self.position_basis(tau, n_steps=n_steps)
        _, y_base, _ = self.rollout(np.zeros_like(mu_w), tau, y0, g,
                                    y0_d=y0, g_d=g, n_steps=n_steps)
        N = len(t)
        mu_t = np.zeros((N, 3))
        sigma_t = np.zeros((N, 3, 3))
        for d in range(3):
            mu_t[:, d] = y_base[:, d] + P @ mu_w[d]
            var = _quadratic_form_rows(P, sigma_w[d])
            sigma_t[:, d, d] = np.clip(var, 0.0, None)
        return t, mu_t, sigma_t

    def velocity_distribution(self, mu_w: np.ndarray, sigma_w: np.ndarray,
                              y0: np.ndarray, g: np.ndarray, tau: float,
                              n_steps: Optional[int] = None,
                              settle: float = 0.0
                              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact closed-form velocity mean/covariance for w ~ N(mu_w, sigma_w).

        Companion to trajectory_distribution, using the velocity response basis
        Pdot from position_basis instead of the position basis P. No sampling:
        see position_basis for the affine argument that makes this exact.
        """
        mu_w = np.asarray(mu_w, dtype=float)
        sigma_w = np.asarray(sigma_w, dtype=float)
        dt = self.cfg.dt
        if n_steps is None:
            n_steps = int((tau + settle) / dt) + 1
        t, _, Pdot = self.position_basis(tau, n_steps=n_steps)
        _, _, ydot_base = self.rollout(np.zeros_like(mu_w), tau, y0, g,
                                       y0_d=y0, g_d=g, n_steps=n_steps)
        N = len(t)
        mu_dot_t = np.zeros((N, 3))
        sigma_dot_t = np.zeros((N, 3, 3))
        for d in range(3):
            mu_dot_t[:, d] = ydot_base[:, d] + Pdot @ mu_w[d]
            var = _quadratic_form_rows(Pdot, sigma_w[d])
            sigma_dot_t[:, d, d] = np.clip(var, 0.0, None)
        return t, mu_dot_t, sigma_dot_t

    # ------------------------------------------------------------------
    # Goal-GENERALIZED distributions (Eq. 5/6 spatial scaling applied)
    # ------------------------------------------------------------------
    # trajectory_distribution / velocity_distribution above return the
    # distribution in the DEMONSTRATION frame only: they call rollout() with
    # y0_d=y0, g_d=g (=> gamma=1, R=I), so the forcing term is NOT rotated or
    # scaled. That is correct when y0/g equal the trained start/goal, but it is
    # the WRONG trajectory once the motion is generalized to a new start/goal
    # (the case that matters for shared autonomy: the reference generator
    # anchors at the live EE and, optionally, a perception/grasp-derived goal).
    #
    # rollout() already generalizes the MEAN correctly via f_real = gamma R f_d.
    # Because the transformation system is LINEAR in the forcing and gamma*R is
    # a constant matrix, the whole forcing response factorizes as
    #   y_forcing(t)   = gamma * R @ (P(t)    @ w)
    #   ydot_forcing(t)= gamma * R @ (Pdot(t) @ w)
    # so the generalized mean is the zero-weight (homogeneous+goal) rollout plus
    # gamma*R applied to the nominal forcing response, and the generalized
    # covariance is the SAME linear map applied to the (Gaussian) forcing
    # distribution: Sigma_gen = (gamma R) Sigma_nom (gamma R)^T. The homogeneous
    # part carries no weight uncertainty, so it does not enter the covariance.
    #
    # These helpers exist so the arbitrator can build EXACTLY the same
    # generalized trajectory the reference generator rolls out (and shows in
    # RViz), rather than the nominal one. Orientation is intentionally NOT
    # spatially scaled anywhere (see prodmp_reference_generator), so orientation
    # channels keep using trajectory_distribution/velocity_distribution with the
    # (possibly re-targeted) orientation goal directly.
    def _generalized_moments(self, mu_w, sigma_w, y0, g, y0_d, g_d, tau,
                             basis_matrix, base_traj):
        """Shared core for the generalized position/velocity distributions.

        basis_matrix is P (position) or Pdot (velocity); base_traj is the
        matching zero-weight rollout output (pos or vel). Returns (mu, sigma)
        with gamma/R applied to both mean forcing and covariance.
        """
        gamma, R = self.spatial_scaling(y0, g, y0_d, g_d)
        Rs = gamma * R  # combined scale+rotation applied to the forcing
        N = base_traj.shape[0]
        # Nominal (demo-frame) forcing mean per source dimension -> (N, 3).
        mu_forcing = np.stack([basis_matrix @ mu_w[d] for d in range(3)], axis=1)
        mu_t = base_traj + mu_forcing @ Rs.T
        # Nominal per-axis forcing variance -> diagonal covariance per step,
        # then rotate/scale into the generalized frame (becomes full 3x3).
        var = np.stack(
            [_quadratic_form_rows(basis_matrix, sigma_w[d])
             for d in range(3)], axis=1)  # (N, 3)
        # Rs @ diag(var[n]) @ Rs.T for every step, vectorised (was an
        # O(n_steps) interpreted loop). Identical result.
        sigma_t = np.einsum('ij,nj,kj->nik', Rs, np.clip(var, 0.0, None), Rs)
        return mu_t, sigma_t

    def generalized_trajectory_distribution(
            self, mu_w: np.ndarray, sigma_w: np.ndarray,
            y0: np.ndarray, g: np.ndarray, y0_d: np.ndarray, g_d: np.ndarray,
            tau: float, n_steps: Optional[int] = None, settle: float = 0.0
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """trajectory_distribution generalized to a new start/goal (y0->g),
        spatially scaled from the demonstrated (y0_d->g_d) via gamma/R.

        The returned mean equals rollout(mu_w, tau, y0, g, y0_d, g_d) exactly,
        and the covariance is transformed consistently as (gamma R) Sigma
        (gamma R)^T (so it is generally a full, non-diagonal 3x3 per step).
        """
        mu_w = np.asarray(mu_w, dtype=float)
        sigma_w = np.asarray(sigma_w, dtype=float)
        dt = self.cfg.dt
        if n_steps is None:
            n_steps = int((tau + settle) / dt) + 1
        t, P, _ = self.position_basis(tau, n_steps=n_steps)
        _, y_base, _ = self.rollout(np.zeros_like(mu_w), tau, y0, g,
                                    y0_d=y0_d, g_d=g_d, n_steps=n_steps)
        mu_t, sigma_t = self._generalized_moments(
            mu_w, sigma_w, y0, g, y0_d, g_d, tau, P, y_base)
        return t, mu_t, sigma_t

    def generalized_velocity_distribution(
            self, mu_w: np.ndarray, sigma_w: np.ndarray,
            y0: np.ndarray, g: np.ndarray, y0_d: np.ndarray, g_d: np.ndarray,
            tau: float, n_steps: Optional[int] = None, settle: float = 0.0
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """velocity_distribution generalized to a new start/goal via gamma/R.

        Companion to generalized_trajectory_distribution, using the velocity
        response basis Pdot and the zero-weight velocity rollout.
        """
        mu_w = np.asarray(mu_w, dtype=float)
        sigma_w = np.asarray(sigma_w, dtype=float)
        dt = self.cfg.dt
        if n_steps is None:
            n_steps = int((tau + settle) / dt) + 1
        t, _, Pdot = self.position_basis(tau, n_steps=n_steps)
        _, _, ydot_base = self.rollout(np.zeros_like(mu_w), tau, y0, g,
                                       y0_d=y0_d, g_d=g_d, n_steps=n_steps)
        mu_dot_t, sigma_dot_t = self._generalized_moments(
            mu_w, sigma_w, y0, g, y0_d, g_d, tau, Pdot, ydot_base)
        return t, mu_dot_t, sigma_dot_t

    def condition_via_point(self, mu_w: np.ndarray, sigma_w: np.ndarray,
                            t_star: float, y_star: np.ndarray,
                            tau: float, y0: np.ndarray, g: np.ndarray,
                            obs_sigma: float = 1e-3
                            ) -> Tuple[np.ndarray, np.ndarray]:
        mu_w = np.array(mu_w, dtype=float)
        sigma_w = np.array(sigma_w, dtype=float)
        dt = self.cfg.dt
        n_steps = int(tau / dt) + 1
        t, P, _ = self.position_basis(tau, n_steps=n_steps)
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
