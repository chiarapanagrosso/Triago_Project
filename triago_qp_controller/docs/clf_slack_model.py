#!/usr/bin/env python3
"""Single-CLF-row model of the QP controller (see QP_CONTROLLER_FORMULATION.md, section 4).

Two parts, numpy only (no QP library needed):

1. `check_closed_form()` solves the exact per-tick QP  (7 joint velocities + 1 slack, one hand-position
   CLF row, the real cost weights from qp_controller.cpp:626-635) with a tiny active-set KKT solver,
   iterates it tick-to-tick until u == u_prev, and compares with the closed form
        slack/gamma = 1/(1+rho),      speed = K*|e_bar|*rho/(1+rho),
        rho = W_s*sigma^2*|e_bar|^2 / (w_v + w_p),   K = k/2.
2. `print_tables()` evaluates the closed form for a straight-line error and integrates e_dot = -speed(e)
   to give "time to reach" tables for the current formulation and for a row normalised by |e_bar|.
3. `sweep_slack()` shows what raising W_s does: the crossover error e* = sqrt(w/(W_s sigma^2)) below which
   the approach turns cubic, and the time to reach 1 cm / 5 mm for several W_s.

Change the constants below to see how each knob moves the result. sigma = |J^T e_hat| is the one
quantity that is NOT known from the code; 0.16 is what fits the recorded runs, 0.6 is a typical guess.
Usage:  python3 clf_slack_model.py [W_s]     (W_s default 1000 = the value of the two analysed runs;
                                              the working tree was later changed to 10000)
"""
import itertools
import sys

import numpy as np

# --- values hard-coded in / configured for qp_controller.cpp ------------------------------------
W_V, W_P, W_D = 5.0, 1.0, 20.0     # weight_vel, weight_posture, weight_damping        (lines 626-628)
W_S = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0   # weight_slack_pos          (line 633)
K_GAMMA = 10.0                     # clf_k_gamma_pos, gamma(V) = k*V                   (qp_controller_sim.yaml)
EPS = 0.05                         # eps_err, tanh saturation [m]                      (qp_controller_sim.yaml)
N = 7                              # joints of one arm
W_SS = W_V + W_P                   # velocity weight that survives when u == u_prev (damping term vanishes)
K = K_GAMMA / 2.0                  # error e-folding rate when the CLF is fully enforced [1/s]


def solve_qp(P, q, G, h):
    """min 1/2 z'Pz + q'z  s.t.  Gz <= h, by brute-force active-set enumeration (P > 0, tiny problem)."""
    m = G.shape[0]
    for r in range(m + 1):
        for act in itertools.combinations(range(m), r):
            A = G[list(act)] if act else np.zeros((0, P.shape[0]))
            kkt = np.block([[P, A.T], [A, np.zeros((len(act), len(act)))]])
            rhs = np.concatenate([-q, h[list(act)] if act else []])
            sol = np.linalg.solve(kkt, rhs)
            z, lam = sol[:P.shape[0]], sol[P.shape[0]:]
            if np.all(G @ z <= h + 1e-10) and np.all(lam >= -1e-10):
                return z
    raise RuntimeError("no feasible active set")


def tick(J, e_bar, u_prev):
    """One QP solve: variables [u (7), delta], one CLF row  a'u + gamma - delta <= 0,  delta >= 0."""
    a = J.T @ e_bar
    gamma = K_GAMMA * 0.5 * e_bar @ e_bar
    P = np.diag([W_V + W_P + W_D] * N + [W_S])
    q = np.concatenate([-W_D * u_prev, [0.0]])
    G = np.vstack([np.concatenate([a, [-1.0]]), np.concatenate([np.zeros(N), [-1.0]])])
    h = np.array([-gamma, 0.0])
    z = solve_qp(P, q, G, h)
    return z[:N], z[N], a, gamma


def speed_closed_form(e, sigma, w_slack=None, normalised=False):
    """Steady-state speed toward the target for a straight-line error of length e [m]."""
    w_slack = W_S if w_slack is None else w_slack
    e_bar = EPS * np.tanh(e / EPS)
    rho = w_slack * sigma**2 / W_SS if normalised else w_slack * sigma**2 * e_bar**2 / W_SS
    return K * e_bar * rho / (1.0 + rho), rho


def check_closed_form():
    rng = np.random.default_rng(0)
    print("numeric QP (tick-to-tick fixed point) vs closed form")
    print(" sigma   |e|[m] | speed numeric  closed form [m/s] | slack/gamma numeric  closed form")
    for sigma in (0.16, 0.60):
        for e in (0.13, 0.05, 0.02, 0.01):
            J = rng.normal(size=(3, N))
            e_hat = np.array([0.0, 0.0, -1.0])
            J *= sigma / np.linalg.norm(J.T @ e_hat)          # enforce |J^T e_hat| = sigma
            e_bar = np.tanh(e * e_hat / EPS) * EPS
            u = np.zeros(N)
            for _ in range(400):
                u_new, delta, a, gamma = tick(J, e_bar, u)
                if np.linalg.norm(u_new - u) < 1e-12:
                    break
                u = u_new
            speed = -(J @ u) @ (e_bar / np.linalg.norm(e_bar))
            v_cf, rho = speed_closed_form(e, sigma)
            print(f" {sigma:4.2f}  {e:6.3f} | {speed:12.6f} {v_cf:14.6f}       | {delta / gamma:12.3f} {1 / (1 + rho):12.3f}")


def time_to_reach(e0, targets, sigma, **kw):
    out, e, t = {}, e0, 0.0
    pending = iter(sorted(targets, reverse=True))
    goal = next(pending)
    while t < 3600.0:
        e -= speed_closed_form(e, sigma, **kw)[0] * 0.01
        t += 0.01
        if e <= goal:
            out[goal] = t
            goal = next(pending, None)
            if goal is None:
                break
    return out


def print_tables():
    print("\nspeed toward the target, current formulation [mm/s]")
    print("   e[m]   sigma=0.16 (rho)      sigma=0.60 (rho)")
    for e in (0.13, 0.05, 0.02, 0.01, 0.005):
        a, ra = speed_closed_form(e, 0.16)
        b, rb = speed_closed_form(e, 0.60)
        print(f"  {e:6.3f}  {a * 1e3:8.3f} ({ra:7.4f})   {b * 1e3:8.3f} ({rb:7.4f})")
    goals = [0.05, 0.02, 0.01, 0.005]
    for sigma in (0.16, 0.60):
        cur = time_to_reach(0.13, goals, sigma)
        nrm = time_to_reach(0.13, goals, sigma, normalised=True)
        fmt = lambda d, f: ", ".join(f"{int(g * 1000)} mm: {d.get(g, float('nan')):{f}} s" for g in goals)
        print(f"\nsigma={sigma}: time from 13 cm to ...")
        print("  current   :", fmt(cur, ".0f"))
        print("  normalised:", fmt(nrm, ".2f"), f"  (row divided by |e_bar|, slack weight {W_S:g})")


def sweep_slack():
    print("\nraising W_s: crossover error e* (rho = 1) and time from 13 cm to 1 cm / 5 mm")
    print("     W_s   | e* sigma=0.16   e* sigma=0.60 | 13cm->1cm, 5mm  sigma=0.16 | sigma=0.60")
    for ws in (1e3, 1e4, 1e5, 1e6):
        cross = [np.sqrt(W_SS / (ws * s**2)) * 100 for s in (0.16, 0.60)]
        t = [time_to_reach(0.13, [0.01, 0.005], s, w_slack=ws) for s in (0.16, 0.60)]
        print(f"  {ws:7.0e}  | {cross[0]:8.2f} cm   {cross[1]:8.2f} cm | "
              f"{t[0][0.01]:7.0f} s, {t[0][0.005]:7.0f} s     | {t[1][0.01]:5.0f} s, {t[1][0.005]:5.0f} s")


if __name__ == "__main__":
    check_closed_form()
    print_tables()
    sweep_slack()
