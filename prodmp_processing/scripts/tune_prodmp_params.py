#!/usr/bin/env python3
"""
tune_prodmp_params.py

Self-tuning hyperparameter search for the ProDMP dual-path extraction pipeline
(prodmp_extractor.py / prodmp_core.py), CROSS-VALIDATED across multiple
independently generated demonstration datasets so the chosen parameters
generalise rather than overfit to a single demo set.

Why this is needed
-------------------
Two of the desired characteristics of the ProDMP are STRUCTURAL guarantees of
the formulation itself and are NOT search targets:
  * The position covariance pinches to exactly 0 at the START, because every
    Monte-Carlo rollout is initialised at the same y0 regardless of its sampled
    weights (see ProDMP.rollout).
  * The forcing term vanishes exactly at s -> 0, because the basis includes the
    explicit phase multiplier Psi(s) = psi(s)*s/sum(psi) (see ProDMP.basis).
  * The position covariance pinches at the GOAL once the phase has actually
    decayed far enough - this is guaranteed for ANY (alpha_s, tau) by
    prodmp_core.required_settle_time(), not by tuning.

What IS a real design choice, and what this script searches over, is how well
the finite RBF basis + ridge regression reconstructs the TRUE nonlinear forcing
term of the demonstrated motion - i.e. how closely the rolled-out mean
trajectory mu_t tracks the DBA-averaged geometric path, and how smooth
(non-ringing, well-conditioned) that reconstruction is. The tunable parameters
are:
  * alpha_z    - transformation-system stiffness
  * alpha_s    - canonical-system phase decay rate (also sets RBF center spread)
  * num_basis  - number of RBF kernels
  * overlap    - RBF kernel width scaling (basis_width)

Method
------
1. Generate N_TRAIN independent datasets (different random seeds) and N_HOLDOUT
   further, disjoint datasets.
2. For each (dataset, arm), run the (hyperparameter-independent) preprocessing +
   DBA ONCE and cache the barycenter/tau_avg - DBA does not depend on
   alpha_z/alpha_s/num_basis/overlap, only on the raw trajectories.
3. Two-stage grid search per candidate hyperparameter set:
     Stage A (cheap, all candidates): reproduction RMS (mu_t vs DBA barycenter),
       forcing-term ringing, and basis-Gram-matrix conditioning - all computed
       from a SHORT rollout (no settle window), so this stage is fast enough to
       grid-search exhaustively.
     Stage B (top-K candidates only): re-score with the FULL settle-aware
       rollout to get an accurate goal-reaching error, since the settle window
       itself can be long for small alpha_s and is not worth paying for on
       every candidate.
   The candidate with the best MEAN score across all TRAIN (dataset, arm) pairs
   is selected.
4. VALIDATE that the selection generalises: evaluate both the selected candidate
   and a fixed baseline candidate on the HOLDOUT datasets (never used in the
   search) and report whether the tuned candidate actually improves over the
   baseline there too. This is the "guarantee improvement on different
   datasets" check - the script reports honestly if it does NOT generalise.

Usage
-----
    python3 tune_prodmp_params.py                        # default grid + datasets
    python3 tune_prodmp_params.py --quick                # small smoke-test grid
    python3 tune_prodmp_params.py --fixed-endpoints       # use the fixed-start/goal
                                                           # synthetic generator
    python3 tune_prodmp_params.py --num-train 5 --num-holdout 3
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
_PKG_MODULE_DIR = os.path.normpath(os.path.join(_THIS_DIR, "..", "prodmp_processing"))
if _PKG_MODULE_DIR not in sys.path:
    sys.path.insert(0, _PKG_MODULE_DIR)

from prodmp_extractor import ProDMPExtractor  # type: ignore
from prodmp_core import ProDMP, ProDMPConfig as CoreConfig, required_settle_time  # type: ignore

# Reuse the dataset generators from the validator (single source of truth for the
# synthetic scenarios) rather than duplicating them here.
import validate_bimanual_prodmp as V  # type: ignore

ARMS: Tuple[str, str] = ("left", "right")

# Default baseline candidate = the current defaults in validate_bimanual_prodmp.py
# (selected by a previous run of this script; kept here so future re-tuning always
# compares against the CURRENT best, not an outdated one).
BASELINE = dict(alpha_z=20.0, alpha_s=2.0, num_basis=15, overlap=0.8)


@dataclass(frozen=True)
class Candidate:
    alpha_z: float
    alpha_s: float
    num_basis: int
    overlap: float

    def as_dict(self) -> Dict[str, float]:
        return dict(alpha_z=self.alpha_z, alpha_s=self.alpha_s,
                    num_basis=self.num_basis, overlap=self.overlap)

    def __str__(self) -> str:
        return (f"alpha_z={self.alpha_z:g} alpha_s={self.alpha_s:g} "
                f"num_basis={self.num_basis} overlap={self.overlap:g}")


@dataclass
class PreparedArm:
    """Hyperparameter-independent preprocessing, cached once per (dataset, arm)."""
    cleaned: List[Tuple[np.ndarray, np.ndarray]]
    taus: List[float]
    barycenter: np.ndarray
    tau_avg: float


# --------------------------------------------------------------------------- #
# Dataset generation
# --------------------------------------------------------------------------- #
def make_datasets(num_datasets: int, num_demos: int, dt: float, fixed_endpoints: bool,
                  seed_start: int) -> List[Tuple[list, List[float]]]:
    """Generate ``num_datasets`` independent (demos, taus) draws."""
    datasets = []
    for i in range(num_datasets):
        seed = seed_start + i
        if fixed_endpoints:
            demos, taus = V.generate_fixed_endpoints_dataset(num_demos=num_demos, dt=dt, seed=seed)
        else:
            demos, taus = V.generate_bimanual_dataset(num_demos=num_demos, dt=dt, seed=seed)
        datasets.append((demos, taus))
    return datasets


def prepare_arm(demos: list, taus: List[float], arm: str, dt: float) -> PreparedArm:
    """Run preprocessing + DBA once (independent of the searched hyperparameters)."""
    dataset = [(d["time"], d[arm]) for d in demos]
    # alpha_z/alpha_s are irrelevant to preprocess_dataset/run_dba (pure geometry),
    # so any fixed values work here; the reference extractor is a throwaway.
    ref = ProDMPExtractor(alpha_z=25.0, alpha_s=2.5, dt=dt, solver="lwr")
    cleaned = ref.preprocess_dataset(dataset)
    barycenter, tau_avg = ref.run_dba(cleaned, taus, max_iter=20, epsilon=1e-5)
    return PreparedArm(cleaned=cleaned, taus=taus, barycenter=barycenter, tau_avg=float(tau_avg))


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def score_stage_a(cand: Candidate, prepared: PreparedArm, dt: float,
                  cond_threshold: float = 1e5) -> Dict[str, float]:
    """Cheap score: reproduction RMS + forcing ringing + basis conditioning.

    Uses a SHORT rollout (no settle window) - no goal-reaching term here, that is
    added in stage B for the surviving top-K candidates only.
    """
    ext = ProDMPExtractor(alpha_z=cand.alpha_z, alpha_s=cand.alpha_s, dt=dt, solver="lwr")
    mu_w, s_phase, _, _, tau_padded = ext.extract_mean_weight_dba(
        prepared.barycenter, prepared.tau_avg, cand.num_basis, cand.overlap
    )
    core = ProDMP(CoreConfig(alpha_z=cand.alpha_z, alpha_s=cand.alpha_s,
                             num_basis=cand.num_basis, basis_width=cand.overlap, dt=dt))

    y0, g = prepared.barycenter[0], prepared.barycenter[-1]
    _, pos, _ = core.rollout(mu_w, prepared.tau_avg, y0, g, y0_d=y0, g_d=g,
                             n_steps=len(prepared.barycenter))
    repro_rms_mm = float(np.sqrt(np.mean(np.sum((pos - prepared.barycenter) ** 2, axis=1)))) * 1000.0

    Psi = core.basis(s_phase)
    mu_f = Psi @ mu_w.T
    d2 = np.diff(mu_f, n=2, axis=0)
    ringing = float(np.sqrt(np.mean(d2 ** 2)) / (np.std(mu_f) + 1e-9))

    gram_cond = float(np.linalg.cond(Psi.T @ Psi))
    cond_penalty_mm = max(0.0, np.log10(max(gram_cond, 1.0)) - np.log10(cond_threshold)) * 10.0

    cheap_score = repro_rms_mm + 1000.0 * ringing + cond_penalty_mm
    return dict(mu_w=mu_w, repro_rms_mm=repro_rms_mm, ringing=ringing,
                gram_cond=gram_cond, cheap_score=cheap_score)


def score_stage_b(cand: Candidate, prepared: PreparedArm, mu_w: np.ndarray, dt: float,
                  s_floor: float = 1e-4) -> Dict[str, float]:
    """Refine with the full settle-aware rollout: adds the goal-reaching error."""
    core = ProDMP(CoreConfig(alpha_z=cand.alpha_z, alpha_s=cand.alpha_s,
                             num_basis=cand.num_basis, basis_width=cand.overlap, dt=dt))
    y0, g = prepared.barycenter[0], prepared.barycenter[-1]
    settle = required_settle_time(cand.alpha_s, prepared.tau_avg, s_floor)
    n_full = int((prepared.tau_avg + settle) / dt) + 1
    _, pos_full, _ = core.rollout(mu_w, prepared.tau_avg, y0, g, y0_d=y0, g_d=g, n_steps=n_full)
    goal_err_mm = float(np.linalg.norm(pos_full[-1] - g)) * 1000.0
    return dict(goal_err_mm=goal_err_mm, settle_s=settle)


def combine_score(stage_a: Dict[str, float], stage_b: Dict[str, float]) -> float:
    """Final scalar score (lower is better). Goal error weighted less heavily
    than shape reproduction, since required_settle_time already guarantees
    convergence given enough settle time - a residual here mostly reflects
    numerical integration error, not a structural failure."""
    return stage_a["cheap_score"] + 0.25 * stage_b["goal_err_mm"]


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
def build_grid(quick: bool, full: bool) -> List[Candidate]:
    if quick:
        alpha_z_vals = [25.0]
        alpha_s_vals = [2.0, 2.5, 3.0]
        num_basis_vals = [20, 40]
        overlap_vals = [1.0]
    elif full:
        alpha_z_vals = [15.0, 20.0, 25.0, 30.0, 40.0]
        alpha_s_vals = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        num_basis_vals = [10, 15, 20, 25, 30, 40, 50]
        overlap_vals = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0]
    else:
        alpha_z_vals = [20.0, 25.0, 30.0]
        alpha_s_vals = [2.0, 2.5, 3.0, 3.5]
        num_basis_vals = [15, 20, 25, 30, 40]
        overlap_vals = [0.8, 1.0, 1.2, 1.5]

    return [Candidate(az, as_, nb, ov) for az, as_, nb, ov in
            itertools.product(alpha_z_vals, alpha_s_vals, num_basis_vals, overlap_vals)]


def run_search(datasets: List[Tuple[list, List[float]]], arms: Tuple[str, ...],
              grid: List[Candidate], dt: float, top_k: int, s_floor: float,
              label: str = "TRAIN") -> Tuple[List[Dict], Dict[Candidate, float]]:
    """Evaluate every candidate on every (dataset, arm) pair (stage A), refine the
    top_k by mean cheap score with stage B, and return the per-candidate mean
    final score. Also returns per-(dataset,arm) PreparedArm info for reuse."""
    print(f"\nPreparing {len(datasets)} {label} dataset(s) x {len(arms)} arm(s) "
          f"(preprocessing + DBA, hyperparameter-independent)...")
    prepared: List[Tuple[int, str, PreparedArm]] = []
    for d_idx, (demos, taus) in enumerate(datasets):
        for arm in arms:
            prepared.append((d_idx, arm, prepare_arm(demos, taus, arm, dt)))

    print(f"Stage A: scoring {len(grid)} candidates x {len(prepared)} (dataset,arm) pairs "
          f"= {len(grid) * len(prepared)} cheap evaluations...")
    t0 = time.time()
    cheap_scores: Dict[Candidate, List[Dict[str, float]]] = {c: [] for c in grid}
    mu_w_cache: Dict[Tuple[Candidate, int, str], np.ndarray] = {}
    for cand in grid:
        for d_idx, arm, prep in prepared:
            res = score_stage_a(cand, prep, dt)
            cheap_scores[cand].append(res)
            mu_w_cache[(cand, d_idx, arm)] = res["mu_w"]
    print(f"  Stage A done in {time.time() - t0:.1f}s")

    mean_cheap = {c: float(np.mean([r["cheap_score"] for r in rs])) for c, rs in cheap_scores.items()}
    ranked = sorted(grid, key=lambda c: mean_cheap[c])
    top_candidates = ranked[:top_k]

    print(f"Stage B: refining top {len(top_candidates)} candidates with full "
          f"settle-aware rollouts...")
    t0 = time.time()
    final_scores: Dict[Candidate, List[float]] = {c: [] for c in top_candidates}
    details: List[Dict] = []
    for cand in top_candidates:
        for (d_idx, arm, prep), stage_a_res in zip(prepared, cheap_scores[cand]):
            stage_b_res = score_stage_b(cand, prep, stage_a_res["mu_w"], dt, s_floor)
            final = combine_score(stage_a_res, stage_b_res)
            final_scores[cand].append(final)
            details.append(dict(candidate=cand, dataset=d_idx, arm=arm,
                                repro_rms_mm=stage_a_res["repro_rms_mm"],
                                ringing=stage_a_res["ringing"], gram_cond=stage_a_res["gram_cond"],
                                goal_err_mm=stage_b_res["goal_err_mm"],
                                settle_s=stage_b_res["settle_s"], score=final))
    print(f"  Stage B done in {time.time() - t0:.1f}s")

    mean_final = {c: float(np.mean(v)) for c, v in final_scores.items()}
    return details, mean_final


def evaluate_on_holdout(candidate: Dict[str, float], holdout_datasets: List[Tuple[list, List[float]]],
                        arms: Tuple[str, ...], dt: float, s_floor: float) -> Dict[str, float]:
    """Evaluate a single fixed candidate (as a plain dict of params) on holdout data."""
    cand = Candidate(**candidate)
    scores = []
    per_arm: Dict[str, List[float]] = {a: [] for a in arms}
    for demos, taus in holdout_datasets:
        for arm in arms:
            prep = prepare_arm(demos, taus, arm, dt)
            stage_a = score_stage_a(cand, prep, dt)
            stage_b = score_stage_b(cand, prep, stage_a["mu_w"], dt, s_floor)
            s = combine_score(stage_a, stage_b)
            scores.append(s)
            per_arm[arm].append(s)
    return dict(mean_score=float(np.mean(scores)),
               **{f"mean_score_{a}": float(np.mean(v)) for a, v in per_arm.items()})


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Cross-validated self-tuning search for ProDMP hyperparameters.")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Directory with recorded demo CSVs (demo_right_*.csv). "
                             "If provided, tunes on REAL data using leave-one-out "
                             "cross-validation instead of generating synthetic datasets.")
    parser.add_argument("--num-train", type=int, default=3,
                        help="Number of independent TRAIN datasets used for the search.")
    parser.add_argument("--num-holdout", type=int, default=2,
                        help="Number of independent HOLDOUT datasets used only to validate "
                             "generalisation of the selected parameters.")
    parser.add_argument("--num-demos", type=int, default=12,
                        help="Number of demonstrations per generated dataset.")
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--s-floor", type=float, default=1e-4,
                        help="Target canonical-phase floor for the settle-time computation.")
    parser.add_argument("--top-k", type=int, default=12,
                        help="Number of stage-A finalists refined with the full rollout.")
    parser.add_argument("--fixed-endpoints", action="store_true",
                        help="Use the fixed-start/goal synthetic generator instead of the "
                             "default (per-demo endpoint jitter) generator.")
    parser.add_argument("--quick", action="store_true", help="Small grid, fast smoke test.")
    parser.add_argument("--full", action="store_true", help="Large exhaustive grid (slow).")
    parser.add_argument("--seed-start", type=int, default=1000,
                        help="Base seed; TRAIN datasets use seed_start..+num_train-1, "
                             "HOLDOUT datasets use a disjoint block after that.")
    args = parser.parse_args(argv)

    grid = build_grid(args.quick, args.full)

    # ---- Load real data or generate synthetic datasets ----
    if args.data_dir is not None:
        # Tune on REAL recorded data using leave-one-out cross-validation.
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from validate_bimanual_prodmp import load_demo_csvs
        demo_dir = os.path.abspath(args.data_dir)
        all_demos, all_taus = load_demo_csvs(demo_dir)
        if len(all_demos) < 3:
            print(f"ERROR: need at least 3 recorded demos, found {len(all_demos)} in {demo_dir}")
            return 1
        # Build leave-one-out folds: each fold uses N-1 demos for training,
        # 1 for holdout. We pack each fold as a "dataset" in the tuner's format.
        print("=" * 78)
        print("ProDMP HYPERPARAMETER SELF-TUNING (leave-one-out on REAL data)")
        print("=" * 78)
        print(f"Grid size: {len(grid)} candidates | {len(all_demos)} demos (leave-one-out) | "
              f"Data dir: {demo_dir}")
        train_datasets = []
        holdout_datasets = []
        for i in range(len(all_demos)):
            train_fold = [all_demos[j] for j in range(len(all_demos)) if j != i]
            train_taus = [all_taus[j] for j in range(len(all_taus)) if j != i]
            holdout_fold = [all_demos[i]]
            holdout_taus = [all_taus[i]]
            train_datasets.append((train_fold, train_taus))
            holdout_datasets.append((holdout_fold, holdout_taus))
    else:
        print("=" * 78)
        print("ProDMP HYPERPARAMETER SELF-TUNING (cross-validated)")
        print("=" * 78)
        print(f"Grid size: {len(grid)} candidates | TRAIN datasets: {args.num_train} | "
              f"HOLDOUT datasets: {args.num_holdout} | arms: {ARMS}")
        train_datasets = make_datasets(args.num_train, args.num_demos, args.dt,
                                       args.fixed_endpoints, args.seed_start)
        holdout_datasets = make_datasets(args.num_holdout, args.num_demos, args.dt,
                                         args.fixed_endpoints, args.seed_start + 10_000)

    details, mean_final = run_search(train_datasets, ARMS, grid, args.dt, args.top_k, args.s_floor)

    best_candidate = min(mean_final, key=mean_final.get)
    print("\n" + "-" * 78)
    print("TOP CANDIDATES ON TRAIN DATASETS (mean score across all dataset/arm pairs)")
    print("-" * 78)
    for cand, score in sorted(mean_final.items(), key=lambda kv: kv[1])[:10]:
        marker = " <== BEST" if cand == best_candidate else ""
        print(f"  score={score:7.3f}  {cand}{marker}")

    # Detailed per-arm breakdown for the best candidate.
    best_rows = [d for d in details if d["candidate"] == best_candidate]
    print(f"\nBest candidate breakdown per (dataset, arm): {best_candidate}")
    for row in best_rows:
        print(f"  dataset={row['dataset']} arm={row['arm']:5s} "
              f"repro={row['repro_rms_mm']:6.2f}mm  goal={row['goal_err_mm']:6.2f}mm  "
              f"ringing={row['ringing']:.5f}  cond={row['gram_cond']:.1e}  "
              f"settle={row['settle_s']:.2f}s  score={row['score']:.3f}")

    # --- Generalisation check on HOLDOUT datasets, never used in the search. ---
    print("\n" + "-" * 78)
    print("HOLDOUT VALIDATION (generalisation check, unseen datasets)")
    print("-" * 78)
    baseline_holdout = evaluate_on_holdout(BASELINE, holdout_datasets, ARMS, args.dt, args.s_floor)
    tuned_holdout = evaluate_on_holdout(best_candidate.as_dict(), holdout_datasets, ARMS, args.dt, args.s_floor)

    print(f"  Baseline {BASELINE}:")
    print(f"    mean_score={baseline_holdout['mean_score']:.3f}  "
          + "  ".join(f"{a}={baseline_holdout[f'mean_score_{a}']:.3f}" for a in ARMS))
    print(f"  Tuned    {best_candidate}:")
    print(f"    mean_score={tuned_holdout['mean_score']:.3f}  "
          + "  ".join(f"{a}={tuned_holdout[f'mean_score_{a}']:.3f}" for a in ARMS))

    improvement = baseline_holdout["mean_score"] - tuned_holdout["mean_score"]
    rel = 100.0 * improvement / max(baseline_holdout["mean_score"], 1e-9)
    print("\n" + "=" * 78)
    if improvement > 0:
        print(f"RESULT: Tuned parameters IMPROVE on holdout by {improvement:.3f} "
              f"score points ({rel:.1f}%) over the baseline. Generalisation confirmed.")
        print(f"Recommended CLI flags:")
        c = best_candidate
        print(f"  --alpha-z {c.alpha_z:g} --alpha-s {c.alpha_s:g} "
              f"--num-basis {c.num_basis} --basis-width {c.overlap:g}")
    else:
        print(f"RESULT: Tuned parameters did NOT improve on holdout "
              f"(delta={improvement:.3f}, {rel:.1f}%). This selection does not "
              f"generalise beyond the training datasets - keeping the baseline "
              f"is safer. Consider more --num-train datasets or a larger --top-k.")
    print("=" * 78)
    return 0 if improvement > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
