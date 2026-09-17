# ProDMP / Shared-Autonomy Architecture Status

**Last updated:** 2026-09-15 — Stage 8 (online reference generator) is built: `nodes/reference_node.py`
publishes `triago_shared_autonomy_msgs/ProDMPGeneralization` on `/prodmp/generalization/<arm>` — the
same message `shared_autonomy_arbitrator` already subscribes to. That message carries only a
generalization *specification* (start/goal/tau/...), not a reconstructed trajectory, so this node is
a safe, like-for-like replacement candidate needing no arbitrator changes to try. The one real new
maths (`core/generalization.py`): propagating the *whole* learned distribution (mean and covariance,
not just the mean path) through Cai & Liu's rotate-and-rescale for position and goal-substitution for
orientation, as one linear map through the model's full 6-DoF joint covariance — deliberately fuller
than `prodmp_processing`'s own `_generalized_moments`, which keeps only each axis's own variance and
discards learned cross-DoF correlation before rotating; since this model's covariance was built
specifically to capture correlation like that, the fuller version was chosen on Chiara's instruction
rather than the shortcut. Verified: a trivial retarget (same start/goal as training) reduces the
*mean* to the plain reconstruction exactly; the band is exactly zero-width at the live boundary
instant; an explicitly induced position-orientation correlation demonstrably survives retargeting
(3.5e-8, nonzero) where the shortcut would have produced exactly zero. Not yet reachable by the live
system — wiring the arbitrator to use it is Stage 9's job, a separate package needing its own
approval. `learning/model_io.py` gained one field (`y0_d`, format version 2) to support the rotation
math; every model regenerates freely, nothing needed migrating. 75/75 tests passing.

Just before this: Stage 7 (demonstration recorder) was built: `nodes/demo_recorder_node.py`
is a `prodmp_learning`-internal recorder (manual `~/start_recording` / `~/stop_recording` services,
no dependency on the grasp module, independent of `prodmp_processing`'s own recorder though the CSV
row format stays compatible with it). It writes two column groups the old recorder's format does
not have — `vel_x/y/z` and `ang_vel_x/y/z`, straight from the live end-effector twist — because
Chiara asked for the forcing route to use a real measured velocity instead of differentiating
position twice. `learning/demos.py::Demonstration` gained optional `velocity`/`angular_velocity`
fields (`None` for older 8-column files, which still load unchanged), threaded through
`preprocess.py`'s resample/trim, and `fit_forcing.fit_dof` now accepts a `dy` override used for the
3 position degrees of freedom only — orientation still differentiates the rotation vector twice,
since a live angular velocity is not the same quantity as a rotation vector's own rate of change and
needs its own conversion (out of scope here, on purpose). Isolated from sensor noise on a synthetic
100 Hz signal, this cuts the worst reconstruction gap by roughly 40x (about 1.0 mm to about 0.02 mm)
— real demonstrations recorded before today have no velocity columns, so today's real-data numbers
are all unchanged. 66/66 tests passing.

Just before this: a from-scratch checkpoint review of everything built (Stages 1-6) found one real
gap — the forcing route's locally-weighted regression divided by a sum that could land at or near
zero with nothing to stop it (the "LWR denominator floor" Chiara's own original build plan named for
this route, never implemented) — fixed with `fit_forcing.DENOMINATOR_FLOOR = 1e-6`
(`np.maximum(denominator, DENOMINATOR_FLOOR)`) and a regression test that deliberately zeroes a raw
denominator; verified the real seven left-arm demonstrations' numbers were unchanged (the floor sits
far below the smallest denominator they ever produce). The same review added a generalization check
(validation-plotter figure 25, Stage 6): the real fitted model, run at four synthetic start/goal
pairs it was never trained on — position generalized via Cai & Liu's rotate-and-rescale (Stage 2),
orientation via `prodmp_processing`'s own method (goal substitution only, nudges left untouched,
since orientation is "intentionally not spatially scaled" there either) — stayed smooth and on-target
in all four cases; a plausibility check, not a numeric one, since none of the four has a real
recording. Full report: <https://claude.ai/code/artifact/9065bd3c-bc24-42e0-8834-9580f87711c1>.

Earlier on 2026-09-15: stage 6 (the model file and extraction command) is built:
`learning/model_io.py` saves one self-describing `.npz` file (learned mean, covariance, and every
basis/fitting setting needed to rebuild it, so a later change to a default constant elsewhere can
never silently change what an already-saved model means) and `tools/extract_model.py` (`ros2 run
prodmp_learning extract_model --align ... --fit ...`) runs the whole offline pipeline end to end.
Per Chiara's explicit instruction, all four (alignment x fitting) combinations remain selectable
through this parameter, not narrowed to one yet. A round-trip check (save, reload, rebuild the
basis from the loaded file's own settings alone, reconstruct) is both a pytest (`test_model_io.py`,
exact field recovery) and a new validation figure comparing the reloaded reconstruction against the
real average path for all four combinations. Building this caught a real bug before it shipped: an
earlier version of the plotter's fit-kwargs helper let the position route's ridge value fall back
to an unlabelled default, so the saved file would have recorded `ridge=None` for a fit that had
actually used ridge=1e-8 -- fixed by naming the tuned value once (`fit_position.DEFAULT_RIDGE`) and
having every caller that needs to *record* it read from that same constant, rather than only its
default parameter. 57/57 tests passing. Stage 5 (weight fitting and the learned distribution) is
built and scored, using an estimator Chiara specified directly rather than the textbook one: the mean weight
vector is the weights of the mean path itself (the DBA barycenter, or normalisation's plain
average), not the sample average of the demonstrations' own fitted weights, and the covariance is
the spread of each demonstration's own weights around that fixed mean (divided by N, not N-1,
since the mean is not estimated from these same samples). Two independent findings surfaced while
building it: the position basis is severely ill-conditioned (condition number ~7.5e8) in its
earliest-firing nudges, a genuine identifiability limit (not a bug) documented and tested directly
rather than hidden by a test that expected exact weight recovery; and, decisively, **DBA's Stage-4
corridor advantage reverses once real weight fitting and a real covariance are involved** —
leave-one-out coverage under the fitted +-2 std band is 68.4-70.4% for DBA versus 82.7-85.2% for
plain normalisation (ideal for a +-2 std band is 95.4%), the opposite of Stage 4's fitting-free
comparison. This is exactly the decision Stage 4 deferred to Stage 5, now measured; Chiara has not
yet made the final pick among the four (alignment x fitting) combinations. Chiara also pushed on
*why* reconstruction wasn't better, given the ill-conditioning finding: more basis functions made
no difference (and worsened conditioning further), but the position route's ridge value did --
the untuned default (1e-6) was costing about 1.3 cm of avoidable reconstruction error, traded for
comparatively little numerical stability; measured and lowered to 1e-8 (`fit_position.py`), which
improved both reconstruction (worst gap 2.35 -> 1.64 cm) and DBA's leave-one-out coverage
(66.9% -> 70.4% for the position route) directly. Stage 4's own DTW
alignment was revised, on Chiara's instruction, from a
single-reference-demonstration warp to a proper DTW Barycenter Average (DBA), computed with the
`dtaidistance` package. `prodmp_processing`'s own audit (ARCH-32) found DBA "never converges" there;
this implementation traces that to smoothing applied *inside* the convergence loop and applies none,
converging to a shift of exactly 0.0 m within 64 iterations on the real left-arm demonstrations, and
tightening the corridor further than the single-reference version did (mean spread 2.35 cm vs. 3.51
cm for plain normalisation, vs. 3.02 cm for the earlier single-reference DTW). The converged
barycenter itself was visibly jagged in places — sharp darts where demonstrations disagree about
pacing, a known rough edge of raw DBA output — and is now fixed with one Savitzky-Golay smoothing
pass applied once, after convergence (never inside the loop, which is exactly ARCH-32's bug), sized
in sample count rather than seconds: a first attempt reused Step 2's window in seconds directly and
left visible spikes, because the barycenter's own grid is much coarser than the raw recordings'. A
first point-count fix (31 points) still left small residual ripples on inspection; widened to 101
points after Chiara asked for finer smoothing, cutting the worst point-to-point jump in the
barycenter from 11.15 cm to 0.3 cm. This default is tuned to the real left-arm data's own timescale
and does not generalise to much shorter or faster-changing recordings (see
`compute_barycenter`'s docstring). The alignment decision itself is still deferred to stage 5,
scored together with the weight-fitting decision under an actual fitted model. Also on 2026-09-15:
fixed a portability bug
in `prodmp_learning`'s validation plotter and tests, which had `/home/chiara` hardcoded as the demo
data path instead of resolving the actual home directory — this broke inside a Docker container
where the user is `user`, not `chiara`. Stages 1-3 (core ProDMP maths, rotation-based spatial
scaling, demonstration loading/cleaning/orientation) were completed 2026-09-14. Earlier that day:
initial version, created from the mathematical review of the ProDMP pipeline (offline extraction +
online arbitration), a codebase sweep of both packages, and the unfinished half of the nine-point
external review. The audit script (ARCH-13) was written and run in the same change, so every number
below is reproducible; it also added leave-one-out coverage, which was not available before.

**Scope:** `prodmp_processing/` and `shared_autonomy_arbitrator/`. Other packages
(`haption_force_manager`, `triago_cbf_constructor`, `triago_teleop_arms`,
`triago_experiment_manager`) are out of scope until they get their own audit.

**Companion documents**
- Full mathematical walkthrough of the pipeline, with formulas, code references and figures:
  <https://claude.ai/code/artifact/64543bd3-9664-42d0-8ea6-f3a5339b362b>
- The measurements behind every number here are reproducible with the audit script
  `prodmp_processing/scripts/audit_prodmp_model.py` (see "How to re-measure" at the bottom).
- Living build log of the rebuild, updated at the end of every stage:
  <https://claude.ai/code/artifact/cccc176f-5891-44ec-bb29-c898431d82d0>

**Rebuild in progress.** `src/prodmp_learning` re-implements the extraction and online generation
from scratch, using three sources only: Ijspeert et al. 2013 (DMP), Li et al. 2023 (ProDMP), and
Cai and Liu 2023 §2.2 (rotation-based spatial scaling). `prodmp_processing` keeps its name and is
**not** modified, because the arbitrator, `triago_teleop_arms` and the experiment manager depend on
it; every item below still describes the code that is actually running. Several items are designed
out of the rebuild by construction — one clock for position and orientation (ARCH-40), one
definition of the mean (ARCH-23), a joint covariance across axes (ARCH-51), smoothing windows in
seconds (ARCH-30/33) — but none of them moves to "Fixed" here until the new package is validated and
the dependents are migrated (stage 9 of the build log, which needs separate approval). Time
alignment (duration normalisation vs. DTW) and weight fitting (forcing-term vs. position) are each
being built two ways behind a config switch, scored by the same comparison, with the loser removed
once Chiara picks one — this is not a permanent configuration option.

---

## How to use this file

This is the single backlog for the architecture. It is a **living document**:

1. **Update it in the same change** that alters the architecture — not afterwards.
2. **Nothing moves to "Fixed" without a measured number.** An item is closed by evidence, not by the
   belief that the edit was right.
3. **When a measurement moves, record both values** (before → after), so a regression can be
   attributed to the change that caused it.

**Severity**
- `blocking` — the architecture is not valid while this stands: it makes the robot behave wrongly,
  or it makes a measurement untrustworthy so other work cannot be judged.
- `important` — real defect or real risk, but the system still behaves defensibly.
- `minor` — correctness of documentation, dead code, or hygiene.

**Provenance of numbers**
- unmarked — measured directly on the deployed models / recorded demonstrations on 14 Sep 2026.
- `†` — found by the codebase sweep and not yet re-measured independently. To be confirmed by the
  audit script before being treated as fact.

**Status values:** `open` · `in progress` · `blocked` · `fixed` · `accepted`.

---

## 1. Current state at a glance

The core mathematics is correct and is the method from the literature: the spring-plus-learned-push
model, the position-basis ("levers") formulation, exact Gaussian propagation of the weight
uncertainty, and the confidence-weighted blending law. The learned path reproduces the averaged
demonstration to about a millimetre, generalisation to a new goal is exact, and the online law is
implemented as documented.

What is **not** solid is the uncertainty corridor and the orientation channel. The corridor is about
the right size when averaged over the whole motion — which is why the in-sample coverage check looks
healthy — but it is locally wrong by factors of 2 to 10 in the first seconds of the motion, and the
wrist is timed against a different clock than the hand. Both feed the arbitration law directly, so
both change how much authority the robot takes. On top of that, several measurement tools cannot be
trusted at a finer extraction grid, which has to be fixed first or the other work cannot be judged.

| Component | Status | Evidence | Date |
|---|---|---|---|
| DMP model equation, phase, basis | solid | matches Ijspeert et al. 2013; critical damping verified (D² = 4K) | 2026-09-14 |
| Position-basis formulation ("levers") | solid | matches ProDMP (Li et al., RA-L 2023); path = baseline + P·w exact | 2026-09-14 |
| Mean path fit | solid | 1.17 mm mean / 8.7 mm max vs barycentre (right); 0.82 / 5.8 (left) | 2026-09-14 |
| Goal generalisation (mean + corridor) | solid | γR applied consistently to both; ellipsoid axes track R to 0.00° | 2026-09-14 |
| Terminal accuracy | solid | exact goal at every dt / s_floor tested (1589–14632 samples, zero difference) — **pending Chiara's test run**, ARCH-01 | 2026-09-10 |
| Online blending law | solid | implements the cited arbitration law with two documented departures | 2026-09-14 |
| Uncertainty corridor, mid/late motion | degraded | 1.2–1.3× demo spread mid-path; late x 0.6×, late z 3.0× (ARCH-22) | 2026-09-14 |
| Uncertainty corridor, first 8 s | **degraded** | 2.2–4.5× (right) and 4.1–10× (left) the real demo spread (ARCH-20) | 2026-09-14 |
| Orientation channel timing | **degraded** | wrist target off by median 8.7°, max 32°, at the same point of the path (ARCH-40) | 2026-09-14 |
| Average path (barycentre) | degraded | cuts a 34 mm corner; nominal goal 25.4 mm from the demos' mean endpoint (ARCH-30/31) | 2026-09-14 |
| Cross-axis covariance | **missing by construction** | x, y, z modelled independently; narrowest true direction is 0.70× (right) / 0.53× (left) of the narrowest modelled axis (ARCH-50/51) | 2026-09-14 |
| Extraction at a finer grid | broken | demo time axis compressed 0.553× at dt=0.01 (ARCH-10) | 2026-09-14 |
| Validation tooling | unverified | index-pairing breaks off the demo rate (ARCH-11); cannot round-trip its own files (ARCH-12)† | 2026-09-14 |
| Corridor, held-out demonstrations | acceptable | leave-one-out coverage 96.0% (right) / 90.7% (left) against a 95.4% target | 2026-09-14 |
| Left object-frame path | unverified | never validated on hardware (`shared_autonomy_arbitrator/README.md:446`)† | 2026-09-14 |
| Extraction pipeline tests | absent | no test covers DBA, the fits, the covariance, or save/load (ARCH-78)† | 2026-09-14 |

**Recommended order:** ~~ARCH-13~~ (done) → ARCH-10 → ARCH-11 → ARCH-12 → ARCH-20 → ARCH-21 →
ARCH-30/31 → ARCH-40 → ARCH-23, then Tranche 5 (gated on recording more demonstrations), then the
rest. ARCH-70 can be done at any time and is cheap.
Measurement integrity comes first: while 86–98% of the corridor's variance is manufactured by
shrinkage, the coverage number saturates and cannot discriminate between any of the other fixes.

---

## 2. Open items

### Tranche 0 — in flight

#### ARCH-01 · Change D (exact terminal pose) awaiting test
**Severity** blocking · **Status** in progress · **Files** `shared_autonomy_arbitrator/shared_autonomy_arbitrator/arbitrator_node.py:1764–1795`, `:1825`, `:1938`

**Problem.** The rollout's last sample was a truncated Euler estimate of the goal, and
`_select_command_target_index` latches the commanded pose to it, so integration settings decided
where the arm finished.

**Effect (before).** 0.281 mm / 0.085° short on the right arm, 0.353 mm / 0.012° on the left, varying
with `dt` and `s_floor`.

**Fix.** Applied: `n_active` is computed from the integrated path *before* the final sample is pinned
to the goal, and both installers copy it rather than recomputing.

**Verification.** `test_D.py` passed: terminal pose exactly the goal across 1589–14632 samples, zero
difference. **Chiara has not yet run it herself** — that is what keeps this item open.

#### ARCH-02 · Reference generator's clock-driven rollout is dead weight
**Severity** important · **Status** open (approved, not started) · **Files** `prodmp_processing/prodmp_processing/prodmp_reference_generator.py:542–613`

**Problem.** After announcing the generalisation, the generator keeps integrating the model on its
own clock and drawing a sphere and a trail in RViz. Nothing in the control path reads it, and it
advances regardless of what the operator does, so it drifts out of step with the real blend and
shows the operator a position the robot is not being commanded to.

**Effect.** Misleading visualisation; ~90 lines of state kept alive for nothing.

**Fix.** Delete the timer rollout, `publish_marker`, `_travelled` and the integration state that only
feeds them. Keep the generalisation broadcast and the static plan markers.

**Verification.** The generalisation still arrives (arbitrator install line appears); the static path
and tube still draw in RViz; no per-tick sphere.

#### ARCH-03 · Comments calling the stored padded `tau_avg` a "duration"
**Severity** minor · **Status** open (approved, not started) · See ARCH-76 for the full list of sites.

---

### Tranche 1 — measurement integrity

#### ARCH-10 · Padding and resampling mix two different clocks
**Severity** blocking · **Status** open · **Files** `prodmp_processing/prodmp_processing/prodmp_extractor.py:458–483`

**Problem.** `_pad_trajectory` appends `n_pad = max(0.1·τ/dt, 3/dt)` rows — a count in `dt` units —
to an array whose existing rows are at the *recording* rate. `_resample_to_dt_grid` then assumes the
whole padded array is evenly spaced over `[0, τ_padded]`. The two rates only agree by coincidence at
the configured `dt = 0.1` and the ~10 Hz recordings.

**Effect.** At `dt = 0.1` the demonstrated motion ends at 28.89 s on a 28.77 s axis — harmless. At
`dt = 0.01` the padding becomes 300 rows instead of 30, and the same motion ends at 15.9 s on a
31.77 s axis: the demonstration is compressed to **0.553×** its true duration, so every weight would
be fitted against a motion happening 1.8× too fast. This is latent today and a hard blocker for
ARCH-21.

**Fix.**
1. Resample to the `dt` grid **first** (`t_src = linspace(0, τ, len(y))`), then pad on that grid.
2. Keep `n_pad·dt = max(0.1·τ, 3.0)` so `tau_avg` is unchanged by construction, and no
   sample-indexed arbitrator parameter needs rescaling.
3. Redefine `s_phase_aligned` (`:632`) as the phase at the barycentre's *own* times, rather than the
   first `len(barycenter)` samples of a `dt` grid.

**Verification.** Grid assertion: the time at which the demonstrated motion ends on the padded grid
must equal `tau_avg` within one `dt`, for `dt ∈ {0.1, 0.01}`. Today: 28.89 s (passes) and 15.91 s
(fails) against 28.77 s. Re-extracting at `dt = 0.1` afterwards must reproduce today's `tau_avg`,
`g_nom` and `mu_w`.

#### ARCH-11 · The validator pairs model and demonstration samples by index
**Severity** blocking · **Status** open · **Files** `prodmp_processing/scripts/validate_bimanual_prodmp_impl.py:786`, `:1144`†

**Problem.** `_aligned_view` and `_plot_active_position_phase` pair the barycentre and aligned
demonstrations (at demo rate) with `mu_t` / `sigma_t` (at `dt` rate) by index, clamping
`n = min(...) = len(barycenter)`. That is only correct while the two rates coincide.

**Effect.** At `dt = 0.01` every ratio and coverage number would silently describe model samples
0–301, i.e. the first 3 s of a 31.8 s motion, with a 10× time skew. Blocks measuring ARCH-21.

**Fix.** Resample by time, as `_plot_orientation_phase:1233` already does (`_on_model_grid`); its
docstring documents this exact failure.

**Verification.** With `dt = 0.1` the numbers must be unchanged; with `dt = 0.01` the ratio curve must
span the whole motion, not the first tenth.

#### ARCH-12 · The validator cannot round-trip its own saved models
**Severity** blocking · **Status** open · **Files** `prodmp_processing/scripts/validate_bimanual_prodmp_impl.py:523–539`, `:642–644`†

**Problem.** `save_model` writes `tau_avg` and `tau_demo` but never `taus`; `load_arm_model` recovers
the demonstration duration only from `taus`, and on a missing key silently falls back to
`tau_demo = tau_avg` — the padded value.

**Effect.** Loading `data/validation_output/prodmp_bimanual_*.npz` with `--model` reports a demo
duration ~3 s too long, which propagates into `reproduction_metrics` and the orientation grid. Models
written by `extractor_node` are unaffected (they do contain `taus`).

**Fix.** Read `tau_demo` when present; write `taus` in `save_model`; make the fallback loud rather
than silent.

**Verification.** Load a validator-written `.npz` and confirm the reported demo duration equals the
mean of the recorded durations, not `tau_avg`.

---

### Tranche 2 — corridor correctness

#### ARCH-20 · Isotropic shrinkage inflates the early corridor
**Severity** blocking · **Status** open · **Files** `prodmp_processing/prodmp_processing/prodmp_extractor.py:527–533`, `prodmp_processing/config/prodmp_params.yaml:54–57`

**Problem.** Seven demonstrations cannot fill an 80×80 covariance, so 10% of it is replaced by a
diagonal giving **every** weight the same variance, `tr(S)/N`. But the weights have very different
leverage on the path: an early basis function moves the path ~2300× more than the last one. The same
added variance therefore widens the corridor ~2300× more when it lands on an early weight. This is
the same trap the ridge comment at `prodmp_core.py:186–193` describes — the ridge was fixed by
scaling each penalty to its own column, the covariance shrinkage never was. Measured†:
`tr(S)/N` is 1.4e4–1.1e5 while the smallest real diagonal is 13.8–56.7.

**Effect.** Over t ∈ [1, 8] s, shrinkage contributes **86%** of the corridor variance on the right arm
and **98%** on the left. There the corridor is 1.06× / 2.20× / 4.55× the real demonstration spread on
x / y / z (left: 10.1× / 4.06× / 4.30×). Consequences for control: the robot term stays near zero for
the first third of the motion because the robot looks unsure, and a real 3 cm deviation reads as a
fraction of a corridor width so the off-path term barely responds. The in-sample coverage of 97.1%
hides this by averaging a too-wide start with an about-right middle.

**Fix.**
1. In `_shrink_covariance`, replace the target `ρ·(tr S / N)·I` with `ρ·diag(diag(S))` — each weight
   shrunk toward its own variance.
2. Update the formula written out in the YAML comment block.
3. Decide explicitly what `cov_floor` is for once it is the only isotropic term (ARCH-24).
4. Re-extract both arms.

**Verification.** Corridor ÷ demo spread over t ∈ [1, 8] s should land in [0.7, 1.4] per axis, and
coverage in [90, 97]%. What-if on today's weights: right 0.86 / 0.89 / 0.99 and 95.2%; left
1.35 / 0.95 / 0.81 and 88.0%. Shrinkage share over the same window should fall below 20% (from 86% /
98%). **These targets move once ARCH-30 lands** — re-read them afterwards. Also check ARCH-24.

#### ARCH-21 · Extraction grid does not match the runtime grid
**Severity** important · **Status** blocked on ARCH-10, ARCH-11 · **Files** `prodmp_processing/config/prodmp_params.yaml:64`

**Problem.** Weights are fitted with `dt = 0.1` and replayed by the arbitrator with `dt = 0.01`. The
arbitrator's comment says the weights are step-size independent; that holds only up to the
integrator's own discretisation error.

**Effect.** The same weights give paths 0.87 mm apart on average and 2.26 mm at worst (left: 0.41 /
1.17 mm). The replayed path is 1.60 mm from the barycentre on average, against 1.17 mm on the fit
grid.

**Fix.**
1. Land ARCH-10 and ARCH-11 first, or the change silently distorts time and cannot be measured.
2. Set the extractor's `dt` to 0.01. **Note `dt` sits in the shared YAML anchor**, so it is also read
   by both reference generators: it would move their integrator step, their rollout length
   (`prodmp_reference_generator.py:642`) and their publish rate from 10 Hz to **100 Hz**†. Either
   split the key or move the generator deliberately, as its own load-tested change.
3. Optionally cache `position_basis` per `(tau, n_steps)`; it is currently recomputed once per
   demonstration with identical arguments†.

**Verification.** Path difference between a `dt = 0.01` and a `dt = 0.1` rebuild below 0.1 mm (from
0.87 mm). Reconstruction error must not degrade by more than 0.3 mm. Extraction cost rises from
~0.7 s to ~1.9 s for both channels† — nothing becomes infeasible.

#### ARCH-22 · Unexplained late-phase corridor mismatch
**Severity** important · **Status** open (investigation) · **Files** —

**Problem.** After t ≈ 20 s the corridor is 0.57–0.59× the real demonstration spread on x and
2.98–3.07× on z (right arm), and shrinkage is only 10% of the variance there, so ARCH-20 will not
explain it. Candidate causes: the γ/R "shape frame" normalisation, which rotates each demonstration's
deviation about its own start (turns of 1–8° right, up to 21° left) and therefore moves the late part
of the path most; or the centring choice (ARCH-23).

**Effect.** The robot is over-confident in x and under-confident in z near the goal — exactly the
region where the terminal lock engages.

**Fix.** Investigate first. Compare the corridor against the demo spread measured *in the same shape
frame* the covariance is built in, to separate a normalisation artefact from a real miscalibration.

**Verification.** Late-phase ratios in [0.7, 1.4] per axis, or a documented explanation of why they
should not be.

#### ARCH-23 · The corridor is centred on a different "average" than the demos scatter around
**Severity** important · **Status** blocked on ARCH-20, ARCH-30 · **Files** `prodmp_processing/prodmp_processing/prodmp_extractor.py:608–623`, `prodmp_processing/config/prodmp_params.yaml:63`

**Problem.** `covariance_center: "dba"` measures the spread around `μ_w`, the fit to the smoothed
barycentre, while the seven per-demonstration weight sets naturally scatter around their own average
`w̄`. The gap between the two centres enters the corridor as if the demonstrations had disagreed:
`Ŝ_dba = Ŝ_sample + M/(M−1)·(w̄ − μ_w)(w̄ − μ_w)ᵀ`.

**Effect.** The paths drawn by `w̄` and by `μ_w` are 21 mm apart on average and 48 mm at worst on the
right arm (9 / 17 mm left). Centring on `μ_w` makes the corridor 1.34× wider than centring on `w̄`
(1.12× left).

**Fix.** Decide **last**, after ARCH-20 and ARCH-30, on the final pipeline; both change the size of
the gap. `"sample"` is already implemented and no consumer reads the stored string.

**Verification.** Keep `"dba"` only if its ratios stay in [0.7, 1.4] and coverage in [93, 97]% on
**both** arms; otherwise switch. What-if today with the ARCH-20 target applied: sample-centred gives
91.5% (right) / 86.6% (left) — slightly narrow, which is why this cannot be decided in isolation.

#### ARCH-24 · `cov_floor` is inert, and `sigma_floor_m` may start binding
**Severity** minor · **Status** open · **Files** `prodmp_processing/config/prodmp_params.yaml:58`, `shared_autonomy_arbitrator/config/arbitrator_params.yaml:281`

**Problem.** `cov_floor: 1e-8` is ~9 orders of magnitude below the smallest real weight variance†, so
it does nothing today; after ARCH-20 it becomes the only isotropic term. Separately, a corrected
narrower corridor may drop below `sigma_floor_m: 0.002`, which floors the covariance before `C_R` and
`M_D` are computed — losing resolution exactly where ARCH-20 restores it.

**Fix.** Decide whether `cov_floor` should be relative or simply removed; measure the floor-binding
fraction before and after ARCH-20.

**Verification.** Fraction of active samples where the per-axis σ is below 2 mm should stay under
10%.

---

### Tranche 3 — the average path

#### ARCH-30 · Over-smoothing cuts real corners
**Severity** blocking · **Status** open · **Files** `prodmp_processing/prodmp_processing/prodmp_extractor.py:395–408`, `:431–434`, `:451`

**Problem.** Two smoothings stack. Each recording is smoothed with a 21-**sample** Savitzky-Golay
window, which is 2.1 s at 10 Hz. Then the barycentre is smoothed again with a window of 10% of its
length — 31 samples (3.0 s) right, 45 (4.1 s) left — **inside every DBA iteration**. Windows of
seconds round real corners, and because they are counted in samples the pipeline is not invariant to
the recording rate.

**Effect.** The pre-smoothing moves recorded points by 2.3 mm rms and 13.8 mm at worst. The
barycentre departs from the plain average of the aligned demonstrations by 34 mm at the corner near
t ≈ 8.5 s.

**Fix.**
1. Express the demo smoothing window in **seconds** (≈0.3–0.5 s), derived per demo from
   `median(diff(t))`; keep the odd-length and `w > polyorder` guards.
2. Remove the in-loop smoothing from `run_dba`; smooth once after convergence with a window in
   seconds (≈0.5 s).
3. Handle the endpoints explicitly — see ARCH-31, which is part of this change, not optional.
4. Re-extract both arms.

**Verification.** Corner cut `max_j ‖barycentre_j − mean_k(aligned_k,j)‖` below 10 mm (from 34 mm).
Path length within 10% of the mean aligned demonstration. Roughness (max second difference) no worse
than the median demonstration's, confirming that removing the in-loop smoothing did not introduce DTW
staircase artefacts. Then re-run ARCH-20's ratios, which are measured against this barycentre.

#### ARCH-31 · The nominal goal is 25 mm from where the demonstrations ended
**Severity** blocking · **Status** open · **Files** same as ARCH-30

**Problem.** The Savitzky-Golay boundary polynomial moves the last barycentre sample, and that sample
**is** `g_nom` — the nominal goal, the `g_d` of every spatial generalisation, and the anchor of every
per-demonstration fit.

**Effect.** `g_nom` sits 25.4 mm from the mean of the demonstrations' endpoints on the right arm
(13.3 mm left), while the start is only 1.2 mm off. Online the goal is replaced by the perception
goal, so the offset matters through the learned shape near the end and through every γ/R, not
through the final position.

**Fix.** Re-pin or explicitly check both endpoints after the single post-DBA smoothing. Note that
`y0_nom` / `g_nom` will move: that changes where the robot goes when `use_nominal_goal` is true and
changes γ and R for every generalisation — flag it before the next experiment run.

**Verification.** Endpoint bias below 5 mm (from 25.4 mm); start bias stays at ~1 mm.

#### ARCH-32 · DBA never converges
**Severity** important · **Status** open · **Files** `prodmp_processing/prodmp_processing/prodmp_extractor.py:443–455`

**Problem.** The loop runs all 20 iterations and ends with an average shift of 7.7e-4 m against the
ε = 1e-5 stop criterion†: the in-loop smoothing keeps moving the barycentre that the update just
computed.

**Effect.** The "average path" is whatever the 20th iteration produced, not a converged answer, and
the number of iterations silently changes the model.

**Fix.** Expect ARCH-30 to fix this; if it does not, raise `max_iter` or revisit ε.

**Verification.** Converges below 1e-5, or shows a monotone decrease ending below 1e-4, with the
iteration count logged.

#### ARCH-33 · The pipeline is not invariant to the recording rate
**Severity** important · **Status** open · **Files** same as ARCH-30

**Problem.** Both smoothing windows and the DBA window are counted in samples, so the same
demonstration recorded at 100 Hz and at 10 Hz produces different models. The repo ships both copies
of the left demonstrations (`data/left_demos` at 100 Hz, `data/left_demos_10hz`).

**Fix.** Falls out of ARCH-30 (windows in seconds).

**Verification.** Extract the left arm from both folders: barycentres must agree within 5 mm rms and
the two `mu_w` must give paths within 2 mm. Fails today by construction†.

---

### Tranche 4 — orientation

#### ARCH-40 · Wrist and position are aligned to two different clocks
**Severity** blocking · **Status** open · **Files** `prodmp_processing/prodmp_processing/extractor_node.py:188`, `:249`, `prodmp_processing/prodmp_processing/prodmp_extractor.py:424`, `:486`, `:580`

**Problem.** DTW/DBA runs twice — once on hand positions, once on wrist rotation vectors — and the
per-demonstration covariance step aligns each channel separately too. Each demonstration therefore
gets two different time pairings. Online, `j*` is found from **position** and then used to read the
wrist table `mu_t_ori[j*]` (`arbitrator_node.py:2962`), which assumes one shared clock.

**Effect.** Rebuilding the wrist average using the *position* pairings — "what the demonstrations'
wrists did when their hands were here" — gives a different answer from the stored one by median
**8.7°**, p90 19°, max **32°** (right); 5.3° / 15° / 21° (left). That is about one standard deviation
of the wrist corridor (9.3°). The wrist spring pulls toward an orientation from a different moment of
the motion, and the wrist's `M_D` measures deviation from the wrong reference.

**Fix.**
1. Return the position warping paths from `run_dba` (recomputed once against the *final* barycentre),
   behind a default-off flag so other callers are unaffected.
2. Build the orientation barycentre from those paths instead of a second `run_dba`.
3. Thread the same paths into `extract_covariance_raw_data` so each demonstration's orientation is
   aligned with its position pairing.
4. Guard that the orientation and position arrays have equal length per demo — `extractor_node.py:217`
   and `:235` can silently shorten the orientation array, and a shared path would then index past its
   end†.
5. Mirror the change in the validator's `train_arm`, or it measures a pipeline that differs from what
   is deployed.
6. Re-extract both arms. Measure **after** ARCH-30, since the paths change with the barycentre.

**Verification.** The position channel must be **bit-identical** before and after — that is the
regression test. The wrist gap should fall to below 3° median / 8° p90 (from 8.7° / 19°).
`len(barycenter_ori) == len(barycenter)`.

#### ARCH-41 · No quaternion sign alignment *between* demonstrations
**Severity** important · **Status** open · **Files** `prodmp_processing/prodmp_processing/extractor_node.py:211–225`

**Problem.** `ensure_quaternion_continuity` removes sign flips *within* each recording. The seven
starting quaternions are then averaged to form `q0_nom` with no hemisphere check between them. Since
`q` and `−q` are the same rotation, one recording stored on the opposite sign would drag the average
toward a meaningless orientation.

**Effect.** Latent today: all seven demonstrations start within 0.3–0.8° of `q0_nom` on both arms. It
becomes real the first time a recording comes back on the other sign — and this is exactly the hazard
point 6 of the external review warns about.

**Fix.** Before averaging, flip each demonstration's whole quaternion sequence if
`dot(q_k[0], q_0[0]) < 0`.

**Verification.** Synthetic check: negate one demonstration's quaternions and confirm `q0_nom` and
`g_ori_nom` are unchanged.

#### ARCH-42 · The wrist plan starts at the demonstrations' wrist, not the robot's
**Severity** important · **Status** open · **Files** `shared_autonomy_arbitrator/shared_autonomy_arbitrator/arbitrator_node.py:1750`, `prodmp_processing/prodmp_processing/prodmp_reference_generator.py:394`

**Problem.** Online the orientation rollout always starts at rotation vector zero, i.e. `q0_nom`,
while the offline fit anchors at `barycenter_ori[0]`, which is not zero. The start orientation is
never announced in `ProDMPGeneralization`, unlike the start position.

**Effect.** The fit/runtime mismatch is 2.66° (right) / 1.37° (left) today. Beyond that, starting the
robot from any wrist pose other than the recording home pose gives the angular channel an initial
error it will try to correct. ARCH-40 will change `barycenter_ori[0]`, so re-measure after it.

**Fix.** Either announce the start orientation in the message and use it as the wrist start, or save
an explicit `y0_ori_nom` in the model and stop assuming zero — and if neither, make "start from the
recording home pose" an explicit protocol requirement.

**Verification.** `‖barycenter_ori[0]‖` in degrees recorded before/after; a rollout started from a
deliberately rotated wrist converges without a visible initial jerk.

---

### Tranche 5 — the covariance model

> Decision (14 Sep 2026): the independence of x, y and z is treated as a **defect to fix**, not as an
> accepted limitation.

#### ARCH-50 · Too few demonstrations to estimate what the model needs
**Severity** blocking · **Status** open · **Files** `prodmp_processing/data/{right,left}_demos*`

**Problem.** Seven demonstrations give a weight scatter of rank 7 in 80 dimensions per axis;
everything else in the corridor is shrinkage. Cross-axis correlation cannot be estimated at all at
this sample size: with 7 samples, a correlation of ~0.3 is what independent data produces by chance,
and the measured values are 0.37–0.45.

**Fix.** Record **≥15 demonstrations per arm**, same protocol, same recorder, starting from the
recording home pose (see ARCH-42).

**Verification.** Rank of the weight scatter rises with the count; leave-one-out coverage becomes
meaningful.

#### ARCH-51 · The corridor cannot represent a diagonal direction
**Severity** blocking · **Status** blocked on ARCH-50 · **Files** `prodmp_processing/prodmp_processing/prodmp_core.py:316–336`, `:394–416`, `prodmp_processing/prodmp_processing/prodmp_extractor.py:608–623`, `shared_autonomy_arbitrator/shared_autonomy_arbitrator/arbitrator_node.py:1296`

**Problem.** `sigma_w` is three separate 80×80 tables, one per axis, and `trajectory_distribution`
fills only the diagonal of the 3×3 corridor: the off-diagonal entries are exactly zero at every one
of the 3178 samples. The off-diagonal terms that appear online come **only** from the rigid rotation
γR — the ellipsoid's axes track the columns of R to 0.00° — so they carry no information about how
the demonstrations actually varied. Position and wrist are likewise two entirely separate models with
no cross term.

**Effect.** The genuinely narrowest direction of the demonstrations' spread is 0.70× (right) and
0.53× (left) of the narrowest direction the model can represent, so deviations along it are
under-counted by the Mahalanobis distance and the operator is corrected less than they should be.
(What *is* modelled: correlation across **time** within one axis — the 80×80 block is full, median
|ρ| 0.19 — which is what makes the corridor a smooth tube.)

**Fix.**
1. Stack the weights into one 240-vector and estimate a joint 240×240 covariance, with the ARCH-20
   shrinkage target.
2. Propagate the full 3×3: `Σ(t)_ab = P(t)·Σ_w,ab·P(t)ᵀ` (9 quadratic forms instead of 3), then
   rotate with γR as today.
3. Update the `.npz` contract, and make the arbitrator's loader accept both shapes during the
   transition.

**Verification.** Leave-one-out coverage at least as good as the per-axis model's; the narrowest-
direction ratio rises toward 1.0; the propagated 3×3 reproduces the empirical 3×3 of held-out
demonstrations.

#### ARCH-52 · Shrinkage in 240 dimensions is a different problem
**Severity** important · **Status** blocked on ARCH-51

Even with 15 demonstrations the joint scatter has rank 15 in 240 dimensions, so the shrinkage target
decides most of the cross-axis structure. Re-tune it with leave-one-out coverage, not in-sample.
Closes point 7 of the external review.

---

### Tranche 6 — unfinished external-review points

#### ARCH-60 · Point 5: reference frame
**Severity** important · **Status** open

The right arm extracts in the base frame and generalises with γ/R; the left arm's trajectory is
rotated into the held-object frame at runtime but is still *extracted* in the base frame. Assess
whether object-centric extraction would represent the handover better, given that the demonstrations
were recorded with the object stationary.

#### ARCH-62 · Point 9: blending discontinuity on a new generalisation
**Severity** important · **Status** open · **Files** `shared_autonomy_arbitrator/shared_autonomy_arbitrator/arbitrator_node.py:1836–1852`

A new `generation_id` with `preserve_arbitration_state = false` resets `x_ref`, `q_ref`, `j_prev`,
`α` and `M_Da`. Authority therefore drops to zero and the reference re-seeds to the current hand
pose. Decide whether α should ramp instead, and what happens if this arrives mid-motion.

#### ARCH-63 · Left object-frame path never validated on hardware
**Severity** blocking (for the left arm) · **Status** open · **Files** `shared_autonomy_arbitrator/README.md:446`†

Needs a supervised live run before the handover skill can be trusted.

---

### Tranche 7 — hygiene, dead code, stale documentation

#### ARCH-70 · `s_floor` can desynchronise the generator from the arbitrator
**Severity** blocking · **Status** open · **Files** `prodmp_processing/prodmp_processing/prodmp_reference_generator.py:99`, `:389`, `shared_autonomy_arbitrator/shared_autonomy_arbitrator/arbitrator_node.py:1742`, `prodmp_processing/config/prodmp_params.yaml:170`, `:262`

**Problem.** The reference generator passes the YAML `s_floor` into `required_settle_time`, while the
arbitrator (since change A) calls the two-argument form and uses the canonical default. Editing the
YAML alone therefore changes one side and not the other.

**Effect.** The two components would build trajectories of different lengths from the same model,
which makes `j*` meaningless as a shared quantity — precisely the failure
`prodmp_core.py:9–18` was written to prevent. Latent while the YAML value equals the default (both
2e-2 today).

**Fix.** One canonical value: remove `s_floor` from the YAML and let both sides use the default, or
have both read the same parameter. The first matches the "one canonical implementation" rule.

**Verification.** Change the canonical value and confirm both the generator's rollout length and the
arbitrator's `n_traj` move together.

#### ARCH-71 · `basis_width` is dead end to end
**Severity** minor · **Status** open · **Files** `prodmp_processing/prodmp_processing/prodmp_core.py:85`, plus both YAMLs and 5+ call sites†

Declared in `ProDMPConfig` and never read: the widths come from the centre spacing (`:127–133`). It is
plumbed through the extractor, the generator, the arbitrator, the validator and the tuning scripts,
and both READMEs claim it "MUST match extraction". Remove it, or implement it.

#### ARCH-72 · `compute_rotation_matrix` returns a reflection at θ = π
**Severity** minor · **Status** open · **Files** `prodmp_processing/prodmp_processing/prodmp_core.py:64–65`

`-I` has determinant −1: it is a mirror image, not a rotation. Unreachable in the current workspace
(observed turns are ≤16°), but wrong. Return a true 180° rotation about any axis perpendicular to the
direction. Related, and accepted: the minimal rotation leaves the roll about the start-goal line
implicit.

#### ARCH-73 · `settle_motion_tol_m` is a distance where it should be a speed
**Severity** important · **Status** open · **Files** `shared_autonomy_arbitrator/config/arbitrator_params.yaml:317`

Per-sample displacement scales with `dt`, so the implied speed threshold does too. Measured: at
`dt = 0.02` the settle tail stops being detected entirely (`n_active == n_traj`). The arbitrator's own
`_validate_dt_coupled_params` already warns about this class of coupling. Express the threshold in
m/s and multiply by `dt` internally.

#### ARCH-74 · The regularisation sweep is a no-op
**Severity** important · **Status** open · **Files** `prodmp_processing/scripts/sweep_weight_regularization.py:63–120`†

It sets `PRODMP_LWR_REG`, which nothing reads any more; the live variable is `PRODMP_RIDGE_REG`.
Every sweep run therefore produces identical results. Point it at the right variable or delete it.

#### ARCH-75 · Dead and stale configuration
**Severity** minor · **Status** open†

`num_mc_samples` (`prodmp_params.yaml:104`, `:236`) and `start_immediately` (`:320`) are never read.
`data_dir` in both YAMLs points at `/home/user/...`, which exists on no machine here, so every run
needs an override.

#### ARCH-76 · Documentation that describes code that no longer exists
**Severity** minor · **Status** open†

- `prodmp_processing/README.md:324–330`, `:356`: documents removed knobs (`weight_reg`, `lwr_reg`,
  `solver`) and `num_basis: 700`.
- The two READMEs contradict each other on whether `dt` must match between extraction and runtime.
- `tau_avg` is described as a duration although it stores the padded duration:
  `prodmp_reference_generator.py:334`, `arbitrator_node.py:1330`, `prodmp README.md:16`, `:342`
  (this is ARCH-03).
- `_rebuild_tables` is referenced in four places and does not exist: `arbitrator_node.py:1358`,
  `:3134`, `prodmp_core.py:29`, `live_plotter_shared_autonomy.py:76`. The real names are
  `_reconstruct_generalized_tables` / `_install_{base,object}_frame_tables`.
- `arbitrator_node.py:1786–1788` explains the un-pinned goal-region corridor as "a real measurement
  of how much the demonstrations disagreed there". It is not: each demonstration is expressed
  relative to its own goal, so endpoint disagreement (9–56 mm) is removed by construction; the
  2–6 mm that remains is the spread of the fitted pushes' tails. The decision not to pin is still
  right, only the reason is wrong.

#### ARCH-77 · Dead and duplicated plotters
**Severity** minor · **Status** open†

`scripts/live_plotter_arbitration_{position,orientation}.py` are referenced by nothing.
`scripts/live_plotter_blending_validation.py` is a drifted copy of the packaged version and still
subscribes to the legacy unqualified topics. `prodmp_processing/setup.py` never installs `scripts/`,
so every script its README documents is source-tree only.

#### ARCH-78 · The extraction pipeline has no tests
**Severity** important · **Status** open†

Only `detect_motion_onset` / `trim_leading_dwell` are covered. Nothing tests `run_dba`,
`extract_mean_weight_dba`, `extract_covariance_raw_data`, `_pad_trajectory`, `_resample_to_dt_grid`
or `save_dataset`, and there is no test of `extractor_node.py` at all — which is why ARCH-10 and
ARCH-12 could sit there unnoticed. Add tests for the grid assertion, the save/load round-trip, and a
synthetic end-to-end extraction whose answer is known.

#### ARCH-79 · Package metadata placeholders
**Severity** minor · **Status** open · `user@todo.todo` and `TODO: License declaration` in both
packages' `setup.py` / `package.xml`†.

---

## 3. Fixed and verified

#### Review point 1 · Hand-rolled fitting — **accepted deliberately** (2026-09)
The workspace keeps its own `prodmp_core` rather than adopting MP_PyTorch. The fitting is
position-space least squares with a documented tie-breaker, which is the property that point 1 was
really asking for.

#### Review point 2 · Ridge regularisation — **fixed** (2026-09)
`ridge_reg: 1e-2`, scaled per basis function by its own column norm. Measured sweep recorded in
`prodmp_params.yaml:38–45`: 2.53 mm reconstruction, tube ratios 0.98/0.99/1.06, 94.8% coverage.

#### Review point 3 · Finite-difference accelerations — **fixed** (2026-09)
The inverse-dynamics route was removed. Weights are fitted against recorded position through the
position basis; `fit_weights_position_deviation` documents the 30× manufactured spread the old route
produced.

#### Review point 4 · Time handling — **verified respected** (2026-09-10)
Pace contributes 2.2% of the corridor width; duration changes the route by ≤2.0 mm across the full
22–36 s spread; nothing in the live control path reads τ as a speed. The discrete rollout depends
only on `Δt/τ`, verified bit-identical across τ from 1 s to 63.5 s.

#### ARCH-61 · Review point 8: per-cycle re-initialisation — **verified respected** (2026-09-14)
No weight fitting, conditioning or optimisation runs anywhere in the control path. The reference
integrates the *commanded* blended velocity; the robot's measured end-effector velocity is never
read. `x_ref` is seeded once from the hand pose and thereafter only integrated.

#### ARCH-13 · Audit script — **done** (2026-09-14)
`prodmp_processing/scripts/audit_prodmp_model.py` reproduces every number in this file from the
deployed `.npz` files and the recorded CSVs, using the real pipeline code. It exits non-zero on a
breached threshold: today 29 thresholds are breached across the two arms, each owned by an item
above.

It also added a measurement that did not exist before, **leave-one-out coverage** — the corridor
rebuilt without a demonstration, then asked whether it covers that demonstration:

| | in-sample | leave-one-out | per held-out demo |
|---|---|---|---|
| right | 97.1% | **96.0%** | 92.9 … 100.0 |
| left | 90.6% | **90.7%** | 81.4 … 97.8 |

This is better news than expected: the corridor is not merely memorising the training
demonstrations. It is a *partial* leave-one-out — the mean path `mu_w` still saw the held-out
demonstration — and it does not rescue ARCH-20, because the aggregate hides the local inflation.

#### Change A · Single canonical `s_floor` — **applied** (2026-09-10)
`s_floor = 2e-2` (just above `e^-4`), removing 41 s of stationary settle tail and 42–46% of the
rollout samples. Note the incomplete part of this change is tracked as ARCH-70.

---

## 4. Accepted limitations

- **Seven demonstrations per arm** until ARCH-50: the corridor can bend in at most seven independent
  ways and the rest is shrinkage (24% of the corridor variance on the right arm along the whole path,
  34% on the left).
- **Minimal-rotation generalisation**: the roll about the start-goal line is chosen implicitly. Fine
  for the turns seen here (≤16°); revisit if goals ever move far off-axis.
- **Two deliberate departures from the arbitration paper**, both documented in the node: the `C_R`
  sigmoid is centred on the trajectory's median rather than the midpoint of its range, and α is
  capped at `alpha_max = 0.8` so the operator always keeps 20% authority.

---

## 5. How to re-measure

```bash
# both arms, ~30 s, read-only, no ROS and no robot needed
python3 prodmp_processing/scripts/audit_prodmp_model.py

# one arm, and keep the numbers for a before/after comparison
python3 prodmp_processing/scripts/audit_prodmp_model.py --arm right --json before.json
```

It loads the deployed `data/<arm>/prodmp_extracted_data_<arm>.npz` and the recorded CSVs and calls
the real `ProDMP` / `ProDMPExtractor` / `compute_warping_path` functions — no metric is recomputed
against a private copy of the maths. Exit code is non-zero while any threshold is breached, so it can
gate a re-extraction. The thresholds are the ones quoted in the items above, so **today it fails on
29 of them**: that is the current state, not a broken script.

Definitions used throughout:

- **Real demo spread** — standard deviation of the seven DTW-aligned demonstrations at each point.
- **Coverage** — share of aligned-demonstration samples within ±2σ per axis, over the moving part of
  the path and after the first 0.5 s. In-sample today; leave-one-out is what ARCH-13 adds.
- **Wrist-clock gap** — angle between the stored orientation mean and one rebuilt using the position
  warping paths.
- **Shrinkage share** — fraction of the corridor's variance contributed by the shrinkage term.

After any extraction change, on the robot: the arbitrator's install line must still report a sane
`n_traj` / `n_active` split (today `3178 / 3032` right, `4459 / 4276` left), and the `[C_R range]`
log must bracket the model's real range (today 4.19 / 5.68 / 11.33 on the right arm).
