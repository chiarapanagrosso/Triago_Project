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

Sections 1-5 below track one specific piece of this architecture: the ProDMP model's own
mathematical correctness (corridor, orientation, covariance). **§6 tracks a separate track —
which Gazebo simulation worlds this architecture is wired into, and how** — start there if the
task at hand is about a world/environment, obstacles, RViz replication, or handover object
selection rather than the learned model's numbers.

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

---

## 6. Simulation world integration: shield_world, rack_world (sessions of 2026-09-29/30)

**Objective.** Wire a second Gazebo world, `shield_world` (a glass-shielded twin-conveyor cell),
into the architecture with the same behavior tutorial.world already has: objects auto-classified
as CBF obstacles or graspable targets, the scene replicated to RViz, and shared-autonomy handover
support (right arm picks, left arm receives) available for it. `factory.world` was removed from
the repo in the same session (explicit, unrelated request). Nothing below required changing the
ProDMP model, the arbitrator, or the CBF constructor's own math — everything here is
world-file/launch/grasp-geometry wiring plus two real bugs the wiring exposed.

**Read this first if you are continuing this work**, before re-deriving any of it from source:

### What was done, in order

1. **Removed `factory.world`.** Deleted `triago_qp_controller/worlds/factory.world`; removed its
   `BASE_TARGET_POSE_BY_WORLD['factory']` entry from `triago_qp_controller/launch/simulation.launch.py`
   (the dict mechanism itself stays, now empty, for any future world that needs a non-origin
   operating pose). No other file referenced `factory` as a world name.

2. **Added `shield_world.world`.** Copied into `triago_qp_controller/worlds/shield_world.world`
   (originally hand-authored outside the repo). Corrected several stale comments in the file that
   described a `config/worlds/shield_world.yaml` obstacle/collision file and sibling worlds
   (`no_obstacle.world`, `rack_world.world`) — **none of these exist**; the real mechanism is
   `triago_perception/scripts/gazebo_groundtruth_obstacles.py`'s `parse_world_sdf()`, which reads
   the world file directly (`world_sdf_path` parameter, set per-world by
   `simulation.launch.py`'s `_create_groundtruth_node`) and classifies every model with a
   `<collision>` element automatically: `static=true` → CBF obstacle, `static=false` → graspable.
   Models with no `<collision>` (decorative scenery, placement-area disks) are correctly invisible
   to this classification by construction, not by any separate config. Verified classification for
   shield_world: `work_table`, `safety_shield_assembly`, `conveyor_right`, `conveyor_left` →
   obstacles; `red_cylinder`, `blue_cylinder` → graspable; 13 other decorative models excluded.
   Advertised the new world in `triago_qp_controller/config/qp_controller_sim.yaml`'s
   "Valid values" comment and `simulation.launch.py`'s `world_name` argument description.
   **Stays opt-in** (`world_name:=shield_world`) — `tutorial` is still the default, matching how
   `factory.world` worked before removal.

3. **Bug found and fixed — missing `/model_states` publisher.** shield_world.world had no
   `<plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so"/>` (tutorial.world has one).
   Without it, Gazebo never publishes `/model_states` at all, so
   `gazebo_groundtruth_obstacles.py`'s `_world_to_base_pose` (which needs the robot's own live pose
   to express everything relative to it) always failed, `PerceivedScene.objects` stayed empty every
   cycle, and the node's `if not scene.objects: return` guard meant it silently published nothing —
   empty `/perception/tracked_scene`, no RViz markers, Gazebo itself rendered fine regardless (it
   doesn't need this plugin to draw the world, only to report it to ROS). **Fixed** by adding the
   plugin line, matching tutorial.world. Caution for future sessions: a copy of this world file was
   also left in `~/Downloads` by whoever originally authored it — that copy is **not** the one any
   launch file reads; only `triago_qp_controller/worlds/shield_world.world` is live.

4. **Bug found and fixed — conveyors resolved to the robot's spawn point.** `conveyor_right`/
   `conveyor_left` had their entire real-world position encoded in the `<collision>` element's own
   local `<pose>`, while the `<model>` element's own pose was left at `0 0 0 0 0 0` (world origin).
   `/model_states` only ever reports a model's own pose, never a nested collision-local offset, so
   both conveyors resolved to the origin — on top of each other, on top of the robot. Per Chiara's
   explicit choice of fix (world-file-only, no code change): moved each conveyor's real position
   onto the `<model>` pose and zeroed the `<collision>` pose, recomputing all ~20 visual sub-poses
   per conveyor (belt, drums, rollers, frame, legs, motor, e-stop, stripe) into the new model-local
   frame with a script, verified by a numeric round-trip check that every single one still resolves
   to its original absolute world position (i.e. nothing moved visually) — see the conversation
   transcript for the exact verification script if this needs redoing elsewhere.
   **`safety_shield_assembly` has the identical kind of bug** (a 5 cm local z-offset on its
   `<collision>` pose, so its CBF obstacle currently registers 5 cm too low) and was **deliberately
   left unfixed** — Chiara scoped the fix to "both conveyor" only. Same fix technique would apply.

5. **Wired shield_world into the handover pipeline.** Added
   `HANDOVER_OBJECT_ID_BY_WORLD = {'tutorial': 'black_box', 'shield_world': 'red_cylinder'}` to
   `triago_teleop_arms/launch/teleop_arms_sim.launch.py`, replacing two literals that were
   hardcoded to `'black_box'` (the right arm's ProDMP `pick_object_id` and the coordinator's
   `target_object_id`, inside `_assistance_actions`, now parameterized by `world_name`).
   `giver_arm`/`receiver_arm` stay `right`/`left`. This **reuses the tutorial-trained ProDMP model
   as-is** (no retraining) — the model generalizes toward `red_cylinder`'s live pose at
   shield_world's very different table geometry. Chiara's explicit decision: ship this now, treat
   guidance quality as unvalidated, record new demonstrations and train a shield_world-specific
   model in a later session.

6. **Bug found and fixed — the right arm's pick-goal resolver was box-only.** Testing step 5
   surfaced a real architecture gap: `prodmp_processing/prodmp_processing/
   prodmp_reference_generator_with_arbitrator_phase.py`'s `_scene_for_goal_callback`/
   `_resolve_grasp_goal_pose` only ever considered `PerceivedObject.SHAPE_BOX` objects and only
   ever computed top-down candidates via `DiscreteBoxGraspSolver` — `red_cylinder`
   (`SHAPE_CYLINDER`) was filtered out before its object_id was even checked, so the ProDMP never
   initialized and no RViz marker ever appeared. **Fixed** by accepting a `SHAPE_CYLINDER` object,
   but only when specifically requested via `grasp_goal.selection_mode == 'object_id'` — the
   generic `single_box` mode (tutorial.world's default path) stays box-only, byte-for-byte
   unchanged, so nothing about tutorial.world's behavior moved. The cylinder path uses
   `TopDownGraspSolver` — an existing class in `triago_teleop_arms/grasp_module_manager.py`
   (already used by the *general* teleop grasp state machine for cylinders, via its
   `'top_down_only'` generator) that was simply never wired into this ProDMP-specific shortcut
   before. Needs the live end-effector pose (a cylinder's top-down wrist angle continuously tracks
   the arm's current orientation, since a cylinder looks the same from every angle), extracted in
   `ee_callback` and threaded through. Updated/extended
   `prodmp_processing/test/test_scene_box_goal.py` (2 new tests: a lone cylinder is still ignored
   in `single_box` mode; a requested cylinder is selected correctly in `object_id` mode; the 2
   pre-existing box tests updated for the tuple's new `shape_type` field). **Not yet confirmed
   live** — implemented and unit-test-covered, awaiting a live Gazebo/RViz check (see below).

### What is verified working today (Chiara-confirmed, live)

- `ros2 launch triago_qp_controller simulation.launch.py world_name:=shield_world` — Gazebo loads
  the world, tuck completes, obstacle/graspable classification confirmed correct on
  `/perception/tracked_scene` and in RViz.
- `ros2 launch triago_teleop_arms teleop_arms_sim.launch.py teleop_device:=joypad
  feedback_mode:=none blending:=true world_name:=shield_world` — the full handover node set
  starts (this required rebuilding `triago_qp_msgs` from a stale, uncommitted local state; see
  note below), and `grasp_goal.object_id`/`target_object_id` both correctly resolve to
  `red_cylinder`.

### What is still open

| Item | Severity | Status | Notes |
|---|---|---|---|
| Reused ProDMP model unvalidated for shield_world's geometry | important | open | Guidance quality unknown until new demonstrations are recorded and a shield_world-specific model is trained; accepted as a deliberate placeholder, not a defect. |
| Right-arm cylinder pick-goal fix (item 6 above) | — | in progress | Code-complete, unit-tested; needs a live confirmation that the "ProDMP right" RViz marker now generalizes toward `red_cylinder`. |
| `safety_shield_assembly` 5 cm local collision z-offset | minor | fixed 2026-09-30 | Fixed together with lowering the shield (see "Handover safety" below). |
| ~~`handover_task_coordinator.py`'s left-arm receive candidate is still box-only~~ | — | fixed 2026-09-30 for cylinders (see "Handover safety" below) | Original note: | Line ~225/578, hardcodes `DiscreteBoxGraspSolver` to lock the lateral grasp the left hand uses to take the object from the right hand mid-air. Will fail as soon as testing reaches this phase for `red_cylinder`. The right tool is `ContinuousGraspManifold` (already in `grasp_module_manager.py`, already does a cylinder's continuous lateral/side grasp) — **not** `TopDownGraspSolver`, since the object is being received mid-air, not picked off a table. Not yet started. |
| `triago_perception.sdf_world_parser` module does not exist | important, pre-existing | open, not this session's scope | `grasp_module_manager.py`'s `_build_registry_from_sdf`/`_build_scene_from_sdf` (SDF auto-discovery for the *general* teleop grasp registry, separate from everything above) import this module and silently fail (broad `except Exception`, empty registry) because it doesn't exist anywhere in the repo. Appears world-independent — would affect tutorial.world too. Discovered incidentally; not investigated further. |

**Build-environment note, not an architecture defect:** mid-session, every handover node crashed
on startup (`undefined symbol ...workspace_boundary_event...`) because the installed
`triago_qp_msgs` typesupport library was stale relative to an uncommitted local deletion of
`triago_qp_msgs/msg/WorkspaceBoundaryEvent.msg` (unrelated to this session's changes, already
present in the working tree beforehand). Resolved with a clean rebuild of `triago_qp_msgs` and its
dependents; no code changed for this.

### rack_world (added 2026-09-30, same recipe as shield_world)

Source was `ros2-ws/src/triago_control/config/worlds/rack_world.world` (a different workspace, with a
sibling `rack_world.yaml` CBF file that this workspace does not use). Copied to
`triago_qp_controller/worlds/rack_world.world` and given the same treatment:

- Added the missing `gazebo_ros_state` plugin (same silent-empty-scene bug as shield_world, item 3).
- **`conveyor`**: same bug as item 4 — model pose at origin, real position only in the collision pose.
  Model pose moved to the collision centre `1.15 -0.85 0.35`, collision pose zeroed, all 23 visual
  sub-poses re-expressed model-locally (round-trip check: every absolute position identical).
- **`storage_rack`**: a *new* variant of the bug. Besides the origin model pose, it had four
  `<collision>`s in one link, and `parse_world_sdf` reads only the **first** one, so only the shelf
  would ever have become an obstacle and the three legs would have been invisible to the CBF. Split
  into four single-collision models (`storage_rack_shelf`, `_leg_bl`, `_leg_br`, `_leg_fc`), each
  positioned by its own model pose (absolute positions verified identical). **General rule for any
  future world: one `<collision>` per model, and the model's own `<pose>` carries the position.**
- Verified with the real `parse_world_sdf` (ROS imports stubbed, no live run): obstacles `work_table`,
  4 rack parts, `conveyor`; graspable `red_cylinder`, `blue_cylinder`. `battery_chest`, placement disks
  and room scenery have no collision and stay invisible by construction.
- Corrected stale comments pointing at `rack_world.yaml` / `no_obstacle.world` (not part of this repo's
  mechanism). Advertised the world in `qp_controller_sim.yaml` and `simulation.launch.py`.
- `HANDOVER_OBJECT_ID_BY_WORLD['rack_world'] = 'red_cylinder'` (right arm picks red off the table, as in
  the world's own task description). Right-arm cylinder pick resolver (item 6) applies unchanged. The
  world's *intended* task (blue via left arm to a handover disk, right arm relays to the conveyor)
  differs from this pipeline's right-picks/left-receives handover; not modelled here.
- **Not run live.** Same open items as shield_world apply: left-arm receive candidate is box-only, the
  reused tutorial ProDMP model is unvalidated for this geometry. `rack_world` requires the shelf
  (z 1.10) to be respected by top-down cylinder grasps: the rack's whole point is to force SIDE grasps,
  and `TopDownGraspSolver` (item 6) does not know about the shelf — expect the right-arm pick goal to
  be a top-down pose *under the shelf* until checked live.

### Operating distance (added 2026-09-30)

The robot still spawns at the world origin and tucks there; `base_stabilizer` (launched only after
`tuck_arm` exits) then drives it to `BASE_TARGET_POSE_BY_WORLD` in `simulation.launch.py`:
`shield_world` (0.20, 0, 0), `rack_world` (0.02, 0, 0; backed off 0.12 m from the rule to leave room for the shelf). Rule: target x = table front edge − 0.50, which
reproduces tutorial.world's 0.14 m base-to-table clearance and puts each table 0.50 m ahead of the base.
Not yet run live; values are first guesses to tune. Watch in rack_world that the shelf (front x=0.61,
underside z=1.10, i.e. 0.47 m ahead of the new base pose) does not touch the torso/arms.

### Handover safety: giver/receiver grasp compatibility (added 2026-09-30)

Problem: during a handover the CBF pairs between the two hands and the object are relaxed, so nothing
stopped the receiver being commanded *through* the giver's hand; when the QP then could not reach the
target the grasp module released the arm and the CBF came back on while already in collision
(infeasible QP). Rule now enforced at candidate-lock time, for cylinders
(`triago_teleop_arms/handover_grasp_band.py`, unit-tested in `test_handover_grasp_band.py`):
- the receiver grasps only in the half of the cylinder *opposite* the giver's hand (top-down giver =>
  lower half), never around mid-height, at the free end (`cylinder_end_margin_fraction` 0.20);
- if the resulting axial gap to the giver's hand is under `receiver_min_grip_separation_m` (0.05) the
  coordinator refuses to lock a candidate (logs why) instead of sending an unsafe one;
- only the yaw around the axis (and wrist Z sign) is then chosen, by closeness to the learned terminal
  orientation, as for boxes.
Wiring: `handover_task_coordinator` now tracks the giver's EE pose (`ee_pose_<giver>` from QpState);
`LearnedOrientationHandoverTaskCoordinator._select_cylinder_candidate` does the lock;
`SceneGraspModuleManager._compose_handover_candidate` now composes cylinder locks (contact point on the
axis at the pregrasp's own height) instead of returning None for anything but boxes. The receiving arm's
grasp height is therefore fixed by the lock, not re-projected from the operator's hand. Boxes unchanged.
**Also in pure teleoperation (added 2026-09-30):** the same rule now lives in the grasp module's own
tracker (`GraspModuleManager._receiver_height_range`, `ContinuousGraspManifold.solve(height_range=...)`),
so it needs no coordinator/ProDMP/arbitrator: when the tracked cylinder is attached to the *other*
arm, the receiver's pregrasp height is pinned to the free end (yaw still follows the operator's hand),
no safe spot => no candidate (GRASP READY never fires), and the receiver's top-down candidate is
suppressed. Height limitation only: the operator's hand is not blocked, the target is corrected.
Params `grasp_module.handover_end_margin_fraction` (0.20), `handover_min_grip_separation_m` (0.05) in
target_manager defaults and both teleop YAMLs. Boxes unchanged. 125/126 tests pass (the 1 failure is
`test_real_handover_launch`, from your uncommitted launch edits).
Not done: (a) the point-5 issue itself (what happens when the QP is infeasible / arm released while in
collision), deliberately postponed; (b) no live run.

shield_world changes for this: shield lowered to top z=0.78 (from 0.90; model pose z 0.69, collision
pose zeroed, which also fixes the old 5 cm offset), batteries swapped (red y=+0.20, blue y=-0.20) so each
must cross to the other arm's conveyor, and `HANDOVER_OBJECT_ID_BY_WORLD['shield_world']` is now
`blue_cylinder` (right arm picks it, left arm receives and would place on Final_L).

**rack_world role reversal (left picks blue, right receives and places) is NOT wired.** The coordinator
and grasp manager are arm-agnostic, but: `prodmp_reference.launch.py` hardcodes the handover generator
to `left`; the arbitrator expects an object-frame trajectory only for `left` (`left_trajectory_frame`);
the learned terminal orientation topic is per receiver arm and only the left model exists; the trained
right model is a table-pick model, the left one an object-frame receive model. Reversing needs a
right-arm object-frame receiving model plus a left-arm table-pick model (new demonstrations) and
parametrizing those three places.

### Grasp-module failure handling (added 2026-09-30, after a run where both arms ended stuck to the battery)

The failing run's console output was not saved (`~/.ros/log/*/launch.log` are empty), so the exact trigger
is **unconfirmed**. Code review of the handover path found three ways to end with both arms wedged
on the same object; all three are fixed in `grasp_module_manager.py`
(tests: `triago_teleop_arms/test/test_grasp_failure_handling.py`):
1. **Unanswered link-attacher call.** ATTACH/DETACH are parked states that `tick()` skips and the service
   calls had no timeout, so one lost answer froze the receiver (ATTACH) and the giver (DETACH) forever,
   and `_request_open` also refuses in those states. Now `LINK_SERVICE_TIMEOUT_S` (3 s) per call; on expiry
   `_recover_link_timeout` asks the attacher to drop the object from *both* end-effectors, clears the
   grasp module's bookkeeping, and runs the normal release discipline (open fingers, back out, then
   RELEASED). A late answer to the abandoned call is ignored (per-arm epoch).
2. **Receiver fingers left closed** after a failure in CLOSE/ATTACH (`_initiate_retreat` assumed the fingers
   never closed). They are now opened first; approach-phase failures are unchanged.
3. **Failed re-attach to the giver** left it parked in HOLD with nothing attached, so the CBF never got
   RELEASED. It now goes through the normal release-retreat.
**Point 5 (added later 2026-09-30): no more RELEASED into a violated barrier.** Every give-up path
(retreat timeout in `_tick_abort_retreat` / `_tick_handover_departure`, departure fallbacks, no pose feedback,
and the watchdog recovery above) used to publish RELEASED and hand the arm back even with the gripper still
around the object, so the CBF came back on already violated -> QP infeasible -> both arms frozen. Now
`_release_pairs_when_clear`: a *measured-complete* retreat still restores at once; otherwise the arm is
**still handed back to the operator (nothing aborts)** but RELEASED is deferred, keeping that arm's
gripper<->object (and, after a handover, EE<->EE) pairs relaxed until the gripper is at least
`release_retreat_distance - retreat_position_tolerance` (0.08 m) from the object centre; `tick()` then
publishes it by itself (`_process_pending_releases`). A pending restore is skipped while the arm is in a new
transaction and dropped when any RELEASED for that (arm, object) goes out. Unknown object pose counts as
clear (never keeps pairs relaxed forever). Test-mode `retreat_skip_motion` paths unchanged. Trade-off: while
pending, the relaxed pairs allow contact between that gripper and the object (and between the hands after a
stalled handover departure) — accepted vs a frozen QP. Tests: `test_deferred_release.py`.
125 -> 137 tests pass (same 1 unrelated failure). If it happens again, save the console: the
`[GRASP]`/`[HANDOVER]`/`[LINK]` lines say which of these it was.

### shield_world simplified to a single battery (2026-09-30)

Only `blue_cylinder` remains (y=-0.20): the right arm picks it top-down, the left arm receives it
laterally and places it on Final_L. Removed from `shield_world.world`: `red_cylinder`, `conveyor_right`,
`placement_area_final_right`, `battery_chest_right` and the right-hand ceiling light/fixture. Parsed
classification is now: obstacles `work_table`, `safety_shield_assembly`, `conveyor_left`; graspable
`blue_cylinder`. `HANDOVER_OBJECT_ID_BY_WORLD['shield_world']` was already `blue_cylinder`. rack_world
unchanged.

### rack_world task change (2026-09-30)

Only the red battery moves: the LEFT arm picks it (now at y=+0.17), passes it to the RIGHT arm on the
Handover disk, and the right arm places it on the right conveyor's Final disk. `blue_cylinder` is now
`<static>true</static>` (so the groundtruth parser registers it as a CBF **obstacle**, not graspable),
moved to the table's rear-left (x=1.12, y=0.14), 0.35 m behind the red battery and 0.26 m behind the
Handover disk, off both trajectories. The conveyor's crate now holds red batteries only. Parsed:
obstacles `work_table`, `blue_cylinder`, four `storage_rack_*`, `conveyor`; graspable `red_cylinder`.
The arm roles (left giver / right receiver) are still the unwired ProDMP/arbitrator reversal described
above; `HANDOVER_OBJECT_ID_BY_WORLD['rack_world']` is already `red_cylinder`.

### Orientation rotation-vector wrap (found 2026-09-30 on the 10 shield_world demos)

The recorded quaternions are continuous (no sign flips, largest step 1.4 deg/sample). The discontinuity is
in the *representation*: the top-down grasp turns the hand by ~175-190 deg from where it starts, and a
rotation vector measured from the start wraps to the opposite axis at 180 deg (a 2*pi jump, all three
components flip). Both packages carry orientation as a rotation vector and both docstrings assume the
angle stays "well below pi". Effect: prodmp_processing's orientation tube on this data is +-1000..4000 deg
wide (`validation/prodmp_processing/*_tube_ori_phase.png`). **Fixed in prodmp_learning:**
`reference_orientation` now measures from the mean *mid-path* orientation (arc-length halfway, so the side
of a 180 deg turn is decided by the demonstrated path) instead of the mean start; max angle from the
reference on these demos 180 (wrapped) -> ~124 deg, all rotation vectors continuous, reconstruction of the
mean path tight in all 6 channels; nothing downstream assumed the reference is the start (`y0_d` carries
the start explicitly). 78/78 tests, 3 new. **Not fixed in prodmp_processing:** it measures from `q0_nom`
(start) and 6+ runtime sites recompute a goal rotation vector with the principal-branch `_quat_to_rotvec`
(prodmp_reference_generator*.py, arbitrator_node.py, policy_field.py), so a real fix has to change all of
them together.

### DBA time-map regularization (prodmp_learning, 2026-09-30)

DBA's per-demo warp was a staircase (vertical jumps, flat runs at the variable-length pre-grasp hover), so
aligned demos were 18x sharper (peak/mean speed) than duration-normalized ones (3.8) and 25 basis functions
could not follow them. `alignment.py`: matched times are now averaged per barycenter sample (was first
visit), the map is regularized (`regularize_time_map`: increasing, local rate within 0.25x-4x of average,
Gaussian-smoothed over 3% of the timeline, end points exact) and orientation is slerped. On the 10
shield_world demos: sharpness 18.2 -> 4.5, DBA reconstruction gap 1.4-5.2 -> 1.4-3.3 cm, corridor mean std
1.54 -> 2.48 cm (normalization 3.73), held-out coverage at nearest phase 86.6 -> 90.0% (= normalization's
90.0%). The earlier "DBA coverage 70.9%" compared held-out demos at equal % progress, which counts their
different pacing as error against a band whose timing variance was removed on purpose; the validation
plotter now reports both that and nearest-phase matching (what the arbitrator does at run time). 83/83
prodmp_learning tests (5 new). Tunables: `WARP_MIN_RATE/WARP_MAX_RATE/WARP_SMOOTH_FRACTION`.

### Stage 9: prodmp_learning wired into the arbitrator and the reference generator (2026-09-30)

Opt-in per arm and per world; nothing changes for arms/worlds without a learning model. Verified offline
only (unit tests + an offline install of the real shield model into the arbitrator); **not run live**.
- `prodmp_learning/online/tables.py` `build_reference_tables(model, start, goal, tau, dt, goal_ori)`: the
  arbitrator's inputs (mean path, per-sample 3x3 position and 3x3 orientation covariance, `n_active`) from the
  model's *joint 6-DoF* distribution and `core/generalization.py`, without ever forming the (6n x 6n)
  covariance (~1.7 GB at 24 s / 100 Hz); equals the full computation (tested), 0.09 s.
- Arbitrator: parameters `learning_model_arms` (default none), `learning_model_dir`, `learning_model_filename`;
  an arm listed there loads `<dir>/<arm>/prodmp_learning_model_<arm>.npz` (`_load_learning_model_for_arm`) and
  `_reconstruct_generalized_tables` delegates to the tables above. `q0_nom` := the model's *reference*
  rotation, so `q_target = q0_nom * exp(rotvec)` is unchanged; the orientation path starts at the model's
  demonstrated start, not at 0. Everything after the tables (install, C_R calibration, j*, blending) is the
  existing code. Real shield model, offline: 2418 samples, C_R linear [4.73, 11.33] median 5.74 (old right
  model: 4.19 / 5.68 / 11.33), angular [1.37, 5.61].
- Generator (`prodmp_reference_generator*.py`): `model_backend` / `learning_model_dir` /
  `learning_model_filename`; loads the learning model, publishes the same `ProDMPGeneralization` (tau =
  mean duration), RViz plan/tube/arrows come from the same tables; the clock-driven rollout (ARCH-02: feeds
  nothing) is skipped.
- Launch: `teleop_arms_sim.launch.py` uses the learning model for the right arm iff
  `prodmp_processing/data/<world>/right/prodmp_learning_model_right.npz` is installed (setup.py installs
  `data/*/*/prodmp_learning_model_*.npz`); otherwise unchanged. `data/shield_world/right/
  prodmp_learning_model_right.npz` is the DBA x position model of the 10 shield demos (regenerate it with
  `extract_model` and copy it when the demos change). Left arm and tutorial/rack worlds unchanged.
- Rebuild needed: `colcon build --packages-select prodmp_learning prodmp_processing
  shared_autonomy_arbitrator triago_teleop_arms`. To go back: delete the model file (and rebuild).
- Not done / known: the message still has no live start orientation (ARCH-42; the path starts at the
  demonstrated start rotation); position-orientation cross-covariance is dropped when reducing to the
  arbitrator's separate 3x3 blocks; the left (receiving) arm still uses the old model; C_R and gains were
  calibrated on the old model, so expect to retune by feel; needs the live check listed in section 6.

### Goal orientation with a prodmp_learning model (2026-09-30)

The top-down solver copies the EE's current wrist yaw (home pose), which differs by ~146 deg from where the
shield demos ended, so the generalized orientation path rotated the other way (155 deg about another axis vs
176 deg). With a prodmp_learning model the generator now takes only the goal *position* from the solver and
keeps the model's demonstrated goal orientation (`_use_resolved_goal_orientation`); the grasp module tracks
the real wrist yaw at grasp time anyway. Also fixed: the clock-timer early return for learning models had
stopped the periodic RViz marker publication.

### ProDMP goal = the pose where GRASP READY is declared (2026-09-30)

The generator's top-down goal was the solver's pre-grasp (object centre + 0.07 m) but the grasp module
raises every top-down pre-grasp by `grasp_module.pregrasp_height_offset_m` (0.05) before it evaluates GRASP
READY, so the path ended 5 cm below the pose where the grasp module takes over. New parameter
`grasp_goal.pregrasp_height_offset_m` (default 0.0 in the generator; `teleop_arms_sim.launch.py` passes 0.05,
keep it in sync with teleop_sim.yaml) lifts the goal for both the cylinder and the box top-down candidates,
so it also changes the tutorial world's goal by the same 5 cm.

### rack_world: assistance for the first part of the task (2026-10-01)

Left-arm approach to the red battery, DBA x position model (10 demos, stopped at GRASP READY; extracted to
`data/rack_world/left/`, deployed as `prodmp_learning_model_left.npz`). `PICK_ASSISTANCE_ARM_BY_WORLD
['rack_world'] = 'left'` in `teleop_arms_sim.launch.py` selects a pick-only profile instead of the
right-pick/left-handover flow: generator `arm:=left`, learning backend, `pick_goal_enabled:=true` with
`pick_selection_mode:=object_id` / `pick_object_id:=red_cylinder` / `cylinder_grasp:=lateral` (updated 2026-10-05:
the goal is the LATERAL pre-grasp that reaches the cylinder with the model's learned final orientation
q0_nom*Exp(g_ori_nom): among `cylinder_receiver_candidates` (every yaw, both wrist signs) at the demonstrated
height along the axis, the one nearest that orientation (error 0.055 rad on the rack_world model; refused above
0.8 rad), so the learned path follows the cylinder wherever the world puts it; the learning model keeps its own
demonstrated goal ORIENTATION and takes only the position), arbitrator `learning_model_arms=[left]`,
`left_trajectory_frame=base`, `initial_assistance_arm=left`. No handover coordinator / held-object tracker /
object-frame left generator. New node `pick_assistance_gate` (triago_teleop_arms) owns
`/handover/assistance_arm`: left at start, 'none' from the grasp module's APPROACHING/ATTACHED/HOLDING,
back to left if the grasp is abandoned before the object was held, 'none' for good once it was.
Not covered: the handover itself and the right arm's receive/place stay unassisted (no right demos);
the goal is resolved ONCE at startup from the frozen scene (a cylinder moved after the generator has
initialized is not followed until it restarts); the generalization message's skill_name still says "right_pick_top_down" (cosmetic).

### Receiver band instead of a single height (2026-10-01)

The receiver used to be pinned to the extreme free end (|axial| = 0.80 x half length), which an object not
lifted high leaves too close to the table. `receiver_axial_range` now gives the whole free half: from the
free end (end margin 20% of the length) up to `handover_mid_guard_m` (0.02) short of mid-height, never
closer than `handover_min_grip_separation_m` (0.05) to the giver's hand. For a 0.15 m cylinder with a
top-down giver that is axial in [-0.06, -0.02]. Pure teleop: the tracker's height range IS the band, so the
grasp point follows the operator's hand inside it. With assistance: the coordinator locks the point of the
band nearest the receiver's current hand (`clamp_to_range`). New parameters
`grasp_module.handover_mid_guard_m` (target_manager + both teleop YAMLs) and the coordinator's
`cylinder_mid_guard_m`. To use even more of the half, lower `*_end_margin_fraction` / the guard.

### How to continue from here

1. Confirm live (Gazebo + RViz) that the right arm's ProDMP marker now generalizes toward
   `red_cylinder` with `teleop_device:=joypad feedback_mode:=none blending:=true
   world_name:=shield_world` — closes item 6 above.
2. Drive an actual pick → lift → handover through the joypad to reach the left arm's receive step;
   expect it to fail at `handover_task_coordinator.py`'s box-only candidate lock. Extend it with
   `ContinuousGraspManifold`, the same way this session extended the right arm's resolver with
   `TopDownGraspSolver`.
3. Decide whether to fix `safety_shield_assembly`'s 5 cm offset (same technique as the conveyor
   fix, smaller in scope).
4. Record real teleoperated demonstrations for shield_world's geometry (right-pick of
   `red_cylinder`, left-handover-receive) and train a shield_world-specific ProDMP model — the
   reused tutorial-trained model is a placeholder only, per Chiara's explicit decision in step 5.
5. Optional, not required: investigate the missing `triago_perception.sdf_world_parser` module if
   the general (non-ProDMP) grasp registry's SDF auto-discovery turns out to matter for shield_world.

### shield_world: left (receiving) arm uses its own prodmp_learning model (2026-10-05)

Offline: `data/shield_world/left/prodmp_learning_model_left.npz`, extracted from the 10 left demos in
`data/shield_world/left_demos/` with the same choice as the deployed right model (DBA x position, 25 basis,
alpha 25 / alpha_x 3, ridge 1e-8, shrinkage 1e-6; `extract_model` re-run on the right demos reproduces the
shipped right file, `mu` to 1e-9). Numbers and figures: `data/shield_world/validation/README.md`.

Online (handover flow, `teleop_arms_sim.launch.py`): `_left_learning_model_dir(world)` is looked up exactly like
the right one. When `data/<world>/left/prodmp_learning_model_left.npz` is installed the launch passes
`receiver_model_backend:=prodmp_learning` / `receiver_learning_model_dir` to `prodmp_reference.launch.py` (new
arguments, applied to the receiver instance, `prodmp_reference_generator_<receiver_arm>`) and sets the arbitrator's
`learning_model_arms` to `[right,left]`. Nothing else changes: the left generator still waits for
`HandoverSkillActivation`, generalizes ONCE with `trajectory_frame=OBJECT`, and the arbitrator still rigidly
converts and caches the tables in the held-object frame (`_install_object_frame_tables`, `left_trajectory_frame`
default `object`), so object motion carries path, tube and guidance with it. Worlds without a left model (and
`rack_world`'s pick-only profile) keep their previous behaviour.

- Tests: `shared_autonomy_arbitrator/test/test_learning_model_backend.py::test_a_learning_left_arm_is_held_in_the_object_frame`
  (learning-model left arm installed in the object frame, C_R calibrated, rigid under a moved/rotated object),
  `triago_teleop_arms/test/test_handover_learning_launch.py` (3 tests). Offline install of the real models through
  the arbitrator: left C_R linear [5.35, 11.33] median 5.88, angular [2.31, 5.61].
- Not run live (no Gazebo on this machine; `gazebo_msgs` is missing, so `prodmp_processing/test/test_learning_backend.py`
  could not be run either). Rebuild: `colcon build --packages-select prodmp_processing triago_teleop_arms
  shared_autonomy_arbitrator`. To go back to the old left model: delete the left `.npz` and rebuild.
- Training assumption unchanged: the demos record only the left end-effector pose, so object drift during the 10
  takes (CBF still active) is inside the learned spread, not removed. Only runtime motion is compensated. Making
  the model object-relative at TRAINING time needs the held-object pose logged next to the EE pose.
- Known: the held_object goal takes the coordinator-locked candidate's orientation (not the model's demonstrated
  goal orientation, unlike the scene_box pick goal), so the left grasp orientation stays a feasible candidate; the
  candidate is already chosen within 0.8 rad of the model's learned terminal orientation (left max angle from the
  reference is 75 deg, so no rotation-vector wrap).

### rack_world: left picks, right receives, both assisted (2026-10-05)

Supersedes the "rack_world role reversal is NOT wired" note above and the pick-only profile of 2026-10-01
(kept as the fallback when the right model is missing).

Offline: `data/rack_world/right/prodmp_learning_model_right.npz` from the 10 right demos in
`data/rack_world/right_demos/` (right arm receiving the red cylinder from the left hand), same recipe as the
left rack model and the shield models (DBA x position, 25 basis, alpha 25 / alpha_x 3, ridge 1e-8, shrinkage
1e-6). Numbers and figures: `data/rack_world/validation/README.md`. The stale "not deployed" line there about the
left model is fixed.

Online: the handover flow is now parametrized by roles instead of hardcoding right-gives / left-receives.
- `teleop_arms_sim.launch.py`: `HANDOVER_ROLES_BY_WORLD = {'rack_world': ('left', 'right')}` (giver, receiver;
  default `('right', 'left')`), `LATERAL_GIVER_WORLDS = ('rack_world',)` (the giver generator takes the
  cylinder from the side with `cylinder_grasp:=lateral`, no top-down height offset). `_assistance_actions` gives
  the giver and the receiver their world's learned model, passes `receiver_arm` to the generators, sets the
  arbitrator's `<giver>_trajectory_frame:=base` and `<receiver>_trajectory_frame:=object`, `initial_assistance_arm`
  = giver, and the coordinator's `giver_arm` / `receiver_arm`. If the RECEIVER has no learned model, rack_world
  falls back to the old pick-only profile (a table-pick model is not an object-frame receiving model).
- `prodmp_reference.launch.py`: new `receiver_arm` (default left) and `receiver_*` arguments replace the
  hardcoded left second instance (node `prodmp_reference_generator_<receiver_arm>`, `generalization.trajectory_frame`
  set to `object`). `arbitrator.launch.py`: new `right_trajectory_frame` argument next to `left_trajectory_frame`.
- Unchanged because already arm-agnostic (read, not run): `handover_task_coordinator` (giver/receiver parameters,
  receiver readiness filter), the learned-orientation candidate selection (cylinder receiver band from the giver's
  hand, yaw by closeness to `/prodmp/learned_terminal_orientation/<receiver>`, which the arbitrator publishes for
  every learned arm), the generator's `HandoverSkillActivation.receiver_arm` filter, `held_object_tracker`, and
  `_install_object_frame_tables` / `_run_object_frame_arbitration` in the arbitrator. The skill topics are still
  named `handover/left_skill_*`; they carry the arm in the message, so the name is cosmetic.
- Tests: `test_learning_model_backend.py::test_a_learning_receiver_arm_is_held_in_the_object_frame` (now for left
  and right), `triago_teleop_arms/test/test_handover_learning_launch.py`, `test_pick_assistance_launch.py`
  (183 tests pass across the arbitrator, launch and prodmp_learning suites).
- Not run live. In particular unchecked: (a) the receiver cylinder band (`handover_grasp_band.py`) is giver-agnostic
  (it only uses the giver hand's axial coordinate, and its docstring covers a lateral giver), but it treats the hand
  as a point on the axis. `red_cylinder` is 0.16 m long and 0.04 m wide, so the usable half is 0.064 m (20% end
  margin) and, with `handover_min_grip_separation_m` 0.05 and `handover_mid_guard_m` 0.02, a left hand lifted to
  about mid-height leaves a free band of only ~1.4 cm (a hand in the upper or lower third leaves several cm); the
  yaw side the giver's fingers occupy is not considered, only the axial separation; (b) the coordinator's RECEIVER
  activation timing after a left lateral lift; (c) the object-frame anchor jump limits with a left hand that moves
  the object while the right approaches. Same training caveat as shield_world: the right demos only record
  the right end-effector pose, so object drift during those 10 takes is inside the learned spread; only motion at
  run time is compensated.
- Rebuild: `colcon build --packages-select prodmp_processing triago_teleop_arms shared_autonomy_arbitrator`
  (the installed share must contain `data/rack_world/right/`; `setup.py` already globs it).

