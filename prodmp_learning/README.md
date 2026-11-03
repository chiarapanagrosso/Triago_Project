# prodmp_learning

Probabilistic Dynamic Movement Primitives (ProDMP) learned from demonstrations: encode a set of
demonstrated end-effector trajectories as a learned mean motion plus a joint covariance, offline, and
reconstruct the trajectory distribution online from the robot's current state and a new goal.

This package is a **from-scratch rebuild**. The existing `prodmp_processing` package is left
unchanged and keeps running the current system until a separate migration is approved.

**Living build log** (updated at the end of every stage):
<https://claude.ai/code/artifact/cccc176f-5891-44ec-bb29-c898431d82d0>

## Sources

The mathematics follows three sources, and only these:

| Part of the model | Source |
|---|---|
| DMP transformation and phase systems | Ijspeert et al., *Neural Computation* 25(2), 2013 |
| Closed-form solution, boundary conditions, trajectory distribution | Li et al., "ProDMPs", *IEEE RA-L* 2023 (arXiv:2210.01531), Eqs. 1–17 |
| Rotation-based global spatial scaling | Cai and Liu, *IFAC-PapersOnLine* 56(2), 2023, §2.2, Eqs. 4–7 |

Anything the implementation needs that these sources do not specify is marked as an **addition** in
the build log and in the code's own docstrings, and has its own validation view in the plotter.

## Design decisions

- Orientation is represented as rotation vectors relative to a reference orientation, as three more
  degrees of freedom of the same model, clock and covariance.
- The covariance is joint across all degrees of freedom.
- Cai and Liu Eq. (7) is implemented exactly as written, including `R = -I` at θ = π.
- **Time alignment** is built two ways behind a config switch — plain duration normalisation and
  DTW Barycenter Averaging (DBA: an averaged *shape*, not any single recording, with every
  demonstration warped onto it, using the `dtaidistance` package) — and compared before one is
  kept. Without alignment, the learned corridor also contains differences in *timing* between
  demonstrations, not just differences in shape. `prodmp_processing`'s own audit found DBA "never
  converges" there (`ARCH-32`), but traced that to smoothing applied *inside* the convergence loop;
  this implementation applies none, and converges to a shift of exactly 0.0 m on the real left-arm
  demonstrations (see the build log). Revised from an earlier version of this stage that picked one
  demonstration as a fixed reference instead of a barycenter. Raw DBA output still has its own known
  rough edge — sharp, physically implausible darts at points where demonstrations disagree about
  pacing — fixed with one Savitzky-Golay smoothing pass, applied once after convergence (never
  inside the loop, which is exactly ARCH-32's bug), sized in *sample count* (`smoothing_points`)
  rather than seconds, since seconds alone means a very different amount of smoothing depending on
  the barycenter's own grid spacing. The default (101 points) was tuned on the real left-arm data —
  cutting the worst point-to-point jump in the barycenter from 11.15 cm to 0.3 cm — and is
  data-scale-dependent: it is too wide for data whose genuine motion changes within a couple of
  seconds (see `compute_barycenter`'s docstring and its own synthetic-data test for the failure
  mode this causes).
- **Weight fitting** is likewise built two ways behind a config switch — a forcing-term route
  (classical DMP: differentiate position twice, fit to the reconstructed push) and a position route
  (ProDMP closed form: fit reconstructed position directly to recorded position, no differentiation)
  — and compared before one is kept.
- **The mean/covariance estimator is not the textbook one** [Addition, Chiara's instruction]: the
  mean weight vector is the weights of *the mean path itself* (the DBA barycenter, or
  normalisation's plain average — `learning/mean_path.py`), not the sample average of every
  demonstration's own fitted weights. The covariance is the spread of each individual
  demonstration's own weights around that fixed mean, divided by N rather than N-1 (Bessel's
  correction does not apply, since the mean here is not estimated from these same samples). See
  `learning/distribution.py`.
- Neither switch is a permanent configuration option: once the comparison picks a winner, the loser
  and the switch are removed. **The real decision is scored in Stage 5** (done — see the build log),
  where both switches (alignment × fitting route) are scored together under an actual fitted
  model — reconstruction gap, leave-one-out coverage under the real +-2 std band — rather than
  being decided separately on weaker, fitting-free statistics. Result: DBA's Stage-4 advantage
  reverses once real weight fitting and a real covariance are involved (leave-one-out coverage,
  after the ridge fix below, 68.4-70.4% for DBA vs. 82.7-85.2% for plain normalisation); the
  position basis is also severely ill-conditioned (condition number ~7.5e8) in its earliest-firing
  nudges, a genuine, documented identifiability limit rather than a bug (see `test_fit.py`). The
  final pick between the four combinations has not yet been made by Chiara.
- **The position route's ridge value was found to be a real, tuned trade-off, not a free safety
  margin** [Addition]: the untuned default (1e-6) cost about 1.3 cm of avoidable reconstruction
  error on the real data (2.35 cm vs. ~1.0 cm at the smallest ridge tried, where the gain
  plateaus), because it over-suppresses the same ill-conditioned directions identified above. A
  smaller ridge closes most of that gap but lets weight values in those directions swing into the
  thousands instead of the hundreds — numbers the data has nothing to say about. `ridge=1e-8`
  (`fit_position.py`) keeps most of the reconstruction gain (2.35 -> 1.64 cm worst case) and
  measurably improves DBA's leave-one-out coverage (66.9% -> 70.4% for the position route; plain
  normalisation was already close to its ceiling and barely moved). See the build log for the full
  sweep (both the reconstruction-gap and the coverage measurements) behind this choice.

## Build status

| Stage | Content | Status |
|---|---|---|
| 0 | Package scaffold, build log | done |
| 1 | Core ProDMP maths | done |
| 2 | Rotation-based spatial scaling | done |
| 3 | Demonstrations and preprocessing | done |
| 4 | Time alignment: normalisation vs. DBA, built | done |
| 5 | Weight fitting: forcing vs. position, compared; distribution learned; alignment × fitting scored | built, pending Chiara's pick |
| 6 | Model file (self-describing, all four combinations selectable) and extraction command | done |
| 7 | Demonstration recorder (`demo_recorder` node); velocity threaded through to the forcing route | done |
| 8 | Online reference generator (`reference_node`); full-covariance generalization math | done |
| 9 | Migration of dependents | needs approval |

## Build and test

Requires `dtaidistance` for Stage 4's DBA alignment (`pip install dtaidistance`; not a rosdep/apt
package, so not declared in `package.xml`).

```bash
cd ~/exchange/ros2_ws_sim
source /opt/ros/humble/setup.bash
colcon build --packages-select prodmp_learning
source install/setup.bash
python3 -m pytest -q src/prodmp_learning/test
ros2 run prodmp_learning validation_plotter --stage 1 --out ~/prodmp_learning_checks/stage1
ros2 run prodmp_learning validation_plotter --stage 2 --out ~/prodmp_learning_checks/stage2
ros2 run prodmp_learning validation_plotter --stage 3 --out ~/prodmp_learning_checks/stage3
ros2 run prodmp_learning validation_plotter --stage 4 --out ~/prodmp_learning_checks/stage4
ros2 run prodmp_learning validation_plotter --stage 5 --out ~/prodmp_learning_checks/stage5
ros2 run prodmp_learning validation_plotter --stage 6 --out ~/prodmp_learning_checks/stage6
ros2 run prodmp_learning extract_model --align normalization --fit position \
    --out ~/prodmp_learning_checks/model.npz
ros2 run prodmp_learning validation_plotter --stage 8 --out ~/prodmp_learning_checks/stage8
```

`extract_model` (Stage 6) runs the whole offline pipeline and saves one model file. `--align` and
`--fit` select which of the four combinations to extract — all four remain valid until Chiara
picks one and the other three are removed. The saved `.npz` is self-describing: it carries the
learned mean and covariance plus every setting needed to rebuild the exact same basis and
reconstruct trajectories from it (`learning/model_io.py`), so a later change to a default constant
elsewhere in the code can never silently change what an already-saved model means.

## Recording new demonstrations (Stage 7)

```bash
ros2 run prodmp_learning demo_recorder --ros-args -p arm:=left -p output_dir:=/path/to/demos
ros2 service call /demo_recorder/start_recording std_srvs/srv/Trigger
# ... perform the reach ...
ros2 service call /demo_recorder/stop_recording std_srvs/srv/Trigger
```

Independent of `prodmp_processing`'s own `data_recorder_node` (same CSV row format, so files from
either are interchangeable), but with a deliberately simpler, manual start/stop trigger instead of
being tied to the grasp module's confirmation logic — this package has no dependency on the grasp
module. Two extra column groups get written that the old recorder's format does not have —
`vel_x/y/z` and `ang_vel_x/y/z`, read directly from the live end-effector twist — so
`load_demonstrations` reads them when present and leaves `Demonstration.velocity` /
`.angular_velocity` as `None` for older files, which still load unchanged.

**Why record velocity at all** [Addition, Chiara's instruction]: the forcing route
(`learning/fit_forcing.py`) needs acceleration, and previously got it by differentiating *position*
twice — two rounds of numerical-differentiation error on top of any sensor noise. When
`demo.velocity` is present, the 3 position degrees of freedom differentiate it only once
(velocity → acceleration) instead. Measured on a synthetic, noiseless 100 Hz signal (isolating the
numerical-differentiation effect on its own): the worst reconstruction gap dropped from about
1.0 mm to about 0.02 mm — roughly 40×. Orientation still always differentiates the rotation vector
twice: a live angular velocity is not the same quantity as a rotation vector's own rate of change,
and turning one into the other needs its own conversion (see `prodmp_processing`'s
`rotvec_rate_to_angular_velocity` for the reverse of that mapping) — deliberately left for a later,
separate proposal rather than folded in here. Nothing about this changes the position route, which
never differentiated position in the first place.

## Generalizing online (Stage 8)

```bash
ros2 run prodmp_learning reference_node --ros-args \
    -p arm:=left -p model_path:=/path/to/model.npz \
    -p goal_position:="[0.6, 0.1, 0.75]"
ros2 service call /reference_node/generalize std_srvs/srv/Trigger
```

Publishes `triago_shared_autonomy_msgs/ProDMPGeneralization` on `/prodmp/generalization/<arm>` —
the same message the existing `shared_autonomy_arbitrator` already subscribes to. That message
deliberately carries only a *specification* (start position, goal, duration, ...), not the
reconstructed mean path and band: the arbitrator reconstructs those itself, from its own loaded
model. Publishing the same kind of specification here — rather than the fuller reconstruction —
makes this node a safe, like-for-like replacement candidate for `prodmp_processing`'s own reference
generator, with no changes needed to the arbitrator to try it out.

**The band can now generalize too, not just the mean path** [Addition, Chiara's instruction]:
`core/generalization.py` propagates the *whole* learned distribution — mean and covariance — through
Cai & Liu's rotate-and-rescale for position, and the goal-substitution rule for orientation, as one
linear map built from the model's real, full 6-degree-of-freedom joint covariance. This deliberately
does more than `prodmp_processing`'s own equivalent (`_generalized_moments`), which keeps only each
axis's own variance and discards any learned correlation between axes before rotating — since this
model's covariance is built to capture exactly that kind of cross-degree-of-freedom pattern (e.g.
"reaches that went higher also went further left"), throwing it away at generalization time would
undo the point of estimating it that way in the first place. Not yet reachable by the live system:
wiring the arbitrator to use this instead of its own copy is Stage 9 — a change to a different
package, needing its own separate approval. Validated standalone for now: unit tests
(`test_generalization.py`) and a validation-plotter figure (`--stage 8`, figure 26) showing the
generalized band on the real fitted model at synthetic start/goal pairs it was never trained on.

The model file gained one field for this (`y0_d`, the mean path's own demonstrated start position —
needed to measure Cai & Liu's rotation against; format version 2). Every model regenerates freely
from `extract_model`, so nothing needed migrating.


## Wired into the arbitrator (Stage 9)

`prodmp_learning.online.tables.build_reference_tables` turns a model plus a generalization spec into the
mean path and per-sample 3x3 covariances the arbitrator consumes. Configure an arm with
`learning_model_arms` / `learning_model_dir` (arbitrator) and `model_backend:=prodmp_learning` (reference
generator); `teleop_arms_sim.launch.py` does it automatically for a world that ships
`data/<world>/right/prodmp_learning_model_right.npz`. See ARCHITECTURE_STATUS.md, "Stage 9".
