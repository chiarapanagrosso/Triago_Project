---
inclusion: manual
---

# Left-arm handover shared-autonomy extension

Status: implemented on `feature/haption-force-manager`, now at the
**"Option A" hybrid-frame** level described in the "Implementation brief:
Option A hybrid-frame shared autonomy". This SUPERSEDES the earlier
**intermediate online-retargeting fallback** (the original left-arm handover
handoff's Section 7): the left ProDMP is no longer live-regeneralized in the
world frame in response to ordinary held-object motion. Instead, it is
generalized EXACTLY ONCE per skill activation and cached by the arbitrator in
the held-object frame; ordinary object motion afterward is handled by a
per-tick coordinate transform, never a trajectory rebuild. This is a
practical, RUNTIME object-relative representation (not object-relative
ProDMP TRAINING -- see "Training assumption" below) -- a step toward, but not
identical to, the fully object-relative design in the original handoff's
Section 6.
The runtime architecture is still the single-arbitrator-dual-arm-shared-
autonomy design: ONE `shared_autonomy_arbitrator` process owns both arm
contexts (see the table below). This note is the map for anyone continuing
the work: what exists, how it is wired, and what is explicitly deferred.

## What this extension does

Bimanual handover: the right arm picks and lifts a target object; once LIFT
has genuinely completed (not merely on ATTACHED), the left arm's
shared-autonomy skill arms and guides the left end-effector toward a locked
lateral pregrasp candidate that is continuously recomputed from the **live**
held-object pose, so translating/rotating the right arm after LIFT moves the
left goal coherently. The existing grasp state machine
(`grasp_module_manager.py`) still owns the final approach/close/transfer --
this extension only adds a second learned approach skill and the
coordination/tracking plumbing around it.

## New/changed components

| Component | Role |
| --- | --- |
| `triago_cbf_msgs/msg/GraspStateUpdate.msg` | Added `HOLDING=4` phase: published once LIFT truly completes (distinct from `ATTACHED`, which only means the gripper closed). The CBF (`cbf_optimizer.cpp`) treats it as a no-op coordination signal, not a collision-pair change. |
| `triago_cbf_msgs/msg/HandoverSkillActivation.msg` (new) | Explicit activate/deactivate contract with an immutable skill context (locked candidate transform, giver/receiver arm, object id). |
| `grasp_module_manager.py` | Captures the rigid EE&lt;-&gt;object transform once at attach (`_capture_attach_transform`), reconstructs the live object pose from it every tick (`_attached_object_pose`) instead of approximating the object as coincident with the EE origin. Publishes `HOLDING` at every HOLD-entry site via `_enter_hold`. |
| `triago_teleop_arms/held_object_tracker.py` (new node) | Republishes the live held-object pose/twist/valid/id/owner on `/handover/held_object_*` topics, derived purely from the `GraspStateUpdate` stream (ownership follows whichever arm most recently reported ATTACHED for an object -- a handover transfer switches ownership automatically). |
| `triago_teleop_arms/handover_task_coordinator.py` (new node) | Owns the task/skill-lifecycle state machine (`RESET -> ... -> LEFT_HOLDING_OBJECT`). Gates left-skill activation on the giver's `HOLDING` event **and** `held_object_tracker` validity for the same object id. Locks one lateral grasp candidate via the same `DiscreteBoxGraspSolver` the grasp manager uses, and publishes `HandoverSkillActivation`. Does **not** publish QP targets or touch grasp transfer logic. |
| `triago_shared_autonomy_msgs/msg/ProDMPGeneralization.msg` (new package) | Unified, typed generalization message published by EVERY arm's `prodmp_reference_generator` on `/prodmp/generalization/<arm>` -- replaces the untyped `Float64MultiArray` broadcast (previously right-only) AND the short-lived `triago_cbf_msgs/ObjectRelativeProDMPInit` one-shot message (previously left-only) with a single contract for both. Carries `trajectory_frame` (`TRAJECTORY_FRAME_BASE`/`TRAJECTORY_FRAME_OBJECT`), a `generation_id`/`header.stamp` for dedup, base-frame start/goal/orientation-goal/tau, `preserve_arbitration_state`, and -- only meaningful for `TRAJECTORY_FRAME_OBJECT` -- `anchor_id`/`candidate_id`/`anchor_pose` (the held-object pose ACTIVE AT GENERATION TIME). The left reference generator publishes this exactly once per skill activation with `trajectory_frame=TRAJECTORY_FRAME_OBJECT`; the right generator publishes it on every generalization with `trajectory_frame=TRAJECTORY_FRAME_BASE`. |
| `triago_cbf_msgs/msg/HandoverSkillReady.msg` (new) | Readiness handshake published by the arbitrator once it has built/cached an object-relative `ArmContext`'s tables for a given `object_id`/`candidate_id`; consumed by the coordinator's `LEFT_HANDOVER_PREPARING` state. |
| `shared_autonomy_arbitrator/arbitrator_node.py` | **Extended with per-arm `expected_trajectory_frame_by_arm` ("base"/"object") and a single, unified `ProDMPGeneralization` subscription per arm** (no more per-arm message-type branching). One `_generalization_callback(arm, msg)` validates the message (arm match, `tau>0`, `generation_id`/`header.stamp` dedup, STRICT `trajectory_frame` enum check against the two declared message constants -- any other numeric value is rejected outright rather than silently treated as base, before either the deployment-expectation check or any state mutation -- then `trajectory_frame` matches that arm's expectation), reconstructs the base-frame tables via the shared `_reconstruct_generalized_tables` helper, then dispatches on `msg.trajectory_frame` to `_install_base_frame_tables` (right, by default -- rebuilt on every message, unchanged behavior) or `_install_object_frame_tables` (left, by default -- generalizes/rotates the whole mean/covariance distribution into the held-object frame, `mu_t_object`/`sigma_t_object`/..., ONCE per activation using the message's `anchor_id`/`candidate_id`/`anchor_pose`); `_held_object_pose/twist/valid/id/owner_callback` are O(1) cache-only updates that NEVER rebuild a trajectory table. Confidence calibration/diagnostics (`_calibrate_cr_bounds`/`_report_confidence_range`) resolve their covariance arrays through a new `_confidence_covariances(ctx)` helper, which selects `sigma_t`/`sigma_t_ori` for a `"base"` context or `sigma_t_object`/`sigma_t_ori_object` for an `"object"` context, instead of assuming the base-frame arrays are populated (they are explicitly cleared to `None` for an object-frame context) -- this is what makes the first left object-frame activation's `auto_calibrate_cr_bounds=true` calibration succeed instead of failing on a `None` covariance. `_run_arbitration_for_arm` still dispatches to `_run_base_frame_arbitration` (right, unchanged) or `_run_object_frame_arbitration` (left): validates the live anchor (`_validate_live_anchor`), transforms `x_ref`/`q_ref` into the object frame, searches `j*`/confidence there, transforms the selected target back to `base_footprint`, adds a bounded anchor-motion feedforward (`_object_feedforward_linear/_angular`), and blends/integrates in the base frame exactly as before. A large single-tick pose/rotation jump invalidates the cached skill package (`_invalidate_object_relative_skill`) rather than regenerating it. Also fixed the `active_arm` startup gate to strict equality (previously tolerated `active_arm is None`, allowing a brief blending window before the Haption active-arm gate had published anything). |
| `shared_autonomy_arbitrator/launch/arbitrator.launch.py` | Launches exactly ONE node (no `arm`/`both_arms`/`node_name` args any more); which arms it owns is controlled by the `arms` YAML parameter. Exposes `initial_assistance_arm` and `assistance_arm_topic`. The new Option A per-arm frame/safety parameters are YAML-only (see `arbitrator_params.yaml`'s "Option A hybrid-frame" section). |
| `triago_teleop_arms/handover_task_coordinator.py` | Publishes `/handover/assistance_arm` (`std_msgs/String`, TRANSIENT_LOCAL, values `right`/`left`/`none`) at every relevant state transition. **New `LEFT_HANDOVER_PREPARING` state** (inserted between `LEFT_HANDOVER_ARMED` and `LEFT_HANDOVER_ASSISTED`): after publishing `HandoverSkillActivation`, the coordinator waits for a matching `HandoverSkillReady` (same `object_id`/`candidate_id`) from the arbitrator before publishing `assistance_arm = "left"` -- previously this was published immediately after activation, before the arbitrator's object-relative context was actually built. Enforces `preparation_timeout_s` (default 3.0s); a stale/mismatched ready message is rejected. |
| `haption_force_manager`'s `ClutchSharedAutonomyStrategy` | Moved stiffness-scale/authority metadata from shared strategy members into the per-arm `ArmData` struct, each fed by its own per-arm topic subscription -- fixes a cross-arm-contamination bug that would otherwise occur with two contexts (or two processes) publishing concurrently. |
| `prodmp_processing/prodmp_reference_generator_with_arbitrator_phase.py` | `grasp_goal.source == 'held_object'` mode now generalizes and publishes ONE `ProDMPGeneralization(trajectory_frame=TRAJECTORY_FRAME_OBJECT)` at activation (via the base class's `_publish_generalization`, using this class's `_generalization_runtime_context()` override to supply `anchor_id`/`candidate_id`/`anchor_pose`), instead of repeatedly recomputing the world-frame goal and republishing a live-retargeted generalization on every held-object pose update. **`_maybe_retarget_held_object_goal` was removed entirely** (in an earlier pass) -- `_held_object_pose_callback_for_goal` now only caches the live pose (for RViz + the anchor used once at initialization, via `self._anchor_object_position`/`_anchor_object_orientation`). The RViz view can still show an object-relative copy of the plan re-projected onto the live object pose, display-only (`_plan_position_object`, cached in `_build_static_markers`, re-projected in `publish_reference_markers`) -- this never feeds the arbitrator or QP. |
| `prodmp_processing/prodmp_reference_generator.py` | Base class now owns `_publish_generalization`/`_generalization_runtime_context`/generation identity, shared by both the plain (right) and held-object (left) subclasses -- see `triago_shared_autonomy_msgs` row above. `generation_id` is restart-safe: `_next_generation_id()` composites a random 32-bit session prefix (`self._generation_session`, drawn once at `__init__` via `secrets.randbits(32)`) with a 32-bit per-process counter (`self._generation_counter`), instead of a bare counter starting at 0 -- a bare counter would replay a pre-restart identity after this process restarts, which the arbitrator (correctly, per its own dedup contract) would reject as a conflict and permanently block a fresh trajectory until the arbitrator itself was also restarted. |
| `prodmp_processing/extractor_node.py` | Added `allow_synthetic_fallback` / `minimum_real_demonstrations`: with the flag off, an under-populated demo set raises instead of silently training on synthetic data. |
| `prodmp_processing/data_recorder_node.py` | Unchanged. Left-handover demonstrations are recorded with the SAME standard schema/tool as any other arm (`-p arm:=left`) -- see "Training assumption" below for why. |
| `triago_teleop_arms/launch/teleop_arms_sim.launch.py` | Added `left_handover:=true` to launch the second reference-generator instance plus `held_object_tracker` and `handover_task_coordinator` alongside the existing right-arm pipeline (still exactly ONE arbitrator process, always). |

## Training assumption: object is stationary during the demonstrated approach

The left-handover ProDMP is trained the same way as any other single-arm
skill: record the left EE trajectory with the standard
`prodmp_processing/data_recorder_node.py` (`-p arm:=left`), assuming the held
object does not move during the demonstrated approach. This is a deliberate
simplification -- it does **not** require synchronized object-pose columns
in the training data, because the moving-anchor behavior is handled entirely
at **runtime**, not train-time.

Under Option A, this is made explicit as a **runtime object-relative
representation, not object-relative model training**:
`prodmp_reference_generator_with_arbitrator_phase.py`'s `held_object` goal
source generalizes the learned trajectory ONCE, against the held-object pose
observed at activation time, and publishes it as a base-frame-plus-anchor
`ProDMPGeneralization(trajectory_frame=TRAJECTORY_FRAME_OBJECT)` message on
the unified `/prodmp/generalization/left` topic; `shared_autonomy_arbitrator`
is the one that rigidly converts that single generalized trajectory into the
held-object frame and caches it there for the rest of the activation. The ProDMP model
itself (`mu_w`/`sigma_w`/...) is still trained/extracted entirely in the
world frame from stationary-object demonstrations -- `extractor_node.py` and
`prodmp_core.py` are unchanged. A later project could record synchronized
object poses and train the ProDMP directly in object coordinates (the
original handoff's Section 6 preferred design), but that remains outside
this change; see "Explicitly NOT implemented yet" below. Only record with
the object already being held and stationary; start the take once the right
arm is holding the object, before moving it again.

## How to try it (once a left-arm model exists)

```
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    strategy:=haption_clutch mode:=shared world_name:=tutorial \
    arbitrator_arm:=right left_handover:=true
```

This starts exactly ONE `shared_autonomy_arbitrator` process (owning both
arm contexts) plus the right and left `prodmp_reference_generator`
instances, `held_object_tracker`, and `handover_task_coordinator`. The right
arm performs its existing pick/lift skill as before (assisted from startup,
since `handover_task_coordinator` publishes `/handover/assistance_arm =
"right"` immediately). Once it reports `HOLDING` and `held_object_tracker`
confirms a valid pose for the same object, the coordinator activates the
left `prodmp_reference_generator_left` skill, which generalizes its ProDMP
ONCE and publishes a single `ProDMPGeneralization(trajectory_frame=
TRAJECTORY_FRAME_OBJECT)` message on `/prodmp/generalization/left`; the
arbitrator builds/caches the object-relative tables and publishes
`HandoverSkillReady(ready=true)`; ONLY THEN does the coordinator republish
`/handover/assistance_arm = "left"` (state `LEFT_HANDOVER_PREPARING` ->
`LEFT_HANDOVER_ASSISTED`). The single arbitrator then blends the LEFT
context only once the operator ALSO switches `virtuose/active_arm` to left.
Moving the right arm afterward moves the left goal coherently WITHOUT any
further ProDMP generalization on this node's side -- the arbitrator handles
it entirely via the per-tick object<->base transform in
`_run_object_frame_arbitration`.

## Explicitly NOT implemented yet (follow-up work)

Option A resolved several items that were previously open in the earlier
online-retargeting fallback (anchor-motion feedforward, object-relative
phase estimation for the left arm). What remains open:

1. **No real left-handover demonstrations exist.** `allow_synthetic_fallback`
   defaults to `true` at the shared-params level; the documented
   `prodmp_offline_extractor_left` reference block in
   `prodmp_processing/config/prodmp_params.yaml` sets it to `false`, but it
   still needs an actual recorded demo set (standard `data_recorder_node.py`,
   `-p arm:=left`, object stationary during each take -- see "Training
   assumption" above) before extraction will succeed.
2. **The ProDMP MODEL is still trained in the world frame.** Option A gives a
   RUNTIME object-relative *representation* of one generalized trajectory
   (rigidly converted into the held-object frame once per activation and
   cached), not object-relative TRAINING. `extractor_node.py` and
   `prodmp_core.py` were not changed to fit `T_obj_left(t)` directly from
   synchronized object-pose demonstration data (the original handoff's
   Section 6 preferred design) -- that remains a separate, larger follow-up
   if the giver's motion during recorded demos ever needs to be
   non-negligible.
3. **Anchor-motion feedforward exists but is not yet validated on real
   hardware/demos.** `_object_feedforward_linear`/`_object_feedforward_angular`
   in `arbitrator_node.py` now consume `held_object_tracker`'s filtered
   `held_object_twist` (clipped by `max_object_feedforward_linear/angular_*`,
   toggled by `object_feedforward_enabled`), but the feedforward
   gains/limits are simulation-only defaults and have not been tuned against
   a real moving handover.
4. **No explicit candidate-invalidation/reselection policy.** The locked
   lateral candidate never changes once `handover_task_coordinator` selects
   it at activation, but there is still no logic to detect when a candidate
   has become geometrically infeasible (e.g. the object rotated far enough
   that the locked lateral face now points away from the receiver) and
   deliberately reselect. Note this is DIFFERENT from the large-jump
   invalidation the arbitrator now does (`_invalidate_object_relative_skill`)
   -- that guards against tracking discontinuities, not against a
   geometrically-stale-but-continuously-tracked candidate.
5. **No dedicated left-placement skill.** Per the original handoff's
   non-goals, this was intentionally not attempted, and Option A's brief
   repeats the same non-goal.
6. **The readiness-handshake preparation window is untested under real
   network/scheduling jitter.** `preparation_timeout_s` (default 3.0s) is a
   simulation-only default; it has not been validated against real-world
   ROS graph startup latency between the left reference generator, the
   arbitrator, and the coordinator.

## Key tunables to revisit once real data exists

- `arbitrator_params.yaml`'s Option A safety parameters:
  `object_pose_timeout_s`/`object_twist_timeout_s`,
  `max_object_pose_jump_m`/`max_object_rotation_jump_rad`,
  `max_trackable_object_linear/angular_speed_*`, and
  `max_object_feedforward_linear/angular_*` -- all simulation-only defaults,
  not validated against real handover motion/tracking noise.
- `handover_task_coordinator`'s `preparation_timeout_s` (default 3.0s) --
  see item 6 above.
- `handover_task_coordinator`'s `object_half_extents_m` -- currently a
  configured constant rather than a live registry lookup (by design, to avoid
  a Gazebo/SDF dependency in the coordinator -- see its module docstring).
- `held_object_tracker`'s `held_object_timeout_s` and `twist_filter_cutoff_hz`.
- The `grasp_goal.retarget_translation_threshold_m`/`retarget_rotation_threshold_rad`/
  `retarget_max_rate_hz` parameters in `prodmp_processing/config/
  prodmp_params.yaml`'s left section are now DEPRECATED/OBSOLETE (Option A
  removed the live-regeneralization control path they used to rate-limit);
  they are kept declared only so an existing override does not fail to load.
