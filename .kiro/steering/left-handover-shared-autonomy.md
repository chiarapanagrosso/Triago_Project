---
inclusion: manual
---

# Left-arm handover shared-autonomy extension

Status: implemented on `feature/haption-force-manager`, at the **intermediate
online-retargeting fallback** level described in the implementation handoff
(Section 7), not yet the fully object-relative ProDMP design (Section 6).
The runtime architecture has since been consolidated per the
single-arbitrator-dual-arm-shared-autonomy handoff: ONE
`shared_autonomy_arbitrator` process now owns both arm contexts (see the
table below), instead of the earlier two-process design. This note is the
map for anyone continuing the work: what exists, how it is wired, and what
is explicitly deferred.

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
| `shared_autonomy_arbitrator/arbitrator_node.py` | **Refactored (single-arbitrator-dual-arm-shared-autonomy handoff) into ONE process owning two `ArmContext` objects** (model, generalized trajectory tables, arbitration state), replacing the earlier two-process design. Fixed pass-through-before-ready ordering (an arm with no active skill yet must still get a QP command path). Added `preserve_state` to the goal-generalization broadcast so a live retarget of a moving anchor does not reset `x_ref`/`j*`/alpha every update. Publishes per-arm guidance-stiffness/alpha/j_star diagnostics (`/arbitrator/<arm>/...`) plus legacy unqualified mirrors of whichever arm is currently blending. Blending for an arm runs only when `task_assistance_arm` (from `/handover/assistance_arm`) AND `virtuose/active_arm` both equal that arm; every other arm/tick is pass-through. |
| `shared_autonomy_arbitrator/launch/arbitrator.launch.py` | Launches exactly ONE node (no `arm`/`both_arms`/`node_name` args any more); which arms it owns is controlled by the `arms` YAML parameter. Exposes `initial_assistance_arm` and `assistance_arm_topic`. |
| `triago_teleop_arms/handover_task_coordinator.py` | Also publishes `/handover/assistance_arm` (`std_msgs/String`, TRANSIENT_LOCAL, values `right`/`left`/`none`) at every relevant state transition -- the task-lifecycle source of truth the single arbitrator reads to decide which arm may receive blending. |
| `haption_force_manager`'s `ClutchSharedAutonomyStrategy` | Moved stiffness-scale/authority metadata from shared strategy members into the per-arm `ArmData` struct, each fed by its own per-arm topic subscription -- fixes a cross-arm-contamination bug that would otherwise occur with two contexts (or two processes) publishing concurrently. |
| `prodmp_processing/prodmp_reference_generator_with_arbitrator_phase.py` | Added `grasp_goal.source == 'held_object'` mode: stays uninitialized until an explicit `HandoverSkillActivation` arrives, then composes the world-frame goal as `T_base_object_live * T_object_pregrasp` every tick the object moves beyond a configurable threshold, republishing the generalization with `preserve_state=True` and **without** resetting the DMP's own phase/position/velocity state. |
| `prodmp_processing/extractor_node.py` | Added `allow_synthetic_fallback` / `minimum_real_demonstrations`: with the flag off, an under-populated demo set raises instead of silently training on synthetic data. |
| `prodmp_processing/data_recorder_node.py` | Unchanged. Left-handover demonstrations are recorded with the SAME standard schema/tool as any other arm (`-p arm:=left`) -- see "Training assumption" below for why. |
| `triago_teleop_arms/launch/teleop_arms_sim.launch.py` | Added `left_handover:=true` to launch the second arbitrator/generator instances plus `held_object_tracker` and `handover_task_coordinator` alongside the existing right-arm pipeline. |

## Training assumption: object is stationary during the demonstrated approach

The left-handover ProDMP is trained the same way as any other single-arm
skill: record the left EE trajectory with the standard
`prodmp_processing/data_recorder_node.py` (`-p arm:=left`), assuming the held
object does not move during the demonstrated approach. This is a deliberate
simplification -- it does **not** require synchronized object-pose columns
in the training data, because the moving-anchor behavior is handled entirely
at **runtime**, not train-time: `prodmp_reference_generator_with_arbitrator_
phase.py`'s `held_object` goal source retargets the learned trajectory's
*goal* from the live held-object pose every tick (Section 7's fallback), it
does not need the object's pose to have been recorded during training. Only
record with the object already being held and stationary; start the take
once the right arm is holding the object, before moving it again.

## How to try it (once a left-arm model exists)

```
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
    strategy:=haption_clutch mode:=shared world_name:=handover \
    arbitrator_arm:=right left_handover:=true
```

This starts exactly ONE `shared_autonomy_arbitrator` process (owning both
arm contexts) plus the right and left `prodmp_reference_generator`
instances, `held_object_tracker`, and `handover_task_coordinator`. The right
arm performs its existing pick/lift skill as before (assisted from startup,
since `handover_task_coordinator` publishes `/handover/assistance_arm =
"right"` immediately). Once it reports `HOLDING` and `held_object_tracker`
confirms a valid pose for the same object, the coordinator activates the
left `prodmp_reference_generator_left` skill AND republishes
`/handover/assistance_arm = "left"`; the single arbitrator then blends the
LEFT context only once the operator ALSO switches `virtuose/active_arm` to
left. Moving the right arm afterward should move the left goal with it.

## Explicitly NOT implemented yet (follow-up work)

These are called out in the handoff as the **preferred, target architecture**
(Section 6) versus the intermediate fallback (Section 7) that is actually
implemented here. Anyone picking this up next should read the handoff's
Sections 6-9 in full before starting:

1. **No real left-handover demonstrations exist.** `allow_synthetic_fallback`
   defaults to `true` at the shared-params level; the documented
   `prodmp_offline_extractor_left` reference block in
   `prodmp_processing/config/prodmp_params.yaml` sets it to `false`, but it
   still needs an actual recorded demo set (standard `data_recorder_node.py`,
   `-p arm:=left`, object stationary during each take -- see "Training
   assumption" above) before extraction will succeed.
2. **The learned trajectory is NOT object-relative.** This implementation
   retargets the world-frame ProDMP *goal* from the live object pose
   (Section 7's fallback), but the learned trajectory *shape* itself is
   still trained/rolled out in the world frame via the existing
   `spatial_scaling`/`rollout` machinery. The preferred design (Section 6)
   trains `T_obj_left(t)` directly and evaluates phase in the object frame,
   which is invariant to the giver's motion in a way a goal-only retarget is
   not for large motions. `extractor_node.py` and `prodmp_core.py` were not
   changed to support object-relative training.
3. **No anchor-motion feedforward in the arbitrator's velocity law.** Section
   6.5's `v_ref_base = v_anchor_base + R_base_obj * v_relative_obj` bounded
   feedforward term is not implemented; `held_object_tracker.py` already
   publishes a filtered `held_object_twist`, but nothing consumes it yet for
   blending. Without it, the left assistive spring only ever chases the
   *current* retargeted goal position -- it does not anticipate/track the
   giver's ongoing velocity, so it will lag a continuously-moving anchor more
   than the preferred design would.
4. **No explicit candidate-invalidation/reselection policy.** The locked
   lateral candidate never changes once `handover_task_coordinator` selects
   it at activation (matching the handoff's stability requirement), but there
   is also no logic to detect when a candidate has become geometrically
   infeasible (e.g. the object rotated far enough that the locked lateral
   face now points away from the receiver) and deliberately reselect. This
   is called out in the handoff (Section 9.1) as something to add "only when
   the candidate becomes invalid according to an explicit safety/reachability
   policy" -- that policy does not exist yet.
5. **Phase estimation is not object-relative.** The arbitrator's
   nearest-point search (`_find_nearest_point`) still operates in the base
   frame. Section 6.2's object-relative phase estimation
   (`T_obj_left_actual = inverse(T_base_obj_live) * T_base_left_actual`) would
   prevent apparent phase jumps caused purely by the right arm translating
   the target; this has not been implemented, so a large/fast retarget could
   still perturb `j*` in the current implementation (mitigated only by the
   configurable retarget thresholds and `preserve_state`, not eliminated).
6. **No dedicated left-placement skill.** Per the handoff's non-goals, this
   was intentionally not attempted.

## Key tunables to revisit once real data exists

- `prodmp_reference_generator_left`'s `grasp_goal.retarget_translation_threshold_m`
  / `retarget_rotation_threshold_rad` / `retarget_max_rate_hz`
  (`prodmp_processing/config/prodmp_params.yaml`) -- explicitly called out in
  the handoff as needing empirical tuning, not final control constants.
- `handover_task_coordinator`'s `object_half_extents_m` -- currently a
  configured constant rather than a live registry lookup (by design, to avoid
  a Gazebo/SDF dependency in the coordinator -- see its module docstring).
- `held_object_tracker`'s `held_object_timeout_s` and `twist_filter_cutoff_hz`.
