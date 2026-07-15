# HandoverSkillActivation.msg
#
# Explicit activation/deactivation contract for a shared-autonomy handover
# "approach" skill on the RECEIVER arm, published by
# triago_teleop_arms/handover_task_coordinator.py and consumed by the
# receiver's ProDMP reference generator
# (prodmp_processing/prodmp_reference_generator_with_arbitrator_phase.py,
# grasp_goal.source == 'held_object' mode).
#
# This message intentionally carries an IMMUTABLE skill context (object id,
# giver/receiver arm, and the locked lateral-grasp candidate transform
# relative to the held object) rather than relying on a coordinator ever
# re-publishing a different candidate mid-skill. The receiving generator
# must lock candidate_object_to_pregrasp for the lifetime of one activation
# (see the handoff's "Candidate identity must remain stable" requirement)
# and only replace it on the NEXT activation (active=true) message.
#
# Publish policy:
#   active=true  : (re)arm the skill with this exact context. A new
#                   active=true message with the SAME object_id and
#                   giver_arm/receiver_arm as the currently active skill is a
#                   no-op for consumers that are already active with that
#                   context (idempotent latch, dedup on receipt).
#   active=false : deactivate/reset the skill (transfer complete, abort, or
#                   task reset). Consumers must stop treating any previously
#                   received candidate/context as valid and must not let a
#                   stale/latched message reactivate assistance implicitly.
#
# Published with TRANSIENT_LOCAL durability so a late-joining generator still
# receives the latest activation state.

std_msgs/Header header

# Human-readable skill identifier, e.g. "left_handover_lateral_approach".
string skill_name

# Target object identifier (matches GraspStateUpdate.object_id / the grasp
# registry key).
string object_id

# Arm currently holding (giving) the object, e.g. "right".
string giver_arm

# Arm this skill drives (the receiver), e.g. "left".
string receiver_arm

# True to (re)arm the skill with this context; false to deactivate/reset.
bool active

# Opaque identifier of the locked lateral-grasp candidate (from
# DiscreteBoxGraspSolver / the continuous grasp manifold). Consumers must NOT
# reselect a different candidate while active=true persists for this
# object_id/giver_arm/receiver_arm triple.
uint32 candidate_id

# Locked transform from the held-object frame to the selected pregrasp pose:
#   T_base_goal(t) = T_base_object_live(t) * candidate_object_to_pregrasp
# Captured once at activation time and held fixed for the skill's lifetime.
geometry_msgs/Transform candidate_object_to_pregrasp

# Receiver arm's measured end-effector pose at the moment of activation
# (informational / for logging and reproducibility only; the generator
# anchors its own DMP start pose independently from live EE feedback).
geometry_msgs/Pose initial_receiver_pose
