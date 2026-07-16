# ObjectRelativeProDMPInit.msg
#
# Typed, one-shot initialization message for the Option A hybrid-frame
# shared-autonomy architecture (Implementation brief: Option A hybrid-frame
# shared autonomy, Section 3). Published EXACTLY ONCE per left-handover skill
# activation by the left ProDMP reference generator
# (prodmp_processing/prodmp_reference_generator_with_arbitrator_phase.py,
# grasp_goal.source == 'held_object'), and consumed EXACTLY ONCE by
# shared_autonomy_arbitrator to build that skill's object-relative trajectory
# tables (arbitrator_node.py's _object_relative_init_callback).
#
# This intentionally replaces the untyped Float64MultiArray generalization
# broadcast for the LEFT arm only (the right arm's base-frame generalization
# still uses /prodmp/generalization/right, unchanged). Held-object pose
# updates after this message must NEVER trigger another
# ObjectRelativeProDMPInit for the SAME activation -- see
# grasp_goal.publish_live_regeneralization (removed/deprecated) and the
# brief's Section 4.2 "Remove the live-regeneralization control path".
#
# Published with a TRANSIENT_LOCAL publisher so a restarted arbitrator
# process still receives the currently active left initialization instead of
# staying uninitialized until the next skill activation.

std_msgs/Header header   # header.frame_id MUST be "base_footprint"

# Which arm this initialization is for. Always "left" for the current
# architecture (Option A only hybrid-frames the left/handover-approach
# skill; the right arm's pick trajectory remains base-frame).
string arm

# Target object identifier (matches held_object_tracker's
# /handover/held_object_id and GraspStateUpdate.object_id).
string object_id

# Opaque identifier of the locked lateral-grasp candidate this
# initialization was generated for (matches
# HandoverSkillActivation.candidate_id). The arbitrator must reject an
# ObjectRelativeProDMPInit whose candidate_id does not match the currently
# active skill's candidate_id (stale/out-of-order message guard).
uint32 candidate_id

# Exact held-object pose used by the generator when it resolved the
# base-frame start/goal below. This is the anchor pose the arbitrator uses
# to convert the base-frame trajectory into the object frame:
#   mu_object = R_anchor^T @ (mu_base - p_anchor)
# where p_anchor = object_pose_at_generation.position and
# R_anchor = Rotation.from_quat(object_pose_at_generation.orientation).
geometry_msgs/Pose object_pose_at_generation

# Base-frame generalization inputs (identical semantics to the existing
# Float64MultiArray generalization layout used for the right arm, but typed
# and named explicitly instead of packed into a flat float array).
float64[3] start_position_base
float64[3] goal_position_base
float64[3] goal_orientation_rotvec
float64 tau
bool has_orientation

# False for a fresh activation. True only if this exact initialization is
# being republished idempotently (e.g. a late-joining/restarted arbitrator
# re-receiving the TRANSIENT_LOCAL latch) -- the arbitrator must NOT treat a
# preserve_state=true redelivery as a new skill activation (no re-seeding of
# x_ref/j_prev/alpha for an already-initialized left context).
bool preserve_state
