# ProDMPGeneralization.msg
#
# Unified ProDMP generalization specification (triago-unified-prodmp-
# generalization-migration-handoff, Section 4.3). Both the right (base-frame)
# and left (object-frame) ProDMP reference generators publish this SAME typed
# message on /prodmp/generalization/<arm>; the single shared_autonomy_
# arbitrator process subscribes to it with ONE subscription type and ONE
# validated callback for every arm (see arbitrator_node.py's
# _generalization_callback), branching internally on trajectory_frame to
# either rebuild base-frame tables (right) or convert-and-cache object-frame
# tables (left).
#
# This message carries a GENERALIZATION SPECIFICATION, not the reconstructed
# trajectory arrays themselves: the arbitrator reconstructs mu(s)/Sigma(s)
# from these fields plus the SAME per-arm .npz model it already loads (see
# _reconstruct_generalized_tables), exactly as the previous
# Float64MultiArray (right) / ObjectRelativeProDMPInit (left) contracts did.
#
# This message REPLACES BOTH of the following (removed from the active
# control graph after this migration):
#   * std_msgs/Float64MultiArray on /prodmp/generalization/<arm> (the
#     previous untyped right-arm broadcast).
#   * triago_cbf_msgs/ObjectRelativeProDMPInit on
#     /prodmp/object_relative_init/left (the previous left-only typed
#     initialization contract, now deleted from triago_cbf_msgs).
#
# Publish with a TRANSIENT_LOCAL publisher (matching both previous
# contracts) so a restarted arbitrator still receives the last generalization
# for each arm instead of staying uninitialized until the next broadcast.

# Frame of start_position, goal_position and anchor_pose below. For the
# current stack this MUST be "base_footprint" -- both generators resolve
# these fields in the robot's base frame regardless of trajectory_frame.
std_msgs/Header header

# Requested frame in which the ARBITRATOR stores and evaluates the
# reconstructed trajectory. This is NOT the coordinate frame of the
# start/goal fields above (header.frame_id defines those) -- it is an
# instruction to the arbitrator about which ArmContext representation to
# populate (see arbitrator_node.py's ArmContext.trajectory_frame).
uint8 TRAJECTORY_FRAME_BASE=0
uint8 TRAJECTORY_FRAME_OBJECT=1

# Which arm this generalization is for.
string arm

# Diagnostic skill identifier (e.g. "right_pick_top_down",
# "left_handover_lateral_approach"). Not used for control decisions; purely
# for logging/diagnostics clarity.
string skill_name

# Monotonically increasing per-arm generalization identity (see Section
# 6.6): the arbitrator's dedup/staleness logic keys on
# (arm, generation_id, header.stamp) instead of a floating-point allclose
# comparison over start/goal. Increment on every FRESH generalization
# (right: every EE-anchored (re)initialization; left: every skill
# activation). A duplicate identical (arm, generation_id) redelivery (e.g. a
# restarted arbitrator re-receiving the TRANSIENT_LOCAL latch) is ignored; a
# repeated generation_id with DIFFERENT content is a conflict and must be
# rejected/logged as an error, never silently accepted.
uint64 generation_id

# Which trajectory-frame representation the arbitrator should build/cache
# for THIS generalization. Right generators must always publish
# TRAJECTORY_FRAME_BASE; the left held_object-mode generator must always
# publish TRAJECTORY_FRAME_OBJECT. The arbitrator's expected_trajectory_
# frame_by_arm (deployment-level YAML expectation) rejects a mismatch rather
# than silently reinterpreting it.
uint8 trajectory_frame

# Common generalization inputs (identical semantics to the fields
# previously carried by Float64MultiArray/ObjectRelativeProDMPInit).
# goal_orientation_rotvec is expressed relative to the loaded model's
# q0_nom, preserving the existing orientation-DMP contract -- deliberately
# NOT redesigned as a quaternion in this migration (see the migration
# handoff's Section 4.4/17 rationale: changing this representation would
# subtly change orientation semantics; a future interface version can
# redesign it deliberately).
float64[3] start_position
float64[3] goal_position
float64[3] goal_orientation_rotvec
float64 tau
bool has_orientation

# False for a fresh skill (re)initialization -- the default, which resets
# the arbitrator's x_ref/q_ref/j_prev/alpha/M_Da for that arm's context.
# True only for an intentional new trajectory version that must PRESERVE
# arbitration state across the update. Note: a duplicate TRANSIENT_LOCAL
# redelivery of the SAME generation_id is ignored independently of this
# flag (see generation_id's dedup rule above) -- preserve_arbitration_state
# only matters when generation_id actually changes.
bool preserve_arbitration_state

# --- Object-frame fields: REQUIRED only when trajectory_frame ==
# TRAJECTORY_FRAME_OBJECT (validated by the arbitrator before installing
# object-frame tables; a base-frame generalization must leave these at
# their zero/empty defaults, which the arbitrator does not read). ---------
# anchor_id: the held object's identifier (matches held_object_tracker's
#     /handover/held_object_id and GraspStateUpdate.object_id).
# candidate_id: the locked lateral-grasp candidate identifier this
#     generalization was resolved against (matches
#     HandoverSkillActivation.candidate_id); the arbitrator rejects a
#     mismatch against the currently active skill's candidate_id.
# anchor_pose: the EXACT held-object pose (in header.frame_id) the
#     generator used to resolve start_position/goal_position above -- the
#     p_anchor/R_anchor the arbitrator uses to rotate the reconstructed
#     base-frame distribution into the object frame:
#         mu_object = R_anchor^T @ (mu_base - p_anchor)
#         sigma_object[j] = R_anchor^T @ sigma_base[j] @ R_anchor
string anchor_id
uint32 candidate_id
geometry_msgs/Pose anchor_pose
