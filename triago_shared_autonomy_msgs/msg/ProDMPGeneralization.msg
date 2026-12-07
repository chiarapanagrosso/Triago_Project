# ProDMPGeneralization.msg
#
# Which learned trajectory the arbitrator follows for one arm. Both the
# base-frame (pick) and the object-frame (handover receiver) ProDMP reference
# generators publish this message on /prodmp/generalization/<arm>; the single
# shared_autonomy_arbitrator process reads it with one callback for every arm
# (arbitrator_node.py, _generalization_callback), branching on
# trajectory_frame.
#
# This message carries a GENERALIZATION SPECIFICATION, not the reconstructed
# trajectory arrays themselves: the arbitrator reconstructs mu(s)/Sigma(s)
# from these fields plus the SAME per-arm .npz model it already loads (see
# _reconstruct_generalized_tables).
#
# Publish with a TRANSIENT_LOCAL publisher so a restarted arbitrator still
# receives the last generalization for each arm instead of staying
# uninitialized until the next broadcast.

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

# Monotonically increasing per-arm generalization identity: the arbitrator's
# dedup/staleness logic keys on (arm, generation_id, header.stamp) instead of
# comparing start/goal values. Increment on every FRESH generalization
# (base frame: every EE-anchored (re)initialization; object frame: every
# skill activation). A repeated generation_id with the SAME header.stamp
# (e.g. a restarted arbitrator re-receiving the TRANSIENT_LOCAL latch) is
# ignored; a repeated generation_id with a DIFFERENT header.stamp is a
# conflict and is rejected and logged as an error.
uint64 generation_id

# Which trajectory-frame representation the arbitrator should build/cache
# for THIS generalization. The pick generator always publishes
# TRAJECTORY_FRAME_BASE; the held_object-mode receiver generator always
# publishes TRAJECTORY_FRAME_OBJECT. The arbitrator's
# expected_trajectory_frame_by_arm (deployment-level YAML expectation)
# rejects a mismatch rather than silently reinterpreting it.
uint8 trajectory_frame

# Generalization inputs. goal_orientation_rotvec is a rotation vector
# relative to the loaded model's q0_nom, not a quaternion.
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
#     HandoverSkillActivation.candidate_id); the arbitrator stores it and
#     reports it back in HandoverSkillReady.
# anchor_pose: the EXACT held-object pose (in header.frame_id) the
#     generator used to resolve start_position/goal_position above -- the
#     p_anchor/R_anchor the arbitrator uses to rotate the reconstructed
#     base-frame distribution into the object frame:
#         mu_object = R_anchor^T @ (mu_base - p_anchor)
#         sigma_object[j] = R_anchor^T @ sigma_base[j] @ R_anchor
string anchor_id
uint32 candidate_id
geometry_msgs/Pose anchor_pose
