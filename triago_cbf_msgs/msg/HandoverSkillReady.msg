# HandoverSkillReady.msg
#
# Deterministic readiness handshake for the Option A hybrid-frame
# shared-autonomy architecture (Implementation brief: Option A hybrid-frame
# shared autonomy, Section 9). Published by shared_autonomy_arbitrator once
# it has successfully built and cached a left ArmContext's object-relative
# trajectory tables from an ObjectRelativeProDMPInit message, and consumed by
# triago_teleop_arms/handover_task_coordinator.py to gate the
# LEFT_HANDOVER_PREPARING -> LEFT_HANDOVER_ASSISTED transition.
#
# Without this handshake, the coordinator would publish
# /handover/assistance_arm = "left" immediately after activation, before the
# arbitrator's left context is actually ready -- safe only because the
# arbitrator falls back to pass-through while tables are unavailable, but
# the task-lifecycle state would claim "assisted" before it is true. This
# message closes that gap explicitly (see the brief's recommended flow:
# right HOLDING -> candidate selected -> activation published ->
# LEFT_HANDOVER_PREPARING/assistance_arm=none -> ObjectRelativeProDMPInit ->
# arbitrator builds/caches tables -> THIS message -> coordinator verifies
# object_id + candidate_id -> LEFT_HANDOVER_ASSISTED/assistance_arm=left).
#
# The coordinator must NEVER accept a readiness message for an object_id or
# candidate_id older than the one it is currently waiting on (stale-message
# guard against out-of-order delivery across a skill re-activation).

std_msgs/Header header

# Which arm this readiness report is for. Always "left" for the current
# architecture.
string arm

# Object/candidate identifiers this readiness corresponds to -- must match
# the ObjectRelativeProDMPInit the arbitrator built its tables from, and in
# turn the HandoverSkillActivation the coordinator is currently waiting on.
string object_id
uint32 candidate_id

# True once the arbitrator's left ArmContext trajectory tables (mu_t_object,
# sigma_t_object, and orientation equivalents if present) have been built
# and are ready for object-frame arbitration. False is published on skill
# deactivation/invalidation so a stale "ready" latch cannot be misread by a
# late-joining coordinator.
bool ready
