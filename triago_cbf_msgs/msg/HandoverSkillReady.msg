# HandoverSkillReady.msg
#
# Readiness of the receiver arm's handover skill. Published by
# shared_autonomy_arbitrator once it has built the receiver's object-frame
# trajectory from the ProDMPGeneralization of the active skill, and consumed
# by triago_teleop_arms/handover_task_coordinator.py, which switches from
# LEFT_HANDOVER_PREPARING to LEFT_HANDOVER_ASSISTED only after it. Until then
# assistance_arm stays "none" (the arbitrator would pass the operator's
# command through while it has no trajectory).
#
# The coordinator must never accept a readiness message for an object_id or
# candidate_id older than the one it is waiting on (out-of-order delivery
# across a skill re-activation).

std_msgs/Header header

# The receiver arm this report is for.
string arm

# The object and grasp candidate of the ProDMPGeneralization the arbitrator
# built its trajectory from; they must match the HandoverSkillActivation the
# coordinator is waiting on.
string object_id
uint32 candidate_id

# True once the arbitrator's object-frame trajectory (mean and covariance,
# and orientation if the model has it) is built. False is published when the
# skill is deactivated, so a late-joining coordinator cannot read a stale
# "ready".
bool ready
