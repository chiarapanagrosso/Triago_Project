#!/usr/bin/env python3

"""
handover_task_coordinator.py

ROS 2 node implementing the bimanual handover task/skill-lifecycle
coordinator described in the left-arm handover shared-autonomy handoff
(Sections 3, 4, 12.1, 13.1). It OWNS the task-phase state machine and the
left handover skill's activate/deactivate lifecycle; it does NOT publish QP
targets, does NOT duplicate the grasp transfer logic (owned by
grasp_module_manager.py), and does NOT compute Haption force (owned by
haption_force_manager).

--------------------------------------------------------------------------
STATE MACHINE (Option A hybrid-frame brief, Section 9/12; extends the
original left-arm handover shared-autonomy handoff's Section 4)
--------------------------------------------------------------------------
RESET -> RIGHT_PICK_ASSISTED -> RIGHT_GRASP_TRANSACTION -> WAIT_RIGHT_LIFT_COMPLETE
      -> LEFT_HANDOVER_ARMED -> LEFT_HANDOVER_PREPARING -> LEFT_HANDOVER_ASSISTED
      -> LEFT_GRASP_TRANSACTION -> LEFT_HOLDING_OBJECT -> LEFT_PLACE / DONE
Any state -> ABORT/RESET on object loss, grasp error, or explicit task reset.

LEFT_HANDOVER_PREPARING is a DETERMINISTIC READINESS HANDSHAKE (Option A
brief, Section 9), inserted between activation and assistance: this
coordinator previously published assistance_arm = receiver_arm immediately
after publishing the HandoverSkillActivation, which is safe only because the
arbitrator falls back to pass-through while its trajectory tables are
unavailable -- but the task-lifecycle state would claim "assisted" before
the arbitrator's object-relative context was actually ready. Now:
  activation published -> state = LEFT_HANDOVER_PREPARING, assistance_arm
      stays 'none'
  -> the left ProDMP reference generator publishes a triago_shared_autonomy_msgs/
     ProDMPGeneralization (trajectory_frame=TRAJECTORY_FRAME_OBJECT) on
     /prodmp/generalization/left
  -> the arbitrator builds/caches its object-relative tables and publishes
     HandoverSkillReady(ready=true) for the matching object_id/candidate_id
  -> ONLY THEN: state = LEFT_HANDOVER_ASSISTED, assistance_arm = receiver_arm
A HandoverSkillReady for an object_id/candidate_id OLDER than the one this
coordinator is currently waiting on is rejected (stale-message guard against
out-of-order delivery across a skill re-activation). If no matching ready
message arrives within preparation_timeout_s, the activation is abandoned
(see _check_preparation_timeout).

This node only tracks the states relevant to gating the LEFT skill's
activation and deactivation; it does not attempt to model or verify the
right arm's PREGRASP/GRASP_ALIGN/FINAL_APPROACH/CLOSE internal sub-states
(those remain entirely owned by grasp_module_manager.py). It listens for:
  * right arm: ATTACHED (recorded, does NOT activate the left skill) then
    HOLDING (activation gate -- the LIFT stage has completed).
  * left arm: APPROACHING (grasp ownership boundary -- the left grasp
    transaction has begun; the left shared-autonomy skill yields).
  * left arm: ATTACHED (the object has been transferred) -> disable the left
    skill and switch to LEFT_HOLDING_OBJECT.
  * either arm: ERROR-equivalent (grasp module publishes IDLE with
    object_id=='' after an abort/retreat -- the module has no explicit ERROR
    GraspStateUpdate phase, so IDLE-after-having-been-active is treated as an
    abort) -> disable all assistance and go to ABORT/RESET.

--------------------------------------------------------------------------
ACTIVATION GATE (handoff Section 4.1/4.2, 13.1)
--------------------------------------------------------------------------
Activation requires ALL of:
  1. right arm published HOLDING for object_id == target_object_id (or any
     object id if target_object_id is left empty, i.e. "track whatever the
     right arm is holding").
  2. held_object_tracker reports the SAME object_id as valid.
If (2) is not yet true when (1) arrives, activation is deferred (not
aborted) and retried on every held_object_valid update while the pending
HOLDING context remains fresh (see _try_activate_left_skill).

--------------------------------------------------------------------------
CANDIDATE SELECTION (handoff Section 9)
--------------------------------------------------------------------------
This coordinator does NOT run the grasp solver itself (that geometry lives
in triago_teleop_arms.grasp_module_manager.DiscreteBoxGraspSolver and is
reused here to guarantee the learned-reference layer and the grasp manager
agree on the same candidate geometry). The candidate is selected and locked
ONCE at activation time using the held object's live pose and the left arm's
current EE pose, then published as an immutable field of
HandoverSkillActivation -- consumers (the left ProDMP reference generator)
must not reselect a different candidate while this activation persists.

--------------------------------------------------------------------------
PUBLISHED CONTRACT
--------------------------------------------------------------------------
  * handover/left_skill_command (HandoverSkillActivation, TRANSIENT_LOCAL) --
    the explicit activate/deactivate contract for the left handover skill.
  * /handover/assistance_arm (std_msgs/String, TRANSIENT_LOCAL) -- the
    task-lifecycle assistance selector consumed by the single
    shared_autonomy_arbitrator process (single-arbitrator-dual-arm-shared-
    autonomy handoff, Sections 1, 4.3, 6.4). Values: "right", "left", "none".
    This makes task ownership of shared-autonomy assistance OBSERVABLE and
    removes any hidden coupling between the arbitrator and this
    coordinator's internal state -- the arbitrator only ever reads this
    topic (plus the device-independent active-arm runtime gate) to decide which arm,
    if any, may receive blending on a given tick. This coordinator NEVER
    infers the assistance arm from /teleop/active_arm: the operator may
    switch to the left arm before the left handover skill is ready, in
    which case the left target must remain pure pass-through until this
    coordinator explicitly publishes "left" here -- which, under the
    LEFT_HANDOVER_PREPARING handshake above, only happens after a matching
    HandoverSkillReady is received, not merely after activation.

--------------------------------------------------------------------------
SUBSCRIBED CONTRACT (in addition to grasp_state/held_object_*/qp_state)
--------------------------------------------------------------------------
  * /handover/left_skill_ready (HandoverSkillReady, TRANSIENT_LOCAL) -- the
    arbitrator's readiness handshake (see the LEFT_HANDOVER_PREPARING
    section above). Only consulted while in LEFT_HANDOVER_PREPARING for the
    object_id/candidate_id THIS coordinator's own activation published; any
    other combination is ignored.
"""

from __future__ import annotations

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Transform
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool, String
from triago_cbf_msgs.msg import (
    GraspStateUpdate, HandoverSkillActivation, HandoverSkillReady)
from triago_qp_msgs.msg import QpState

from triago_teleop_arms.grasp_module_manager import DiscreteBoxGraspSolver


class HandoverTaskCoordinator(Node):

    RESET = 'RESET'
    RIGHT_PICK_ASSISTED = 'RIGHT_PICK_ASSISTED'
    RIGHT_GRASP_TRANSACTION = 'RIGHT_GRASP_TRANSACTION'
    WAIT_RIGHT_LIFT_COMPLETE = 'WAIT_RIGHT_LIFT_COMPLETE'
    LEFT_HANDOVER_ARMED = 'LEFT_HANDOVER_ARMED'
    # Option A hybrid-frame brief, Section 9: inserted between activation and
    # assistance. The skill has been activated (HandoverSkillActivation
    # published) but the arbitrator has not yet confirmed (via
    # HandoverSkillReady) that its object-relative trajectory tables are
    # built. assistance_arm remains 'none' throughout this state.
    LEFT_HANDOVER_PREPARING = 'LEFT_HANDOVER_PREPARING'
    LEFT_HANDOVER_ASSISTED = 'LEFT_HANDOVER_ASSISTED'
    LEFT_GRASP_TRANSACTION = 'LEFT_GRASP_TRANSACTION'
    LEFT_HOLDING_OBJECT = 'LEFT_HOLDING_OBJECT'
    ABORT = 'ABORT'

    def __init__(self):
        super().__init__('handover_task_coordinator')

        self.declare_parameter('grasp_state_topic', '/grasp_module/grasp_state')
        self.declare_parameter('held_object_valid_topic', '/handover/held_object_valid')
        self.declare_parameter('held_object_id_topic', '/handover/held_object_id')
        self.declare_parameter('held_object_pose_topic', '/handover/held_object_pose')
        self.declare_parameter('skill_command_topic', 'handover/left_skill_command')
        self.declare_parameter('assistance_arm_topic', '/handover/assistance_arm')
        # Readiness handshake (Option A hybrid-frame brief, Section 9):
        # published by the arbitrator once its object-relative trajectory
        # tables for THIS activation are built and cached.
        self.declare_parameter('skill_ready_topic', '/handover/left_skill_ready')
        self.declare_parameter('qp_state_topic', '/qp_debug/ee_real')
        self.declare_parameter('giver_arm', 'right')
        self.declare_parameter('receiver_arm', 'left')
        self.declare_parameter('skill_name', 'left_handover_lateral_approach')
        # Empty string -> activate on ANY object the giver arm holds. Set to a
        # specific object_id to only activate the left skill for that object.
        self.declare_parameter('target_object_id', '')
        # How long a HOLDING event is considered "pending activation" while
        # waiting for held_object_tracker to catch up (e.g. its own timeout
        # window or a startup race). See _try_activate_left_skill.
        self.declare_parameter('activation_pending_timeout_s', 2.0)
        # How long LEFT_HANDOVER_PREPARING waits for a matching
        # HandoverSkillReady before abandoning the activation (Option A
        # brief, Section 9: "Add a preparation timeout. On timeout, keep
        # assistance at none and abort or return to a defined safe task
        # state."). See _check_preparation_timeout.
        self.declare_parameter('preparation_timeout_s', 3.0)
        # Box dimensions for the DiscreteBoxGraspSolver candidate lock. In the
        # absence of a live registry lookup (this coordinator intentionally
        # does not depend on Gazebo/SDF parsing -- see the handoff's
        # coordinator boundary table, Section 12.1: "should not depend
        # directly on Gazebo if a robot-state-based tracker is available"),
        # these are configured directly. Override to match the real target
        # object's collision half-extents.
        self.declare_parameter('object_half_extents_m', [0.015, 0.025, 0.05])
        self.declare_parameter('pregrasp_distance_m', 0.18)
        self.declare_parameter('top_down_pregrasp_distance_m', 0.18)
        # Only lateral candidates (indices [0:8)) are valid for a handover
        # lateral approach (handoff Section 9: "The left handover requires a
        # lateral candidate").
        self.declare_parameter('lateral_candidate_count', 8)

        gp = self.get_parameter
        self.grasp_state_topic = gp('grasp_state_topic').get_parameter_value().string_value
        self.held_object_valid_topic = gp('held_object_valid_topic').get_parameter_value().string_value
        self.held_object_id_topic = gp('held_object_id_topic').get_parameter_value().string_value
        self.held_object_pose_topic = gp('held_object_pose_topic').get_parameter_value().string_value
        self.skill_command_topic = gp('skill_command_topic').get_parameter_value().string_value
        self.assistance_arm_topic = gp('assistance_arm_topic').get_parameter_value().string_value
        self.skill_ready_topic = gp('skill_ready_topic').get_parameter_value().string_value
        self.qp_state_topic = gp('qp_state_topic').get_parameter_value().string_value
        self.giver_arm = gp('giver_arm').get_parameter_value().string_value
        self.receiver_arm = gp('receiver_arm').get_parameter_value().string_value
        self.skill_name = gp('skill_name').get_parameter_value().string_value
        self.target_object_id = gp('target_object_id').get_parameter_value().string_value
        self.activation_pending_timeout_s = float(
            gp('activation_pending_timeout_s').get_parameter_value().double_value)
        self.preparation_timeout_s = float(
            gp('preparation_timeout_s').get_parameter_value().double_value)
        half_extents = np.asarray(
            gp('object_half_extents_m').get_parameter_value().double_array_value, dtype=float)
        if half_extents.shape != (3,):
            half_extents = np.array([0.015, 0.025, 0.05])
        self._box_dimensions = {
            'x': float(half_extents[0]) * 2.0,
            'y': float(half_extents[1]) * 2.0,
            'z': float(half_extents[2]) * 2.0,
        }
        pregrasp_distance = float(gp('pregrasp_distance_m').get_parameter_value().double_value)
        top_down_pregrasp_distance = float(
            gp('top_down_pregrasp_distance_m').get_parameter_value().double_value)
        self._lateral_candidate_count = max(
            1, int(gp('lateral_candidate_count').get_parameter_value().integer_value))

        self._solver = DiscreteBoxGraspSolver(
            pregrasp_distance=pregrasp_distance,
            top_down_pregrasp_distance=top_down_pregrasp_distance)

        # --- State -------------------------------------------------------
        self.state = self.RESET
        self._left_skill_active = False
        self._held_object_valid = False
        self._held_object_id = ''
        self._held_object_position = None
        self._held_object_orientation = None
        self._receiver_ee_position = None
        self._receiver_ee_orientation = None
        # Giver hand position: where along the held object the giver grips
        # decides which part of it the receiver may take (see
        # handover_grasp_band.py).
        self._giver_ee_position = None
        # Pending activation context: set when the giver reports HOLDING but
        # the held-object tracker has not yet caught up.
        self._pending_object_id = None
        self._pending_stamp = None
        # LEFT_HANDOVER_PREPARING context (Option A hybrid-frame brief,
        # Section 9): the object_id/candidate_id THIS activation published,
        # and when preparation started -- used to reject a stale
        # HandoverSkillReady (an older activation's readiness arriving late)
        # and to enforce preparation_timeout_s.
        self._preparing_object_id = None
        self._preparing_candidate_id = None
        self._preparing_stamp = None

        ee_field = f'ee_pose_{self.receiver_arm}'
        self._receiver_pose_field = ee_field
        self._giver_pose_field = f'ee_pose_{self.giver_arm}'

        # --- ROS interfaces ------------------------------------------------
        self.sub_grasp_state = self.create_subscription(
            GraspStateUpdate, self.grasp_state_topic, self._grasp_state_callback, 10)
        self.sub_held_object_valid = self.create_subscription(
            Bool, self.held_object_valid_topic, self._held_object_valid_callback, 10)
        self.sub_held_object_id = self.create_subscription(
            String, self.held_object_id_topic, self._held_object_id_callback, 10)
        self.sub_held_object_pose = self.create_subscription(
            PoseStamped, self.held_object_pose_topic, self._held_object_pose_callback, 10)
        self.sub_qp_state = self.create_subscription(
            QpState, self.qp_state_topic, self._qp_state_callback, 10)

        activation_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sub_skill_ready = self.create_subscription(
            HandoverSkillReady, self.skill_ready_topic, self._skill_ready_callback,
            activation_qos)
        # Periodic check for the LEFT_HANDOVER_PREPARING timeout (Section 9).
        # A timer rather than only checking on message receipt, so a
        # NEVER-arriving HandoverSkillReady (e.g. the arbitrator failed to
        # load the left model) still times out deterministically.
        self._preparation_timer = self.create_timer(0.5, self._check_preparation_timeout)
        self.pub_skill_command = self.create_publisher(
            HandoverSkillActivation, self.skill_command_topic, activation_qos)
        # TRANSIENT_LOCAL so a late-joining (or restarted) arbitrator process
        # still receives this coordinator's LAST published assistance
        # selection instead of defaulting to its own initial_assistance_arm
        # indefinitely.
        self.pub_assistance_arm = self.create_publisher(
            String, self.assistance_arm_topic, activation_qos)

        self._candidate_counter = 0
        self._current_assistance_arm: str | None = None

        # Publish the starting assistance selection immediately: the giver's
        # pick approach is assisted from task startup (handoff Section 4.3,
        # "Startup / right pick approach" row).
        self._publish_assistance_arm(self.giver_arm)

        self.get_logger().info(
            f"Handover task coordinator ready: giver={self.giver_arm}, "
            f"receiver={self.receiver_arm}, skill='{self.skill_name}', "
            f"target_object_id={self.target_object_id or '<any>'}, "
            f"assistance_arm_topic='{self.assistance_arm_topic}'.")

    # ------------------------------------------------------------------
    def _publish_assistance_arm(self, value: str) -> None:
        """Publish the task-lifecycle assistance selector (handoff Section
        4.3/6.4). Deduplicates identical consecutive values so the
        TRANSIENT_LOCAL latch does not spam redundant re-publishes, but ALWAYS
        publishes on the first call (self._current_assistance_arm is None)
        so a fresh/restarted coordinator immediately establishes its
        starting selection for any already-running arbitrator."""
        if value not in ('right', 'left', 'none'):
            self.get_logger().error(
                f"Refusing to publish invalid assistance_arm value '{value}'.")
            return
        if value == self._current_assistance_arm:
            return
        self._current_assistance_arm = value
        self.pub_assistance_arm.publish(String(data=value))
        self.get_logger().info(f"Published /handover/assistance_arm = '{value}'.")

    # ------------------------------------------------------------------
    def _held_object_valid_callback(self, msg: Bool) -> None:
        was_valid = self._held_object_valid
        self._held_object_valid = bool(msg.data)
        if not self._held_object_valid and was_valid:
            self._on_held_object_invalidated()
        elif self._held_object_valid and self._pending_object_id is not None:
            self._try_activate_left_skill()

    def _held_object_id_callback(self, msg: String) -> None:
        self._held_object_id = msg.data
        if self._held_object_valid and self._pending_object_id is not None:
            self._try_activate_left_skill()

    def _held_object_pose_callback(self, msg) -> None:
        self._held_object_position = np.array([
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        self._held_object_orientation = np.array([
            msg.pose.orientation.x, msg.pose.orientation.y,
            msg.pose.orientation.z, msg.pose.orientation.w])
        if self._held_object_valid and self._pending_object_id is not None:
            self._try_activate_left_skill()

    def _qp_state_callback(self, msg: QpState) -> None:
        pose = getattr(msg, self._receiver_pose_field)
        self._receiver_ee_position = np.array([
            pose.position.x, pose.position.y, pose.position.z])
        self._receiver_ee_orientation = np.array([
            pose.orientation.x, pose.orientation.y,
            pose.orientation.z, pose.orientation.w])
        giver_pose = getattr(msg, self._giver_pose_field)
        self._giver_ee_position = np.array([
            giver_pose.position.x, giver_pose.position.y, giver_pose.position.z])

    # ------------------------------------------------------------------
    def _grasp_state_callback(self, msg: GraspStateUpdate) -> None:
        if msg.arm == self.giver_arm:
            self._on_giver_event(msg)
        elif msg.arm == self.receiver_arm:
            self._on_receiver_event(msg)

    def _on_giver_event(self, msg: GraspStateUpdate) -> None:
        if msg.grasp_phase == GraspStateUpdate.APPROACHING:
            if self.state in (self.RESET,):
                self.state = self.RIGHT_PICK_ASSISTED
            self.state = self.RIGHT_GRASP_TRANSACTION
            # Handoff Section 4.3 "Right grasp transaction APPROACHING /
            # ATTACHED / lift" row: pause assistance while the grasp module
            # owns the giver arm's motion.
            self._publish_assistance_arm('none')
            return

        if msg.grasp_phase == GraspStateUpdate.ATTACHED:
            # Recorded as attachment success but does NOT activate the left
            # skill (handoff Section 3, requirement 2 -- the critical
            # correction from any earlier ATTACHED-gated design).
            if self.state in (self.RIGHT_GRASP_TRANSACTION, self.RIGHT_PICK_ASSISTED):
                self.state = self.WAIT_RIGHT_LIFT_COMPLETE
            self.get_logger().info(
                f"{self.giver_arm} ATTACHED to '{msg.object_id}' (LIFT in progress; "
                "left skill NOT activated yet).")
            return

        if msg.grasp_phase == GraspStateUpdate.HOLDING:
            if self.target_object_id and msg.object_id != self.target_object_id:
                return
            self.get_logger().info(
                f"{self.giver_arm} HOLDING '{msg.object_id}' (LIFT complete) -> "
                "arming left handover skill activation.")
            self.state = self.LEFT_HANDOVER_ARMED
            self._pending_object_id = msg.object_id
            self._pending_stamp = self.get_clock().now()
            self._try_activate_left_skill()
            return

        if msg.grasp_phase == GraspStateUpdate.RELEASED:
            # Giver released without a receiver ever attaching (e.g. placed
            # back down) or the handover's giver-side retreat completed after
            # a successful transfer. Either way, if the left skill is still
            # tracking this object and the receiver never took ownership,
            # treat it as an abort.
            if (self._left_skill_active
                    and self.state in (self.LEFT_HANDOVER_ARMED,
                                       self.LEFT_HANDOVER_PREPARING,
                                       self.LEFT_HANDOVER_ASSISTED)):
                self._abort('giver released the object before the left arm received it')
            elif (not self._left_skill_active
                  and self.state in (self.RIGHT_PICK_ASSISTED,
                                     self.RIGHT_GRASP_TRANSACTION,
                                     self.WAIT_RIGHT_LIFT_COMPLETE,
                                     self.LEFT_HANDOVER_ARMED)):
                # The giver let go before the handover started (e.g. one Haption
                # press, which toggles the gripper, instead of the double press
                # that switches hand) -- also while the lift was still running,
                # when no HOLDING had been published yet. Without this the
                # assistance stayed at 'none' for good: nothing else restores
                # it. Back to the giver's pick approach; the learned path is
                # NOT regenerated (the arbitrator keeps the one it identified).
                self._reset_to_idle()
            return

        if msg.grasp_phase == GraspStateUpdate.IDLE:
            if self.state not in (self.RESET,):
                self._abort(f'{self.giver_arm} grasp transaction returned to IDLE unexpectedly')

    def _on_receiver_event(self, msg: GraspStateUpdate) -> None:
        if msg.grasp_phase == GraspStateUpdate.APPROACHING:
            # Grasp ownership boundary (handoff Section 3, requirement 8):
            # the left grasp manager now owns final alignment/approach/close/
            # transfer. Shared-autonomy guidance must yield.
            if self._left_skill_active:
                self.get_logger().info(
                    f"{self.receiver_arm} APPROACHING -> left grasp transaction "
                    "owns the arm; deactivating shared-autonomy skill.")
                self._deactivate_left_skill(reason='left grasp transaction started')
            self.state = self.LEFT_GRASP_TRANSACTION
            # Handoff Section 4.3 "Left grasp transaction begins" row: pause
            # assistance while the grasp module owns the receiver arm.
            self._publish_assistance_arm('none')
            return

        if msg.grasp_phase == GraspStateUpdate.ATTACHED:
            # Transfer complete: the receiver now holds the object. Clear any
            # stale left-skill context (should already be deactivated above,
            # but this is the authoritative completion point per the handoff's
            # requirement 9).
            if self._left_skill_active:
                self._deactivate_left_skill(reason='transfer complete')
            self.state = self.LEFT_HOLDING_OBJECT
            # Handoff Section 4.3 "Transfer complete / left HOLDING" row:
            # "task dependent" -- no shared-autonomy skill is defined yet for
            # a post-transfer placement phase, so remain at 'none' until a
            # later placement skill (non-goal for this refactor) exists.
            self._publish_assistance_arm('none')
            self.get_logger().info(
                f"{self.receiver_arm} now holds '{msg.object_id}'. Handover complete.")
            return

        if msg.grasp_phase == GraspStateUpdate.IDLE and self.state == self.LEFT_GRASP_TRANSACTION:
            self._abort(f'{self.receiver_arm} grasp transaction aborted (returned to IDLE)')

    def _on_held_object_invalidated(self) -> None:
        if self._left_skill_active:
            self._abort('held-object tracker invalidated while left skill was active')

    # ------------------------------------------------------------------
    def _try_activate_left_skill(self) -> None:
        if self._pending_object_id is None or self._left_skill_active:
            return
        if self._pending_stamp is not None:
            elapsed = (self.get_clock().now() - self._pending_stamp).nanoseconds * 1e-9
            if elapsed > self.activation_pending_timeout_s:
                self.get_logger().warn(
                    f"Held-object tracker did not validate '{self._pending_object_id}' "
                    f"within {self.activation_pending_timeout_s:.1f}s of the giver's "
                    "HOLDING event; abandoning this activation attempt.")
                self._pending_object_id = None
                self._pending_stamp = None
                if self.state == self.LEFT_HANDOVER_ARMED:
                    self._reset_to_idle()
                return
        if not (self._held_object_valid and self._held_object_id == self._pending_object_id):
            return
        if self._held_object_position is None or self._receiver_ee_position is None:
            return

        object_id = self._pending_object_id
        candidate = self._select_lateral_candidate(
            self._held_object_position, self._held_object_orientation,
            self._receiver_ee_position)
        if candidate is None:
            self.get_logger().error(
                f"No lateral grasp candidate could be computed for '{object_id}'; "
                "left skill activation aborted.")
            self._pending_object_id = None
            self._pending_stamp = None
            self._reset_to_idle()
            return

        self._publish_activation(object_id, candidate, active=True)
        self._left_skill_active = True
        # Option A hybrid-frame brief, Section 9: do NOT jump straight to
        # LEFT_HANDOVER_ASSISTED / publish assistance_arm=receiver here. The
        # arbitrator has not yet built its object-relative tables for THIS
        # activation -- wait for a matching HandoverSkillReady first (see
        # _skill_ready_callback). assistance_arm stays 'none' throughout
        # LEFT_HANDOVER_PREPARING.
        self.state = self.LEFT_HANDOVER_PREPARING
        self._preparing_object_id = object_id
        self._preparing_candidate_id = int(candidate['candidate_id'])
        self._preparing_stamp = self.get_clock().now()
        self._pending_object_id = None
        self._pending_stamp = None
        self._publish_assistance_arm('none')
        self.get_logger().info(
            f"Left handover skill ACTIVATED for '{object_id}': candidate_id="
            f"{candidate['candidate_id']}, giver={self.giver_arm}, "
            f"receiver={self.receiver_arm}. Entering LEFT_HANDOVER_PREPARING; "
            f"waiting up to {self.preparation_timeout_s:.1f}s for a matching "
            f"HandoverSkillReady on '{self.skill_ready_topic}' before assisting.")

    def _skill_ready_callback(self, msg: HandoverSkillReady) -> None:
        """Consume the arbitrator's readiness handshake (Option A hybrid-frame
        brief, Section 9). Only acts while LEFT_HANDOVER_PREPARING AND the
        message's object_id/candidate_id match THIS activation -- a ready
        message for an older activation (candidate_id mismatch, e.g. arriving
        late after a re-activation) is rejected outright, never accepted."""
        if msg.arm != self.receiver_arm:
            return
        if self.state != self.LEFT_HANDOVER_PREPARING:
            return
        if (msg.object_id != self._preparing_object_id
                or int(msg.candidate_id) != self._preparing_candidate_id):
            self.get_logger().warn(
                f"Ignoring HandoverSkillReady for object_id='{msg.object_id}', "
                f"candidate_id={msg.candidate_id}: does not match the activation "
                f"currently preparing (object_id='{self._preparing_object_id}', "
                f"candidate_id={self._preparing_candidate_id}).")
            return
        if not msg.ready:
            # The arbitrator explicitly reported NOT ready for this exact
            # activation (e.g. it rejected the object-frame
            # ProDMPGeneralization message). Abandon this activation
            # deterministically rather than wait out
            # the full preparation_timeout_s.
            self.get_logger().error(
                f"Arbitrator reported ready=false for '{msg.object_id}' "
                f"(candidate_id={msg.candidate_id}) while preparing; abandoning "
                "this activation.")
            self._abort('arbitrator reported the left skill package as not ready')
            return

        self.state = self.LEFT_HANDOVER_ASSISTED
        self._preparing_object_id = None
        self._preparing_candidate_id = None
        self._preparing_stamp = None
        # Handoff Section 4.3 "Right HOLDING and held-object tracker valid"
        # row: transfer assistance eligibility to the receiver, NOW that the
        # arbitrator has confirmed its object-relative context is ready. The
        # arbitrator will only actually blend once the operator ALSO
        # switches /teleop/active_arm to this arm (the runtime gate) --
        # this publish alone does not move the arm.
        self._publish_assistance_arm(self.receiver_arm)
        self.get_logger().info(
            f"Arbitrator confirmed READY for '{msg.object_id}' "
            f"(candidate_id={msg.candidate_id}); transitioning to "
            "LEFT_HANDOVER_ASSISTED.")

    def _check_preparation_timeout(self) -> None:
        if self.state != self.LEFT_HANDOVER_PREPARING or self._preparing_stamp is None:
            return
        elapsed = (self.get_clock().now() - self._preparing_stamp).nanoseconds * 1e-9
        if elapsed > self.preparation_timeout_s:
            self.get_logger().error(
                f"No matching HandoverSkillReady for '{self._preparing_object_id}' "
                f"(candidate_id={self._preparing_candidate_id}) within "
                f"{self.preparation_timeout_s:.1f}s of activation; abandoning this "
                "activation and returning to a safe task state (assistance_arm "
                "stays 'none').")
            self._abort('left skill preparation timed out waiting for arbitrator readiness')

    def _select_lateral_candidate(self, object_position, object_orientation, ee_position):
        """Lock one lateral pregrasp candidate relative to the held object.

        Mirrors the handoff's Section 9 pseudocode: solve all box candidates,
        restrict to the lateral subset, score by proximity to the receiver's
        current EE position, and return the candidate expressed as a
        transform relative to the object (so it can be recomposed with the
        LIVE object pose at every tick downstream -- see
        T_base_goal(t) = T_base_object_live(t) * T_object_selected_pregrasp).
        """
        if object_orientation is None:
            return None
        candidates = self._solver.solve(
            object_position, object_orientation, self._box_dimensions,
            ee_position=ee_position)
        lateral_candidates = candidates[:self._lateral_candidate_count]
        if not lateral_candidates:
            return None

        best_index = None
        best_score = float('inf')
        for index, (pregrasp_pos, pregrasp_ori, _grasp_pos) in enumerate(lateral_candidates):
            score = float(np.linalg.norm(np.asarray(pregrasp_pos) - ee_position))
            if score < best_score:
                best_score = score
                best_index = index
        if best_index is None:
            return None

        pregrasp_pos, pregrasp_ori, _grasp_pos = lateral_candidates[best_index]

        # Express the selected pregrasp pose relative to the object frame:
        #   T_object_pregrasp = inverse(T_base_object) * T_base_pregrasp
        R_obj = Rotation.from_quat(object_orientation)
        relative_position = R_obj.inv().apply(np.asarray(pregrasp_pos) - object_position)
        relative_orientation = (R_obj.inv() * Rotation.from_quat(pregrasp_ori)).as_quat()

        self._candidate_counter += 1
        return {
            'candidate_id': self._candidate_counter,
            'relative_position': relative_position,
            'relative_orientation': relative_orientation,
        }

    def _publish_activation(self, object_id: str, candidate: dict | None, active: bool) -> None:
        msg = HandoverSkillActivation()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.skill_name = self.skill_name
        msg.object_id = object_id
        msg.giver_arm = self.giver_arm
        msg.receiver_arm = self.receiver_arm
        msg.active = active
        if candidate is not None:
            msg.candidate_id = int(candidate['candidate_id'])
            transform = Transform()
            transform.translation.x = float(candidate['relative_position'][0])
            transform.translation.y = float(candidate['relative_position'][1])
            transform.translation.z = float(candidate['relative_position'][2])
            transform.rotation.x = float(candidate['relative_orientation'][0])
            transform.rotation.y = float(candidate['relative_orientation'][1])
            transform.rotation.z = float(candidate['relative_orientation'][2])
            transform.rotation.w = float(candidate['relative_orientation'][3])
            msg.candidate_object_to_pregrasp = transform
        if self._receiver_ee_position is not None and self._receiver_ee_orientation is not None:
            msg.initial_receiver_pose.position.x = float(self._receiver_ee_position[0])
            msg.initial_receiver_pose.position.y = float(self._receiver_ee_position[1])
            msg.initial_receiver_pose.position.z = float(self._receiver_ee_position[2])
            msg.initial_receiver_pose.orientation.x = float(self._receiver_ee_orientation[0])
            msg.initial_receiver_pose.orientation.y = float(self._receiver_ee_orientation[1])
            msg.initial_receiver_pose.orientation.z = float(self._receiver_ee_orientation[2])
            msg.initial_receiver_pose.orientation.w = float(self._receiver_ee_orientation[3])
        self.pub_skill_command.publish(msg)

    def _deactivate_left_skill(self, reason: str) -> None:
        if not self._left_skill_active:
            return
        self._publish_activation(self._held_object_id or '', None, active=False)
        self._left_skill_active = False
        # Clear any in-progress preparation handshake context (Section 9):
        # deactivating mid-LEFT_HANDOVER_PREPARING must not leave a stale
        # object_id/candidate_id that a later, unrelated HandoverSkillReady
        # could spuriously match against.
        self._preparing_object_id = None
        self._preparing_candidate_id = None
        self._preparing_stamp = None
        self.get_logger().info(f"Left handover skill DEACTIVATED: {reason}.")

    def _abort(self, reason: str) -> None:
        self.get_logger().error(f"Handover task ABORTED: {reason}.")
        if self._left_skill_active:
            self._deactivate_left_skill(reason=reason)
        self._pending_object_id = None
        self._pending_stamp = None
        self._preparing_object_id = None
        self._preparing_candidate_id = None
        self._preparing_stamp = None
        self.state = self.ABORT
        # Handoff Section 4.3 "Abort / reset" row + Definition of Done:
        # "never leave stale assistance active". Deterministically drop to
        # 'none' rather than leaving whatever arm was selected before the
        # abort -- the operator must not receive autonomous assistance while
        # the task is in an unknown/aborted state.
        self._publish_assistance_arm('none')

    def _reset_to_idle(self) -> None:
        self.state = self.RESET
        # Deterministic restart point: the right (giver) arm's pick approach
        # is assisted first (mirrors the startup publish in __init__).
        self._publish_assistance_arm(self.giver_arm)


def main(args=None):
    rclpy.init(args=args)
    node = HandoverTaskCoordinator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
