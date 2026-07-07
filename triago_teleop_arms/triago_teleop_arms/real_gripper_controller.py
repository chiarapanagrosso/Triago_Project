"""Real-hardware grasping logic for the TRIAGo grippers.

This controller is the hardware counterpart to :class:`GraspModuleManager`.
The simulation manager fakes a perfect grasp with the Gazebo link-attacher and
assumes a known object shape; that cannot work on the real robot, which has no
end-effector force/torque sensors and no privileged knowledge of the objects.

Instead this controller implements a model-free closure:

* While the operator requests ``close`` (holds the close button) the commanded
  finger-joint position is moved incrementally towards the fully-closed limit,
  one small step per control tick, so closing tracks how long the button is
  pressed rather than jumping to a hard-coded width.
* Closure is stopped without a force sensor by detecting *contact*.  On the real
  TIAGo the gripper joint does NOT publish effort on ``/joint_states`` nor in the
  controller state (the position-controlled fingers have no torque sensor).
  What the controller state topic
  ``/gripper_<side>_controller/controller_state``
  (``control_msgs/JointTrajectoryControllerState``) DOES provide is the measured
  finger position (``feedback.positions``) and the position following error
  (``error.positions``).  We use those for a **stall** signal: while closing, the
  command keeps advancing but, once the fingers press on a rigid object, the
  measured position can no longer follow.  That shows up two ways, either of
  which declares contact:
    1. the following error ``|reference - feedback|`` rises above a threshold;
    2. the measured position stops progressing towards closed even though we
       keep commanding it (a true stall).
  On contact we latch the closure (optionally a small margin further to keep
  grip force).

``contact_mode`` selects the stop signal:
    * ``stall``  - following error and/or no-progress (works on TIAGo; default).
    * ``effort`` - magnitude of the joint effort, for robots that expose it.
    * ``auto``   - effort when the feedback provides it, else stall.
"""

from __future__ import annotations

from collections import deque

from control_msgs.msg import JointTrajectoryControllerState
from std_msgs.msg import Float64MultiArray


class RealGripperController:
    """Incremental, contact-stopped gripper closure for the physical robot."""

    # Per-arm closure phases.
    OPEN = 'OPEN'          # gripper open / idle
    CLOSING = 'CLOSING'    # actively stepping the fingers closed
    HOLDING = 'HOLDING'    # close button released mid-close; pose maintained
    GRASPED = 'GRASPED'    # contact detected; closure latched
    CLOSED = 'CLOSED'      # reached the mechanical closed limit, no contact

    _STATE_CODE = {OPEN: 0.0, CLOSING: 1.0, HOLDING: 2.0, GRASPED: 3.0, CLOSED: 4.0}

    # Why a grasp was latched (reported in the status so the plotter can show
    # whether it was the following-error/blocked path or the stall path).
    REASON_NONE = 0
    REASON_STALL = 1      # finger moved, then stopped advancing (no-progress)
    REASON_BLOCKED = 2    # finger never started; command pinned ahead of it
    REASON_EFFORT = 3     # joint effort exceeded the threshold (if exposed)

    def __init__(self, manager):
        self.manager = manager
        self.enabled = bool(manager.param('grippers.real.enabled'))

        # Closure behaviour.
        self.close_mode = str(manager.param('grippers.real.close_mode')).lower()
        self.contact_mode = str(manager.param('grippers.real.contact_mode')).lower()
        self.close_speed = float(manager.param('grippers.real.close_speed_mps'))
        self.closed_position = float(manager.param('grippers.real.closed_position_m'))
        self.point_time = float(manager.param('grippers.real.point_time_s'))
        self.publish_interval = float(manager.param('grippers.real.command_publish_interval_s'))
        self.hold_timeout = float(manager.param('grippers.real.hold_timeout_s'))
        self.hold_margin = float(manager.param('grippers.real.hold_margin_m'))

        # Contact detection.
        self.stall_error = float(manager.param('grippers.real.stall_position_error_m'))
        self.stall_window = float(manager.param('grippers.real.stall_window_s'))
        self.stall_min_measured_progress = float(
            manager.param('grippers.real.stall_min_measured_progress_m'))
        self.max_command_lead = float(manager.param('grippers.real.max_command_lead_m'))
        self.startup_progress = float(manager.param('grippers.real.startup_progress_m'))
        self.startup_timeout = float(manager.param('grippers.real.startup_timeout_s'))
        self.contact_effort = float(manager.param('grippers.real.contact_effort'))
        self.contact_debounce = float(manager.param('grippers.real.contact_debounce_s'))
        self.contact_grace = float(manager.param('grippers.real.contact_grace_s'))

        self.open_position = {
            'left': float(manager.param('grippers.left.open_position')),
            'right': float(manager.param('grippers.right.open_position')),
        }
        self.joint_name = {
            'left': str(manager.param('grippers.left.joint_name')),
            'right': str(manager.param('grippers.right.joint_name')),
        }
        self.state_topic = {
            'left': str(manager.param('grippers.left.controller_state_topic')),
            'right': str(manager.param('grippers.right.controller_state_topic')),
        }

        # Per-arm runtime state.
        self.state = {'left': self.OPEN, 'right': self.OPEN}
        self.commanded = {'left': self.open_position['left'],
                          'right': self.open_position['right']}
        self.last_close_request = {'left': -1e9, 'right': -1e9}
        self.close_start_time = {'left': 0.0, 'right': 0.0}
        self.close_start_position = {'left': 0.0, 'right': 0.0}
        self.last_publish_time = {'left': -1e9, 'right': -1e9}
        self.contact_since = {'left': None, 'right': None}
        self.trigger_reason = {'left': self.REASON_NONE, 'right': self.REASON_NONE}
        self.pos_history = {'left': deque(), 'right': deque()}

        # Latest controller_state feedback per arm.
        self.measured_position = {'left': None, 'right': None}
        self.following_error = {'left': None, 'right': None}
        self.measured_effort = {'left': None, 'right': None}
        self._feedback_warned = {'left': False, 'right': False}

        if not self.enabled:
            return

        self.state_sub = {}
        for side in ('left', 'right'):
            self.state_sub[side] = manager.create_subscription(
                JointTrajectoryControllerState,
                self.state_topic[side],
                lambda msg, s=side: self._controller_state_cb(msg, s),
                10,
            )
        self.status_pub = manager.create_publisher(
            Float64MultiArray, str(manager.param('grippers.real.status_topic')), 10)

        manager.get_logger().info(
            'Real gripper controller enabled (close_mode=%s, contact_mode=%s): '
            'incremental closure stopped on contact.'
            % (self.close_mode, self.contact_mode))

    # --- ROS input -----------------------------------------------------------
    def _controller_state_cb(self, msg: JointTrajectoryControllerState, side: str) -> None:
        try:
            idx = list(msg.joint_names).index(self.joint_name[side])
        except ValueError:
            return
        # control_msgs renamed desired/actual -> reference/feedback across
        # distros; support both so this works on Humble and newer.
        feedback = getattr(msg, 'feedback', None) or getattr(msg, 'actual', None)
        if feedback is not None and idx < len(feedback.positions):
            self.measured_position[side] = float(feedback.positions[idx])
        if feedback is not None and idx < len(feedback.effort):
            self.measured_effort[side] = float(feedback.effort[idx])
        error = getattr(msg, 'error', None)
        if error is not None and idx < len(error.positions):
            self.following_error[side] = abs(float(error.positions[idx]))

    # --- Operator requests ---------------------------------------------------
    def request(self, arm: str, command: str, source: str = 'unknown') -> bool:
        """Handle an open/close intent routed from TargetManager.request_gripper."""
        if arm not in ('left', 'right') or command not in ('open', 'close'):
            self.manager.get_logger().error(
                f'Invalid real-gripper request: {arm}/{command}.')
            return False

        now = self.manager.now_seconds()
        if command == 'open':
            self._open(arm)
            self.manager.get_logger().info(f'[{source}] {arm} gripper opening.')
            return True

        # command == 'close'
        self.last_close_request[arm] = now
        if self.state[arm] in (self.OPEN, self.HOLDING):
            # Resume from the current measured position so the first commanded
            # step does not jump.
            self.commanded[arm] = self._current_position(arm)
            self.close_start_time[arm] = now
            self.close_start_position[arm] = self.commanded[arm]
            self.last_publish_time[arm] = -1e9
            self.contact_since[arm] = None
            self.trigger_reason[arm] = self.REASON_NONE
            self.pos_history[arm].clear()
            self.state[arm] = self.CLOSING
            self.manager.get_logger().info(f'[{source}] {arm} gripper closing.')
        return True

    def is_gripper_closed(self, arm: str) -> bool:
        """Return the ACTUAL physical gripper state (contact latched or at the
        mechanical closed limit), not merely 'a close command was sent'.

        Input strategies must consult this instead of a locally-cached toggle,
        so a close request that never made contact (e.g. aborted before
        reaching CLOSING, or interrupted) doesn't leave the toggle desynced
        from the real finger state.
        """
        if arm not in ('left', 'right'):
            return False
        return self.state[arm] in (self.GRASPED, self.CLOSED)

    def _open(self, arm: str) -> None:
        self.state[arm] = self.OPEN
        self.contact_since[arm] = None
        self.trigger_reason[arm] = self.REASON_NONE
        self.pos_history[arm].clear()
        self.commanded[arm] = self.open_position[arm]
        self.manager._command_gripper_position(
            arm, self.open_position[arm],
            float(self.manager.param('grippers.command_duration_s')))

    # --- Periodic update -----------------------------------------------------
    def update(self) -> None:
        """Advance both grippers; called once per TargetManager control loop."""
        if not self.enabled:
            return
        for arm in ('left', 'right'):
            if self.state[arm] == self.CLOSING:
                self._step_closing(arm)
            self._publish_status(arm)

    def _step_closing(self, arm: str) -> None:
        now = self.manager.now_seconds()
        self._record_position(arm, now)

        # In hold mode, closing only continues while the button is freshly held.
        if self.close_mode == 'hold' and (
                now - self.last_close_request[arm]) > self.hold_timeout:
            self.state[arm] = self.HOLDING
            return

        # Contact detection after a short grace period, with debounce.
        if (now - self.close_start_time[arm]) >= self.contact_grace:
            reason = self._contact_reason(arm, now)
            if reason != self.REASON_NONE:
                if self.contact_since[arm] is None:
                    self.contact_since[arm] = now
                elif (now - self.contact_since[arm]) >= self.contact_debounce:
                    self._latch_grasp(arm, reason)
                    return
            else:
                self.contact_since[arm] = None

        # No contact yet: step towards the closed limit, but never let the
        # command run more than max_command_lead ahead of the *measured* finger.
        # This paces the command to the actual (possibly slow) finger so it
        # can't race away during startup, and bounds the holding force.
        direction = self._closing_direction(arm)
        lower, upper = self._limits(arm)
        target = self.commanded[arm] + direction * self.close_speed * self.manager.dt
        measured = self.measured_position[arm]
        if measured is not None:
            lead_cap = measured + direction * self.max_command_lead
            target = min(target, lead_cap) if direction > 0.0 else max(target, lead_cap)
        target = max(lower, min(upper, target))
        self.commanded[arm] = target

        closed_limit = lower if direction < 0.0 else upper
        if abs(target - closed_limit) <= 1e-6:
            self.state[arm] = self.CLOSED
            self.manager.get_logger().info(
                '%s gripper reached the closed limit (%.4f) without detecting '
                'contact.' % (arm, target))

        # Publish the goal SPARSELY (a few Hz), not every control tick. This
        # gripper controller restarts its trajectory on every received message,
        # so streaming at the 100 Hz loop rate continuously preempts it and the
        # finger never moves until the stream stops. Publishing every
        # command_publish_interval_s lets the controller actually execute.
        if (now - self.last_publish_time[arm]) >= self.publish_interval:
            self.manager._command_gripper_position(arm, target, self.point_time)
            self.last_publish_time[arm] = now

    def _contact_reason(self, arm: str, now: float) -> int:
        """Why (if at all) the fingers are pressing on something.

        Returns one of REASON_NONE / REASON_EFFORT / REASON_STALL /
        REASON_BLOCKED so callers (and the status/plotter) can tell which
        condition triggered.
        """
        # Effort, if this robot happens to expose it.
        effort = self.measured_effort[arm]
        if self.contact_mode in ('effort', 'auto') and effort is not None:
            if self.contact_mode == 'effort':
                return self.REASON_EFFORT if abs(effort) >= self.contact_effort else self.REASON_NONE
            if abs(effort) >= self.contact_effort:
                return self.REASON_EFFORT

        measured = self.measured_position[arm]
        if measured is None:
            self._warn_missing_feedback(arm)
            return self.REASON_NONE

        direction = self._closing_direction(arm)
        moved = direction * (measured - self.close_start_position[arm])
        has_moved = moved >= self.startup_progress

        if has_moved:
            # STALL: the finger was moving, then stops advancing over the window
            # even though we keep commanding it closed. Because the command is
            # paced to the finger, "measured stopped" is the reliable contact
            # signal and it is not fooled by startup lag.
            progress = self._measured_progress(arm, now)
            if progress is not None and progress < self.stall_min_measured_progress:
                return self.REASON_STALL
            return self.REASON_NONE

        # BLOCKED from the start: the finger never started moving. Only declare
        # contact if it is still stuck after startup_timeout AND we are clearly
        # pushing (the command is pinned ahead of the measured position). This
        # tolerates slow actuator startup without false stalls.
        if (now - self.close_start_time[arm]) >= self.startup_timeout:
            if abs(self.commanded[arm] - measured) >= self.stall_error:
                return self.REASON_BLOCKED
        return self.REASON_NONE

    def _measured_progress(self, arm: str, now: float):
        """Finger travel (closing direction) over the last stall_window."""
        old = self._sample_window_ago(arm, now, self.stall_window)
        measured = self.measured_position[arm]
        if old is None or measured is None:
            return None
        return self._closing_direction(arm) * (measured - old[1])

    _REASON_NAME = {0: 'none', 1: 'stall', 2: 'blocked', 3: 'effort'}

    def _latch_grasp(self, arm: str, reason: int) -> None:
        measured = self.measured_position[arm]
        self.trigger_reason[arm] = reason
        # Push a small margin past the contact point to keep grip force.
        if measured is not None:
            lower, upper = self._limits(arm)
            target = measured + self._closing_direction(arm) * self.hold_margin
            self.commanded[arm] = max(lower, min(upper, target))
        self.state[arm] = self.GRASPED
        self.manager._command_gripper_position(arm, self.commanded[arm], self.point_time)
        self.manager.get_logger().info(
            '%s gripper grasp detected by %s condition at position %.4f; '
            'closure latched.'
            % (arm, self._REASON_NAME.get(reason, '?'), self.commanded[arm]))

    # --- Geometry helpers ----------------------------------------------------
    def _closing_direction(self, arm: str) -> float:
        """-1 if closing decreases the joint value, +1 if it increases it."""
        return -1.0 if self.closed_position < self.open_position[arm] else 1.0

    def _limits(self, arm: str):
        lower = min(self.closed_position, self.open_position[arm])
        upper = max(self.closed_position, self.open_position[arm])
        return lower, upper

    def _record_position(self, arm: str, now: float) -> None:
        measured = self.measured_position[arm]
        if measured is None:
            return
        history = self.pos_history[arm]
        history.append((now, measured, self.commanded[arm]))
        while history and (now - history[0][0]) > (self.stall_window * 2.0):
            history.popleft()

    def _sample_window_ago(self, arm: str, now: float, window: float):
        """Oldest (t, measured, commanded) sample at least ``window`` s old."""
        for sample in self.pos_history[arm]:
            if (now - sample[0]) >= window:
                return sample
        return None

    def _current_position(self, arm: str) -> float:
        measured = self.measured_position[arm]
        return measured if measured is not None else self.commanded[arm]

    def _warn_missing_feedback(self, arm: str) -> None:
        if not self._feedback_warned[arm]:
            self.manager.get_logger().warn(
                "No feedback yet on '%s'; the %s gripper will close to its "
                'mechanical limit until controller_state is received. Check the '
                'controller_state topic name.' % (self.state_topic[arm], arm))
            self._feedback_warned[arm] = True

    def _publish_status(self, arm: str) -> None:
        now = self.manager.now_seconds()
        measured = self.measured_position[arm]
        following_error = (abs(self.commanded[arm] - measured)
                           if measured is not None else float('nan'))
        progress = self._measured_progress(arm, now)
        if measured is not None:
            direction = self._closing_direction(arm)
            has_moved = direction * (measured - self.close_start_position[arm]) >= self.startup_progress
        else:
            has_moved = False
        message = Float64MultiArray()
        # [0 state, 1 commanded, 2 measured, 3 following_error,
        #  4 following_error_threshold (blocked trips ABOVE this),
        #  5 finger_progress (over stall_window), 6 progress_floor (stall trips
        #  BELOW this once moving), 7 has_moved, 8 trigger_reason, 9 side]
        message.data = [
            self._STATE_CODE[self.state[arm]],
            float(self.commanded[arm]),
            float(measured) if measured is not None else float('nan'),
            float(following_error),
            float(self.stall_error),
            float(progress) if progress is not None else float('nan'),
            float(self.stall_min_measured_progress),
            1.0 if has_moved else 0.0,
            float(self.trigger_reason[arm]),
            1.0 if arm == 'right' else 0.0,
        ]
        self.status_pub.publish(message)
