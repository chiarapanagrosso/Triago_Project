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
  TIAGo the gripper joint does NOT publish effort on ``/joint_states`` (the
  joint_state_broadcaster only fills interfaces the hardware exports, and the
  position-controlled fingers have no torque sensor).  What the robot *does*
  expose is the controller state topic
  ``/gripper_<side>_controller/controller_state``
  (``control_msgs/JointTrajectoryControllerState``), which reports the measured
  finger position.  We therefore use a **stall** signal: while closing, the
  commanded position keeps advancing but, once the fingers press on a rigid
  object, the measured position can no longer follow, so the following error
  ``|commanded - measured|`` grows.  When that error stays above a threshold we
  declare the grasp and latch the closure (optionally pushing a small margin
  further to keep grip force).

``contact_mode`` selects the stop signal:
    * ``stall``  - position following error (works on TIAGo; the default).
    * ``effort`` - magnitude of the joint effort reported in controller_state
                   feedback, for robots that expose it.
    * ``auto``   - use effort when the feedback provides it, else fall back to
                   stall.

Only :class:`TargetManager` publishes finger trajectories, so this class never
touches a command publisher directly: it asks the manager to command a finger
position.
"""

from __future__ import annotations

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

    def __init__(self, manager):
        self.manager = manager
        self.enabled = bool(manager.param('grippers.real.enabled'))

        # Closure behaviour.
        self.close_mode = str(manager.param('grippers.real.close_mode')).lower()
        self.contact_mode = str(manager.param('grippers.real.contact_mode')).lower()
        self.close_speed = float(manager.param('grippers.real.close_speed_mps'))
        self.min_position = float(manager.param('grippers.real.min_position_m'))
        self.point_time = float(manager.param('grippers.real.point_time_s'))
        self.hold_timeout = float(manager.param('grippers.real.hold_timeout_s'))
        self.hold_margin = float(manager.param('grippers.real.hold_margin_m'))

        # Contact detection.
        self.stall_error = float(manager.param('grippers.real.stall_position_error_m'))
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
        self.contact_since = {'left': None, 'right': None}

        # Latest controller_state feedback per arm.
        self.measured_position = {'left': None, 'right': None}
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
        # control_msgs renamed desired/actual -> reference/feedback across
        # distros; support both so this works on Humble and newer.
        point = getattr(msg, 'feedback', None)
        if point is None or len(point.positions) == 0:
            point = getattr(msg, 'actual', None)
        if point is None:
            return
        try:
            idx = list(msg.joint_names).index(self.joint_name[side])
        except ValueError:
            return
        if idx < len(point.positions):
            self.measured_position[side] = float(point.positions[idx])
        if idx < len(point.effort):
            self.measured_effort[side] = float(point.effort[idx])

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
            self.contact_since[arm] = None
            self.state[arm] = self.CLOSING
            self.manager.get_logger().info(f'[{source}] {arm} gripper closing.')
        return True

    def _open(self, arm: str) -> None:
        self.state[arm] = self.OPEN
        self.contact_since[arm] = None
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

        # In hold mode, closing only continues while the button is freshly held.
        if self.close_mode == 'hold' and (
                now - self.last_close_request[arm]) > self.hold_timeout:
            self.state[arm] = self.HOLDING
            return

        # Contact detection after a short grace period, with debounce.
        if (now - self.close_start_time[arm]) >= self.contact_grace:
            in_contact = self._contact_detected(arm)
            if in_contact:
                if self.contact_since[arm] is None:
                    self.contact_since[arm] = now
                elif (now - self.contact_since[arm]) >= self.contact_debounce:
                    self._latch_grasp(arm)
                    return
            else:
                self.contact_since[arm] = None

        # No contact yet: take one incremental step towards the closed limit.
        direction = -1.0 if self.min_position < self.open_position[arm] else 1.0
        lower = min(self.min_position, self.open_position[arm])
        upper = max(self.min_position, self.open_position[arm])
        target = self.commanded[arm] + direction * self.close_speed * self.manager.dt
        target = max(lower, min(upper, target))
        self.commanded[arm] = target

        closed_limit = lower if direction < 0.0 else upper
        if abs(target - closed_limit) <= 1e-6:
            self.state[arm] = self.CLOSED
            self.manager.get_logger().info(
                '%s gripper reached the closed limit (%.4f m) without detecting '
                'contact.' % (arm, target))

        self.manager._command_gripper_position(arm, target, self.point_time)

    def _contact_detected(self, arm: str) -> bool:
        """True when the closing fingers are pressing on something."""
        effort = self.measured_effort[arm]
        if self.contact_mode in ('effort', 'auto') and effort is not None:
            if self.contact_mode == 'effort' or abs(effort) >= self.contact_effort:
                return abs(effort) >= self.contact_effort

        # Stall: the measured position can no longer follow the command.
        measured = self.measured_position[arm]
        if measured is None:
            self._warn_missing_feedback(arm)
            return False
        following_error = abs(self.commanded[arm] - measured)
        return following_error >= self.stall_error

    def _latch_grasp(self, arm: str) -> None:
        measured = self.measured_position[arm]
        signal = self._signal_value(arm)
        # Push a small margin past the contact point to keep grip force, then
        # hold there.
        if measured is not None:
            direction = -1.0 if self.min_position < self.open_position[arm] else 1.0
            lower = min(self.min_position, self.open_position[arm])
            upper = max(self.min_position, self.open_position[arm])
            self.commanded[arm] = max(
                lower, min(upper, measured + direction * self.hold_margin))
        self.state[arm] = self.GRASPED
        self.manager._command_gripper_position(arm, self.commanded[arm], self.point_time)
        self.manager.get_logger().info(
            '%s gripper grasp detected (%s signal=%.4f) at position %.4f m; '
            'closure latched.' % (arm, self.contact_mode, signal, self.commanded[arm]))

    # --- Helpers -------------------------------------------------------------
    def _current_position(self, arm: str) -> float:
        measured = self.measured_position[arm]
        return measured if measured is not None else self.commanded[arm]

    def _signal_value(self, arm: str) -> float:
        """The contact signal currently driving the decision, for logging."""
        if self.contact_mode in ('effort', 'auto') and self.measured_effort[arm] is not None:
            return abs(self.measured_effort[arm])
        measured = self.measured_position[arm]
        if measured is None:
            return float('nan')
        return abs(self.commanded[arm] - measured)

    def _warn_missing_feedback(self, arm: str) -> None:
        if not self._feedback_warned[arm]:
            self.manager.get_logger().warn(
                "No feedback yet on '%s'; the %s gripper will close to its "
                'mechanical limit until controller_state is received. Check the '
                'controller_state topic name.' % (self.state_topic[arm], arm))
            self._feedback_warned[arm] = True

    def _publish_status(self, arm: str) -> None:
        measured = self.measured_position[arm]
        effort = self.measured_effort[arm]
        following_error = (abs(self.commanded[arm] - measured)
                           if measured is not None else float('nan'))
        message = Float64MultiArray()
        # [state, commanded, measured, following_error, effort, stall_threshold,
        #  effort_threshold, side]
        message.data = [
            self._STATE_CODE[self.state[arm]],
            float(self.commanded[arm]),
            float(measured) if measured is not None else float('nan'),
            float(following_error),
            float(effort) if effort is not None else float('nan'),
            float(self.stall_error),
            float(self.contact_effort),
            1.0 if arm == 'right' else 0.0,
        ]
        self.status_pub.publish(message)
