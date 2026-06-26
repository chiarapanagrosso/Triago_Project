"""Real-hardware grasping logic for the TRIAGo grippers.

This controller is the hardware counterpart to :class:`GraspModuleManager`.
The simulation manager fakes a perfect grasp with the Gazebo link-attacher and
assumes a known object shape; that cannot work on the real robot, which has no
end-effector force/torque sensors and no privileged knowledge of the objects.

Instead this controller implements a model-free, effort-limited closure:

* While the operator requests ``close`` (holds the close button), the commanded
  finger-joint position is moved incrementally towards the fully-closed limit,
  one small step per control tick.  Closing therefore tracks how long the button
  is pressed rather than jumping straight to a hard-coded width.
* Because the gripper joint is the only available contact sensor, the closure is
  stopped using the *effort* reported for that joint on ``/joint_states``.  When
  the fingers meet a rigid object the controller has to push harder to keep
  closing, so the measured effort rises.  Once it stays above a configurable
  threshold (after a short grace period and a debounce window) we declare the
  grasp successful and latch the commanded position: no further closing is sent
  until the operator opens the gripper again.

Only :class:`TargetManager` publishes finger trajectories, so this class never
touches a publisher directly: it asks the manager to command a finger position.
"""

from __future__ import annotations

from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


class RealGripperController:
    """Incremental, effort-limited gripper closure for the physical robot."""

    # Per-arm closure phases.
    OPEN = 'OPEN'          # gripper open / idle
    CLOSING = 'CLOSING'    # actively stepping the fingers closed
    HOLDING = 'HOLDING'    # close button released mid-close; pose maintained
    GRASPED = 'GRASPED'    # contact detected from joint effort; latched
    CLOSED = 'CLOSED'      # reached the mechanical closed limit, no contact

    _STATE_CODE = {OPEN: 0.0, CLOSING: 1.0, HOLDING: 2.0, GRASPED: 3.0, CLOSED: 4.0}

    def __init__(self, manager):
        self.manager = manager
        self.enabled = bool(manager.param('grippers.real.enabled'))

        # Closure behaviour.
        self.close_mode = str(manager.param('grippers.real.close_mode')).lower()
        self.close_speed = float(manager.param('grippers.real.close_speed_mps'))
        self.min_position = float(manager.param('grippers.real.min_position_m'))
        self.point_time = float(manager.param('grippers.real.point_time_s'))
        self.hold_timeout = float(manager.param('grippers.real.hold_timeout_s'))

        # Effort-based contact detection.
        self.contact_effort = float(manager.param('grippers.real.contact_effort'))
        self.contact_debounce = float(manager.param('grippers.real.contact_debounce_s'))
        self.contact_grace = float(manager.param('grippers.real.contact_grace_s'))

        self.open_position = {
            'left': float(manager.param('grippers.left.open_position')),
            'right': float(manager.param('grippers.right.open_position')),
        }
        # Joint whose effort signals contact (defaults to the commanded joint).
        self.effort_joint = {}
        for side in ('left', 'right'):
            override = str(manager.param(f'grippers.{side}.effort_joint_name')).strip()
            self.effort_joint[side] = override or str(
                manager.param(f'grippers.{side}.joint_name'))

        # Per-arm runtime state.
        self.state = {'left': self.OPEN, 'right': self.OPEN}
        self.commanded = {'left': self.open_position['left'],
                          'right': self.open_position['right']}
        self.last_close_request = {'left': -1e9, 'right': -1e9}
        self.close_start_time = {'left': 0.0, 'right': 0.0}
        self.contact_since = {'left': None, 'right': None}

        # Latest /joint_states snapshot for the relevant joints.
        self.measured_position: dict[str, float] = {}
        self.measured_effort: dict[str, float] = {}
        self._effort_warned = False

        if not self.enabled:
            return

        self.joint_state_sub = manager.create_subscription(
            JointState,
            str(manager.param('grippers.real.joint_states_topic')),
            self._joint_state_callback,
            10,
        )
        self.status_pub = manager.create_publisher(
            Float64MultiArray, str(manager.param('grippers.real.status_topic')), 10)

        manager.get_logger().info(
            'Real gripper controller enabled (mode=%s, contact_effort=%.2f): '
            'incremental closure with effort-based stop.'
            % (self.close_mode, self.contact_effort))

    # --- ROS input -----------------------------------------------------------
    def _joint_state_callback(self, msg: JointState) -> None:
        has_effort = len(msg.effort) == len(msg.name)
        has_position = len(msg.position) == len(msg.name)
        for index, name in enumerate(msg.name):
            if has_position:
                self.measured_position[name] = float(msg.position[index])
            if has_effort:
                self.measured_effort[name] = float(msg.effort[index])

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
            # Begin (or resume) a closure from the current measured position so
            # the first commanded step does not jump.
            self.commanded[arm] = self._current_position(arm)
            self.close_start_time[arm] = now
            self.contact_since[arm] = None
            self.state[arm] = self.CLOSING
            self.manager.get_logger().info(f'[{source}] {arm} gripper closing.')
        # If already CLOSING/GRASPED/CLOSED the periodic update keeps the latch.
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

        # Effort-based contact detection (after a grace period, with debounce).
        if (now - self.close_start_time[arm]) >= self.contact_grace:
            effort = self.measured_effort.get(self.effort_joint[arm])
            if effort is None:
                self._warn_missing_effort(arm)
            elif abs(effort) >= self.contact_effort:
                if self.contact_since[arm] is None:
                    self.contact_since[arm] = now
                elif (now - self.contact_since[arm]) >= self.contact_debounce:
                    self.state[arm] = self.GRASPED
                    self.manager.get_logger().info(
                        '%s gripper grasp detected: effort %.2f >= %.2f at '
                        'position %.4f m; closure latched.'
                        % (arm, abs(effort), self.contact_effort, self.commanded[arm]))
                    return
            else:
                self.contact_since[arm] = None

        # No contact yet: take one incremental step towards the closed limit.
        direction = -1.0 if self.min_position < self.open_position[arm] else 1.0
        step = direction * self.close_speed * self.manager.dt
        target = self.commanded[arm] + step
        lower = min(self.min_position, self.open_position[arm])
        upper = max(self.min_position, self.open_position[arm])
        target = max(lower, min(upper, target))
        self.commanded[arm] = target

        closed_limit = lower if direction < 0.0 else upper
        if abs(target - closed_limit) <= 1e-6:
            self.state[arm] = self.CLOSED
            self.manager.get_logger().info(
                '%s gripper reached the closed limit (%.4f m) without detecting '
                'contact.' % (arm, target))

        self.manager._command_gripper_position(arm, target, self.point_time)

    # --- Helpers -------------------------------------------------------------
    def _current_position(self, arm: str) -> float:
        measured = self.measured_position.get(self.effort_joint[arm])
        if measured is not None:
            return measured
        return self.commanded[arm]

    def _warn_missing_effort(self, arm: str) -> None:
        if not self._effort_warned:
            self.manager.get_logger().warn(
                "No effort reported for '%s' on the joint-states topic; the "
                'gripper will close to its mechanical limit without effort-based '
                'stopping. Check that the controller publishes joint effort.'
                % self.effort_joint[arm])
            self._effort_warned = True

    def _publish_status(self, arm: str) -> None:
        effort = self.measured_effort.get(self.effort_joint[arm], float('nan'))
        position = self.measured_position.get(self.effort_joint[arm], float('nan'))
        message = Float64MultiArray()
        message.data = [
            self._STATE_CODE[self.state[arm]],
            float(self.commanded[arm]),
            float(position),
            float(effort),
            float(self.contact_effort),
            1.0 if arm == 'right' else 0.0,
        ]
        self.status_pub.publish(message)
