"""Bridge from the grasp machinery to the Haption force router.

Two signals are published for the arm the device currently controls (the
active arm); the router (``haption_force_manager``) turns them into forces:

* ``haption.autonomous_topic`` (``std_msgs/Bool``): True while the active arm
  is owned by anything but teleop (the grasp module). The router
  parks the device, suppresses feedback forces and plays a light constant
  vibration for as long as it is True. Republished every ``_HEARTBEAT_S`` so
  the router can treat a silent publisher as "not owned".
* ``haption.cue_topic`` (``std_msgs/String``): one-shot cues, ``ready`` when
  GRASP READY is reached and ``lost`` when it is left before the grasp button
  was pressed. Cues of the inactive arm are dropped.
"""

from std_msgs.msg import Bool, String

_HEARTBEAT_S = 0.1


class HapticCueBridge:
    """Publish arm ownership and grasp-ready cues for the Haption device."""

    def __init__(self, manager):
        self.manager = manager
        self.enabled = bool(manager.param('haption.cues.enabled'))
        self._pub_owned = manager.create_publisher(
            Bool, manager.param('haption.autonomous_topic'), 10)
        self._pub_cue = manager.create_publisher(
            String, manager.param('haption.cue_topic'), 10)
        self._owned = False
        self._last_sent = -float('inf')

    def tick(self, now: float) -> None:
        """Publish the ownership flag on change and as a heartbeat."""
        if not self.enabled:
            return
        arm = self.manager.active_arm
        owned = arm is not None and self.manager.motion_owner[arm] != 'teleop'
        if owned != self._owned:
            if owned:
                text = (f'{self.manager.motion_owner[arm]} took over the {arm} arm: '
                        'parking the device, constant vibration on')
            else:
                text = f'the {arm} arm is back under operator control: vibration and hold released'
            self.manager.get_logger().info(f'[HAPTIC] {text}.')
            self._owned = owned
        elif now - self._last_sent < _HEARTBEAT_S:
            return
        self._last_sent = now
        self._pub_owned.publish(Bool(data=owned))

    def cue(self, arm: str, name: str) -> None:
        """Send a one-shot cue (``ready`` or ``lost``) if ``arm`` is the active arm."""
        if not self.enabled or arm != self.manager.active_arm:
            return
        self._pub_cue.publish(String(data=name))
        self.manager.get_logger().info(f'[HAPTIC] cue {name.upper()} ({arm} arm).')
