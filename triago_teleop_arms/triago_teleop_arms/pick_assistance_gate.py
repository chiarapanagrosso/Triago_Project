#!/usr/bin/env python3
"""Assist only the approach to a pick, then hand the arm back unassisted.

Used where the shared-autonomy assistance covers just the FIRST part of a task
(rack_world: the left arm's approach to the red battery) and no handover
coordinator runs. It owns the same ``/handover/assistance_arm`` selector the
handover coordinator publishes, which the arbitrator consumes:

* at startup: the assisted arm gets the assistance;
* the grasp module takes the arm (APPROACHING) or holds the object
  (ATTACHED / HOLDING): assistance goes to 'none' -- the learned approach path
  must not keep pulling the operator back towards the pre-grasp while they
  carry the object;
* a grasp that is abandoned (RELEASED / IDLE before the object was ever
  attached): the assistance returns, so the operator can try the approach
  again;
* once the object has been held it stays 'none' for the rest of the run.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from std_msgs.msg import String
from triago_cbf_msgs.msg import GraspStateUpdate


class PickAssistanceGate(Node):

    def __init__(self) -> None:
        super().__init__('pick_assistance_gate')
        self.declare_parameter('assisted_arm', 'left')
        self.declare_parameter('assistance_arm_topic', '/handover/assistance_arm')
        self.declare_parameter('grasp_state_topic', '/grasp_module/grasp_state')
        self.assisted_arm = str(self.get_parameter('assisted_arm').value)
        if self.assisted_arm not in ('left', 'right'):
            raise ValueError(f"assisted_arm must be 'left' or 'right', got '{self.assisted_arm}'")

        self._object_was_held = False
        self._current = None
        qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._pub = self.create_publisher(
            String, str(self.get_parameter('assistance_arm_topic').value), qos)
        self.create_subscription(
            GraspStateUpdate, str(self.get_parameter('grasp_state_topic').value),
            self._grasp_state_callback, 10)
        self._publish(self.assisted_arm)

    def _publish(self, value: str) -> None:
        if value == self._current:
            return
        self._current = value
        self._pub.publish(String(data=value))
        self.get_logger().info(f"Published /handover/assistance_arm = '{value}'.")

    def _grasp_state_callback(self, msg: GraspStateUpdate) -> None:
        if msg.arm != self.assisted_arm:
            return
        phase = msg.grasp_phase
        if phase in (GraspStateUpdate.ATTACHED, GraspStateUpdate.HOLDING):
            self._object_was_held = True
            self._publish('none')
        elif phase == GraspStateUpdate.APPROACHING:
            self._publish('none')
        elif phase in (GraspStateUpdate.RELEASED, GraspStateUpdate.IDLE):
            self._publish('none' if self._object_was_held else self.assisted_arm)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PickAssistanceGate()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
