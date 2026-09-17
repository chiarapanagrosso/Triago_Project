#!/usr/bin/env python3

"""Stage 8: publishes a ProDMPGeneralization specification for a live
start and a chosen goal -- the thin ROS wrapper around
online/reference_generator.py.

[Addition]: not part of any of the three trusted sources. Publishes the
SAME message the existing shared-autonomy arbitrator already subscribes to
(`triago_shared_autonomy_msgs/ProDMPGeneralization`, on
`/prodmp/generalization/<arm>`, latched) -- a safe, like-for-like
replacement candidate for `prodmp_processing`'s own reference generator, no
changes to the arbitrator needed to try it. It does NOT reconstruct the
mean path or its band itself: the message carries only the generalization
inputs, and the arbitrator reconstructs the trajectory distribution from
them plus its own loaded model, exactly as it already does today (see
reference_generator.py's module docstring for the full reasoning).

Deliberately minimal for a first pass: the goal is read from parameters,
not perceived automatically, and a manual `~/generalize` service (matching
Stage 7's demo_recorder_node's own manual-trigger convention) publishes one
fresh generalization at the arm's current live position. Automatic goal
perception and re-triggering are out of this stage's scope.

Usage:
    ros2 run prodmp_learning reference_node --ros-args \\
        -p arm:=left -p model_path:=/path/to/model.npz \\
        -p goal_position:="[0.6, 0.1, 0.75]"
    ros2 service call /reference_node/generalize std_srvs/srv/Trigger
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, HistoryPolicy
from scipy.spatial.transform import Rotation
from std_srvs.srv import Trigger
from triago_qp_msgs.msg import QpState
from triago_shared_autonomy_msgs.msg import ProDMPGeneralization

from prodmp_learning.learning import model_io
from prodmp_learning.online.reference_generator import ReferenceGenerator


class ReferenceNode(Node):
    def __init__(self):
        super().__init__('reference_node')

        self.arm = self.declare_parameter('arm', 'left').get_parameter_value().string_value
        model_path = self.declare_parameter('model_path', '').get_parameter_value().string_value
        self.state_topic = self.declare_parameter(
            'state_topic', '/qp_debug/ee_real').get_parameter_value().string_value
        self.skill_name = self.declare_parameter(
            'skill_name', '').get_parameter_value().string_value
        # NaN sentinel rather than an empty list [Addition]: rclpy cannot
        # infer an array parameter's type from an empty-list default, and a
        # zero default (as prodmp_processing's own goal_orientation
        # parameter uses) is ambiguous with a genuine goal at the origin.
        # Set goal_position before calling ~/generalize (see the module
        # docstring's example); goal_orientation_quat stays NaN for a model
        # with no orientation DMP / a purely positional generalization.
        self.declare_parameter('goal_position', [float('nan')] * 3)
        self.declare_parameter('goal_orientation_quat', [float('nan')] * 4)

        if not model_path:
            raise ValueError("the 'model_path' parameter is required (a .npz from extract_model)")
        self.model = model_io.load_model(model_path)
        self.generator = ReferenceGenerator(self.model)

        self._pose_field = f'ee_pose_{self.arm}'
        self._live_position = None
        self.sub = self.create_subscription(QpState, self.state_topic, self._state_callback, 50)

        latched = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                              durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(
            ProDMPGeneralization, f'/prodmp/generalization/{self.arm}', latched)
        self.generalize_srv = self.create_service(Trigger, '~/generalize', self._handle_generalize)

        self.get_logger().info(
            f"Reference node ready for arm '{self.arm}' (model: {model_path}, "
            f"{self.model.align_method} x {self.model.fit_method}). Set the 'goal_position' "
            f"(and optional 'goal_orientation_quat') parameters, then call ~/generalize.")

    def _state_callback(self, msg: QpState):
        pose = getattr(msg, self._pose_field).position
        self._live_position = np.array([pose.x, pose.y, pose.z])

    def _handle_generalize(self, _request, response):
        if self._live_position is None:
            response.success = False
            response.message = f"No live state received yet on '{self.state_topic}'."
            return response

        goal_position = list(self.get_parameter('goal_position').get_parameter_value().double_array_value)
        if len(goal_position) != 3 or np.isnan(goal_position).any():
            response.success = False
            response.message = "Set the 'goal_position' parameter to 3 numbers [x, y, z] first."
            return response

        goal_orientation = None
        goal_quat = list(self.get_parameter(
            'goal_orientation_quat').get_parameter_value().double_array_value)
        if len(goal_quat) == 4 and not np.isnan(goal_quat).any():
            goal_orientation = Rotation.from_quat(goal_quat)

        spec = self.generator.spec_for(
            live_position=self._live_position, goal_position=goal_position,
            goal_orientation=goal_orientation)
        self.pub.publish(self._to_message(spec))
        response.success = True
        response.message = f"Published generalization #{spec.generation_id} for arm '{self.arm}'."
        return response

    def _to_message(self, spec) -> ProDMPGeneralization:
        msg = ProDMPGeneralization()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.trajectory_frame = ProDMPGeneralization.TRAJECTORY_FRAME_BASE
        msg.arm = self.arm
        msg.skill_name = self.skill_name
        msg.generation_id = spec.generation_id
        msg.start_position = [float(v) for v in spec.start_position]
        msg.goal_position = [float(v) for v in spec.goal_position]
        msg.goal_orientation_rotvec = [float(v) for v in spec.goal_orientation_rotvec]
        msg.tau = float(spec.tau)
        msg.has_orientation = bool(spec.has_orientation)
        # Every fresh call to ~/generalize is a new initialization, not a
        # continuation -- see generation_id's dedup rule in the message
        # definition. Object-frame fields (anchor_id, candidate_id,
        # anchor_pose) are left at their zero/empty defaults: this node
        # only ever publishes TRAJECTORY_FRAME_BASE, matching a plain
        # base-frame reach, not the held-object handover mode.
        msg.preserve_arbitration_state = False
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = ReferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
