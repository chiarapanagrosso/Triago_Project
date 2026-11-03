#!/usr/bin/env python3
"""RViz phase-marker extension for the existing ProDMP reference generator.

The executable name remains ``prodmp_reference_generator``.  This module reuses
``ProDMPReferenceGenerator`` for rollout, target publication and the existing RViz
look, and adds three groups of behavior on top of it:

* optionally replace the ProDMP final goal with one top-down pre-grasp pose for
  a selected graspable box in the canonical frozen perception scene. Real
  trials select the single box by shape; simulation requires ``black_box`` by
  ID. Its pose and full dimensions come from
  ``/perception/world_snapshot`` and are fed to
  the same box-grasp solver used by
  ``triago_teleop_arms.grasp_module_manager``
  (``grasp_goal.source == 'scene_box'``);
* OR track a MOVING held-object handover goal
  (``grasp_goal.source == 'held_object'``): wait for an explicit
  ``HandoverSkillActivation`` before initializing at all, then generalize the
  left ProDMP ONCE against the held-object pose observed at that moment and
  publish a single ``triago_shared_autonomy_msgs/ProDMPGeneralization``
  message with ``trajectory_frame=TRAJECTORY_FRAME_OBJECT`` -- this is the
  "Option A hybrid-frame shared autonomy" architecture: the arbitrator
  converts this one-shot base-frame trajectory into the held-object frame and
  caches it there, so ordinary object motion during the handover NEVER
  triggers another ProDMP generalization or trajectory-table rebuild (see
  shared_autonomy_arbitrator/arbitrator_node.py's ArmContext.trajectory_frame
  and the repo's left-handover steering note). This SUPERSEDES the earlier
  "minimum viable online-retargeting fallback" (repeatedly recomputing the
  world-frame goal and republishing generalization with preserve_state=True
  on every held-object pose update), which is now removed for the
  held_object goal source. It also SUPERSEDES the intermediate Option A
  left-only typed ``triago_cbf_msgs/ObjectRelativeProDMPInit`` contract on a
  separate topic (``/prodmp/object_relative_init/left``): under the unified
  ProDMP generalization interface (triago-unified-prodmp-generalization-
  migration-handoff), the SAME ``/prodmp/generalization/<arm>`` topic and
  message type carries both the right (base-frame) and left (object-frame)
  generalization specifications;
"""

from __future__ import annotations

import os

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, Pose, PoseStamped
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy)
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool
from triago_cbf_msgs.msg import HandoverSkillActivation
from triago_perception_msgs.msg import PerceivedObject, PerceivedScene
from triago_shared_autonomy_msgs.msg import ProDMPGeneralization
from visualization_msgs.msg import Marker, MarkerArray

from prodmp_processing.prodmp_reference_generator import ProDMPReferenceGenerator
from prodmp_processing.prodmp_core import required_settle_time
from prodmp_processing.prodmp_extractor import (
    _quat_conjugate, _quat_multiply, _quat_to_rotvec, rotvec_to_quaternion)
from triago_teleop_arms.grasp_module_manager import (
    DiscreteBoxGraspSolver,
    TopDownGraspSolver,
)
from triago_teleop_arms.handover_grasp_band import (
    clamp_to_range,
    cylinder_receiver_candidates,
    usable_half_length,
)


class ProDMPReferenceGeneratorWithArbitratorPhase(ProDMPReferenceGenerator):
    """Existing reference generator plus grasp-goal and phase RViz markers."""

    def __init__(self):
        self._rviz_pos_plan = None
        self._rviz_quat_plan = None
        self._grasp_goal_wait_logged = False
        self._scene_box = None
        self._scene_box_count_logged = None

        # Super() builds the normal reference generator: it loads the model,
        # captures EE state later, and publishes the standard ProDMP targets.
        super().__init__()

        defaults = self._load_reference_default_params()
        # Extra RViz-only parameters. They are intentionally local to the
        # reference generator, because this is the node that owns the actual
        # startup-generalized rollout shown in RViz.
        self.declare_parameter(
            'rviz_show_orientation_arrows',
            bool(defaults.get('rviz_show_orientation_arrows', False)))
        # Which goal source drives this instance's ProDMP generalisation:
        #   'scene_box'    (default) -- one static top-down pre-grasp target
        #                   derived from a graspable box in the canonical
        #                   frozen PerceivedScene. selection_mode determines
        #                   whether shape-only or object-ID selection is used.
        #   'held_object'  -- the left-handover behavior (handoff Section 7):
        #                   wait for an explicit HandoverSkillActivation, then
        #                   track a MOVING goal derived from the live
        #                   held-object pose composed with the activation's
        #                   locked object-relative pregrasp transform. See
        #                   _setup_held_object_goal_source below.
        self.declare_parameter(
            'grasp_goal.source', defaults.get('grasp_goal.source', 'scene_box'))
        self.grasp_goal_source = str(
            self.get_parameter('grasp_goal.source').value).strip().lower()
        if self.grasp_goal_source not in ('scene_box', 'held_object'):
            self.get_logger().warn(
                f"Unknown grasp_goal.source '{self.grasp_goal_source}'; expected "
                "'scene_box' or 'held_object'. Falling back to 'scene_box'.")
            self.grasp_goal_source = 'scene_box'

        # Optional grasp-derived goal.  This deliberately bypasses the grasp
        # module's action/activation-radius gate: at startup we compute a single
        # top-down pre-grasp target for the detected box and use it as the
        # ProDMP generalisation goal.
        self.declare_parameter(
            'grasp_goal.enabled', bool(defaults.get('grasp_goal.enabled', False)))
        self.declare_parameter(
            'grasp_goal.scene_topic',
            defaults.get('grasp_goal.scene_topic', '/perception/world_snapshot'))
        self.declare_parameter(
            'grasp_goal.reference_frame',
            defaults.get('grasp_goal.reference_frame', 'base_footprint'))
        self.declare_parameter(
            'grasp_goal.require_converged_scene',
            bool(defaults.get('grasp_goal.require_converged_scene', True)))
        self.declare_parameter(
            'grasp_goal.selection_mode',
            defaults.get('grasp_goal.selection_mode', 'single_box'))
        self.declare_parameter(
            'grasp_goal.object_id', defaults.get('grasp_goal.object_id', ''))
        self.declare_parameter(
            'grasp_goal.pregrasp_distance_m',
            float(defaults.get('grasp_goal.pregrasp_distance_m', 0.18)))
        self.declare_parameter(
            'grasp_goal.top_down_pregrasp_distance_m',
            float(defaults.get('grasp_goal.top_down_pregrasp_distance_m', 0.18)))
        # The grasp module raises every TOP-DOWN pre-grasp (GRASP READY) pose by
        # grasp_module.pregrasp_height_offset_m along the table normal
        # (GraspModuleManager._raise_pregrasp). The ProDMP goal must be that same
        # pose, or the operator finishes the path 5 cm below the pose where the
        # grasp module actually declares GRASP READY. Keep in sync with
        # teleop_sim.yaml / teleop_robot.yaml.
        self.declare_parameter(
            'grasp_goal.pregrasp_height_offset_m',
            float(defaults.get('grasp_goal.pregrasp_height_offset_m', 0.0)))
        # How a CYLINDER is grasped for the goal: 'top_down' (default, the
        # TopDownGraspSolver pose above it) or 'lateral' (a side grasp whose
        # orientation is the model's learned final orientation; see
        # _resolve_lateral_cylinder_goal).
        self.declare_parameter(
            'grasp_goal.cylinder_grasp',
            str(defaults.get('grasp_goal.cylinder_grasp', 'top_down')))
        self.declare_parameter(
            'grasp_goal.cylinder_end_margin_fraction',
            float(defaults.get('grasp_goal.cylinder_end_margin_fraction', 0.20)))
        self.declare_parameter(
            'grasp_goal.cylinder_angle_samples',
            int(defaults.get('grasp_goal.cylinder_angle_samples', 72)))
        self.declare_parameter(
            'grasp_goal.learned_orientation_max_error_rad',
            float(defaults.get('grasp_goal.learned_orientation_max_error_rad', 0.80)))
        self.declare_parameter(
            'grasp_goal.top_down_candidate_index',
            int(defaults.get('grasp_goal.top_down_candidate_index', 0)))
        self.declare_parameter(
            'grasp_goal.use_orientation',
            bool(defaults.get('grasp_goal.use_orientation', True)))
        # --- held_object goal-source parameters (Option A hybrid-frame) -----
        self.declare_parameter(
            'grasp_goal.skill_command_topic',
            defaults.get('grasp_goal.skill_command_topic', 'handover/left_skill_command'))
        self.declare_parameter(
            'grasp_goal.held_object_pose_topic',
            defaults.get('grasp_goal.held_object_pose_topic', '/handover/held_object_pose'))
        self.declare_parameter(
            'grasp_goal.held_object_valid_topic',
            defaults.get('grasp_goal.held_object_valid_topic', '/handover/held_object_valid'))
        # NOTE: grasp_goal.object_relative_init_topic REMOVED (unified ProDMP
        # generalization migration): the held_object goal source now
        # publishes on the SAME /prodmp/generalization/<arm> topic as every
        # other generator, via the base class's generalization_pub (see
        # _generalization_runtime_context override below). There is no
        # separate one-shot init topic any more.
        # DEPRECATED / OBSOLETE for the Option A hybrid-frame control path
        # (brief Section 4.2: "Remove the live-regeneralization control
        # path"). No longer read by _resolve_held_object_goal_pose /
        # _held_object_pose_callback_for_goal below -- ordinary held-object
        # pose updates now only cache the live pose for RViz/diagnostics and
        # NEVER trigger a ProDMP regeneralization or trajectory-table
        # rebuild. Kept declared (default-only, unused) so an existing
        # override in a params file does not fail to load; do not add new
        # call sites that read these.
        self.declare_parameter(
            'grasp_goal.retarget_translation_threshold_m',
            float(defaults.get('grasp_goal.retarget_translation_threshold_m', 0.003)))
        self.declare_parameter(
            'grasp_goal.retarget_rotation_threshold_rad',
            float(defaults.get('grasp_goal.retarget_rotation_threshold_rad', 0.0175)))
        self.declare_parameter(
            'grasp_goal.retarget_max_rate_hz',
            float(defaults.get('grasp_goal.retarget_max_rate_hz', 20.0)))
        # Explicit mode flags (Option A brief, Section 13, prodmp_params.yaml
        # bullet list). trajectory_runtime_frame is informational/logging
        # only from this node's side (the arbitrator is the one that
        # actually branches on ArmContext.trajectory_frame); publish_live_
        # regeneralization MUST stay false for the held_object goal source
        # under Option A -- true would resurrect the removed live-retarget
        # control path this refactor deletes. Not intended to be set true in
        # this codebase; kept as an explicit, visible switch rather than a
        # silently-hardcoded assumption.
        self.declare_parameter(
            'grasp_goal.trajectory_runtime_frame',
            defaults.get('grasp_goal.trajectory_runtime_frame', 'object'))
        self.declare_parameter(
            'grasp_goal.publish_live_regeneralization',
            bool(defaults.get('grasp_goal.publish_live_regeneralization', False)))

        self.grasp_goal_skill_command_topic = str(
            self.get_parameter('grasp_goal.skill_command_topic').value)
        self.grasp_goal_held_object_pose_topic = str(
            self.get_parameter('grasp_goal.held_object_pose_topic').value)
        self.grasp_goal_held_object_valid_topic = str(
            self.get_parameter('grasp_goal.held_object_valid_topic').value)
        self.grasp_goal_trajectory_runtime_frame = str(
            self.get_parameter('grasp_goal.trajectory_runtime_frame').value).strip().lower()
        self.grasp_goal_publish_live_regeneralization = bool(
            self.get_parameter('grasp_goal.publish_live_regeneralization').value)
        if self.grasp_goal_publish_live_regeneralization:
            self.get_logger().warn(
                "grasp_goal.publish_live_regeneralization=true is NOT supported by "
                "this node's held_object goal source any more (Option A hybrid-frame "
                "removed the live-regeneralization control path); this flag is "
                "ignored and no live retarget will be published regardless.")

        # Held-object goal-source state (only used when
        # grasp_goal_source == 'held_object').
        self._skill_active = False
        self._skill_context = None       # dict with candidate transform, etc.
        self._held_object_valid = False
        self._held_object_position = None
        self._held_object_orientation = None
        # RViz-only cache of the object pose active at initialization time,
        # used purely to transform the object-relative visualization plan
        # (plan_position_object/plan_orientation_object) with the LIVE object
        # pose every publish -- this path never feeds the arbitrator or QP
        # (Option A brief, Section 4.4).
        self._anchor_object_position = None
        self._anchor_object_orientation = None

        self.rviz_show_orientation_arrows = bool(
            self.get_parameter('rviz_show_orientation_arrows').value)

        self.grasp_goal_enabled = bool(self.get_parameter('grasp_goal.enabled').value)
        self.grasp_goal_object_id = ''
        self.grasp_goal_scene_topic = str(
            self.get_parameter('grasp_goal.scene_topic').value)
        self.grasp_goal_reference_frame = str(
            self.get_parameter('grasp_goal.reference_frame').value)
        self.grasp_goal_require_converged_scene = bool(
            self.get_parameter('grasp_goal.require_converged_scene').value)
        self.grasp_goal_selection_mode = str(
            self.get_parameter('grasp_goal.selection_mode').value).strip().lower()
        self.grasp_goal_configured_object_id = str(
            self.get_parameter('grasp_goal.object_id').value).strip()
        if self.grasp_goal_selection_mode not in ('single_box', 'object_id'):
            self.get_logger().warn(
                f"Unknown grasp_goal.selection_mode "
                f"'{self.grasp_goal_selection_mode}'; expected 'single_box' or "
                "'object_id'. Falling back to 'single_box'.")
            self.grasp_goal_selection_mode = 'single_box'
        if (self.grasp_goal_selection_mode == 'object_id'
                and not self.grasp_goal_configured_object_id):
            raise ValueError(
                "grasp_goal.object_id must be non-empty when "
                "grasp_goal.selection_mode='object_id'")
        self.grasp_goal_pregrasp_distance = float(
            self.get_parameter('grasp_goal.pregrasp_distance_m').value)
        self.grasp_goal_top_down_pregrasp_distance = float(
            self.get_parameter('grasp_goal.top_down_pregrasp_distance_m').value)
        self.grasp_goal_pregrasp_height_offset = float(
            self.get_parameter('grasp_goal.pregrasp_height_offset_m').value)
        self.grasp_goal_top_down_candidate_index = int(
            self.get_parameter('grasp_goal.top_down_candidate_index').value)
        self.grasp_goal_use_orientation = bool(
            self.get_parameter('grasp_goal.use_orientation').value)
        self.grasp_goal_cylinder_grasp = str(
            self.get_parameter('grasp_goal.cylinder_grasp').value).strip().lower()
        if self.grasp_goal_cylinder_grasp not in ('top_down', 'lateral'):
            self.get_logger().warn(
                f"Unknown grasp_goal.cylinder_grasp '{self.grasp_goal_cylinder_grasp}'; "
                "expected 'top_down' or 'lateral'. Falling back to 'top_down'.")
            self.grasp_goal_cylinder_grasp = 'top_down'
        self.grasp_goal_cylinder_end_margin_fraction = float(
            self.get_parameter('grasp_goal.cylinder_end_margin_fraction').value)
        self.grasp_goal_cylinder_angle_samples = max(
            8, int(self.get_parameter('grasp_goal.cylinder_angle_samples').value))
        self.grasp_goal_learned_orientation_max_error = float(
            self.get_parameter('grasp_goal.learned_orientation_max_error_rad').value)
        if self.grasp_goal_source == 'held_object':
            self._setup_held_object_goal_source()
        elif self.grasp_goal_enabled:
            scene_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.sub_scene_for_goal = self.create_subscription(
                PerceivedScene, self.grasp_goal_scene_topic,
                self._scene_for_goal_callback, scene_qos)
            self.get_logger().info(
                "Perception-derived ProDMP goal enabled: "
                f"selection_mode='{self.grasp_goal_selection_mode}', "
                f"object_id='{self.grasp_goal_configured_object_id}', "
                f"scene='{self.grasp_goal_scene_topic}', "
                f"top_down_candidate={self.grasp_goal_top_down_candidate_index}, "
                f"reference_frame='{self.grasp_goal_reference_frame}'.")

    def _load_reference_default_params(self) -> dict:
        try:
            package_share_dir = get_package_share_directory('prodmp_processing')
            default_yaml_path = os.path.join(package_share_dir, 'config', 'prodmp_params.yaml')
            with open(default_yaml_path, 'r') as file:
                yaml_content = yaml.safe_load(file) or {}
            return yaml_content.get('prodmp_reference_generator', {}).get('ros__parameters', {}) or {}
        except Exception as exc:  # pragma: no cover
            self.get_logger().warn(
                f"Could not read ProDMP reference defaults for RViz/grasp options: {exc}")
            return {}

    def _scene_for_goal_callback(self, scene: PerceivedScene) -> None:
        """Cache the selected valid graspable box from the frozen scene.

        Real trials use semantic/geometric selection because RGB-D track IDs are
        not stable across runs. Simulation can instead require the deterministic
        ``black_box`` ID. The snapshot already uses the QP/grasp reference frame,
        so no Gazebo world-to-base transform is involved in either mode.
        """
        if self.initialized:
            return
        if (scene.header.frame_id
                and scene.header.frame_id != self.grasp_goal_reference_frame):
            self.get_logger().error(
                f"Ignoring PerceivedScene in frame '{scene.header.frame_id}'; "
                f"expected '{self.grasp_goal_reference_frame}'.")
            self._scene_box = None
            return
        if scene.stale:
            self.get_logger().warn(
                "Ignoring stale PerceivedScene while resolving the pick goal.")
            self._scene_box = None
            return
        if self.grasp_goal_require_converged_scene and not scene.converged:
            self.get_logger().info(
                "Waiting for a converged PerceivedScene before resolving the pick goal.")
            self._scene_box = None
            return

        boxes = []
        for obj in scene.objects:
            if obj.role != PerceivedObject.ROLE_GRASPABLE:
                continue
            # SHAPE_BOX is always eligible, in every selection mode (unchanged
            # behavior). SHAPE_CYLINDER is eligible only when a specific
            # object was explicitly requested by id -- a cylinder is never
            # picked up implicitly by the generic "the one box on the table"
            # (single_box) mode, since that mode's whole premise is that
            # there is exactly one box. This keeps single_box selection
            # box-only exactly as before.
            if obj.shape_type == PerceivedObject.SHAPE_BOX:
                pass
            elif (obj.shape_type == PerceivedObject.SHAPE_CYLINDER
                    and self.grasp_goal_selection_mode == 'object_id'):
                pass
            else:
                continue
            if (self.grasp_goal_selection_mode == 'object_id'
                    and obj.object_id != self.grasp_goal_configured_object_id):
                continue
            if obj.lifecycle_state in (
                    PerceivedObject.STATE_TENTATIVE, PerceivedObject.STATE_STALE):
                continue

            dimensions = np.asarray(obj.dimensions, dtype=float)
            position = np.array([
                obj.pose.position.x, obj.pose.position.y, obj.pose.position.z],
                dtype=float)
            orientation = np.array([
                obj.pose.orientation.x, obj.pose.orientation.y,
                obj.pose.orientation.z, obj.pose.orientation.w], dtype=float)
            # A box needs 3 finite positive dimensions (x, y, z); a cylinder
            # needs 2 (diameter, length) -- see gazebo_groundtruth_obstacles.
            # py's _shape_and_dimensions for the [diameter, length] ordering.
            required_dims = 3 if obj.shape_type == PerceivedObject.SHAPE_BOX else 2
            if (dimensions.shape[0] < required_dims
                    or not np.all(np.isfinite(dimensions[:required_dims]))
                    or np.any(dimensions[:required_dims] <= 0.0)
                    or not np.all(np.isfinite(position))
                    or not np.all(np.isfinite(orientation))
                    or np.linalg.norm(orientation) < 1e-6):
                self.get_logger().warn(
                    f"Ignoring invalid geometry for '{obj.object_id}'.")
                continue

            orientation /= np.linalg.norm(orientation)
            if obj.shape_type == PerceivedObject.SHAPE_BOX:
                dims = {
                    'x': float(dimensions[0]),
                    'y': float(dimensions[1]),
                    'z': float(dimensions[2]),
                }
            else:
                dims = {
                    'diameter': float(dimensions[0]),
                    'length': float(dimensions[1]),
                }
            boxes.append((
                str(obj.object_id), position, orientation, dims,
                obj.shape_type,
            ))

        if len(boxes) != 1:
            self._scene_box = None
            if self._scene_box_count_logged != len(boxes):
                selector = (
                    f"object_id='{self.grasp_goal_configured_object_id}'"
                    if self.grasp_goal_selection_mode == 'object_id'
                    else 'the single graspable SHAPE_BOX')
                self.get_logger().error(
                    f"Pick-goal selection for {selector} resolved to "
                    f"{len(boxes)} candidate objects. The ProDMP remains "
                    "uninitialized.")
                self._scene_box_count_logged = len(boxes)
            return

        previous_id = None if self._scene_box is None else self._scene_box[0]
        self._scene_box = boxes[0]
        self._scene_box_count_logged = None
        self.grasp_goal_object_id = boxes[0][0]
        self._grasp_goal_wait_logged = False
        if previous_id != self.grasp_goal_object_id:
            self.get_logger().info(
                f"Selected perceived object '{self.grasp_goal_object_id}' "
                f"with dimensions {list(boxes[0][3].values())} m as the "
                "pick target.")

    def _raised_pregrasp(self, pregrasp_pos):
        """The pose where the grasp module declares GRASP READY for a top-down
        grasp: the solver's pre-grasp lifted along the vertical by
        grasp_goal.pregrasp_height_offset_m (mirrors
        GraspModuleManager._raise_pregrasp)."""
        offset = float(getattr(self, 'grasp_goal_pregrasp_height_offset', 0.0))
        return np.asarray(pregrasp_pos, dtype=float) + np.array([0.0, 0.0, offset])

    def _resolve_grasp_goal_pose(self, ee_position=None, ee_orientation=None):
        if self._scene_box is None:
            if not self._grasp_goal_wait_logged:
                self.get_logger().info(
                    "Waiting for one perceived graspable object on "
                    f"'{self.grasp_goal_scene_topic}' before initializing the ProDMP goal.")
                self._grasp_goal_wait_logged = True
            return None

        object_id, object_position, object_orientation, dimensions, shape_type = (
            self._scene_box)

        if (shape_type == PerceivedObject.SHAPE_CYLINDER
                and getattr(self, 'grasp_goal_cylinder_grasp', 'top_down') == 'lateral'):
            return self._resolve_lateral_cylinder_goal(
                object_id, object_position, object_orientation, dimensions,
                ee_orientation)

        if shape_type == PerceivedObject.SHAPE_CYLINDER:
            # A standing cylinder offers no box-style side faces to pinch,
            # and its round top face can't be pinched by a parallel gripper
            # either -- the only sensible parallel-jaw grasp is a top-down
            # descent that closes around the diameter, at whatever wrist
            # angle the arm currently has (the cylinder looks the same from
            # every angle, so there is exactly one candidate, not several).
            # TopDownGraspSolver already implements exactly this for the
            # regular (non-ProDMP) grasp state machine's cylinder objects
            # (see grasp_module_manager.py's 'top_down_only' generator); it
            # needs the live EE pose to compute that wrist angle, unlike the
            # box solver below.
            if ee_position is None or ee_orientation is None:
                self.get_logger().info(
                    "Waiting for the current end-effector pose before "
                    f"resolving a cylinder pick goal for {object_id}.")
                return None
            solver = TopDownGraspSolver(
                pregrasp_distance=self.grasp_goal_top_down_pregrasp_distance,
                half_height=dimensions['length'] / 2.0)
            pregrasp_pos, pregrasp_ori, grasp_pos = solver.solve(
                ee_position, ee_orientation, object_position, object_orientation)
            return self._raised_pregrasp(pregrasp_pos), pregrasp_ori, grasp_pos, 0

        solver = DiscreteBoxGraspSolver(
            pregrasp_distance=self.grasp_goal_pregrasp_distance,
            top_down_pregrasp_distance=self.grasp_goal_top_down_pregrasp_distance)
        candidates = solver.solve(
            object_position, object_orientation, dimensions)
        # DiscreteBoxGraspSolver: 8 lateral candidates (4 faces × 2 z-signs)
        # followed by 4 top-down candidates. Slice at [8:] to get top-down only.
        top_down_candidates = candidates[8:]
        if not top_down_candidates:
            self.get_logger().error(
                f"No top-down box grasp candidates computed for {object_id}.")
            return None

        idx = max(0, min(len(top_down_candidates) - 1, self.grasp_goal_top_down_candidate_index))
        pregrasp_pos, pregrasp_ori, grasp_pos = top_down_candidates[idx]
        return self._raised_pregrasp(pregrasp_pos), pregrasp_ori, grasp_pos, idx

    def _learned_terminal_orientation(self, ee_orientation):
        """The orientation the demonstrations end with, q0_nom * Exp(g_ori_nom).
        Without an orientation model, the live EE orientation (or None)."""
        if (getattr(self, 'has_orientation', False)
                and getattr(self, 'q0_nom', None) is not None
                and getattr(self, 'g_ori_nom', None) is not None):
            return (Rotation.from_quat(self.q0_nom)
                    * Rotation.from_rotvec(self.g_ori_nom)).as_quat()
        return None if ee_orientation is None else np.asarray(ee_orientation, dtype=float)

    def _resolve_lateral_cylinder_goal(self, object_id, object_position,
                                       object_orientation, dimensions, ee_orientation):
        """Side-grasp pre-grasp of a cylinder, with the learned final orientation.

        The goal is the pose the gripper must reach to grasp the cylinder with
        the orientation the demonstrations end with: among the lateral
        candidates around the cylinder (every yaw, both wrist signs) at one
        axial height, the one closest to that orientation. Its position is
        the goal, so the learned path follows the cylinder wherever it stands.

        The axial height is the demonstrated pre-grasp height relative to the
        cylinder (the cylinder stands on the table, so its centre height does
        not change when it is moved), kept inside the usable part of the axis.
        Lateral pre-grasps are not raised by pregrasp_height_offset_m (it only
        applies to top-down grasps).
        """
        diameter, length = float(dimensions['diameter']), float(dimensions['length'])
        reference_orientation = self._learned_terminal_orientation(ee_orientation)
        if reference_orientation is None:
            self.get_logger().info(
                "Waiting for the learned final orientation or the current "
                f"end-effector pose before resolving a lateral pick goal for {object_id}.")
            return None

        axis = Rotation.from_quat(object_orientation).apply([0.0, 0.0, 1.0])
        usable = usable_half_length(
            length, self.grasp_goal_cylinder_end_margin_fraction)
        axial = clamp_to_range(
            float(np.dot(np.asarray(self.g_nom, dtype=float) - object_position, axis)),
            (-usable, usable))
        pregrasp_distance = max(
            self.grasp_goal_pregrasp_distance, 0.5 * diameter + 0.02)
        candidates = cylinder_receiver_candidates(
            object_position, object_orientation, diameter, axial,
            pregrasp_distance, self.grasp_goal_cylinder_angle_samples)

        reference = Rotation.from_quat(reference_orientation)
        errors = [(reference.inv() * Rotation.from_quat(orientation)).magnitude()
                  for _pregrasp, orientation, _grasp in candidates]
        index = int(np.argmin(errors))
        error = float(errors[index])
        if (not np.isfinite(error)
                or error > self.grasp_goal_learned_orientation_max_error):
            self.get_logger().error(
                f"No lateral grasp of '{object_id}' is compatible with the learned "
                f"final orientation: best error={error:.3f} rad, allowed<="
                f"{self.grasp_goal_learned_orientation_max_error:.3f} rad. The "
                "ProDMP remains uninitialized.")
            return None
        pregrasp_pos, orientation, grasp_pos = candidates[index]
        self.get_logger().info(
            f"Lateral grasp of '{object_id}': axial={axial:+.3f} m, "
            f"orientation error to the learned final orientation={error:.3f} rad.")
        return (np.asarray(pregrasp_pos, dtype=float),
                np.asarray(orientation, dtype=float),
                np.asarray(grasp_pos, dtype=float), index)

    def ee_callback(self, msg):
        """Capture EE pose, optionally replacing the goal with a grasp-derived one."""
        if self.initialized:
            return

        if self.grasp_goal_source == 'held_object':
            resolved = self._resolve_held_object_goal_pose()
            if resolved is None:
                if self._skill_active:
                    # Armed but cannot initialize yet: say what it is waiting for.
                    self.get_logger().warn(
                        f"[{self.arm}] Handover skill armed but not initialized: "
                        f"held_object_valid={self._held_object_valid}, "
                        f"held_object_pose_received={self._held_object_position is not None}.",
                        throttle_duration_sec=5.0)
                return
            goal_position, goal_orientation = resolved
            self.goal_position_param = goal_position
            if self.grasp_goal_use_orientation:
                self.goal_orientation_param = goal_orientation
            self.use_nominal_goal = False
            # Anchor pose used for THIS resolution -- captured before
            # super().ee_callback() runs so it exactly matches the start/goal
            # composed above (Option A brief, Section 4.1: "Capture the
            # current left EE pose" + "Compose the locked candidate with the
            # current held-object pose"). This is the p_anchor/R_anchor the
            # arbitrator will use to convert the base-frame trajectory into
            # the object frame -- it must be the SAME pose used to compute
            # goal_position/goal_orientation above, not a later sample.
            # Cache the anchor BEFORE calling super().ee_callback(): that
            # call ends by invoking self._publish_generalization(), whose
            # _generalization_runtime_context() override below reads
            # self._anchor_object_position/_anchor_object_orientation to
            # populate the unified ProDMPGeneralization message's anchor_id/
            # candidate_id/anchor_pose fields for THIS activation. Must be
            # the SAME object pose used to compute goal_position/
            # goal_orientation above, not a later sample.
            self._anchor_object_position = self._held_object_position.copy()
            self._anchor_object_orientation = self._held_object_orientation.copy()
            super().ee_callback(msg)
            if self.initialized:
                self.get_logger().info(
                    f"Left handover skill INITIALIZED (Option A hybrid-frame, unified "
                    f"ProDMP generalization interface): "
                    f"object='{self._skill_context['object_id']}', "
                    f"candidate_id={self._skill_context['candidate_id']}, "
                    f"goal={np.round(goal_position, 3)}. Published ONE-SHOT "
                    f"ProDMPGeneralization(trajectory_frame=OBJECT) on "
                    f"/prodmp/generalization/{self.arm}; the arbitrator now owns "
                    "converting/caching this trajectory in the object frame. "
                    "Held-object motion will NOT trigger another initialization "
                    "for this activation.")
            else:
                # Initialization did not succeed (e.g. super().ee_callback
                # returned early for some other reason); clear the anchor so
                # a stale value is never read by a later, unrelated
                # generalization publish.
                self._anchor_object_position = None
                self._anchor_object_orientation = None
            return

        if getattr(self, 'grasp_goal_enabled', False):
            # Only the cylinder path (TopDownGraspSolver) actually needs the
            # live EE pose -- extracted the same way the base class's own
            # ee_callback does, since this runs before super().ee_callback().
            ee_pose = getattr(msg, self._ee_field)
            ee_position = np.array([
                ee_pose.position.x, ee_pose.position.y, ee_pose.position.z],
                dtype=float)
            ee_orientation = np.array([
                ee_pose.orientation.x, ee_pose.orientation.y,
                ee_pose.orientation.z, ee_pose.orientation.w], dtype=float)
            resolved = self._resolve_grasp_goal_pose(ee_position, ee_orientation)
            if resolved is None:
                return
            pregrasp_pos, pregrasp_ori, grasp_pos, idx = resolved
            self.goal_position_param = np.asarray(pregrasp_pos, dtype=float)
            use_resolved_orientation = self._use_resolved_goal_orientation()
            if use_resolved_orientation:
                self.goal_orientation_param = np.asarray(pregrasp_ori, dtype=float)
            self.use_nominal_goal = False
            self.get_logger().info(
                f"Using {self.grasp_goal_object_id} pre-grasp as ProDMP goal: "
                f"candidate={idx}, pregrasp={np.round(pregrasp_pos, 3)}, "
                f"grasp={np.round(grasp_pos, 3)}, "
                f"orientation={np.round(pregrasp_ori, 4) if use_resolved_orientation else 'nominal'}")

        super().ee_callback(msg)

    # ------------------------------------------------------------------
    # held_object goal source (handoff Section 7: minimum viable
    # online-retargeting fallback)
    # ------------------------------------------------------------------
    def _use_resolved_goal_orientation(self) -> bool:
        """Whether the pick goal's orientation replaces the model's own.

        The top-down solver copies the EE's CURRENT wrist yaw (a cylinder looks
        the same from every angle), which is the home pose's yaw, not the one
        the demonstrations ended with -- on the shield_world demos the two
        differ by ~146 deg, so the generalized orientation path rotated the
        other way. A prodmp_learning model therefore keeps its own demonstrated
        goal orientation and takes only the goal POSITION from the solver; the
        grasp module tracks the real wrist yaw at grasp time anyway.
        """
        return bool(self.grasp_goal_use_orientation) and self.learning_model is None

    def _setup_held_object_goal_source(self) -> None:
        """Wire the subscriptions for the held_object goal source.

        Initialization does NOT happen here: this node stays uninitialized
        (no ProDMP rollout, no target publication) until an explicit
        HandoverSkillActivation with active=true arrives AND the held-object
        tracker reports the SAME object_id as valid AND this arm's own EE
        pose has been observed at least once (see ee_callback above). This
        matches the handoff's requirement that the left skill "becomes
        eligible only after the right-arm LIFT has completed" -- the
        activation message itself is only published once that has happened
        (see triago_teleop_arms/handover_task_coordinator.py).
        """
        activation_qos = QoSProfile(
            depth=1, history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sub_skill_activation = self.create_subscription(
            HandoverSkillActivation, self.grasp_goal_skill_command_topic,
            self._skill_activation_callback, activation_qos)
        self.sub_held_object_valid = self.create_subscription(
            Bool, self.grasp_goal_held_object_valid_topic,
            self._held_object_valid_callback, 10)
        self.sub_held_object_pose_for_goal = self.create_subscription(
            PoseStamped, self.grasp_goal_held_object_pose_topic,
            self._held_object_pose_callback_for_goal, 10)
        # No separate one-shot init publisher any more (unified ProDMP
        # generalization migration): initialization is published on the
        # SAME /prodmp/generalization/<arm> topic as every other generator,
        # via the base class's self.generalization_pub (see
        # _generalization_runtime_context override below).
        self.get_logger().info(
            "Held-object goal source enabled (Option A hybrid-frame, unified ProDMP "
            f"generalization interface): waiting for HandoverSkillActivation on "
            f"'{self.grasp_goal_skill_command_topic}' before initializing this arm's "
            f"ProDMP skill and publishing ONE ProDMPGeneralization "
            f"(trajectory_frame=OBJECT) on /prodmp/generalization/{self.arm}.")

    def _skill_activation_callback(self, msg: HandoverSkillActivation) -> None:
        if msg.receiver_arm != self.arm:
            # Not silent: an activation that never matches any generator
            # (e.g. receiver_arm and the generator's arm out of step) otherwise
            # looks exactly like an activation that was never sent.
            self.get_logger().warn(
                f"Ignoring HandoverSkillActivation for receiver_arm='{msg.receiver_arm}' "
                f"(object='{msg.object_id}', active={msg.active}): this node drives "
                f"arm '{self.arm}'.")
            return
        if not msg.active:
            if self._skill_active:
                self.get_logger().info(
                    f"Left handover skill DEACTIVATED for '{msg.object_id}': clearing "
                    "stale references. A later activation will reinitialize from scratch.")
            self._skill_active = False
            self._skill_context = None
            self.initialized = False
            self._anchor_object_position = None
            self._anchor_object_orientation = None
            return

        transform = msg.candidate_object_to_pregrasp
        relative_position = np.array([
            transform.translation.x, transform.translation.y, transform.translation.z])
        relative_orientation = np.array([
            transform.rotation.x, transform.rotation.y,
            transform.rotation.z, transform.rotation.w])
        self._skill_context = {
            'object_id': msg.object_id,
            'giver_arm': msg.giver_arm,
            'candidate_id': int(msg.candidate_id),
            'relative_position': relative_position,
            'relative_orientation': relative_orientation,
        }
        self._skill_active = True
        self.get_logger().info(
            f"Left handover skill ARMED for '{msg.object_id}' "
            f"(candidate_id={msg.candidate_id}, giver={msg.giver_arm}). Waiting for "
            "held-object validity and this arm's EE pose to initialize.")

    def _held_object_valid_callback(self, msg: Bool) -> None:
        self._held_object_valid = bool(msg.data)

    def _held_object_pose_callback_for_goal(self, msg: PoseStamped) -> None:
        """Cache the live held-object pose ONLY (RViz visualization + used
        once by ee_callback to resolve the initialization goal). Option A
        hybrid-frame REMOVES the previous live-regeneralization control
        path: this callback must NEVER call a ProDMP regeneralization or
        trajectory-table rebuild in response to ordinary object motion --
        that responsibility now belongs entirely to the arbitrator's
        per-tick object-frame transform (see
        shared_autonomy_arbitrator/arbitrator_node.py's
        _run_object_frame_arbitration). The removed call here was
        self._maybe_retarget_held_object_goal(); do not reintroduce it."""
        self._held_object_position = np.array([
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        self._held_object_orientation = np.array([
            msg.pose.orientation.x, msg.pose.orientation.y,
            msg.pose.orientation.z, msg.pose.orientation.w])

    def _resolve_held_object_goal_pose(self):
        """Compose the live held-object pose with the locked candidate
        transform to get the world-frame goal, gated on activation + validity."""
        if not self._skill_active or self._skill_context is None:
            return None
        if not self._held_object_valid:
            return None
        if self._held_object_position is None or self._held_object_orientation is None:
            return None
        return self._compute_world_goal_from_held_object()

    def _compute_world_goal_from_held_object(self):
        """T_base_goal(t) = T_base_object_live(t) * T_object_selected_pregrasp
        (handoff Section 9.2) -- the central runtime behavior: translating or
        rotating the giver arm after grasp/LIFT moves this goal coherently."""
        R_obj = Rotation.from_quat(self._held_object_orientation)
        goal_position = (
            self._held_object_position
            + R_obj.apply(self._skill_context['relative_position']))
        goal_orientation = (
            R_obj * Rotation.from_quat(self._skill_context['relative_orientation'])).as_quat()
        return goal_position, goal_orientation

    def _generalization_runtime_context(self) -> dict:
        """Override the base class's hook (triago-unified-prodmp-
        generalization-migration-handoff, Section 5.3) for the held_object
        goal source ONLY: return TRAJECTORY_FRAME_OBJECT plus the locked
        candidate's object_id/candidate_id and the anchor pose cached by
        ee_callback just before calling super().ee_callback() (which is what
        triggers this hook, via _publish_generalization()). For every other
        goal source (scene_box), defer entirely to the base class's
        implementation (base-frame, no object anchor) -- this is exactly the
        same behavior as before this migration for the right arm."""
        if self.grasp_goal_source != 'held_object':
            return super()._generalization_runtime_context()

        if self.generalization_trajectory_frame_param != 'object':
            self.get_logger().warn(
                f"generalization.trajectory_frame is configured as "
                f"'{self.generalization_trajectory_frame_param}', but the held_object "
                "goal source always publishes TRAJECTORY_FRAME_OBJECT. Set "
                "generalization.trajectory_frame: \"object\" in prodmp_params.yaml's "
                "prodmp_reference_generator_left section to match actual behavior.")

        anchor_pose = Pose()
        if self._anchor_object_position is not None and self._anchor_object_orientation is not None:
            anchor_pose.position.x = float(self._anchor_object_position[0])
            anchor_pose.position.y = float(self._anchor_object_position[1])
            anchor_pose.position.z = float(self._anchor_object_position[2])
            anchor_pose.orientation.x = float(self._anchor_object_orientation[0])
            anchor_pose.orientation.y = float(self._anchor_object_orientation[1])
            anchor_pose.orientation.z = float(self._anchor_object_orientation[2])
            anchor_pose.orientation.w = float(self._anchor_object_orientation[3])
        else:
            # Should not happen (ee_callback always sets the anchor before
            # triggering this hook for held_object mode), but fail safe with
            # an identity pose rather than raising, so a logic error here
            # degrades to an easily-diagnosable bad generalization rather
            # than crashing this node.
            anchor_pose.orientation.w = 1.0
            self.get_logger().error(
                "_generalization_runtime_context called for held_object mode "
                "with no cached anchor pose; publishing an identity anchor_pose "
                "(this indicates a bug -- ee_callback should always set "
                "_anchor_object_position/_anchor_object_orientation first).")

        skill_name = self.generalization_skill_name_param or "left_handover_lateral_approach"
        return {
            "skill_name": skill_name,
            "trajectory_frame": ProDMPGeneralization.TRAJECTORY_FRAME_OBJECT,
            "anchor_id": str(self._skill_context['object_id']) if self._skill_context else "",
            "candidate_id": int(self._skill_context['candidate_id']) if self._skill_context else 0,
            "anchor_pose": anchor_pose,
        }

    def _build_static_markers(self):
        """Build the reference-generator RViz view from the generalized rollout.

        This mirrors ``prodmp_reference_generator.py`` but stores the generalized
        plan so the arbitrator phase marker can be placed on that actual plan. It
        does not use the nominal training rollout, and it does not use the
        arbitrator guidance pose as a position source.
        """
        self._static_markers = []
        r, g, b = self._rgb
        n_steps = int((self.tau + self.settle_time) / self.dt_val) + 1

        # Same generalized mean trajectory as the current reference generator:
        # anchored at the measured startup pose and spatially scaled/rotated.
        learning_tables = None
        if self.learning_model is not None:
            learning_tables = self._learning_reference_tables()
            pos_plan = learning_tables.mu_position
        else:
            _, pos_plan, _ = self.core.rollout(
                self.mu_w, self.tau, self.start_pos, self.current_goal,
                y0_d=self.y0_nom, g_d=self.g_nom, n_steps=n_steps)
        self._rviz_pos_plan = pos_plan
        self._rviz_quat_plan = (self._learning_orientation_plan(learning_tables)
                                if learning_tables is not None
                                else self._rollout_orientation_plan(len(pos_plan)))

        # --- Convergence diagnostic: log the final rollout state vs the goal.
        pos_final = pos_plan[-1]
        pos_err = np.linalg.norm(pos_final - self.current_goal)
        ori_final_rv = None
        ori_err_deg = None
        if self.has_orientation and self._rviz_quat_plan is not None:
            # Convert final quaternion back to rotvec relative to q0_nom.
            from prodmp_processing.prodmp_extractor import _quat_conjugate, _quat_multiply, _quat_to_rotvec
            q_final = self._rviz_quat_plan[-1]
            q_rel = _quat_multiply(_quat_conjugate(self.q0_nom), q_final)
            ori_final_rv = _quat_to_rotvec(q_rel)
            ori_err_deg = float(np.linalg.norm(ori_final_rv - self.current_g_ori) * 180.0 / np.pi)
        self.get_logger().info(
            f"[Rollout convergence] pos_final={np.round(pos_final, 4)}, "
            f"goal={np.round(self.current_goal, 4)}, pos_err={pos_err:.4f} m"
            + (f", ori_final_rv={np.round(ori_final_rv, 4)}, "
               f"g_ori={np.round(self.current_g_ori, 4)}, ori_err={ori_err_deg:.1f} deg"
               if ori_final_rv is not None else "")
            + f" | y0_nom={np.round(self.y0_nom, 4)}, g_nom={np.round(self.g_nom, 4)}, "
            f"gamma={self.gamma:.4f}, tau={self.tau:.2f}s, n_steps={n_steps}")

        # 1. Mean trajectory line.
        line = self._marker(0, Marker.LINE_STRIP, (0.006, 0.0, 0.0), (r, g, b, self.rviz_line_alpha))
        step = max(1, len(pos_plan) // 200)
        line_idxs = np.arange(0, len(pos_plan), step)
        line.points = [Point(x=float(pos_plan[i][0]), y=float(pos_plan[i][1]), z=float(pos_plan[i][2]))
                       for i in line_idxs]
        self._static_markers.append(line)

        # 2. Covariance (uncertainty) tube as translucent spheres.
        tube_idxs = None
        if self.rviz_show_tube and self.sigma_w is not None:
            try:
                if learning_tables is not None:
                    sigma_t = learning_tables.sigma_position   # already generalized to this goal
                    gamma_scale = 1.0
                else:
                    _, _, sigma_t = self.core.trajectory_distribution(
                        self.mu_w, self.sigma_w, self.y0_nom, self.g_nom,
                        self.tau, n_steps=n_steps)
                    gamma_scale = self.gamma
                rms = np.sqrt(np.clip(np.einsum('nii->n', sigma_t) / 3.0, 0.0, None))
                radius = self.rviz_sigma_scale * gamma_scale * rms
                k = max(2, int(self.rviz_tube_samples))
                tube_idxs = np.linspace(0, len(pos_plan) - 1, k).astype(int)
                for j, i in enumerate(tube_idxs):
                    d = float(max(2.0 * radius[i], 0.01))
                    sph = self._marker(10 + j, Marker.SPHERE, d, (r, g, b, self.rviz_tube_alpha))
                    sph.pose.position = Point(
                        x=float(pos_plan[i][0]),
                        y=float(pos_plan[i][1]),
                        z=float(pos_plan[i][2]))
                    self._static_markers.append(sph)
            except Exception as exc:  # pragma: no cover
                self.get_logger().warn(f"Could not build uncertainty tube: {exc}")

        # --- Option A brief, Section 4.4: cache an OBJECT-RELATIVE copy of
        # the line/tube points, expressed relative to the held-object pose
        # active at generation time (self._anchor_object_position/
        # _anchor_object_orientation). This is used ONLY by
        # publish_reference_markers below to re-project the visualization
        # onto the LIVE held-object pose every publish, purely for display --
        # it never feeds the arbitrator, the QP, or any control decision.
        self._plan_position_object = None
        self._plan_line_idxs = None
        self._plan_tube_idxs = None
        if (self.grasp_goal_source == 'held_object'
                and self._anchor_object_position is not None
                and self._anchor_object_orientation is not None):
            R_anchor_inv = Rotation.from_quat(self._anchor_object_orientation).inv()
            self._plan_position_object = R_anchor_inv.apply(
                pos_plan - self._anchor_object_position[None, :])
            self._plan_line_idxs = line_idxs
            self._plan_tube_idxs = tube_idxs

        # 3. Small red X-axis direction arrows along the desired trajectory,
        #    showing the expected gripper approach direction at each point.
        if self.has_orientation and self._rviz_quat_plan is not None:
            n_arrows = min(self.rviz_arrow_count, len(pos_plan))
            arrow_idxs = np.linspace(0, len(pos_plan) - 1, n_arrows).astype(int)
            for j, idx in enumerate(arrow_idxs):
                q = self._rviz_quat_plan[idx]
                arrow = self._marker(100 + j, Marker.ARROW, (0.006, 0.014, 0.02),
                                     (0.9, 0.15, 0.15, self.rviz_line_alpha))
                arrow.pose.position = Point(
                    x=float(pos_plan[idx][0]),
                    y=float(pos_plan[idx][1]),
                    z=float(pos_plan[idx][2]))
                arrow.pose.orientation.x = float(q[0])
                arrow.pose.orientation.y = float(q[1])
                arrow.pose.orientation.z = float(q[2])
                arrow.pose.orientation.w = float(q[3])
                # Arrow length along the local X-axis.
                arrow.scale.x = 0.06
                self._static_markers.append(arrow)

    def _rollout_orientation_plan(self, n_steps: int) -> np.ndarray:
        if not self.has_orientation:
            q = self.start_quat.copy()
            q = q / max(float(np.linalg.norm(q)), 1e-12)
            return np.tile(q[None, :], (n_steps, 1))

        rv = np.zeros(3)
        rv_dot = np.zeros(3)
        K_g = self.alpha_z * self.beta_z
        D_g = self.alpha_z
        quats = np.zeros((n_steps, 4))
        for k in range(n_steps):
            quats[k] = rotvec_to_quaternion(rv, self.q0_nom)
            t_k = k * self.dt_val
            s_k = float(np.exp(-(self.alpha_s / self.tau) * t_k))
            f_o = self.core.basis(np.array([s_k]))[0] @ self.mu_w_ori.T
            rv_dd = (K_g * (self.current_g_ori - rv)
                     - D_g * self.tau * rv_dot + f_o) / (self.tau ** 2)
            rv_dot = rv_dot + rv_dd * self.dt_val
            rv = rv + rv_dot * self.dt_val
        return quats

    def publish_reference_markers(self):
        """Publish the static reference view: trajectory + covariance tube +
        orientation arrows. No live target sphere, no trail, no gripper.

        For the held_object goal source (Option A brief, Section 4.4): if an
        object-relative copy of the plan was cached at generation time
        (self._plan_position_object), re-project it with the CURRENT live
        held-object pose before publishing, so the displayed line/tube
        visually tracks the object as it moves -- this transform is
        display-only and does not alter self._static_markers' cached poses
        used for anything else, nor feed the arbitrator/QP in any way."""
        arr = MarkerArray()
        now = self.get_clock().now().to_msg()

        live_transform_available = (
            self.grasp_goal_source == 'held_object'
            and self._plan_position_object is not None
            and self._held_object_position is not None
            and self._held_object_orientation is not None)
        if live_transform_available:
            R_live = Rotation.from_quat(self._held_object_orientation)
            plan_position_live = (
                self._held_object_position[None, :]
                + R_live.apply(self._plan_position_object))
        else:
            plan_position_live = None

        for m in self._static_markers:
            m.header.stamp = now
            if plan_position_live is not None and m.ns == f"prodmp_{self.arm}":
                if m.id == 0 and self._plan_line_idxs is not None:
                    m.points = [
                        Point(x=float(plan_position_live[i][0]),
                             y=float(plan_position_live[i][1]),
                             z=float(plan_position_live[i][2]))
                        for i in self._plan_line_idxs]
                elif self._plan_tube_idxs is not None and 10 <= m.id < 10 + len(self._plan_tube_idxs):
                    i = self._plan_tube_idxs[m.id - 10]
                    m.pose.position = Point(
                        x=float(plan_position_live[i][0]),
                        y=float(plan_position_live[i][1]),
                        z=float(plan_position_live[i][2]))
            arr.markers.append(m)
        # Discard the travelled history since we don't display it.
        self._travelled.clear()
        self.rviz_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = ProDMPReferenceGeneratorWithArbitratorPhase()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
