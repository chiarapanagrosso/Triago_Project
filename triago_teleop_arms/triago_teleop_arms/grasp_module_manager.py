"""Grasp transaction manager shared by every teleoperation strategy.

The manager is deliberately owned by :class:`TargetManager`: it is the only
component allowed to publish QP targets and gripper trajectories.  Input
strategies merely request ``open`` or ``close`` for an arm.

The base backend uses Gazebo link-attacher services. The physical-robot
backend subclasses the same state machine and replaces only attach/detach.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import TransformStamped
from linkattacher_msgs.srv import AttachLink, DetachLink
from scipy.spatial.transform import Rotation
from tf2_ros import TransformBroadcaster
from triago_cbf_msgs.msg import GraspStateUpdate
from visualization_msgs.msg import Marker, MarkerArray

from triago_teleop_arms import grasp_solution_layout
from triago_teleop_arms.lift_clearance import (
    BOX_HEIGHT_MARGIN_FRACTION, required_lift_distance)
from triago_teleop_arms.handover_grasp_band import (
    giver_axial_coordinate,
    receiver_axial_range,
)


def _align_single_axis(source: np.ndarray, target: np.ndarray) -> Rotation:
    """Rotation mapping the single vector ``source`` onto ``target``.

    Aligning just one vector pair leaves the rotation ABOUT that axis
    undetermined (any twist satisfies the constraint) -- SciPy warns
    "Optimal rotation is not uniquely or poorly defined" for exactly this
    reason. That is expected here, not a bug: every caller immediately
    composes the result with an explicit `Rotation.from_euler('z', theta)`
    to pin down that missing twist, so the underdetermined component is
    handled deliberately rather than silently relied upon. Suppress the
    warning at the source instead of at every call site or globally.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', message='Optimal rotation is not uniquely or poorly defined',
            category=UserWarning)
        rotation, _ = Rotation.align_vectors(
            np.asarray([target]), np.asarray([source]))
    return rotation


@dataclass
class GraspCandidate:
    """A configured object grasp expressed in the world frame."""

    object_id: str
    grasp_name: str
    model: str
    link: str
    grasp_position: np.ndarray
    grasp_orientation: np.ndarray
    pregrasp_position: np.ndarray
    score: float
    # When set to 'left'/'right', this grasp targets an object currently held
    # by that arm -- i.e. it is a HANDOVER, not a pick from the table. The
    # grasp module then runs the handover attach/detach/retreat sequence
    # instead of the normal attach/lift. None for an ordinary pick.
    held_by: str | None = None


class ContinuousGraspManifold:
    """Continuous cylinder-lateral grasp manifold parameterized by yaw angle theta.

    Instead of discretizing into N candidate poses around the cylinder, this
    class treats the grasp as a continuous ring of lateral poses parameterized
    by theta in [0, 2*pi).  Given the EE position, it computes the theta that
    minimizes angular distance (closest point on the manifold).

    The manifold position is:
        object_center + R_object @ (r * cos(theta), r * sin(theta), h_clamped)

    where r is the grasp radius (distance from cylinder axis to grasp point)
    and h_clamped is the height along the cylinder axis clamped to the
    configured height range.

    The orientation is derived from the lateral_basis (mapping local +Z to the
    cylinder axis) composed with Rotation.from_euler('z', theta).
    """

    def __init__(
        self,
        cylinder_axis_object: np.ndarray,
        ee_z_direction_object: np.ndarray,
        grasp_offset: np.ndarray,
        approach_axis_grasp: np.ndarray,
        pregrasp_distance: float,
        height_range: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """Initialize the continuous manifold.

        Parameters
        ----------
        cylinder_axis_object : np.ndarray
            Unit vector of the cylinder axis in the object frame.
        ee_z_direction_object : np.ndarray
            Unit vector for the desired EE local Z in the object frame
            (must be parallel/anti-parallel to cylinder_axis_object).
        grasp_offset : np.ndarray
            The nominal grasp position offset in the object frame (used to
            extract the radial distance from the cylinder axis).
        approach_axis_grasp : np.ndarray
            Unit vector in the grasp frame pointing from pregrasp to grasp.
        pregrasp_distance : float
            Distance along the approach axis from grasp to pregrasp.
        height_range : tuple[float, float]
            Min/max height along the cylinder axis (relative to the object
            center) that the grasp can slide to. (0.0, 0.0) means center only.
        """
        self.cylinder_axis = cylinder_axis_object / np.linalg.norm(cylinder_axis_object)
        self.ee_z_direction = ee_z_direction_object / np.linalg.norm(ee_z_direction_object)
        self.approach_axis_grasp = approach_axis_grasp / np.linalg.norm(approach_axis_grasp)
        self.pregrasp_distance = float(pregrasp_distance)
        self.height_range = (float(height_range[0]), float(height_range[1]))

        # The lateral_basis maps local +Z to the cylinder axis direction.
        self.lateral_basis = _align_single_axis(
            [0.0, 0.0, 1.0], self.ee_z_direction)

        # Grasp radius: radial distance of the nominal grasp offset from the
        # cylinder axis.  For a position like [0,0,0], the radius is 0 (grasp
        # is on the axis).  The radius is the magnitude of the component of
        # grasp_offset perpendicular to the cylinder axis.
        offset = np.asarray(grasp_offset, dtype=float)
        along_axis = np.dot(offset, self.cylinder_axis) * self.cylinder_axis
        radial_component = offset - along_axis
        self.grasp_radius = float(np.linalg.norm(radial_component))

    def solve(
        self,
        ee_position: np.ndarray,
        object_position: np.ndarray,
        object_orientation: np.ndarray,
        ee_orientation: np.ndarray | None = None,
        height_range: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the optimal pre-grasp pose on the continuous manifold.

        The manifold continuously tracks the pre-grasp pose (the position and
        orientation from which the final approach begins).  The grasp pose
        (contact position on the cylinder surface) is derived by stepping
        forward along the approach axis by pregrasp_distance.

        Projects the EE position onto the cylinder's radial plane and takes
        atan2 of the radial components to find the closest angle theta.

        Parameters
        ----------
        ee_position : np.ndarray
            Current end-effector position in the base frame (3D).
        object_position : np.ndarray
            Object center position in the base frame (3D).
        object_orientation : np.ndarray
            Object orientation quaternion (xyzw) in the base frame.
        ee_orientation : np.ndarray | None
            Current EE orientation quaternion (xyzw) in the base frame.
            When provided, the gripper Z axis sign (up or down along the
            cylinder axis) is chosen to match the EE's current Z direction.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            (pregrasp_position, pregrasp_orientation_quat, grasp_position)
            all in the base/world frame.  The pregrasp is the primary tracked
            pose; the grasp is derived from it.
        """
        object_rotation = Rotation.from_quat(object_orientation).as_matrix()

        # Determine the effective EE Z direction in the object frame.
        # If ee_orientation is provided, pick the sign (up or down along the
        # cylinder axis) that is closest to the EE's current Z axis.
        if ee_orientation is not None:
            R_ee_world = Rotation.from_quat(ee_orientation).as_matrix()
            ee_z_world = R_ee_world[:, 2]
            ee_z_object = object_rotation.T @ ee_z_world
            dot_with_axis = float(np.dot(ee_z_object, self.cylinder_axis))
            z_sign = 1.0 if dot_with_axis >= 0.0 else -1.0
            effective_ee_z = z_sign * self.cylinder_axis
        else:
            effective_ee_z = self.ee_z_direction

        # Build the lateral basis on the fly using the effective Z direction.
        lateral_basis = _align_single_axis([0.0, 0.0, 1.0], effective_ee_z)

        # Transform EE position into the object frame.
        ee_in_object = object_rotation.T @ (ee_position - object_position)

        # Project onto the plane perpendicular to the cylinder axis.
        # The radial basis must be consistent with the lateral_basis so that
        # the orientation from_euler('z', theta) produces a local +X that
        # points radially inward at the computed theta.
        #
        # At theta, the orientation is lateral_basis * from_euler('z', theta).
        # Its local +X in the object frame is:
        #   lateral_basis.apply([cos(theta), sin(theta), 0])
        # This must point inward (toward the axis), i.e. opposite to the
        # position offset.  So position = radius * (cos(theta)*radial_x +
        # sin(theta)*radial_y) requires:
        #   radial_x = -lateral_basis.apply([1, 0, 0])  (in object frame)
        #   radial_y = -lateral_basis.apply([0, 1, 0])  (in object frame)
        axis = self.cylinder_axis
        radial_x = -lateral_basis.apply([1.0, 0.0, 0.0])
        radial_y = -lateral_basis.apply([0.0, 1.0, 0.0])

        # EE projection onto the radial plane (in object frame).
        ee_rx = float(np.dot(ee_in_object, radial_x))
        ee_ry = float(np.dot(ee_in_object, radial_y))

        # Optimal theta: angle of the EE projection in the radial plane.
        theta = np.arctan2(ee_ry, ee_rx)

        # Clamp height along cylinder axis.
        ee_height = float(np.dot(ee_in_object, axis))
        low, high = self.height_range if height_range is None else height_range
        h_clamped = float(np.clip(ee_height, low, high))

        # Compute grasp position in object frame (contact point on cylinder surface).
        grasp_pos_object = (
            self.grasp_radius * (np.cos(theta) * radial_x + np.sin(theta) * radial_y)
            + h_clamped * axis
        )

        # Compute grasp orientation in object frame.
        grasp_rotation_object = (lateral_basis * Rotation.from_euler('z', theta)).as_matrix()

        # Transform to world/base frame.
        grasp_position = object_position + object_rotation @ grasp_pos_object
        world_rotation = object_rotation @ grasp_rotation_object
        grasp_orientation = Rotation.from_matrix(world_rotation).as_quat()

        # Pregrasp: step back along the approach axis in the grasp frame.
        # The pre-grasp is the primary tracked/visualized pose.
        pregrasp_position = (
            grasp_position - world_rotation @ self.approach_axis_grasp * self.pregrasp_distance
        )

        return pregrasp_position, grasp_orientation, grasp_position

    def is_feasible(
        self,
        ee_position: np.ndarray,
        object_position: np.ndarray,
        feasibility_radius: float,
        radial_band: tuple[float, float] | None = None,
        object_orientation: np.ndarray | None = None,
    ) -> bool:
        """Check whether the EE is within the feasibility region for tracking.

        The feasibility region is a sphere of configurable radius around the
        object center.  Optionally, a radial band check ensures the EE is not
        too close or too far from the cylinder surface by computing the true
        radial distance (distance from the cylinder axis in the plane
        perpendicular to that axis).

        Parameters
        ----------
        ee_position : np.ndarray
            Current EE position (3D, base frame).
        object_position : np.ndarray
            Object center position (3D, base frame).
        feasibility_radius : float
            Maximum distance from the object center for tracking to engage.
        radial_band : tuple[float, float] | None
            Optional (min_radial, max_radial) band around the cylinder axis.
            If None, only the sphere check is applied.
        object_orientation : np.ndarray | None
            Object orientation quaternion (xyzw) in the base frame.  Required
            when radial_band is specified so that the true radial distance from
            the cylinder axis can be computed.  If None and radial_band is
            given, falls back to Euclidean distance (less accurate for tilted
            cylinders or vertical offsets).

        Returns
        -------
        bool
            True if the EE is within the feasibility region.
        """
        distance = float(np.linalg.norm(ee_position - object_position))
        if distance > feasibility_radius:
            return False

        if radial_band is not None:
            min_r, max_r = radial_band
            if min_r > 0.0 or max_r > 0.0:
                # Compute the true radial distance from the cylinder axis by
                # projecting the EE-object vector onto the plane perpendicular
                # to the cylinder axis (in world frame).
                if object_orientation is not None:
                    object_rotation = Rotation.from_quat(object_orientation).as_matrix()
                    # Cylinder axis in the world/base frame.
                    axis_world = object_rotation @ self.cylinder_axis
                    # Vector from object center to EE.
                    delta = ee_position - object_position
                    # Component along the cylinder axis.
                    along_axis = np.dot(delta, axis_world) * axis_world
                    # Radial component (perpendicular to axis).
                    radial_component = delta - along_axis
                    radial_distance = float(np.linalg.norm(radial_component))
                else:
                    # Fallback: use Euclidean distance when orientation is
                    # unavailable (less accurate for tilted cylinders).
                    radial_distance = distance

                if radial_distance < min_r or radial_distance > max_r:
                    return False

        return True


class DiscreteBoxGraspSolver:
    """Computes grasp poses for a box object with continuous height.

    A box can be grasped from 5 directions:
      - 4 lateral faces (approach along +-X_object, +-Y_object)
      - 1 top face (approach along -Z_object, i.e., from above)

    For lateral faces, the grasp HEIGHT is treated as a continuous manifold:
    given the EE position, the solver projects it onto the object's vertical
    axis (clamped to a valid range) and produces the grasp at that height.
    This is identical in spirit to ``ContinuousGraspManifold``'s height
    handling for cylinders. The tracking loop still picks the best face/Z-sign
    from the candidates, but the vertical position within each face is
    continuous.

    For each lateral face × Z-sign:
      - Grasp position: on the object's vertical axis at the projected height
      - Pregrasp position: offset outward along the approach direction
      - EE orientation: local X toward object center (approach), local Z up/down

    The solver returns all candidate poses. The tracking loop picks the one
    with the lowest EE pose error.
    """

    def __init__(self, pregrasp_distance: float, top_down_pregrasp_distance: float | None = None,
                 height_margin_fraction: float = BOX_HEIGHT_MARGIN_FRACTION) -> None:
        self.pregrasp_distance = pregrasp_distance
        # Small offset used only for the top-down poses.
        self.top_down_pregrasp_distance = (
            top_down_pregrasp_distance if top_down_pregrasp_distance is not None
            else pregrasp_distance)
        # Margin from the object edges for the continuous height: the valid
        # height range is [-half_height*(1-margin), +half_height*(1-margin)].
        self.height_margin_fraction = float(height_margin_fraction)

    def solve(
        self,
        object_position: np.ndarray,
        object_orientation: np.ndarray,
        box_dimensions: dict,
        ee_position: np.ndarray | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Compute grasp poses for a box with continuous lateral height.

        Parameters
        ----------
        object_position : np.ndarray (3,)
            Object center in base frame.
        object_orientation : np.ndarray (4,) xyzw quaternion
            Object orientation in base frame.
        box_dimensions : dict with keys 'x', 'y', 'z'
            Full side lengths of the box.
        ee_position : np.ndarray (3,) or None
            Current EE position; used to project onto the object's vertical
            axis for continuous lateral height. If None, defaults to the
            object center (height_offset = 0).

        Returns
        -------
        list of (pregrasp_position, grasp_orientation_quat, grasp_position)
            Candidate grasp poses in the base frame (8 lateral + 4 top).
        """
        R_obj = Rotation.from_quat(object_orientation).as_matrix()

        # Object frame axes in the world/base frame
        x_obj = R_obj[:, 0]  # object local X
        y_obj = R_obj[:, 1]  # object local Y
        z_obj = R_obj[:, 2]  # object local Z

        # Grasp position is always the object center
        grasp_pos = object_position.copy()

        results = []

        # --- Lateral faces with continuous height. ---
        # Project the EE position onto the object's vertical axis to find the
        # optimal grasp height (clamped to a safe range within the box).
        half_height_z = box_dimensions.get('z', 0.08) / 2.0
        margin = half_height_z * self.height_margin_fraction
        h_min = -half_height_z + margin
        h_max = half_height_z - margin

        if ee_position is not None:
            delta = ee_position - object_position
            ee_height = float(np.dot(delta, z_obj))
            h_clamped = float(np.clip(ee_height, h_min, h_max))
        else:
            h_clamped = 0.0

        lateral_approaches = [
            (+x_obj, 'face_+x'),
            (-x_obj, 'face_-x'),
            (+y_obj, 'face_+y'),
            (-y_obj, 'face_-y'),
        ]

        for approach_dir, _name in lateral_approaches:
            # EE X = -approach_dir (local X points toward object, approach comes FROM outside)
            ee_x = -approach_dir
            for z_sign in (1.0, -1.0):
                # EE Z = along the box's vertical axis (Z_obj), pointing up or down
                ee_z = z_sign * z_obj
                # EE Y = Z cross X (right-hand rule)
                ee_y = np.cross(ee_z, ee_x)
                ee_y_norm = np.linalg.norm(ee_y)
                if ee_y_norm < 1e-6:
                    continue  # degenerate (approach parallel to Z)
                ee_y = ee_y / ee_y_norm

                # Build rotation matrix [ee_x | ee_y | ee_z] as columns
                rot_mat = np.column_stack([ee_x, ee_y, ee_z])
                grasp_ori = Rotation.from_matrix(rot_mat).as_quat()

                # Grasp position at the continuous height on the object's vertical axis
                grasp_pos_h = object_position + z_obj * h_clamped
                # Pregrasp: offset along approach_dir (away from object)
                pregrasp_pos = grasp_pos_h + approach_dir * self.pregrasp_distance
                results.append((pregrasp_pos, grasp_ori, grasp_pos_h))

        # --- Top face (4 equivalent orientations) ---
        # Approach from above: EE X points down (-Z_obj).
        # EE Z can point along any of the 4 directions perpendicular to the
        # approach axis: +X_obj, -X_obj, +Y_obj, -Y_obj. All are valid.
        # We generate all 4 so the tracking loop picks the closest to the
        # current EE orientation.
        #
        # Grasp position for top-down is NOT the object center: reaching the
        # center of a tall object requires the gripper to descend deep into
        # the CBF safety zone, which the table/other-obstacle barrier often
        # prevents. Instead, grasp near the TOP FACE (offset up from center),
        grasp_pos_top = object_position + z_obj * (half_height_z * 0.5)

        ee_x_top = -z_obj  # EE X points down toward the object
        top_z_candidates = [x_obj, -x_obj, y_obj, -y_obj]

        for ee_z_top in top_z_candidates:
            ee_y_top = np.cross(ee_z_top, ee_x_top)
            ee_y_top_norm = np.linalg.norm(ee_y_top)
            if ee_y_top_norm < 1e-6:
                continue
            ee_y_top = ee_y_top / ee_y_top_norm
            rot_mat_top = np.column_stack([ee_x_top, ee_y_top, ee_z_top])
            grasp_ori_top = Rotation.from_matrix(rot_mat_top).as_quat()
            # Pregrasp: computed relative to object_position (the object
            # CENTER), not chained on top of grasp_pos_top. Same convention
            # as TopDownGraspSolver, avoiding any compounding with the
            # top-face shift applied to grasp_pos_top.
            pregrasp_pos_top = object_position + z_obj * self.top_down_pregrasp_distance
            results.append((pregrasp_pos_top, grasp_ori_top, grasp_pos_top))

        return results


class TopDownGraspSolver:
    """Computes continuous top-down grasp poses for cylindrical objects.

    Approach from above: EE local X points down (-Z_object).
    The orientation around the approach axis (wrist rotation) is CONTINUOUS:
    it tracks the current EE orientation projected onto the plane perpendicular
    to the approach axis, giving the closest valid top-down orientation.

    This means the operator can approach from above with ANY wrist rotation
    and the grasp pose smoothly tracks it — no discrete jumps.

    Grasp position: shifted up from object center toward the top face (60% of
    half_height), to stay reachable within the CBF safety zone.
    Pregrasp position: object CENTER + pregrasp_distance along the object's
    vertical axis. Computed independently from grasp_pos (not chained on top
    of it) to avoid compounding the top-face shift with the pregrasp offset.
    """

    def __init__(self, pregrasp_distance: float, half_height: float = 0.0) -> None:
        # pregrasp_distance here is an ABSOLUTE offset above the object
        # CENTER (object_position), computed independently from the grasp
        # pose — not chained on top of it. This avoids any compounding
        # between the grasp-pose top-face shift and the pregrasp offset.
        self.pregrasp_distance = pregrasp_distance
        self.half_height = half_height  # half the object height along Z

    def solve(
        self,
        ee_position: np.ndarray,
        ee_orientation: np.ndarray,
        object_position: np.ndarray,
        object_orientation: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the continuous top-down grasp pose closest to the current EE.

        Returns (pregrasp_position, grasp_orientation_quat, grasp_position).
        """
        R_obj = Rotation.from_quat(object_orientation).as_matrix()
        z_obj = R_obj[:, 2]  # object vertical axis (cylinder axis)

        # Grasp position: slightly below the top face (not at center).
        # This avoids the gripper having to reach deep into the CBF zone.
        # Offset = half_height * 0.2 above center (80% of the way up from center to top).
        grasp_pos = object_position + z_obj * (self.half_height * 0.5)

        # EE X must point down (-Z_obj) for a top-down approach.
        ee_x = -z_obj

        # For the ZY plane orientation, project the current EE's Y axis onto the
        # plane perpendicular to the approach axis (ee_x). Using Y instead of Z
        # because when the gripper points down, EE Z can be nearly parallel to
        # the approach axis (both along world Z), which makes the Z projection
        # degenerate. EE Y (the finger-opening direction) is always perpendicular
        # to the approach when the gripper is correctly oriented for top-down.
        R_ee = Rotation.from_quat(ee_orientation).as_matrix()
        ee_y_current = R_ee[:, 1]  # current EE Y in world frame

        # Remove the component along the approach axis
        ee_y_proj = ee_y_current - np.dot(ee_y_current, ee_x) * ee_x
        ee_y_proj_norm = np.linalg.norm(ee_y_proj)

        if ee_y_proj_norm < 1e-6:
            # Degenerate: EE Y is parallel to approach axis. Use object X as fallback.
            ee_y_proj = R_obj[:, 0]
        else:
            ee_y_proj = ee_y_proj / ee_y_proj_norm

        # Build orthonormal frame: EE X = down, EE Y = projected, EE Z = X cross Y
        ee_y = ee_y_proj
        ee_z = np.cross(ee_x, ee_y)
        ee_z_norm = np.linalg.norm(ee_z)
        if ee_z_norm < 1e-6:
            ee_z = R_obj[:, 1]
        else:
            ee_z = ee_z / ee_z_norm

        rot_mat = np.column_stack([ee_x, ee_y, ee_z])
        grasp_ori = Rotation.from_matrix(rot_mat).as_quat()

        # Pregrasp: computed relative to object_position (the object CENTER),
        # exactly like DiscreteBoxGraspSolver's top-down poses, instead of
        # chaining on top of the already-shifted grasp_pos. This avoids any
        # compounding between the grasp-pose top-face shift and the pregrasp
        # offset.
        pregrasp_pos = object_position + z_obj * self.pregrasp_distance

        return pregrasp_pos, grasp_ori, grasp_pos


class GraspModuleManager:
    """Execute select, approach, close, attach, lift, and release operations."""

    IDLE = 'IDLE'
    # Precise centering on the object's approach axis before the straight-line
    # insertion. The trigger
    # tolerances are generous; this nulls the LATERAL offset from the approach
    # axis so the fingers do not sweep into the side of the object.
    GRASP_ALIGN = 'GRASP_ALIGN'
    FINAL_APPROACH = 'FINAL_APPROACH'
    CLOSE = 'CLOSE'
    ATTACH = 'ATTACH'
    LIFT = 'LIFT'
    HOLD = 'HOLD'
    DETACH = 'DETACH'
    ABORT_RETREAT = 'ABORT_RETREAT'
    # Handover: the giver arm backs out along its approach axis after the
    # object has been transferred to the receiver, then restores its CBF
    # collision pairs. Mechanically similar to ABORT_RETREAT but semantically
    # a success path (the giver's fingers were closed and are opened here).
    HANDOVER_DEPART = 'HANDOVER_DEPART'
    # Normal release: after the object is detached, the (now empty) gripper backs
    # straight out along its approach axis to a clear standoff BEFORE RELEASED is
    # published, so the CBF restores the gripper<->object pair only once the
    # gripper no longer overlaps the just-placed object. Same retreat-then-restore
    # discipline as ABORT_RETREAT / HANDOVER_DEPART.
    RELEASE_RETREAT = 'RELEASE_RETREAT'
    ERROR = 'ERROR'

    # Longest a link-attacher attach/detach call may stay unanswered.
    LINK_SERVICE_TIMEOUT_S = 3.0
    attachment_backend_name = 'Gazebo link-attacher'

    def __init__(self, manager):
        self.manager = manager
        self.enabled = bool(manager.param('grasp_module.enabled'))
        self.robot_model = str(manager.param('grasp_module.robot_model'))
        self.model_states: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.state = {'left': self.IDLE, 'right': self.IDLE}
        self.context: dict[str, GraspCandidate | None] = {'left': None, 'right': None}
        self.attached: dict[str, GraspCandidate | None] = {'left': None, 'right': None}
        # Rigid EE<->object transform captured ONCE at the instant of a
        # successful attach (see _capture_attach_transform), stored as
        # (relative_position, relative_orientation_quat_xyzw) expressed in the
        # holding arm's EE frame. Reapplied to the LIVE measured EE pose every
        # tick (see _attached_object_pose) so the object pose published to the
        # CBF -- and consumable by triago_teleop_arms/held_object_tracker.py --
        # tracks any subsequent arm motion rigidly, instead of approximating
        # the object as exactly coincident with the EE origin.
        self.attach_transform: dict[str, tuple[np.ndarray, np.ndarray] | None] = {
            'left': None, 'right': None}
        self.deadline = {'left': 0.0, 'right': 0.0}
        self.close_ready_time = {'left': 0.0, 'right': 0.0}
        # Link-attacher watchdog (see _arm_link_watchdog): ATTACH/DETACH are
        # parked states that tick() skips, so a service call that never
        # answers would freeze the arm (and, in a handover, both arms).
        self._link_deadline = {'left': None, 'right': None}
        self._link_epoch = {'left': 0, 'right': 0}

        # Structured-log state (see _glog, _log_phase_transition).
        self.log_period = float(manager.param('grasp_module.log_period_s'))
        self._logged_state = {'left': self.IDLE, 'right': self.IDLE}
        self._phase_start = {'left': 0.0, 'right': 0.0}
        self._last_progress_log = {'left': -float('inf'), 'right': -float('inf')}
        self._last_ready_log = {'left': -float('inf'), 'right': -float('inf')}
        self._ready_summary = {'left': '', 'right': ''}

        # Abort-retreat state: when a grasp fails mid-approach, the arm retreats
        # along the reverse approach axis before restoring CBF collision pairs.
        self.retreat_start_time: dict[str, float] = {'left': 0.0, 'right': 0.0}
        self.retreat_speed_mps = float(manager.param('grasp_module.retreat_speed_mps'))
        self.retreat_timeout = float(manager.param('grasp_module.retreat_timeout_s'))
        self.retreat_position_tolerance = float(
            manager.param('grasp_module.retreat_position_tolerance_m'))
        self.retreat_debug_period = max(
            0.1, float(manager.param('grasp_module.retreat_debug_period_s')))
        self.retreat_target: dict[str, np.ndarray | None] = {'left': None, 'right': None}
        self.retreat_origin: dict[str, np.ndarray | None] = {'left': None, 'right': None}
        self._last_retreat_debug = {'left': -float('inf'), 'right': -float('inf')}
        # TEST MODE (see grasp_module.retreat_skip_motion): skip the backing-out
        # motion on release/handover-departure and let the QP/CBF alone resolve
        # the reanchored-in-place pose.
        self.retreat_skip_motion = bool(manager.param('grasp_module.retreat_skip_motion'))

        self.ee_links = {
            'left': str(manager.param('grasp_module.left.ee_link')),
            'right': str(manager.param('grasp_module.right.ee_link')),
        }
        self.pregrasp_distance = float(manager.param('grasp_module.pregrasp_distance_m'))
        # See _min_pregrasp_standoff: the per-object floor that keeps the
        # PREGRASP/top-down hover point outside the CBF's gripper<->object
        # barrier, derived from the CBF's own capsule reach + safety margin
        # instead of a single flat distance.
        self.gripper_capsule_reach = float(manager.param('grasp_module.gripper_capsule_reach_m'))
        self.pregrasp_height_offset = float(manager.param('grasp_module.pregrasp_height_offset_m'))
        self.cbf_safety_margin = float(manager.param('grasp_module.cbf_safety_margin_m'))
        self.pregrasp_clearance_slack = float(manager.param('grasp_module.pregrasp_clearance_slack_m'))
        # How far the gripper backs out along its approach axis on release/abort
        # BEFORE RELEASED is published (which tells the CBF to restore the
        # gripper<->object collision pair). Must clear the gripper collision
        # capsule so the restored barrier is not born already-violated.
        self.release_retreat_distance = float(
            manager.param('grasp_module.release_retreat_distance_m'))
        # Top-down pregrasp offset above the grasp pose. Kept smaller than the
        # lateral pregrasp_distance because the grasp pose for top-down grasps
        # is already shifted up (toward the top face) to stay clear of the CBF
        # zone — stacking the full lateral offset on top of that shift pushes
        # the pregrasp unnecessarily high above the object.
        self.top_down_pregrasp_distance = float(
            manager.param('grasp_module.top_down_pregrasp_distance_m'))
        self.lift_distance = float(manager.param('grasp_module.lift_distance_m'))
        # Radius of the CBF gripper capsule (cbf_optimizer.cpp, PAL gripper): with
        # cbf_safety_margin_m and pregrasp_clearance_slack_m it sets how high a
        # picked object must be lifted for the other hand to grasp it low.
        self.gripper_capsule_radius = float(
            manager.param('grasp_module.gripper_capsule_radius_m'))
        self.position_tolerance = float(manager.param('grasp_module.position_tolerance_m'))
        self.orientation_tolerance = float(manager.param('grasp_module.orientation_tolerance_rad'))
        self.align_speed_mps = float(manager.param('grasp_module.align_speed_mps'))
        self.final_approach_speed_mps = float(manager.param('grasp_module.final_approach_speed_mps'))
        # Gains for the continuously-recomputed, error-driven velocity law
        # (see _command_track / TargetManager.compute_track_velocity) that
        # drives every autonomous motion phase: GRASP_ALIGN, FINAL_APPROACH,
        # LIFT and the release/abort/handover retreats.
        self.track_kp_lin = float(manager.param('grasp_module.track_kp_lin'))
        self.track_kp_ang = float(manager.param('grasp_module.track_kp_ang'))
        self.track_w_max_radps = float(manager.param('grasp_module.track_w_max_radps'))
        self.lift_speed_mps = float(manager.param('grasp_module.lift_speed_mps'))
        self.timeout_scale = max(0.1, float(manager.param('grasp_module.timeout_scale')))
        self.min_timeout_margin = max(0.0, float(manager.param('grasp_module.min_timeout_margin_s')))
        self.final_approach_timeout = float(manager.param('grasp_module.final_approach_timeout_s'))
        self.close_timeout = float(manager.param('grasp_module.close_timeout_s'))
        self.lift_timeout = float(manager.param('grasp_module.lift_timeout_s'))
        self.table_normal = self._unit_vector(manager.param('grasp_module.table_normal'))
        # GRASP READY semaphore (blinking green sphere above the object).
        self.ready_blink_hz = float(manager.param('visualization.grasp_ready_blink_hz'))
        self.ready_sphere_diameter_m = float(
            manager.param('visualization.grasp_ready_sphere_diameter_m'))
        self.model_to_base_translation = np.asarray(
            manager.param('grasp_module.model_to_base_translation'), dtype=float)
        self.model_to_base_rotation = Rotation.from_euler(
            'xyz', manager.param('grasp_module.model_to_base_rpy')).as_matrix()
        self.registry = self._load_registry_auto_or_manual(manager)
        self.scene_registry = self._load_scene_auto_or_manual(manager)
        self.reference_frame = str(manager.param('grasp_module.reference_frame'))

        self.model_states_sub = manager.create_subscription(
            ModelStates,
            str(manager.param('grasp_module.model_states_topic')),
            self._model_states_callback,
            10,
        )
        self.attach_client = manager.create_client(
            AttachLink, str(manager.param('grasp_module.attach_service')))
        self.detach_client = manager.create_client(
            DetachLink, str(manager.param('grasp_module.detach_service')))
        self.marker_pub = manager.create_publisher(
            MarkerArray, str(manager.param('grasp_module.visualization_topic')), 10)
        self.tf_broadcaster = TransformBroadcaster(manager)

        # --- Grasp-state notification publisher (for CBF collision management) ---
        grasp_state_topic = str(manager.param('grasp_module.grasp_state_topic'))
        self.grasp_state_pub = manager.create_publisher(
            GraspStateUpdate, grasp_state_topic, 10)

        # --- Grasp error publisher (for live debugging/plotting) ---
        # Publishes Float64MultiArray: [pos_error, ori_error, feasible, object_found]
        # per arm on /grasp_module/error/<arm>
        from std_msgs.msg import Float64MultiArray
        self._float64_multi_array_msg_type = Float64MultiArray
        self.grasp_error_pub = {
            'left': manager.create_publisher(Float64MultiArray, '/grasp_module/error/left', 10),
            'right': manager.create_publisher(Float64MultiArray, '/grasp_module/error/right', 10),
        }
        # The grasp solution itself (pose, type, READY, errors), for post-analysis:
        # layout in grasp_solution_layout.py, plus the candidate's label on change.
        from std_msgs.msg import String
        self._string_msg_type = String
        self.grasp_solution_pub = {
            arm: manager.create_publisher(
                Float64MultiArray, grasp_solution_layout.topic(arm), 10)
            for arm in ('left', 'right')}
        self.grasp_solution_key_pub = {
            arm: manager.create_publisher(String, grasp_solution_layout.key_topic(arm), 10)
            for arm in ('left', 'right')}
        self._solution_label: dict[str, str | None] = {'left': None, 'right': None}

        if self.enabled:
            manager.get_logger().info(
                'Grasp module enabled (attachment backend: %s).'
                % self.attachment_backend_name)

        # --- Continuous grasp manifold tracking state. -----------------------
        # Pre-filter: only compute grasp poses for objects within this radius
        # of the EE (saves CPU by skipping distant objects).
        self.manifold_activation_radius = float(
            manager.param('grasp_module.manifold_activation_radius_m'))
        # Hysteresis thresholds for GRASP READY:
        # - ENTER: tighter thresholds to become feasible (must cross these)
        # - STAY: looser thresholds to remain feasible (once inside, stays until these are exceeded)
        # This prevents oscillation at the boundary when the EE is noisy.
        self.grasp_position_threshold_enter = float(
            manager.param('grasp_module.grasp_position_threshold_m'))
        self.grasp_orientation_threshold_enter = float(
            manager.param('grasp_module.grasp_orientation_threshold_rad'))
        self.grasp_position_threshold_stay = float(
            manager.param('grasp_module.grasp_position_threshold_stay_m'))
        self.grasp_orientation_threshold_stay = float(
            manager.param('grasp_module.grasp_orientation_threshold_stay_rad'))
        # --- Decomposed GRASP READY alignment thresholds. --------------------
        self.axis_alignment_threshold_enter = float(
            manager.param('grasp_module.axis_alignment_threshold_rad'))
        self.axis_alignment_threshold_stay = float(
            manager.param('grasp_module.axis_alignment_threshold_stay_rad'))
        self.plane_perpendicularity_threshold_enter = float(
            manager.param('grasp_module.plane_perpendicularity_threshold_rad'))
        self.plane_perpendicularity_threshold_stay = float(
            manager.param('grasp_module.plane_perpendicularity_threshold_stay_rad'))
        self.centering_threshold_enter = float(
            manager.param('grasp_module.centering_threshold_m'))
        self.centering_threshold_stay = float(
            manager.param('grasp_module.centering_threshold_stay_m'))
        self.manifold_update_every_n_ticks = max(1, int(
            manager.param('grasp_module.manifold_update_every_n_ticks')))
        self.manifold_height_margin = float(
            manager.param('grasp_module.manifold_height_margin_m'))
        self.handover_end_margin_fraction = float(
            manager.param('grasp_module.handover_end_margin_fraction'))
        self.handover_min_grip_separation = float(
            manager.param('grasp_module.handover_min_grip_separation_m'))
        self.handover_mid_guard = float(
            manager.param('grasp_module.handover_mid_guard_m'))
        # GRASP_ALIGN centering thresholds.
        self.align_centering_tol = float(manager.param('grasp_module.align_centering_tol_m'))
        self.align_orientation_tol = float(manager.param('grasp_module.align_orientation_tol_rad'))
        self.align_standoff = float(manager.param('grasp_module.align_standoff_m'))
        self.align_timeout = float(manager.param('grasp_module.align_timeout_s'))
        # Dead zone on the solver's query point (see _leashed_query): the free
        # manifold parameters (cylinder yaw/height, box height) follow a point
        # that only moves once the EE is more than this far from it, so the
        # pre-grasp stays still while the operator makes small corrections.
        self.candidate_leash = float(manager.param('grasp_module.candidate_leash_m'))
        # Combined-error advantage another candidate needs to replace the one
        # currently shown (stops face/object/grasp-type flips at the boundary).
        self.candidate_switch_margin = float(
            manager.param('grasp_module.candidate_switch_margin'))
        # The leash only makes sense while the operator is lining up with the
        # shown pose: it shrinks as the EE gets misplaced with respect to it,
        # starting at the GRASP READY STAY thresholds and gone at these errors
        # (see _leash_scale).
        self.candidate_leash_release_position = float(
            manager.param('grasp_module.candidate_leash_release_position_m'))
        self.candidate_leash_release_orientation = float(
            manager.param('grasp_module.candidate_leash_release_orientation_rad'))
        self._query_anchor: dict[str, tuple | None] = {'left': None, 'right': None}
        self._selected_key: dict[str, tuple | None] = {'left': None, 'right': None}
        self._manifold_tick_counter = 0
        self.continuous_tracking: dict[str, dict | None] = {'left': None, 'right': None}
        self.continuous_feasible: dict[str, bool] = {'left': False, 'right': False}
        # Pose locking: when GRASP READY triggers, freeze the tracked pose and
        # stop re-solving until the user exits the STAY band.
        self._locked_tracking: dict[str, dict | None] = {'left': None, 'right': None}
        self._locked_object_orientation: dict[str, np.ndarray | None] = {'left': None, 'right': None}

        # Build ContinuousGraspManifold instances from registry entries that
        # use the cylinder_lateral generator. Also store DiscreteBoxGraspSolver
        # for box objects and TopDownGraspSolver for top-down grasps.
        #
        # Pregrasp/top-down offsets are measured from the object's CENTER/axis
        # (see ContinuousGraspManifold.solve / DiscreteBoxGraspSolver.solve /
        # TopDownGraspSolver.solve), not its surface, so the standoff must
        # clear the object's own radius/half-extent on top of the gripper
        # capsule + CBF margin -- _min_pregrasp_standoff below folds that in
        # per object instead of relying on a single flat distance being
        # conservative enough for the largest object in the scene.
        self._manifolds: dict[str, list[tuple[str, dict, ContinuousGraspManifold]]] = {}
        self._box_solvers: dict[str, tuple[dict, DiscreteBoxGraspSolver, dict]] = {}
        self._top_down_solvers: dict[str, tuple[dict, TopDownGraspSolver]] = {}
        for object_id, object_config in self.registry.items():
            if not isinstance(object_config, dict):
                continue
            # Derive height range from cylinder dimensions when available.
            visualization = object_config.get('visualization', {})
            dimensions = visualization.get('dimensions', None)
            is_cylinder_viz = (dimensions is not None and len(dimensions) >= 2
                               and visualization.get('shape', '').lower() == 'cylinder')
            if is_cylinder_viz:
                cylinder_radius = float(dimensions[0])
                cylinder_height = float(dimensions[1])
                half_height = cylinder_height / 2.0
                margin = self.manifold_height_margin
                height_range = (-half_height + margin, half_height - margin)
            else:
                cylinder_radius = 0.0
                height_range = (0.0, 0.0)

            for grasp in object_config.get('grasps', []):
                generator = grasp.get('generator', '')

                if generator == 'cylinder_lateral':
                    try:
                        cylinder_axis = self._unit_vector(
                            grasp.get('cylinder_axis_object', [0.0, 0.0, 1.0]))
                        ee_z_direction = self._unit_vector(
                            grasp.get('ee_z_direction_object', cylinder_axis))
                        approach_axis = self._unit_vector(
                            grasp.get('approach_axis_grasp', [1.0, 0.0, 0.0]))
                        grasp_offset = np.asarray(
                            grasp.get('position', [0.0, 0.0, 0.0]), dtype=float)
                    except (TypeError, ValueError):
                        continue
                    effective_pregrasp = max(
                        self.pregrasp_distance,
                        self._min_pregrasp_standoff(cylinder_radius))
                    manifold = ContinuousGraspManifold(
                        cylinder_axis_object=cylinder_axis,
                        ee_z_direction_object=ee_z_direction,
                        grasp_offset=grasp_offset,
                        approach_axis_grasp=approach_axis,
                        pregrasp_distance=effective_pregrasp,
                        height_range=height_range,
                    )
                    if object_id not in self._manifolds:
                        self._manifolds[object_id] = []
                    self._manifolds[object_id].append((object_id, object_config, manifold))

                elif generator == 'top_down' or generator == 'discrete_box':
                    # Box objects: use the DiscreteBoxGraspSolver (4 lateral + 4 top)
                    # Store the box dimensions from the collision_shape
                    collision_shape = object_config.get('collision_shape', {})
                    collision_dims = collision_shape.get('dimensions', [0.02, 0.02, 0.04])
                    box_dims = {
                        'x': collision_dims[0] * 2.0,  # half -> full
                        'y': collision_dims[1] * 2.0,
                        'z': collision_dims[2] * 2.0,
                    }
                    if object_id not in self._box_solvers:
                        # Lateral faces clear the half-extent facing the
                        # approach direction; conservatively use the larger
                        # of x/y since the solver doesn't know which face a
                        # given approach picks at this point. Top faces clear
                        # the half-height.
                        lateral_extent = max(box_dims['x'], box_dims['y']) / 2.0
                        top_extent = box_dims['z'] / 2.0
                        effective_pregrasp = max(
                            self.pregrasp_distance, self._min_pregrasp_standoff(lateral_extent))
                        effective_top_down = max(
                            self.top_down_pregrasp_distance, self._min_pregrasp_standoff(top_extent))
                        solver = DiscreteBoxGraspSolver(
                            pregrasp_distance=effective_pregrasp,
                            top_down_pregrasp_distance=effective_top_down)
                        self._box_solvers[object_id] = (object_config, solver, box_dims)

                elif generator == 'top_down_only':
                    # Top-down only (e.g. for cylinders): continuous orientation from above
                    if object_id not in self._top_down_solvers:
                        # Get half-height from the object dimensions
                        collision_shape = object_config.get('collision_shape', {})
                        collision_dims = collision_shape.get('dimensions', [0.02, 0.06, 0.0])
                        viz = object_config.get('visualization', {})
                        viz_dims = viz.get('dimensions', None)
                        viz_shape = viz.get('shape', '').lower()
                        if viz_shape == 'cylinder' and viz_dims and len(viz_dims) >= 2:
                            obj_half_height = float(viz_dims[1]) / 2.0  # [radius, length]
                        elif viz_dims and len(viz_dims) >= 3:
                            obj_half_height = float(viz_dims[2]) / 2.0  # [x, y, z]
                        else:
                            obj_half_height = 0.06  # fallback
                        effective_top_down = max(
                            self.top_down_pregrasp_distance,
                            self._min_pregrasp_standoff(obj_half_height))
                        solver = TopDownGraspSolver(
                            pregrasp_distance=effective_top_down,
                            half_height=obj_half_height)
                        self._top_down_solvers[object_id] = (object_config, solver)

    def _raise_pregrasp(self, pregrasp_position: np.ndarray) -> np.ndarray:
        """Lift a TOP-DOWN pregrasp/GRASP-READY pose along the table normal (up).

        Only used for top-down grasps, where up is the approach axis (it just
        adds standoff). It must NOT be applied to lateral grasps: their pregrasp
        has to stay at the height of the grasp point, otherwise GRASP_ALIGN
        first drives the arm down to the object's height before the insertion.
        """
        return pregrasp_position + self.table_normal * self.pregrasp_height_offset

    def _min_pregrasp_standoff(self, obstruction_extent: float) -> float:
        """Minimum center/axis-to-hover distance that clears the CBF barrier.

        pregrasp/top-down offsets are measured from the object's center or
        axis, so this is (a) the object's own radius/half-extent along the
        approach direction, plus (b) how far the gripper's collision capsule
        reaches forward of the EE frame, plus (c) the CBF's required
        clearance, plus (d) a slack term -- i.e. the real gap between the
        capsule tip and the object surface at this hover point is exactly
        cbf_safety_margin_m + slack, never less.
        """
        return (float(obstruction_extent) + self.gripper_capsule_reach
                + self.cbf_safety_margin + self.pregrasp_clearance_slack)

    @staticmethod
    def _unit_vector(values: Any) -> np.ndarray:
        vector = np.asarray(values, dtype=float)
        if vector.shape != (3,) or np.linalg.norm(vector) < 1e-9:
            raise ValueError('A grasp-module direction must contain three non-zero values.')
        return vector / np.linalg.norm(vector)

    def _load_registry(self, raw_registry: str) -> dict[str, dict[str, Any]]:
        if not raw_registry.strip():
            return {}
        try:
            registry = yaml.safe_load(raw_registry)
        except yaml.YAMLError as error:
            self.manager.get_logger().error(f'Invalid grasp_module.registry_yaml: {error}')
            return {}
        if not isinstance(registry, dict):
            self.manager.get_logger().error('grasp_module.registry_yaml must contain an object-id mapping.')
            return {}
        return registry

    # =========================================================================
    # SDF AUTO-DISCOVERY
    # =========================================================================

    def _load_registry_auto_or_manual(self, manager) -> dict[str, dict[str, Any]]:
        """Load registry from SDF if world_sdf_path is set, else from inline YAML."""
        world_sdf_path = str(manager.param('grasp_module.world_sdf_path'))
        grasp_strategies_yaml = str(manager.param('grasp_module.grasp_strategies_yaml'))

        if world_sdf_path.strip():
            registry = self._build_registry_from_sdf(world_sdf_path, grasp_strategies_yaml)
            manager.get_logger().info(
                f'Grasp module: auto-discovered {len(registry)} graspable objects from SDF.')
            return registry
        # Backward compatibility: load from inline YAML parameter.
        return self._load_registry(str(manager.param('grasp_module.registry_yaml')))

    def _load_scene_auto_or_manual(self, manager) -> dict[str, dict[str, Any]]:
        """Load scene from SDF if world_sdf_path is set, else from inline YAML."""
        world_sdf_path = str(manager.param('grasp_module.world_sdf_path'))

        if world_sdf_path.strip():
            scene = self._build_scene_from_sdf(world_sdf_path)
            manager.get_logger().info(
                f'Grasp module: auto-discovered {len(scene)} scene objects from SDF.')
            return scene
        # Backward compatibility: load from inline YAML parameter.
        return self._load_registry(str(manager.param('grasp_module.scene_yaml')))

    @staticmethod
    def _gazebo_material_to_color(material_name: str | None, shape_type: str) -> list[float]:
        """Map a Gazebo material name to an RGBA color list."""
        material_colors = {
            'Red': [1.0, 0.0, 0.0, 0.65],
            'Blue': [0.0, 0.0, 1.0, 0.65],
            'Green': [0.0, 0.8, 0.0, 0.65],
            'Yellow': [1.0, 1.0, 0.0, 0.65],
            'Orange': [1.0, 0.5, 0.0, 0.65],
            'Wood': [0.45, 0.25, 0.10, 0.70],
            'Grey': [0.5, 0.5, 0.5, 0.70],
        }
        if material_name and material_name in material_colors:
            return material_colors[material_name]
        # Default by shape type
        defaults = {'cylinder': [0.7, 0.0, 0.0, 0.65], 'box': [0.0, 0.7, 0.0, 0.65]}
        return defaults.get(shape_type, [0.7, 0.7, 0.7, 0.65])

    def _build_registry_from_sdf(self, sdf_path: str, strategies_yaml: str) -> dict[str, dict]:
        """Build the grasp registry from SDF world file + shape-type strategies."""
        try:
            from triago_perception.sdf_world_parser import parse_world_sdf
            models = parse_world_sdf(sdf_path)
        except Exception as e:
            self.manager.get_logger().error(f'Failed to parse SDF: {e}')
            return {}

        # Parse strategies YAML
        strategies = {}
        if strategies_yaml.strip():
            try:
                data = yaml.safe_load(strategies_yaml)
                strategies = data.get('grasp_strategies', {})
            except yaml.YAMLError as e:
                self.manager.get_logger().error(f'Invalid grasp_strategies_yaml: {e}')

        registry = {}
        for model in models:
            if model['static']:
                continue  # Static objects go to scene, not registry

            shape = model['shape_type']
            dims = model['dimensions']
            shape_strategies = strategies.get(shape, [])
            # Support both old format (single dict) and new format (list of dicts)
            if isinstance(shape_strategies, dict):
                shape_strategies = [shape_strategies]
            if not shape_strategies:
                continue  # No strategy for this shape type

            # Build visualization dimensions and collision shape
            if shape == 'cylinder':
                viz_dims = [dims['radius'], dims['length']]
                collision_dims = [dims['radius'], dims['length'] / 2.0, 0.0]
                collision_type = 'cylinder'
            elif shape == 'box':
                viz_dims = [dims['x'], dims['y'], dims['z']]
                collision_dims = [dims['x'] / 2.0, dims['y'] / 2.0, dims['z'] / 2.0]
                collision_type = 'box'
            else:
                continue

            color = self._gazebo_material_to_color(model.get('material_name'), shape)
            viz_shape = 'cylinder' if shape == 'cylinder' else 'cube'

            # Build grasp entries from all strategies for this shape
            grasps = []
            for strategy in shape_strategies:
                generator = strategy.get('generator', 'cylinder_lateral')

                if generator == 'cylinder_lateral':
                    # Lateral approach: grasp_radius determines the radial offset
                    if shape == 'cylinder':
                        grasp_radius = dims['radius'] * float(
                            strategy.get('grasp_offset_radius_scale', 0.0))
                    else:
                        grasp_radius = max(dims['x'] / 2.0, dims['y'] / 2.0) * float(
                            strategy.get('grasp_offset_radius_scale', 0.0))

                    grasps.append({
                        'name': f'lateral_{len(grasps)}',
                        'generator': 'cylinder_lateral',
                        'cylinder_axis_object': strategy.get('cylinder_axis_object', [0.0, 0.0, 1.0]),
                        'ee_z_direction_object': strategy.get('ee_z_direction_object', [0.0, 0.0, -1.0]),
                        'position': [grasp_radius, 0.0, 0.0],
                        'approach_axis_grasp': strategy.get('approach_axis_grasp', [1.0, 0.0, 0.0]),
                    })

                elif generator == 'top_down':
                    # Top-down approach: grasp at the top face center, approach from above.
                    # The grasp height offset is half the object height (top face).
                    if shape == 'box':
                        height_offset = dims['z'] / 2.0
                    elif shape == 'cylinder':
                        height_offset = dims['length'] / 2.0
                    else:
                        height_offset = 0.0

                    grasps.append({
                        'name': f'top_down_{len(grasps)}',
                        'generator': 'top_down',
                        'ee_z_direction_object': strategy.get('ee_z_direction_object', [0.0, 0.0, -1.0]),
                        'approach_axis_object': strategy.get('approach_axis_object', [0.0, 0.0, -1.0]),
                        'height_offset': height_offset,
                    })

                elif generator == 'discrete_box':
                    # Discrete box solver: 4 lateral + 4 top-down = 8 poses
                    grasps.append({
                        'name': f'discrete_box_{len(grasps)}',
                        'generator': 'discrete_box',
                    })

                elif generator == 'top_down_only':
                    # Top-down only (continuous): approach from above, any wrist rotation
                    grasps.append({
                        'name': f'top_down_only_{len(grasps)}',
                        'generator': 'top_down_only',
                    })

            entry = {
                'gazebo_model': model['model_name'],
                'gazebo_link': model['link_name'],
                'visualization': {
                    'shape': viz_shape,
                    'dimensions': viz_dims,
                    'color': color,
                },
                'collision_shape': {
                    'type': collision_type,
                    'dimensions': collision_dims,
                },
                'grasps': grasps,
            }
            registry[model['model_name']] = entry

        return registry

    def _build_scene_from_sdf(self, sdf_path: str) -> dict[str, dict]:
        """Build scene registry (static objects) from SDF world file."""
        try:
            from triago_perception.sdf_world_parser import parse_world_sdf
            models = parse_world_sdf(sdf_path)
        except Exception as e:
            self.manager.get_logger().error(f'Failed to parse SDF for scene: {e}')
            return {}

        scene = {}
        for model in models:
            if not model['static']:
                continue  # Dynamic objects go to registry, not scene

            shape = model['shape_type']
            dims = model['dimensions']
            color = self._gazebo_material_to_color(model.get('material_name'), shape)

            if shape == 'cylinder':
                viz_dims = [dims['radius'], dims['length']]
                viz_shape = 'cylinder'
            elif shape == 'box':
                viz_dims = [dims['x'], dims['y'], dims['z']]
                viz_shape = 'cube'
            else:
                continue

            entry = {
                'gazebo_model': model['model_name'],
                'fallback_pose': {
                    'position': [0.0, 0.0, 0.0],
                    'rpy': [0.0, 0.0, 0.0],
                },
                'visualization': {
                    'shape': viz_shape,
                    'dimensions': viz_dims,
                    'color': color,
                },
            }
            scene[model['model_name']] = entry

        return scene

    def _model_states_callback(self, msg: ModelStates) -> None:
        self.model_states.clear()
        for name, pose in zip(msg.name, msg.pose):
            position = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
            orientation = np.array(
                [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w], dtype=float)
            self.model_states[name] = (position, orientation)
        self._publish_scene_visualization()

    def _world_to_base_pose(self, world_position, world_orientation):
        """Convert a Gazebo world pose into the QP base_footprint frame."""
        robot_state = self.model_states.get(self.robot_model)
        if robot_state is None:
            # Before TRIAGo appears in /model_states there is no valid mapping.
            return None
        world_model_position, world_model_orientation = robot_state
        world_model_rotation = Rotation.from_quat(world_model_orientation).as_matrix()
        world_base_rotation = world_model_rotation @ self.model_to_base_rotation
        world_base_position = (
            world_model_position + world_model_rotation @ self.model_to_base_translation)
        base_world_rotation = world_base_rotation.T
        base_position = base_world_rotation @ (world_position - world_base_position)
        base_rotation = base_world_rotation @ Rotation.from_quat(world_orientation).as_matrix()
        return base_position, Rotation.from_matrix(base_rotation).as_quat()

    def is_gripper_closed(self, arm: str) -> bool:
        """Return the ACTUAL physical gripper state, not a locally-cached toggle.

        Input strategies (Haption, RViz, ...) must consult this instead of
        maintaining their own open/closed flag. A flag that flips
        unconditionally on every button press gets out of sync whenever a
        grasp attempt fails (e.g. GRASP_ALIGN/FINAL_APPROACH times out and the
        fingers never actually closed) -- the next press would then send
        'open' for a gripper that was never closed.

        True only once an object is actually attached (HOLD state or the
        LIFT phase right after a successful ATTACH); False in every other
        state, including all abort/retreat/error paths where the fingers
        never closed on anything.
        """
        if arm not in ('left', 'right'):
            return False
        return self.attached[arm] is not None

    def request_gripper(self, arm: str, command: str, source: str = 'unknown') -> bool:
        """Handle a generic peripheral request to open or close an arm gripper."""
        if arm not in ('left', 'right') or command not in ('open', 'close'):
            self.manager.get_logger().error(f'Invalid gripper request: {arm}/{command}.')
            return False
        self._glog(arm, 'BUTTON', f'{command} requested by {source}  (state={self.state[arm]})')

        if command == 'open':
            return self._request_open(arm)
        if not self.enabled:
            self.manager._command_gripper_fingers(arm, 'close')
            return True
        if self.state[arm] not in (self.IDLE, self.HOLD, self.ERROR):
            self._glog(arm, 'BUTTON', f'ignored: grasp transaction already in {self.state[arm]}', 'warn')
            return False
        if self.attached[arm] is not None:
            self._glog(arm, 'BUTTON', 'ignored: already holding an object, open the gripper to release first', 'warn')
            return False

        # A grasp (or handover) starts ONLY from GRASP READY: the continuous
        # tracker must report the EE inside the pregrasp tolerances. If it does
        # not, the button just closes the fingers.
        candidate = None
        tracked = self.continuous_tracking[arm]
        if tracked is not None and self.continuous_feasible[arm]:
            held_by = self._object_holder(tracked['object_id'])
            if held_by == arm:
                # A holding arm is not IDLE and so is not tracking; guard anyway.
                held_by = None
            candidate = GraspCandidate(
                object_id=tracked['object_id'],
                grasp_name='continuous_manifold',
                model=tracked['model'],
                link=tracked['link'],
                grasp_position=tracked['grasp_position'],
                grasp_orientation=tracked['pregrasp_orientation'],
                pregrasp_position=tracked['pregrasp_position'],
                score=0.0,
                held_by=held_by,
            )
            kind = f'HANDOVER from {held_by}' if held_by is not None else 'GRASP'
            self._glog(arm, 'BUTTON',
                       f'starting {kind}  obj={candidate.object_id}  (GRASP READY: '
                       f'{getattr(self, "_ready_summary", {}).get(arm, "")})')

        if candidate is None:
            reason = getattr(self, '_ready_summary', {}).get(arm) or 'no object tracked'
            self._glog(arm, 'BUTTON',
                       f'no GRASP READY -> closing fingers only  ({reason})')
            self.manager._command_gripper_fingers(arm, 'close')
            return True

        if not self.manager.claim_motion(arm, 'grasp_module'):
            self._glog(arm, 'BUTTON', 'grasp not started: motion is owned by another source', 'warn')
            return False
        self.context[arm] = candidate
        # Open the fingers so the object passes BETWEEN them during the approach
        # instead of the gripper body colliding with it in Gazebo (a physical
        # crash the QP then fights, causing lag and nudging the object).
        self.manager._command_gripper_fingers(arm, 'open')
        # Notify CBF FIRST so it relaxes the gripper<->object collision (and, for
        # a handover, the end-effector<->end-effector pairs) before the arm
        # starts moving into the object.
        self._publish_grasp_state(arm, candidate.object_id, GraspStateUpdate.APPROACHING)

        # The EE is already on the pregrasp pose (GRASP READY). Center precisely
        # on the approach axis (GRASP_ALIGN, a small lateral correction), then
        # do a single straight-line insertion so the fingers straddle the
        # object rather than sweeping into its side.
        self._enter_grasp_align(arm, candidate)
        return True

    def _request_open(self, arm: str) -> bool:
        if self.state[arm] == self.ATTACH:
            self.manager.get_logger().warn(
                f'{arm} attachment request is in flight; wait for its result before releasing.')
            return False
        if self.attached[arm] is None:
            self._abort_motion(arm)
            self.manager._command_gripper_fingers(arm, 'open')
            return True
        if not self.manager.claim_motion(arm, 'grasp_module'):
            return False
        if self.state[arm] == self.DETACH:
            return False
        candidate = self.attached[arm]
        if not self.detach_client.service_is_ready():
            self.manager.get_logger().error('Link-attacher detach service is not available; fingers remain closed.')
            return False
        request = DetachLink.Request()
        self._fill_link_request(request, arm, candidate)
        self.state[arm] = self.DETACH
        epoch = self._arm_link_watchdog(arm)[arm]
        self.detach_client.call_async(request).add_done_callback(
            lambda future, selected_arm=arm, e=epoch:
                self._detach_done(selected_arm, future, e))
        return True

    def _command_track(self, arm, position, orientation, v_max_lin) -> bool:
        """Command a continuously-tracked pose goal (TRACK mode).

        Velocity is recomputed every tick from the REAL measured pose toward a
        FIXED target (TargetManager.compute_track_velocity): it decelerates by
        itself as the error shrinks and is not tied to a preplanned duration
        that CBF-throttled tracking lag can outrun.
        """
        return self.manager.set_goal_pose(
            arm, *position, *orientation, source='grasp_module', profile='track',
            kp_lin=self.track_kp_lin, v_max_lin=v_max_lin,
            kp_ang=self.track_kp_ang, w_max_ang=self.track_w_max_radps)

    def _send_track_goal(self, arm, position, orientation, v_max_lin, timeout, state) -> None:
        """Enter ``state`` and drive to the goal in TRACK mode, with a deadline."""
        if not self._command_track(arm, position, orientation, v_max_lin):
            self._fail(arm, f'Unable to set the {state} target.', cause='GOAL_REJECTED')
            return
        self.state[arm] = state
        self.deadline[arm] = self.manager.now_seconds() + self._phase_timeout(timeout)
        self._log_phase_transition(arm)

    def _phase_timeout(self, timeout) -> float:
        """Return a timeout with one global scale and a minimum floor."""
        return max(float(timeout) * self.timeout_scale, self.min_timeout_margin)

    # =========================================================================
    # STRUCTURED LOGGING
    #
    # Every grasp-machinery line has the form
    #   [GRASP <arm>] <TAG>  <message>
    # with TAG one of:
    #   BUTTON    a gripper request and how it was interpreted
    #   READY     GRASP READY gained / lost, and which check blocks it
    #   PHASE     phase transition, with the goal tolerances of the new phase
    #             and the errors at which the previous phase exited
    #   PROGRESS  periodic errors vs tolerances of the running phase
    #   ACTION    one-shot actions (fingers close, CBF notification)
    #   ABORT     the cause of an abort, with the phase errors at that moment
    #   RETREAT   retreat progress / completion
    # Only the teleoperated arm (manager.active_arm) is printed, except ABORT.
    # Metrics read `name=value/tolerance unit ok|FAIL`; `name=value unit` is
    # informational (no tolerance).
    # =========================================================================

    def _glog(self, arm: str, tag: str, message: str, level: str = 'info') -> None:
        # Both arms are always evaluated (state, readiness, summaries), but only
        # the arm being teleoperated is printed -- EXCEPT ABORT lines and
        # anything at 'error' level, which must never be silently dropped just
        # because the operator happened to be looking at the other arm.
        active_arm = getattr(self.manager, 'active_arm', None)
        if (tag != 'ABORT' and level != 'error'
                and active_arm is not None and active_arm != arm):
            return
        logger = self.manager.get_logger()
        line = f'[GRASP {arm:<5}] {tag:<8} {message}'
        # rclpy raises if one call site logs at two severities, so each severity
        # needs its own call line here (do not collapse into getattr(logger, level)).
        if level == 'error':
            logger.error(line)
        elif level == 'warn':
            logger.warn(line)
        else:
            logger.info(line)

    @staticmethod
    def _fmt_metrics(metrics) -> str:
        parts = []
        for name, value, tol, unit in metrics:
            if tol is None:
                parts.append(f'{name}={value:.3f}{unit}')
            else:
                verdict = 'ok' if value <= tol else 'FAIL'
                parts.append(f'{name}={value:.3f}/{tol:.3f}{unit} {verdict}')
        return '  '.join(parts)

    @staticmethod
    def _blocking(metrics) -> str:
        names = [name for name, value, tol, _ in metrics if tol is not None and value > tol]
        return ','.join(names) if names else 'none'

    @staticmethod
    def _fmt_tolerances(metrics) -> str:
        return ' '.join(f'{name}<={tol:.3f}{unit}'
                        for name, _, tol, unit in metrics if tol is not None)

    def _object_label(self, arm: str) -> str:
        candidate = self.context[arm] or self.attached[arm]
        return candidate.object_id if candidate is not None else '-'

    def _target_lead(self, arm: str) -> float:
        """Distance between the published target and the real EE.

        Near track_max_lead_m with the arm not moving means the QP/CBF (or a
        contact) is holding the arm against its target.
        """
        p_curr = getattr(self.manager, f'p_curr_{arm}')
        p_real = getattr(self.manager, f'p_real_{arm}')
        if p_curr is None or p_real is None:
            return float('nan')
        return float(np.linalg.norm(np.asarray(p_curr) - np.asarray(p_real)))

    def _phase_metrics(self, arm: str, state: str) -> list:
        """(name, value, tolerance|None, unit) errors of ``state`` for ``arm``.

        Same quantities and tolerances the state machine tests for completion,
        so a FAIL entry is exactly what keeps the phase from finishing.
        """
        p_real = getattr(self.manager, f'p_real_{arm}')
        q_real = getattr(self.manager, f'q_real_{arm}')
        candidate = self.context[arm]
        if p_real is None or q_real is None:
            return []
        if state in (self.ABORT_RETREAT, self.RELEASE_RETREAT, self.HANDOVER_DEPART):
            dist = self._retreat_distance(arm, p_real)
            if not np.isfinite(dist):
                return []
            return [('dist', dist, self.retreat_position_tolerance, 'm'),
                    ('lead', self._target_lead(arm), None, 'm')]
        if candidate is None:
            return []
        orientation_error = float(
            (Rotation.from_quat(candidate.grasp_orientation).inv()
             * Rotation.from_quat(q_real)).magnitude())
        axis = self._insertion_axis(candidate)
        depth = float(np.dot(p_real - candidate.grasp_position, axis))
        if state == self.GRASP_ALIGN:
            return [('center', self._centering_error(arm, candidate),
                     self.align_centering_tol, 'm'),
                    ('ori', orientation_error, self.align_orientation_tol, 'rad'),
                    ('depth', depth, None, 'm'),
                    ('lead', self._target_lead(arm), None, 'm')]
        if state == self.FINAL_APPROACH:
            return [('pos', float(np.linalg.norm(p_real - candidate.grasp_position)),
                     self.position_tolerance, 'm'),
                    ('ori', orientation_error, self.orientation_tolerance, 'rad'),
                    ('lateral', self._centering_error(arm, candidate), None, 'm'),
                    ('depth', depth, None, 'm'),
                    ('lead', self._target_lead(arm), None, 'm')]
        if state == self.LIFT:
            goal = getattr(self.manager, f'p_goal_{arm}')
            return [('pos', float(np.linalg.norm(p_real - goal)),
                     self.position_tolerance, 'm'),
                    ('ori', orientation_error, self.orientation_tolerance, 'rad'),
                    ('lead', self._target_lead(arm), None, 'm')]
        return []

    def _log_phase_transition(self, arm: str) -> None:
        """Log the phase change since the last tick (called every tick)."""
        previous, state = self._logged_state[arm], self.state[arm]
        if state == previous:
            return
        now = self.manager.now_seconds()
        text = f'{previous} -> {state}  obj={self._object_label(arm)}'
        goal = self._fmt_tolerances(self._phase_metrics(arm, state))
        if state in (self.GRASP_ALIGN, self.FINAL_APPROACH, self.LIFT, self.CLOSE):
            budget = max(self.deadline[arm] - now, 0.0)
            text += f'  goal: {goal}' if goal else ''
            text += f'  timeout={budget:.1f}s'
        elif state in (self.ABORT_RETREAT, self.RELEASE_RETREAT, self.HANDOVER_DEPART):
            text += f'  goal: {goal}  cap={self.retreat_timeout:.1f}s'
        if (previous in (self.GRASP_ALIGN, self.FINAL_APPROACH, self.LIFT)
                and state != self.ABORT_RETREAT):
            exited = self._fmt_metrics(self._phase_metrics(arm, previous))
            if exited:
                text += (f'  | {previous} exit after '
                         f'{now - self._phase_start[arm]:.1f}s: {exited}')
        self._glog(arm, 'PHASE', text)
        self._logged_state[arm] = state
        self._phase_start[arm] = now
        self._last_progress_log[arm] = now

    def _log_phase_progress(self, arm: str) -> None:
        """Periodic errors vs tolerances of the running phase."""
        state = self.state[arm]
        if state not in (self.GRASP_ALIGN, self.FINAL_APPROACH, self.LIFT, self.CLOSE):
            return
        now = self.manager.now_seconds()
        if now - self._last_progress_log[arm] < self.log_period:
            return
        self._last_progress_log[arm] = now
        elapsed = now - self._phase_start[arm]
        budget = self.deadline[arm] - self._phase_start[arm]
        if state == self.CLOSE:
            detail = f'fingers closing, attach in {max(self.close_ready_time[arm] - now, 0.0):.1f}s'
        else:
            detail = self._fmt_metrics(self._phase_metrics(arm, state)) or 'no pose feedback'
        self._glog(arm, 'PROGRESS', f'{state}  t={elapsed:.1f}/{budget:.1f}s  {detail}')

    def _readiness_metrics(self, best_result, object_orientation, ee_position,
                           ee_orientation, stay: bool) -> list:
        """GRASP READY checks against the enter (or, once ready, stay) thresholds."""
        pick = (lambda enter, keep: keep if stay else enter)
        metrics = [
            ('pos', float(best_result['position_error']),
             pick(self.grasp_position_threshold_enter, self.grasp_position_threshold_stay), 'm'),
            ('ori', float(best_result['orientation_error']),
             pick(self.grasp_orientation_threshold_enter,
                  self.grasp_orientation_threshold_stay), 'rad'),
        ]
        if object_orientation is not None:
            check = (self._check_topdown_grasp_alignment
                     if best_result.get('grasp_type', 'lateral') == 'top_down'
                     else self._check_lateral_grasp_alignment)
            axis_err, plane_err, center_err = check(
                ee_position, ee_orientation, object_orientation,
                best_result['object_position'])
            metrics += [
                ('axis', float(axis_err),
                 pick(self.axis_alignment_threshold_enter,
                      self.axis_alignment_threshold_stay), 'rad'),
                ('plane', float(plane_err),
                 pick(self.plane_perpendicularity_threshold_enter,
                      self.plane_perpendicularity_threshold_stay), 'rad'),
                ('center', float(center_err),
                 pick(self.centering_threshold_enter,
                      self.centering_threshold_stay), 'm'),
            ]
        return metrics

    def _haptic_cue(self, arm: str, name: str) -> None:
        """Send a one-shot cue ('ready' / 'lost') to the Haption device, if any."""
        bridge = getattr(self.manager, 'haptic_cues', None)
        if bridge is not None:
            bridge.cue(arm, name)

    def _note_readiness(self, arm: str, was_ready: bool, best_result,
                        object_orientation, ee_position, ee_orientation) -> None:
        """Log GRASP READY gained/lost, and periodically why it is not reached."""
        ready = self.continuous_feasible[arm]
        if best_result is None:
            self._ready_summary[arm] = 'no object within the activation radius'
            if was_ready:
                self._glog(arm, 'READY', 'lost: no object within the activation radius', 'warn')
                self._haptic_cue(arm, 'lost')
            return
        metrics = self._readiness_metrics(
            best_result, object_orientation, ee_position, ee_orientation,
            stay=was_ready)
        kind = best_result.get('grasp_type', 'lateral')
        summary = f'obj={best_result["object_id"]} type={kind}  {self._fmt_metrics(metrics)}'
        self._ready_summary[arm] = f'{summary}  blocked_by={self._blocking(metrics)}'
        now = self.manager.now_seconds()
        if ready and not was_ready:
            self._glog(arm, 'READY', f'GRASP READY  {summary}  -> press the gripper button')
            self._haptic_cue(arm, 'ready')
            self._last_ready_log[arm] = now
        elif was_ready and not ready:
            self._glog(arm, 'READY',
                       f'lost  {summary}  blocked_by={self._blocking(metrics)}', 'warn')
            self._haptic_cue(arm, 'lost')
            self._last_ready_log[arm] = now
        elif not ready and now - self._last_ready_log[arm] >= self.log_period:
            self._glog(arm, 'READY',
                       f'not ready  {summary}  blocked_by={self._blocking(metrics)}')
            self._last_ready_log[arm] = now

    def tick(self) -> None:
        """Advance active grasp transactions; called by TargetManager's control loop."""
        if not self.enabled:
            return
        # Continuous manifold tracking at a reduced rate.
        self._manifold_tick_counter += 1
        if self._manifold_tick_counter % self.manifold_update_every_n_ticks == 0:
            self._update_continuous_tracking()
            # Publish pose updates for attached objects so the CBF tracks
            # their position as they move with the arm. This ensures the
            # object↔other-arm and object↔other-obstacle constraints remain
            # geometrically correct while the arm is moving.
            self._update_attached_object_poses()
        self._check_link_watchdog()
        self._process_pending_releases()
        for arm in ('left', 'right'):
            self._log_phase_transition(arm)
            state = self.state[arm]
            if state in (self.IDLE, self.HOLD, self.ATTACH, self.DETACH, self.ERROR):
                continue
            self._log_phase_progress(arm)
            if state == self.ABORT_RETREAT:
                self._tick_abort_retreat(arm)
                continue
            if state == self.HANDOVER_DEPART:
                self._tick_handover_departure(arm)
                continue
            if state == self.RELEASE_RETREAT:
                # Same completion logic as an abort-retreat: on arrival, publish
                # RELEASED (restoring CBF pairs) and go IDLE.
                self._tick_abort_retreat(arm)
                continue
            if self.manager.now_seconds() > self.deadline[arm]:
                if state == self.LIFT and self.attached[arm] is not None:
                    # The lift did not fully complete, but the object IS attached
                    # -- the grasp itself already succeeded. Do NOT abort/retreat
                    # and do NOT publish RELEASED: the object is still physically
                    # in the gripper, so restoring its CBF collision pairs (as a
                    # release would) is wrong, and we must NOT forget we are
                    # holding it. Treat a partial lift as success and enter HOLD.
                    held = self.attached[arm]
                    self._enter_hold(arm, held)
                    self.manager.release_motion(arm, 'grasp_module')
                    self._glog(
                        arm, 'PHASE',
                        f'LIFT timed out but obj={held.object_id} is attached: entering HOLD '
                        f'(object kept, CBF stays in ATTACHED config)  '
                        f'{self._fmt_metrics(self._phase_metrics(arm, state))}', 'warn')
                    continue
                self._initiate_retreat(
                    arm, f'{state} did not reach its tolerances within the phase timeout',
                    cause='TIMEOUT')
                continue
            candidate = self.context[arm]
            if state == self.GRASP_ALIGN and self._grasp_align_ready(arm, candidate):
                # Centered on the approach axis -> straight-line insertion.
                self._send_track_goal(arm, candidate.grasp_position, candidate.grasp_orientation,
                                      self.final_approach_speed_mps, self.final_approach_timeout,
                                      self.FINAL_APPROACH)
            elif state == self.FINAL_APPROACH and self._pose_reached(arm, candidate.grasp_position, candidate.grasp_orientation):
                # Closure is triggered ONLY by precision positioning over the
                # grasp pose. _pose_reached requires the EE to be within
                # position_tolerance of the grasp POSITION and within
                # orientation_tolerance of the grasp ORIENTATION. Matching the
                # full grasp orientation guarantees the axis alignment that
                # matters: for a lateral cylinder grasp the EE Z axis is parallel
                # to the cylinder axis; for a top-down grasp the EE approach axis
                # is parallel to the object vertical -- both are baked into
                # candidate.grasp_orientation.
                # If the grasp pose cannot be reached, FINAL_APPROACH times out
                # and retreats instead of closing while mis-positioned.
                self._begin_close(arm, candidate, 'grasp pose reached')
            elif state == self.CLOSE and self.manager.now_seconds() >= self.close_ready_time[arm]:
                self._attach(arm, candidate)
            elif state == self.LIFT and self._pose_reached(arm, getattr(self.manager, f'p_goal_{arm}'), candidate.grasp_orientation):
                self._enter_hold(arm, candidate)
                self.manager.release_motion(arm, 'grasp_module')

    def _pose_reached(self, arm, position, orientation) -> bool:
        actual_position = getattr(self.manager, f'p_real_{arm}')
        actual_orientation = getattr(self.manager, f'q_real_{arm}')
        if actual_position is None or actual_orientation is None:
            return False
        position_error = np.linalg.norm(actual_position - position)
        orientation_error = (Rotation.from_quat(orientation).inv() * Rotation.from_quat(actual_orientation)).magnitude()
        return position_error <= self.position_tolerance and orientation_error <= self.orientation_tolerance

    def _insertion_axis(self, candidate) -> np.ndarray:
        """Unit approach axis in the base frame: the grasp orientation's +X.

        Taken from the orientation, not from (grasp - pregrasp): the pregrasp
        is raised by pregrasp_height_offset_m, so that difference is tilted
        off the true approach direction.
        """
        return Rotation.from_quat(candidate.grasp_orientation).as_matrix()[:, 0]

    def _centering_error(self, arm, candidate) -> float:
        """Perpendicular distance from the EE to the object's insertion axis.

        This is the miss-distance that decides whether the open fingers will
        straddle the object symmetrically (small) or clip one side of it during
        the straight-line insertion (large).
        """
        p_real = getattr(self.manager, f'p_real_{arm}')
        if p_real is None:
            return float('inf')
        axis = self._insertion_axis(candidate)
        delta = p_real - candidate.grasp_position
        perpendicular = delta - np.dot(delta, axis) * axis
        return float(np.linalg.norm(perpendicular))

    def _enter_grasp_align(self, arm, candidate) -> None:
        """Center the gripper on the object's approach axis before insertion.

        The trigger tolerances are generous, so before the straight-line
        insertion we first null the LATERAL offset from the object's approach
        axis and square up the orientation. The centering
        target keeps (or slightly backs off to) a small standoff behind the grasp
        point so the correction happens in free space -- it does NOT retreat all
        the way to the pregrasp pose (that was the slow, wide motion).
        """
        p_real = getattr(self.manager, f'p_real_{arm}')
        if p_real is None:
            # No pose feedback: skip alignment, go straight to the insertion.
            self._send_track_goal(arm, candidate.grasp_position, candidate.grasp_orientation,
                                  self.final_approach_speed_mps, self.final_approach_timeout,
                                  self.FINAL_APPROACH)
            return
        axis = self._insertion_axis(candidate)
        # Signed depth of the EE along the approach axis relative to the grasp
        # point (negative = behind it, on the approach side). Center at least
        # align_standoff behind the grasp point so the lateral correction is in
        # free space, but never move the EE forward/deeper here.
        depth = float(np.dot(p_real - candidate.grasp_position, axis))
        depth = min(depth, -self.align_standoff)
        align_position = candidate.grasp_position + axis * depth
        self._send_track_goal(arm, align_position, candidate.grasp_orientation,
                              self.align_speed_mps, self.align_timeout, self.GRASP_ALIGN)

    def _grasp_align_ready(self, arm, candidate) -> bool:
        """True once the gripper is centered on the approach axis and squared up."""
        if self._centering_error(arm, candidate) > self.align_centering_tol:
            return False
        q_real = getattr(self.manager, f'q_real_{arm}')
        if q_real is None:
            return False
        orientation_error = (
            Rotation.from_quat(candidate.grasp_orientation).inv()
            * Rotation.from_quat(q_real)).magnitude()
        return orientation_error <= self.align_orientation_tol

    def _begin_close(self, arm, candidate, reason: str) -> None:
        """Freeze the arm where it is, then command the fingers to close.

        Freezing at the ACHIEVED pose (instead of continuing to command the
        grasp pose) is what stops the QP from pushing into the object while the
        fingers close: the held target is reachable, so the controller stays
        quiet and the object is not shoved.
        """
        p_real = getattr(self.manager, f'p_real_{arm}')
        q_real = getattr(self.manager, f'q_real_{arm}')
        if p_real is not None and q_real is not None:
            self.manager.set_goal_pose(
                arm, *p_real, *q_real, duration_s=0.2, source='grasp_module')
        # Close the fingers to the measured object width (dimension-based),
        # instead of a single flat closed position for every object. The
        # manager maps the physical width to a finger joint value and falls
        # back to the flat close if the feature is disabled or width unknown.
        width = self._object_grip_width(candidate)
        self.manager._command_gripper_close_to_width(arm, width)
        self.state[arm] = self.CLOSE
        now = self.manager.now_seconds()
        self.close_ready_time[arm] = now + float(self.manager.param('grippers.command_duration_s'))
        self.deadline[arm] = now + self._phase_timeout(self.close_timeout)
        self._log_phase_transition(arm)
        width_txt = f'{width:.3f}m' if width is not None else 'unknown'
        self._glog(arm, 'ACTION',
                   f'close fingers  obj={candidate.object_id} width={width_txt}  '
                   f'({reason}; arm frozen at the achieved pose)')

    def _capture_attach_transform(self, arm: str, candidate: GraspCandidate) -> None:
        """Capture the rigid EE<->object transform at the instant of attach.

        Computed as T_ee_object = inverse(T_base_ee) * T_base_object, using the
        arm's measured EE pose and the object's actual pose from
        /model_states (via _world_to_base_pose), falling back to the grasp
        candidate's planned grasp pose/orientation when the live object pose
        is unavailable (e.g. object not yet seen in /model_states this tick).
        This is the "attachment transform" the handoff's held-object tracker
        composes with the live EE pose every tick, instead of approximating
        the object as exactly coincident with the EE origin (see
        _attached_object_pose).
        """
        ee_position = getattr(self.manager, f'p_real_{arm}')
        ee_orientation = getattr(self.manager, f'q_real_{arm}')
        if ee_position is None or ee_orientation is None:
            self.attach_transform[arm] = None
            return
        state = self.model_states.get(candidate.model)
        pose = self._world_to_base_pose(*state) if state is not None else None
        if pose is not None:
            object_position, object_orientation = pose
        else:
            # Fall back to the planned grasp pose/orientation (still a
            # physically reasonable estimate of where the object sits
            # relative to the gripper at the moment of contact) when the
            # object has not yet been seen in /model_states this tick.
            object_position = np.asarray(candidate.grasp_position, dtype=float)
            object_orientation = np.asarray(candidate.grasp_orientation, dtype=float)

        R_ee = Rotation.from_quat(ee_orientation)
        relative_position = R_ee.inv().apply(object_position - ee_position)
        relative_orientation = (R_ee.inv() * Rotation.from_quat(object_orientation)).as_quat()
        self.attach_transform[arm] = (relative_position, relative_orientation)

    def _attached_object_pose(self, arm: str):
        """Reconstruct the live held-object pose from the current EE pose and
        the transform captured at attach time (see _capture_attach_transform):

            T_base_object(t) = T_base_ee(t) * T_ee_object

        Falls back to treating the object as coincident with the EE (the
        previous approximation) when no attach transform was captured (e.g.
        loaded from an older session / attach happened before this feature
        existed). Returns (position, orientation_xyzw) or (None, None) if the
        EE pose itself is unavailable.
        """
        ee_position = getattr(self.manager, f'p_real_{arm}')
        ee_orientation = getattr(self.manager, f'q_real_{arm}')
        if ee_position is None or ee_orientation is None:
            return None, None
        transform = self.attach_transform.get(arm)
        if transform is None:
            return ee_position, ee_orientation
        relative_position, relative_orientation = transform
        R_ee = Rotation.from_quat(ee_orientation)
        object_position = ee_position + R_ee.apply(relative_position)
        object_orientation = (R_ee * Rotation.from_quat(relative_orientation)).as_quat()
        return object_position, object_orientation

    def _enter_hold(self, arm: str, candidate: GraspCandidate) -> None:
        """Transition ``arm`` into HOLD and publish the HOLDING coordination
        event exactly once per LIFT completion (see GraspStateUpdate.msg).

        HOLDING is a strictly later, more detailed signal than ATTACHED: it
        marks that the internal LIFT stage has completed and the grasp
        transaction is now in its stable held state. Consumers that must gate
        on "lift fully complete" (e.g. handover_task_coordinator.py arming the
        receiver arm's shared-autonomy approach skill) subscribe to this
        event instead of inferring completion from ATTACHED or from elapsed
        time. The CBF ignores HOLDING (see cbf_optimizer.cpp) -- it is a
        coordination-only signal, not a collision-pair change.
        """
        self.state[arm] = self.HOLD
        self._publish_grasp_state(arm, candidate.object_id, GraspStateUpdate.HOLDING)

    def _object_base_orientation(self, candidate):
        """Return the object's current orientation (xyzw) in the base frame.

        Looks the object model up in the latest /model_states and converts its
        world pose into the QP base frame. Returns None if unavailable.
        """
        state = self.model_states.get(candidate.model)
        if state is None:
            return None
        pose = self._world_to_base_pose(*state)
        if pose is None:
            return None
        _, orientation = pose
        return orientation

    def _object_grip_width(self, candidate):
        """Estimate the object width along the gripper closing axis (local Y).

        The gripper fingers open/close along the grasp frame's local Y axis
        (see visualization.gripper_parts, offset at +/-Y). This returns the
        object's extent along that axis:
          - cylinder: the fingers always close across the circular cross-section,
            so the width is the diameter (2 * radius) for both lateral and
            top-down grasps;
          - box: project the box half-extents onto the gripper Y axis and double
            it, giving the box side the fingers actually span for this candidate;
          - sphere/unknown: diameter fallback.
        Returns None when the geometry cannot be determined.
        """
        shape_type, dims = self._get_collision_shape(candidate.object_id)
        if shape_type == 0:  # cylinder: dims = [radius, half_length, 0]
            return 2.0 * float(dims[0])
        if shape_type == 1:  # box: dims = [half_x, half_y, half_z]
            grasp_rotation = Rotation.from_quat(candidate.grasp_orientation).as_matrix()
            ee_y = grasp_rotation[:, 1]
            object_orientation = self._object_base_orientation(candidate)
            if object_orientation is None:
                # Fallback: assume the narrower horizontal side is being grasped.
                return 2.0 * min(float(dims[0]), float(dims[1]))
            object_rotation = Rotation.from_quat(object_orientation).as_matrix()
            # Extent of the box along ee_y = sum of half-extents projected onto it.
            return 2.0 * float(sum(
                float(dims[i]) * abs(float(np.dot(object_rotation[:, i], ee_y)))
                for i in range(3)))
        if shape_type == 2:  # sphere: dims = [radius, 0, 0]
            return 2.0 * float(dims[0])
        return None

    def _override_continuous_tracking_candidate(
        self,
        arm: str,
        result: dict | None,
        object_orientation: np.ndarray | None,
        grasp_type: str,
    ) -> tuple[dict | None, np.ndarray | None, str]:
        """Allow a geometry backend to replace the selected grasp candidate.

        The default manager uses the nearest locally generated candidate.  A
        backend with an explicit task-level candidate contract can override it
        here, before feasibility, diagnostics, pose locking and visualization
        are computed.
        """
        return result, object_orientation, grasp_type

    def _object_position(self, object_id: str) -> np.ndarray | None:
        """Current base-frame position of a registry object, or None."""
        config = self.registry.get(object_id)
        if not isinstance(config, dict):
            return None
        state = (self.model_states.get(str(config.get('gazebo_model', object_id)))
                 or self.model_states.get(object_id))
        pose = self._world_to_base_pose(*state) if state is not None else None
        return None if pose is None else np.asarray(pose[0], dtype=float)

    @staticmethod
    def _release_fraction(value: float, start: float, end: float) -> float:
        """0 up to ``start``, rising linearly to 1 at ``end`` (a step if end <= start)."""
        if value <= start:
            return 0.0
        if end <= start:
            return 1.0
        return min(1.0, (value - start) / (end - start))

    def _leash_scale(self, arm: str, ee_position: np.ndarray,
                     ee_orientation: np.ndarray) -> float:
        """Fraction of the leash that applies: 1 = all of it, 0 = none.

        The leash keeps the pose still while the operator lines up with it,
        which is only wanted when the EE is already close to it. When the EE
        is far from the shown pose (position or orientation), holding the
        pose back just leaves it stale, so the leash shrinks from the GRASP
        READY STAY thresholds (still lining up) to
        ``candidate_leash_release_*`` (clearly misplaced), where the solvers
        follow the raw EE.
        """
        shown = self.continuous_tracking[arm]
        if shown is None:
            return 1.0
        position_error = float(np.linalg.norm(
            np.asarray(ee_position, dtype=float) - shown['pregrasp_position']))
        orientation_error = float(
            (Rotation.from_quat(shown['pregrasp_orientation']).inv()
             * Rotation.from_quat(ee_orientation)).magnitude())
        misplacement = max(
            self._release_fraction(
                position_error, self.grasp_position_threshold_stay,
                self.candidate_leash_release_position),
            self._release_fraction(
                orientation_error, self.grasp_orientation_threshold_stay,
                self.candidate_leash_release_orientation))
        return 1.0 - misplacement

    def _leashed_query(self, arm: str, ee_position: np.ndarray,
                       leash_scale: float = 1.0) -> np.ndarray:
        """Point the grasp solvers track instead of the raw EE position.

        The solvers put the free manifold parameters (cylinder yaw and height,
        box height) wherever the query point is, so feeding them the raw EE
        makes the pre-grasp slide along with every correction the operator
        makes while lining up with it. Instead the query point stays put
        while the EE moves within ``candidate_leash`` of it and is dragged
        along (trailing by the leash) only by larger motions: small
        corrections see a still target, walking around the object still
        moves it smoothly. The point is stored relative to the tracked
        object's position so it follows the object if the object moves.
        """
        leash = self.candidate_leash * leash_scale
        anchor = self._query_anchor[arm]
        query = None
        if leash > 0.0 and anchor is not None:
            object_id, offset = anchor
            base = np.zeros(3) if object_id is None else self._object_position(object_id)
            if base is not None:
                query = base + offset
        if query is None:
            return np.asarray(ee_position, dtype=float).copy()
        gap = ee_position - query
        distance = float(np.linalg.norm(gap))
        if distance > leash:
            query = ee_position - gap * (leash / distance)
        return query

    def _publish_solution(self, arm: str, result: dict | None, ready: bool,
                          leash_scale: float) -> None:
        """Publish the shown grasp solution (see grasp_solution_layout.py)."""
        if result is None:
            data = grasp_solution_layout.empty()
        else:
            data = grasp_solution_layout.pack(
                pregrasp_position=result['pregrasp_position'],
                pregrasp_orientation=result['pregrasp_orientation'],
                grasp_position=result['grasp_position'],
                object_position=result['object_position'],
                grasp_type=grasp_solution_layout.GRASP_TYPE_CODE.get(
                    result.get('grasp_type', 'lateral'), 0.0),
                ready=1.0 if ready else 0.0,
                found=1.0,
                position_error=result['position_error'],
                orientation_error=result['orientation_error'],
                leash_scale=leash_scale)
        message = self._float64_multi_array_msg_type()
        message.data = data
        self.grasp_solution_pub[arm].publish(message)
        label = grasp_solution_layout.label(result, self._selected_key[arm])
        if label != self._solution_label[arm]:
            self._solution_label[arm] = label
            key_message = self._string_msg_type()
            key_message.data = label
            self.grasp_solution_key_pub[arm].publish(key_message)

    def _store_query_anchor(self, arm: str, query: np.ndarray, tracked: dict | None) -> None:
        if tracked is None:
            self._query_anchor[arm] = (None, query)
        else:
            self._query_anchor[arm] = (
                tracked['object_id'], query - np.asarray(tracked['object_position'], dtype=float))

    def _reset_candidate_tracking(self, arm: str) -> None:
        """Forget the tracked candidate, its READY lock and its query point."""
        self.continuous_tracking[arm] = None
        self.continuous_feasible[arm] = False
        self._locked_tracking[arm] = None
        self._locked_object_orientation[arm] = None
        self._query_anchor[arm] = None
        self._selected_key[arm] = None

    def _update_continuous_tracking(self) -> None:
        """Recompute the continuous manifold tracking for each arm.

        Called at a reduced rate (every N ticks).  For each arm, for each
        registry object with a cylinder_lateral grasp entry: get the object
        pose, check feasibility, and if feasible solve for the closest point
        on the continuous manifold.  If multiple objects are feasible, the
        closest one wins.

        Tracking is frozen (not recomputed) when the arm is in a grasp
        transaction (state != IDLE).  The frozen pose remains in
        continuous_tracking so visualization can still display it.

        Pose locking: once continuous_feasible transitions to True, the tracked
        pose is frozen (locked). While locked, solve() is NOT called and STAY
        thresholds are checked against the locked pose. If any STAY threshold is
        violated, the lock is released and solving resumes.

        Before GRASP READY the pose is steadied in two ways, so it does not
        slide away while the operator lines up with it: the solvers track a
        leashed query point instead of the raw EE (see _leashed_query), and
        the currently shown candidate keeps winning unless another one is
        better by candidate_switch_margin. The leash shrinks when the EE is
        misplaced with respect to the shown pose (see _leash_scale), so a
        far-off hand gets a pose that follows it right away.
        """
        for arm in ('left', 'right'):
            # Freeze tracking during an active grasp transaction: do not
            # recompute the pre-grasp pose while the arm is executing or holding.
            if self.state[arm] != self.IDLE:
                # Arm is busy (grasping, holding, retreating) -- no grasp pose needed.
                self._reset_candidate_tracking(arm)
                continue

            ee_position = getattr(self.manager, f'p_real_{arm}')
            ee_orientation = getattr(self.manager, f'q_real_{arm}')
            if ee_position is None or ee_orientation is None:
                self._reset_candidate_tracking(arm)
                continue

            was_ready = self.continuous_feasible[arm]
            leash_scale = self._leash_scale(arm, ee_position, ee_orientation)
            query = self._leashed_query(arm, ee_position, leash_scale)

            # --- Pose locking: if locked, check STAY thresholds only. ---
            if self._locked_tracking[arm] is not None:
                locked = self._locked_tracking[arm]
                locked_ori = self._locked_object_orientation[arm]
                self._store_query_anchor(arm, query, locked)
                # Compute STAY errors against the locked pose.
                pos_err = float(np.linalg.norm(
                    ee_position - locked['pregrasp_position']))
                ori_err = float(
                    (Rotation.from_quat(locked['pregrasp_orientation']).inv()
                     * Rotation.from_quat(ee_orientation)).magnitude())

                # Decomposed alignment STAY checks.
                stay_ok = (
                    pos_err <= self.grasp_position_threshold_stay
                    and ori_err <= self.grasp_orientation_threshold_stay
                )
                if stay_ok and locked_ori is not None:
                    grasp_type = locked.get('grasp_type', 'lateral')
                    if grasp_type == 'top_down':
                        axis_err, perp_err, cent_err = (
                            self._check_topdown_grasp_alignment(
                                ee_position, ee_orientation, locked_ori,
                                locked.get(
                                    'object_position', ee_position)))
                        stay_ok = (
                            axis_err <= self.axis_alignment_threshold_stay
                            and perp_err
                            <= self.plane_perpendicularity_threshold_stay
                            and cent_err
                            <= self.centering_threshold_stay
                        )
                    else:
                        axis_err, perp_err, cent_err = (
                            self._check_lateral_grasp_alignment(
                                ee_position, ee_orientation, locked_ori,
                                locked.get(
                                    'object_position', ee_position)))
                        stay_ok = (
                            axis_err <= self.axis_alignment_threshold_stay
                            and perp_err
                            <= self.plane_perpendicularity_threshold_stay
                            and cent_err
                            <= self.centering_threshold_stay
                        )

                if stay_ok:
                    # Still within STAY band: keep locked pose.
                    locked['position_error'] = pos_err
                    locked['orientation_error'] = ori_err
                    self.continuous_tracking[arm] = locked
                    self.continuous_feasible[arm] = True
                    error_msg = self._float64_multi_array_msg_type()
                    error_msg.data = [pos_err, ori_err, 1.0, 1.0]
                    self.grasp_error_pub[arm].publish(error_msg)
                    self._publish_solution(arm, locked, True, leash_scale)
                    continue
                else:
                    # Exited STAY band: unlock and resume solving.
                    self._locked_tracking[arm] = None
                    self._locked_object_orientation[arm] = None
                    self.continuous_feasible[arm] = False

            # --- Normal tracking: re-solve for the best candidate. ---
            best_result = None
            best_grasp_error = float('inf')
            best_object_orientation = None
            best_grasp_type = 'lateral'
            best_key = None
            previous_key = self._selected_key[arm]

            def selection_score(key, combined_error):
                # Hysteresis: the candidate already shown wins ties.
                if key == previous_key:
                    return combined_error - self.candidate_switch_margin
                return combined_error

            for object_id, entries in self._manifolds.items():
                object_config = self.registry.get(object_id)
                if object_config is None or not isinstance(object_config, dict):
                    continue
                model = str(object_config.get('gazebo_model', object_id))
                link = str(object_config.get('gazebo_link', 'link'))
                state = self.model_states.get(model)
                if state is None:
                    continue
                pose = self._world_to_base_pose(*state)
                if pose is None:
                    continue
                object_position, object_orientation = pose

                # Pre-filter: skip objects too far from the EE (saves CPU).
                distance_to_object = float(np.linalg.norm(ee_position - object_position))
                if distance_to_object > self.manifold_activation_radius:
                    continue

                height_range = self._receiver_height_range(
                    arm, object_id, object_config, object_position,
                    object_orientation)
                if height_range is self._NO_SAFE_GRASP:
                    continue

                for entry_index, (_, _, manifold) in enumerate(entries):
                    pregrasp_pos, pregrasp_ori, grasp_pos = manifold.solve(
                        query, object_position, object_orientation,
                        ee_orientation=ee_orientation,
                        height_range=height_range)

                    # GRASP READY is measured against the PRE-GRASP (standoff)
                    # pose (alignment is measured against the standoff goal,
                    # not the contact pose).
                    # The operator commits from the clear standoff; the tight
                    # centering onto the contact happens later in GRASP_ALIGN.
                    position_error = float(np.linalg.norm(ee_position - pregrasp_pos))
                    orientation_error = float(
                        (Rotation.from_quat(pregrasp_ori).inv()
                         * Rotation.from_quat(ee_orientation)).magnitude())

                    # Use combined weighted error as the selection metric
                    # (lower = closer to a valid grasp configuration)
                    combined_error = position_error + 0.1 * orientation_error
                    key = ('lateral', object_id, entry_index)
                    score = selection_score(key, combined_error)

                    if score < best_grasp_error:
                        best_grasp_error = score
                        best_key = key
                        best_object_orientation = object_orientation
                        best_grasp_type = 'lateral'
                        best_result = {
                            'object_id': object_id,
                            'model': model,
                            'link': link,
                            'object_position': object_position,
                            'pregrasp_position': pregrasp_pos,
                            'pregrasp_orientation': pregrasp_ori,
                            'grasp_position': grasp_pos,
                            'position_error': position_error,
                            'orientation_error': orientation_error,
                            'grasp_type': 'lateral',
                        }

            # Also check discrete box grasps (8 lateral + 4 top = 12 faces).
            for object_id, (object_config, solver, box_dims) in self._box_solvers.items():
                model = str(object_config.get('gazebo_model', object_id))
                link = str(object_config.get('gazebo_link', 'link'))
                state = self.model_states.get(model)
                if state is None:
                    continue
                pose = self._world_to_base_pose(*state)
                if pose is None:
                    continue
                object_position, object_orientation = pose

                distance_to_object = float(np.linalg.norm(ee_position - object_position))
                if distance_to_object > self.manifold_activation_radius:
                    continue

                # Compute all discrete grasp poses for this box
                candidates = solver.solve(object_position, object_orientation,
                                          box_dims, ee_position=query)
                # Lateral candidates: 4 faces × 2 Z-signs = 8, then top-down.
                n_lateral = 8

                for idx, (pregrasp_pos, grasp_ori, grasp_pos) in enumerate(candidates):
                    if idx >= n_lateral:  # top-down candidates only
                        pregrasp_pos = self._raise_pregrasp(pregrasp_pos)
                    # Measure GRASP READY against the PRE-GRASP (standoff) pose.
                    position_error = float(np.linalg.norm(ee_position - pregrasp_pos))
                    orientation_error = float(
                        (Rotation.from_quat(grasp_ori).inv()
                         * Rotation.from_quat(ee_orientation)).magnitude())
                    combined_error = position_error + 0.1 * orientation_error
                    key = ('box', object_id, idx)
                    score = selection_score(key, combined_error)

                    if score < best_grasp_error:
                        best_grasp_error = score
                        best_key = key
                        best_object_orientation = object_orientation
                        cand_type = 'top_down' if idx >= n_lateral else 'lateral'
                        best_grasp_type = cand_type
                        best_result = {
                            'object_id': object_id,
                            'model': model,
                            'link': link,
                            'object_position': object_position,
                            'pregrasp_position': pregrasp_pos,
                            'pregrasp_orientation': grasp_ori,
                            'grasp_position': grasp_pos,
                            'position_error': position_error,
                            'orientation_error': orientation_error,
                            'grasp_type': cand_type,
                        }

            # Also check top-down grasps (for cylinders and any object with top_down_only).
            for object_id, (object_config, solver) in self._top_down_solvers.items():
                model = str(object_config.get('gazebo_model', object_id))
                link = str(object_config.get('gazebo_link', 'link'))
                state = self.model_states.get(model)
                if state is None:
                    continue
                pose = self._world_to_base_pose(*state)
                if pose is None:
                    continue
                object_position, object_orientation = pose

                distance_to_object = float(np.linalg.norm(ee_position - object_position))
                if distance_to_object > self.manifold_activation_radius:
                    continue

                # An object held by the other arm is received laterally only:
                # a top-down receiver would put its hand on the giver's.
                if self._held_by_other_arm(arm, object_id):
                    continue

                # Continuous top-down: returns single best pose tracking current EE rotation
                pregrasp_pos, grasp_ori, grasp_pos = solver.solve(
                    ee_position, ee_orientation, object_position, object_orientation)
                pregrasp_pos = self._raise_pregrasp(pregrasp_pos)

                # Measure GRASP READY against the PRE-GRASP (standoff) pose.
                position_error = float(np.linalg.norm(ee_position - pregrasp_pos))
                orientation_error = float(
                    (Rotation.from_quat(grasp_ori).inv()
                     * Rotation.from_quat(ee_orientation)).magnitude())
                combined_error = position_error + 0.1 * orientation_error
                key = ('top_down', object_id)
                score = selection_score(key, combined_error)

                if score < best_grasp_error:
                    best_grasp_error = score
                    best_key = key
                    best_object_orientation = object_orientation
                    best_grasp_type = 'top_down'
                    best_result = {
                        'object_id': object_id,
                        'model': model,
                        'link': link,
                        'object_position': object_position,
                        'pregrasp_position': pregrasp_pos,
                        'pregrasp_orientation': grasp_ori,
                        'grasp_position': grasp_pos,
                        'position_error': position_error,
                        'orientation_error': orientation_error,
                        'grasp_type': 'top_down',
                    }

            # Scene-backed handover execution may provide an explicit
            # object-relative candidate selected by the learned-skill
            # coordinator. Apply that contract before every downstream
            # consumer (feasibility, diagnostics, locking and markers).
            best_result, best_object_orientation, best_grasp_type = (
                self._override_continuous_tracking_candidate(
                    arm,
                    best_result,
                    best_object_orientation,
                    best_grasp_type,
                ))
            self._selected_key[arm] = best_key
            self._store_query_anchor(arm, query, best_result)
            self.continuous_tracking[arm] = best_result
            # GRASP READY is feasible ONLY if the EE pose error relative to the
            # PRE-GRASP (standoff) pose is within thresholds (see position_error
            # above, measured to pregrasp_pos).
            # HYSTERESIS: use tighter thresholds to ENTER feasibility, looser
            # to STAY. Also run decomposed axis/plane/centering checks.
            if best_result is not None:
                pos_err = best_result['position_error']
                ori_err = best_result['orientation_error']
                if self.continuous_feasible[arm]:
                    # Already feasible -- use STAY thresholds (looser)
                    feasible = (
                        pos_err <= self.grasp_position_threshold_stay
                        and ori_err <= self.grasp_orientation_threshold_stay
                    )
                else:
                    # Not yet feasible -- use ENTER thresholds (tighter)
                    feasible = (
                        pos_err <= self.grasp_position_threshold_enter
                        and ori_err <= self.grasp_orientation_threshold_enter
                    )

                # Decomposed alignment checks.
                if feasible and best_object_orientation is not None:
                    g_type = best_result.get('grasp_type', 'lateral')
                    if self.continuous_feasible[arm]:
                        if g_type == 'top_down':
                            ax_e, pp_e, cn_e = (
                                self._check_topdown_grasp_alignment(
                                    ee_position, ee_orientation,
                                    best_object_orientation,
                                    best_result['object_position']))
                            feasible = (
                                ax_e <= self.axis_alignment_threshold_stay
                                and pp_e
                                <= self.plane_perpendicularity_threshold_stay
                                and cn_e <= self.centering_threshold_stay
                            )
                        else:
                            ax_e, pp_e, cn_e = (
                                self._check_lateral_grasp_alignment(
                                    ee_position, ee_orientation,
                                    best_object_orientation,
                                    best_result['object_position']))
                            feasible = (
                                ax_e <= self.axis_alignment_threshold_stay
                                and pp_e
                                <= self.plane_perpendicularity_threshold_stay
                                and cn_e <= self.centering_threshold_stay
                            )
                    else:
                        if g_type == 'top_down':
                            ax_e, pp_e, cn_e = (
                                self._check_topdown_grasp_alignment(
                                    ee_position, ee_orientation,
                                    best_object_orientation,
                                    best_result['object_position']))
                            feasible = (
                                ax_e <= self.axis_alignment_threshold_enter
                                and pp_e
                                <= self.plane_perpendicularity_threshold_enter
                                and cn_e <= self.centering_threshold_enter
                            )
                        else:
                            ax_e, pp_e, cn_e = (
                                self._check_lateral_grasp_alignment(
                                    ee_position, ee_orientation,
                                    best_object_orientation,
                                    best_result['object_position']))
                            feasible = (
                                ax_e <= self.axis_alignment_threshold_enter
                                and pp_e
                                <= self.plane_perpendicularity_threshold_enter
                                and cn_e <= self.centering_threshold_enter
                            )

                # Transition to feasible: lock the pose.
                if feasible and not self.continuous_feasible[arm]:
                    self._locked_tracking[arm] = dict(best_result)
                    self._locked_object_orientation[arm] = (
                        best_object_orientation.copy()
                        if best_object_orientation is not None else None)

                self.continuous_feasible[arm] = feasible
            else:
                self.continuous_feasible[arm] = False

            self._note_readiness(arm, was_ready, best_result, best_object_orientation,
                                 ee_position, ee_orientation)

            # Publish grasp error for live debugging/plotting.
            error_msg = self._float64_multi_array_msg_type()
            if best_result is not None:
                error_msg.data = [
                    best_result['position_error'],
                    best_result['orientation_error'],
                    1.0 if self.continuous_feasible[arm] else 0.0,
                    1.0,  # object found within activation radius
                ]
            else:
                error_msg.data = [0.0, 0.0, 0.0, 0.0]  # no object in range
            self.grasp_error_pub[arm].publish(error_msg)
            self._publish_solution(
                arm, best_result, self.continuous_feasible[arm], leash_scale)

        # Publish visualization for the continuous tracking state.
        self._publish_continuous_tracking_visualization()

    _NO_SAFE_GRASP = object()

    def _held_by_other_arm(self, arm: str, object_id: str) -> bool:
        if not hasattr(self, 'attached'):
            return False
        holder = self._object_holder(object_id)
        return holder is not None and holder != arm

    def _receiver_height_range(
        self,
        arm: str,
        object_id: str,
        object_config: dict,
        object_position: np.ndarray,
        object_orientation: np.ndarray,
    ):
        """Axial range the RECEIVING arm may grasp a held cylinder at.

        Returns None when the object is not held by the other arm (the
        manifold's own range applies), the ``(low, high)`` band of the free half
        of the cylinder when it is (the grasp height then follows the
        operator's hand inside that band), or ``_NO_SAFE_GRASP`` when the
        giver's hand leaves no safe spot. See handover_grasp_band.py for the rule; it
        applies in pure teleoperation too, since it lives in the tracker.
        """
        if not self._held_by_other_arm(arm, object_id):
            return None
        holder = self._object_holder(object_id)
        giver_ee = getattr(self.manager, f'p_real_{holder}', None)
        dimensions = object_config.get('visualization', {}).get('dimensions')
        if giver_ee is None or dimensions is None or len(dimensions) < 2:
            return None
        length = float(dimensions[1])
        axial = giver_axial_coordinate(
            giver_ee, object_position, object_orientation, length)
        band = receiver_axial_range(
            axial,
            length,
            getattr(self, 'handover_end_margin_fraction', 0.20),
            getattr(self, 'handover_min_grip_separation', 0.05),
            getattr(self, 'handover_mid_guard', 0.02),
        )
        if band is None:
            return self._NO_SAFE_GRASP
        return band

    def _check_lateral_grasp_alignment(
        self,
        ee_position: np.ndarray,
        ee_orientation: np.ndarray,
        object_orientation: np.ndarray,
        object_position: np.ndarray,
    ) -> tuple[float, float, float]:
        """Compute decomposed alignment errors for a lateral grasp.

        Returns (axis_alignment_error, plane_coincidence_error,
        centering_error):
          - axis_alignment_error: angle between EE Z axis and the object
            vertical (allowing 0 or pi alignment, i.e. up or down).
          - plane_coincidence_error: angle between the EE's XY plane and the
            candidate's XY plane — measured as the angular distance between the
            EE's Z axis and the object vertical (same as axis_alignment for a
            perfect lateral grasp, since the candidate's Z IS the object
            vertical). Equivalently, it checks that the EE's XY plane is
            perpendicular to the object vertical axis and thus coincides with
            the candidate's XY plane.
          - centering_error: perpendicular miss distance between the line the
            gripper points along (EE +X through the EE position) and the
            object's vertical axis at the EE's height. It is ~0 when the
            gripper is aimed at the object from ANY standoff distance -- the
            distance from the object axis itself is NOT measured, since the
            correct lateral hover point sits a full standoff away from it.
        """
        R_obj = Rotation.from_quat(object_orientation).as_matrix()
        z_obj = R_obj[:, 2]  # object vertical axis in world frame

        R_ee = Rotation.from_quat(ee_orientation).as_matrix()
        ee_z = R_ee[:, 2]  # EE Z axis in world frame
        ee_x = R_ee[:, 0]  # EE X axis (approach) in world frame

        # Axis alignment: EE Z should be parallel to object vertical (0 or pi).
        dot_z = float(np.dot(ee_z, z_obj))
        dot_z_abs = float(np.clip(abs(dot_z), 0.0, 1.0))
        axis_err = float(np.arccos(dot_z_abs))

        # Plane coincidence: For a lateral grasp candidate, the candidate's XY
        # plane is the plane perpendicular to the object vertical (since
        # candidate Z = object vertical). The EE's XY plane is perpendicular to
        # the EE's Z axis. The two planes coincide when EE Z ∥ object vertical.
        # Additionally verify EE X lies in the horizontal plane (approach axis
        # should be perpendicular to the object vertical).
        dot_x_vertical = float(np.dot(ee_x, z_obj))
        x_perp_err = abs(float(np.arcsin(np.clip(dot_x_vertical, -1.0, 1.0))))
        # The plane coincidence error is the maximum of the Z-axis misalignment
        # and the X-axis out-of-plane component.
        plane_err = max(axis_err, x_perp_err)

        # Centering: how far the gripper's pointing line misses the object axis.
        # Height along the axis is free (as in the manifold), so compare against
        # the axis point at the EE's own height.
        axis_point = object_position + z_obj * float(np.dot(ee_position - object_position, z_obj))
        miss = axis_point - ee_position
        cent_err = float(np.linalg.norm(miss - np.dot(miss, ee_x) * ee_x))

        return axis_err, plane_err, cent_err

    def _check_topdown_grasp_alignment(
        self,
        ee_position: np.ndarray,
        ee_orientation: np.ndarray,
        object_orientation: np.ndarray,
        object_position: np.ndarray,
    ) -> tuple[float, float, float]:
        """Compute decomposed alignment errors for a top-down grasp.

        Returns (axis_alignment_error, plane_coincidence_error,
        centering_error):
          - axis_alignment_error: angle between EE X axis (approach) and the
            object vertical (EE X should point down along the object vertical).
          - plane_coincidence_error: For a top-down candidate, the candidate's
            YZ plane is perpendicular to the object vertical (since candidate X
            = object vertical). The EE's YZ plane coincides with it when EE X
            is parallel to the object vertical. Additionally verify that EE Y
            and Z lie in the horizontal plane.
          - centering_error: lateral distance from the EE to the object's
            vertical axis (projection onto the horizontal plane).
        """
        R_obj = Rotation.from_quat(object_orientation).as_matrix()
        z_obj = R_obj[:, 2]  # object vertical axis in world frame

        R_ee = Rotation.from_quat(ee_orientation).as_matrix()
        ee_x = R_ee[:, 0]
        ee_y = R_ee[:, 1]
        ee_z = R_ee[:, 2]

        # Axis alignment: EE X should be parallel to object vertical (0 or pi).
        dot_x_z = float(np.dot(ee_x, z_obj))
        dot_x_z_abs = float(np.clip(abs(dot_x_z), 0.0, 1.0))
        axis_err = float(np.arccos(dot_x_z_abs))

        # Plane coincidence: For a top-down candidate, candidate YZ plane is
        # perpendicular to object vertical. EE's YZ plane coincides when EE X
        # is parallel to the object vertical AND EE Y,Z lie in the horizontal.
        dot_y_vert = abs(float(np.dot(ee_y, z_obj)))
        dot_z_vert = abs(float(np.dot(ee_z, z_obj)))
        perp_err_y = float(np.arcsin(np.clip(dot_y_vert, 0.0, 1.0)))
        perp_err_z = float(np.arcsin(np.clip(dot_z_vert, 0.0, 1.0)))
        plane_err = max(axis_err, perp_err_y, perp_err_z)

        # Centering: lateral distance from EE to the object's vertical axis.
        delta = ee_position - object_position
        along_axis = np.dot(delta, z_obj) * z_obj
        radial_component = delta - along_axis
        cent_err = float(np.linalg.norm(radial_component))

        return axis_err, plane_err, cent_err

    def _delete_marker(self, markers: MarkerArray, stamp, namespace: str, marker_id: int) -> None:
        marker = Marker()
        marker.header.frame_id = self.reference_frame
        marker.header.stamp = stamp
        marker.ns = namespace
        marker.id = marker_id
        marker.action = Marker.DELETE
        markers.markers.append(marker)

    def _object_top_offset(self, object_id: str) -> float:
        """Distance from the object's centre to the top of its bounding extent."""
        config = self.registry.get(object_id, {})
        visualization = config.get('visualization', {}) if isinstance(config, dict) else {}
        dimensions = visualization.get('dimensions') or []
        shape = str(visualization.get('shape', '')).lower()
        try:
            values = [float(v) for v in dimensions]
        except (TypeError, ValueError):
            values = []
        if shape == 'cylinder' and len(values) >= 2:
            return max(values[0], values[1] / 2.0)  # radius, height / 2
        if shape == 'sphere' and values:
            return values[0]
        if values:
            return max(values) / 2.0
        return 0.06

    def _publish_continuous_tracking_visualization(self) -> None:
        """Publish the PRE-GRASP gripper markers and the GRASP READY semaphore.

        Only the arm the operator is teleoperating (``manager.active_arm``) gets
        markers. The gripper markers (gold) are drawn at the PRE-GRASP (standoff)
        pose -- the exact pose the GRASP READY test compares the EE against
        (position_error is measured to pregrasp_position); the operator lines the
        EE up with them to commit and the tight centering onto the contact pose
        happens afterwards in GRASP_ALIGN. While GRASP READY holds, a blinking
        green sphere is shown above the object about to be grasped. During an
        active grasp transaction (FINAL_APPROACH, CLOSE, ATTACH, LIFT) the gold
        markers and the semaphore are hidden and a sphere marks the contact target.
        """
        markers = MarkerArray()
        stamp = self.manager.get_clock().now().to_msg()
        gripper_parts = np.asarray(
            self.manager.param('visualization.gripper_parts'), dtype=float).reshape(-1, 6)
        active_arm = getattr(self.manager, 'active_arm', None)
        blink_hz = float(getattr(self, 'ready_blink_hz', 2.0))
        blink_on = int(self.manager.now_seconds() * 2.0 * blink_hz) % 2 == 0

        for arm_index, arm in enumerate(('left', 'right')):
            id_offset = arm_index * 100
            tracked = self.continuous_tracking[arm]
            in_transaction = self.state[arm] in (
                self.FINAL_APPROACH, self.CLOSE, self.ATTACH, self.LIFT)
            show_pregrasp = tracked is not None and not in_transaction and arm == active_arm
            show_ready = show_pregrasp and self.continuous_feasible[arm]

            for part_id, part_values in enumerate(gripper_parts):
                namespace = f'continuous_grasp_target_{arm}'
                if not show_pregrasp:
                    self._delete_marker(markers, stamp, namespace, id_offset + part_id)
                    continue
                position = tracked['pregrasp_position']
                orientation = tracked['pregrasp_orientation']
                offset, size = part_values[:3], part_values[3:]
                marker = Marker()
                marker.header.frame_id = self.reference_frame
                marker.header.stamp = stamp
                marker.ns = namespace
                marker.id = id_offset + part_id
                marker.type = Marker.CUBE
                marker.action = Marker.ADD
                # Rotate offset by the grasp orientation (quaternion rotation).
                q_vec = orientation[:3]
                q_w = orientation[3]
                rotated = (offset
                           + 2.0 * q_w * np.cross(q_vec, offset)
                           + 2.0 * np.cross(q_vec, np.cross(q_vec, offset)))
                marker.pose.position.x = float(position[0] + rotated[0])
                marker.pose.position.y = float(position[1] + rotated[1])
                marker.pose.position.z = float(position[2] + rotated[2])
                marker.pose.orientation.x = float(orientation[0])
                marker.pose.orientation.y = float(orientation[1])
                marker.pose.orientation.z = float(orientation[2])
                marker.pose.orientation.w = float(orientation[3])
                marker.scale.x, marker.scale.y, marker.scale.z = map(float, size)
                marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 0.84, 0.0, 0.7
                markers.markers.append(marker)

            # Semaphore: blinking green sphere on top of the object to be grasped.
            if show_ready and blink_on:
                sphere = Marker()
                sphere.header.frame_id = self.reference_frame
                sphere.header.stamp = stamp
                sphere.ns = f'continuous_grasp_ready_{arm}'
                sphere.id = id_offset + 70
                sphere.type = Marker.SPHERE
                sphere.action = Marker.ADD
                up = self.table_normal
                diameter = float(getattr(self, 'ready_sphere_diameter_m', 0.05))
                anchor = (np.asarray(tracked['object_position'], dtype=float)
                          + up * (self._object_top_offset(tracked['object_id'])
                                  + 0.5 * diameter + 0.04))
                sphere.pose.position.x = float(anchor[0])
                sphere.pose.position.y = float(anchor[1])
                sphere.pose.position.z = float(anchor[2])
                sphere.pose.orientation.w = 1.0
                sphere.scale.x = sphere.scale.y = sphere.scale.z = diameter
                sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = 0.0, 1.0, 0.0, 0.95
                markers.markers.append(sphere)
            else:
                self._delete_marker(markers, stamp, f'continuous_grasp_ready_{arm}', id_offset + 70)
            # The old "GRASP READY" text marker is gone; make sure none is left.
            self._delete_marker(markers, stamp, f'continuous_grasp_text_{arm}', id_offset + 50)

            # During a grasp transaction, show the grasp target (contact
            # position) as a distinct sphere so the operator can see where the
            # arm is heading.
            if tracked is not None and in_transaction:
                target = Marker()
                target.header.frame_id = self.reference_frame
                target.header.stamp = stamp
                target.ns = f'grasp_contact_target_{arm}'
                target.id = id_offset + 60
                target.type = Marker.SPHERE
                target.action = Marker.ADD
                grasp_pos = tracked['grasp_position']
                target.pose.position.x = float(grasp_pos[0])
                target.pose.position.y = float(grasp_pos[1])
                target.pose.position.z = float(grasp_pos[2])
                target.pose.orientation.w = 1.0
                target.scale.x = target.scale.y = target.scale.z = 0.02
                target.color.r, target.color.g, target.color.b, target.color.a = 0.0, 1.0, 1.0, 0.9
                markers.markers.append(target)
            else:
                self._delete_marker(markers, stamp, f'grasp_contact_target_{arm}', id_offset + 60)

        if markers.markers:
            self.marker_pub.publish(markers)

    def _attach(self, arm: str, candidate: GraspCandidate) -> None:
        if candidate.held_by is not None and candidate.held_by != arm:
            # HANDOVER: the object is still attached to the giver. The IFRA
            # link-attacher rejects attaching a link that is already attached
            # ("second requested link is already attached to another link"), so
            # we MUST detach from the giver first, then attach to the receiver.
            self._handover_transfer(arm, candidate)
            return
        if not self.attach_client.service_is_ready():
            self._fail(arm, 'Link-attacher attach service is not available.', cause='ATTACH_UNAVAILABLE')
            return
        request = AttachLink.Request()
        self._fill_link_request(request, arm, candidate)
        self.state[arm] = self.ATTACH
        epoch = self._arm_link_watchdog(arm)[arm]
        self.attach_client.call_async(request).add_done_callback(
            lambda future, selected_arm=arm, e=epoch:
                self._attach_done(selected_arm, future, e))

    def _fill_link_request(self, request, arm: str, candidate: GraspCandidate) -> None:
        request.model1_name = self.robot_model
        request.link1_name = self.ee_links[arm]
        request.model2_name = candidate.model
        request.link2_name = candidate.link

    def _attach_done(self, arm, future, epoch=None) -> None:
        if self._stale_link_callback(arm, epoch, 'attach'):
            return
        try:
            response = future.result()
        except Exception as error:  # rclpy surfaces transport errors through the future.
            self._fail(arm, f'Attach service call failed: {error}', cause='ATTACH_ERROR')
            return
        if not response.success:
            self._fail(arm, f'Attach rejected by link-attacher: {response.message}', cause='ATTACH_REJECTED')
            return
        candidate = self.context[arm]
        self._complete_attachment(arm, candidate)

    def _complete_attachment(self, arm: str, candidate: GraspCandidate) -> None:
        """Finish a successful attachment independently of its backend."""
        self.attached[arm] = candidate
        # Capture the rigid EE<->object transform at this exact instant, so the
        # held-object pose can be reconstructed from live EE feedback for the
        # rest of the hold (see _capture_attach_transform / _attached_object_pose).
        self._capture_attach_transform(arm, candidate)
        # Notify CBF: object is now ATTACHED to this arm.
        self._publish_grasp_state(arm, candidate.object_id, GraspStateUpdate.ATTACHED)
        # Normal pick: lift the object off the surface. (Handovers do not flow
        # through this callback -- see _attach -> _handover_transfer.)
        current_position = getattr(self.manager, f'p_real_{arm}').copy()
        lift_distance = self._lift_distance_for(arm, candidate)
        lift_position = current_position + self.table_normal * lift_distance
        self._send_track_goal(arm, lift_position, candidate.grasp_orientation,
                              self.lift_speed_mps, self.lift_timeout, self.LIFT)

    def _lift_distance_for(self, arm: str, candidate: GraspCandidate) -> float:
        """Lift after a table pick: at least ``lift_distance_m``, and enough that
        the other hand can grasp the object's lowest allowed point without its
        gripper capsule entering the CBF margin around the table (see
        lift_clearance.py). Shapes without a lateral grasp rule keep the
        configured distance."""
        shape_type, dims = self._get_collision_shape(candidate.object_id)
        _, orientation = self._attached_object_pose(arm)
        needed = required_lift_distance(
            shape_type, dims, orientation, self.table_normal,
            self.gripper_capsule_radius, self.cbf_safety_margin,
            self.pregrasp_clearance_slack,
            getattr(self, 'handover_end_margin_fraction', 0.20))
        if needed is None or needed <= self.lift_distance:
            return self.lift_distance
        self.manager.get_logger().info(
            f'[GRASP {arm}] LIFT raised {self.lift_distance:.3f} -> {needed:.3f} m so the '
            f'other hand can grasp {candidate.object_id} low without the table '
            'blocking the QP.')
        return needed

    def _detach_done(self, arm, future, epoch=None) -> None:
        if self._stale_link_callback(arm, epoch, 'detach'):
            return
        try:
            response = future.result()
        except Exception as error:
            self._fail(arm, f'Detach service call failed: {error}', cause='DETACH_ERROR')
            return
        if not response.success:
            self._fail(arm, f'Detach rejected by link-attacher: {response.message}', cause='DETACH_REJECTED')
            return
        released_candidate = self.attached[arm]
        if released_candidate is None:
            # Nothing was actually held; just open and go idle.
            self.attached[arm] = None
            self.attach_transform[arm] = None
            self.context[arm] = None
            self.state[arm] = self.IDLE
            self.manager._command_gripper_fingers(arm, 'open')
            self.manager.release_motion(arm, 'grasp_module')
            return
        # Do NOT publish RELEASED yet. The gripper is still wrapped around the
        # just-placed object, so telling the CBF to restore the gripper<->object
        # pair now would create a barrier that is already violated (the gripper
        # capsule overlaps the object) -> QP infeasible -> EMERGENCY STOP. First
        # back the (now open) gripper straight out to a clear standoff; RELEASED
        # is published only once that retreat completes.
        self._initiate_release_retreat(arm, released_candidate)

    def _object_holder(self, object_id: str) -> str | None:
        """Return the arm ('left'/'right') currently holding ``object_id``, else None.

        The grasp module is the sole owner of the attach/detach transactions,
        so ``self.attached`` is an authoritative record of which arm holds
        which object -- no query to the Gazebo link-attacher plugin is needed.
        """
        for arm in ('left', 'right'):
            held = self.attached[arm]
            if held is not None and held.object_id == object_id:
                return arm
        return None

    def _handover_transfer(self, receiver: str, candidate: GraspCandidate) -> None:
        """Transfer a held object from the giver to the receiver.

        The IFRA link-attacher forbids a link from being attached to two links
        at once, so the order is DETACH-from-giver first, then ATTACH-to-receiver.
        During the (sub-millisecond) window between the two service calls the
        object is held only by the two grippers' closed fingers, which are
        clamped around it, so it does not fall.

        Both arms are parked in an in-flight state (receiver=ATTACH, giver=DETACH)
        that ``tick`` skips until the service chain completes.
        """
        giver = candidate.held_by
        if not self.detach_client.service_is_ready():
            self._fail(receiver, 'Handover: detach service is not available.', cause='HANDOVER_DETACH_UNAVAILABLE')
            return
        self.state[receiver] = self.ATTACH
        self.state[giver] = self.DETACH
        epoch = self._arm_link_watchdog(receiver, giver)[receiver]
        request = DetachLink.Request()
        # Detach the object (model2/link2) from the GIVER's EE (link1).
        self._fill_link_request(request, giver, candidate)
        self.manager.get_logger().info(
            f'Handover: detaching {candidate.object_id} from giver {giver} before '
            f'attaching to receiver {receiver}.')
        self.detach_client.call_async(request).add_done_callback(
            lambda future, g=giver, r=receiver, c=candidate, e=epoch:
                self._handover_giver_detached(g, r, c, future, e))

    def _handover_giver_detached(self, giver: str, receiver: str,
                                 candidate: GraspCandidate, future,
                                 epoch=None) -> None:
        """Giver detach done -> now attach the object to the receiver."""
        if self._stale_link_callback(receiver, epoch, 'handover giver-detach'):
            return
        try:
            response = future.result()
        except Exception as error:
            self._fail(receiver, f'Handover giver-detach call failed: {error}', cause='HANDOVER_DETACH_ERROR')
            self.state[giver] = self.HOLD  # giver still physically holds the object
            return
        if not response.success:
            self._fail(receiver, f'Handover giver-detach rejected: {response.message}', cause='HANDOVER_DETACH_REJECTED')
            self.state[giver] = self.HOLD
            return
        # Giver no longer holds the object.
        self.attached[giver] = None
        self.attach_transform[giver] = None

        if not self.attach_client.service_is_ready():
            # Object is already detached from the giver; we cannot attach it to
            # the receiver. Re-attach to the giver to avoid dropping it, then
            # abort the receiver.
            self.manager.get_logger().error(
                'Handover: attach service unavailable after giver detach; '
                're-attaching to giver to avoid dropping the object.')
            self._handover_reattach_giver(giver, receiver, candidate)
            return
        request = AttachLink.Request()
        # Attach the object (model2/link2) to the RECEIVER's EE (link1).
        self._fill_link_request(request, receiver, candidate)
        # Second call of the chain: fresh time budget (the epoch moves on, so
        # only this call's answer is accepted from here).
        next_epoch = self._arm_link_watchdog(receiver, giver)[receiver]
        self.attach_client.call_async(request).add_done_callback(
            lambda future, r=receiver, g=giver, c=candidate, e=next_epoch:
                self._handover_receiver_attached(r, g, c, future, e))

    def _handover_receiver_attached(self, receiver: str, giver: str,
                                    candidate: GraspCandidate, future,
                                    epoch=None) -> None:
        """Receiver attach done -> receiver holds, giver retreats and restores CBF."""
        if self._stale_link_callback(receiver, epoch, 'handover receiver-attach'):
            return
        try:
            response = future.result()
        except Exception as error:
            self.manager.get_logger().error(
                f'Handover receiver-attach failed: {error}. Re-attaching to giver.')
            self._handover_reattach_giver(giver, receiver, candidate)
            return
        if not response.success:
            self.manager.get_logger().error(
                f'Handover receiver-attach rejected: {response.message}. Re-attaching to giver.')
            self._handover_reattach_giver(giver, receiver, candidate)
            return
        # Receiver now holds the object.
        self.attached[receiver] = candidate
        # Capture the receiver's own EE<->object transform now that the object
        # is rigidly attached to it (the giver's transform no longer applies).
        self._capture_attach_transform(receiver, candidate)
        self._publish_grasp_state(receiver, candidate.object_id, GraspStateUpdate.ATTACHED)
        # No LIFT stage for a handover receiver (the transfer itself IS the
        # completion event), so go straight to HOLD/HOLDING: this keeps the
        # receiver's own "is holding" status consistent for any future
        # chaining (e.g. a second handover) and for held_object_tracker.py's
        # ownership switch, which is triggered by GraspStateUpdate.ATTACHED
        # for the receiver, not by this HOLDING event.
        self._enter_hold(receiver, candidate)
        self.manager.release_motion(receiver, 'grasp_module')
        self.manager.get_logger().info(
            f'{receiver} received {candidate.object_id} via handover; giver {giver} will retreat.')
        # Giver (now empty) retreats along its approach axis and restores CBF.
        self._initiate_handover_departure(giver, candidate)

    def _handover_reattach_giver(self, giver: str, receiver: str,
                                 candidate: GraspCandidate) -> None:
        """Recovery: the transfer failed after detaching the giver. Re-attach the
        object to the giver so it is not lost, and abort the receiver.
        """
        if self.attach_client.service_is_ready():
            request = AttachLink.Request()
            self._fill_link_request(request, giver, candidate)
            epoch = self._arm_link_watchdog(giver)[giver]

            def _reattached(future, g=giver, c=candidate, e=epoch):
                if self._stale_link_callback(g, e, 'handover re-attach'):
                    return
                try:
                    resp = future.result()
                    ok = resp.success
                except Exception:
                    ok = False
                if ok:
                    self.attached[g] = c
                    # Re-attached to the SAME arm at (approximately) the same
                    # pose it was at before the failed transfer; recapture the
                    # transform defensively rather than assuming the previous
                    # one (from before the detach attempt) is still valid.
                    self._capture_attach_transform(g, c)
                    self._publish_grasp_state(g, c.object_id, GraspStateUpdate.ATTACHED)
                    self._enter_hold(g, c)
                    self.manager.get_logger().warn(
                        f'Handover aborted: {c.object_id} re-attached to giver {g}.')
                else:
                    # The object is free and the giver no longer holds it:
                    # do not park the giver in HOLD with nothing attached
                    # (CBF would never get RELEASED). Open, back out, restore.
                    self.manager.get_logger().error(
                        f'Handover recovery failed: could not re-attach {c.object_id} to {g}; '
                        'treating it as released.')
                    self._initiate_release_retreat(g, c)

            self.attach_client.call_async(request).add_done_callback(_reattached)
        else:
            self.manager.get_logger().error(
                'Handover recovery: attach service unavailable; treating the '
                'object as released by the giver.')
            self._initiate_release_retreat(giver, candidate)
        # The receiver closed its fingers but ends up empty; open them and abort
        # its transaction (retreat to its pregrasp).
        self.manager._command_gripper_fingers(receiver, 'open')
        self._initiate_retreat(
            receiver, 'receiver attach failed after the giver was detached',
            cause='HANDOVER_TRANSFER_FAILED')

    def _initiate_handover_departure(self, giver: str, candidate: GraspCandidate) -> None:
        """Back the (now empty) giver arm out along its approach axis.

        The retreat target is computed from the giver's CURRENT pose (not the
        stale table-relative pregrasp) by stepping back along the gripper's
        local +X approach axis. On completion (:meth:`_tick_handover_departure`)
        the giver publishes RELEASED, which restores its object collision pairs
        and the gripper<->gripper pair relaxed for the transfer.
        """
        current_pos = getattr(self.manager, f'p_real_{giver}')
        current_quat = getattr(self.manager, f'q_real_{giver}')

        # Take control of the giver arm (released to teleop when it entered
        # HOLD) so we can command the retreat.
        if not self.manager.claim_motion(giver, 'grasp_module'):
            self.manager.get_logger().warn(
                f'Handover: could not claim {giver} for retreat; restoring CBF and going IDLE.')
            self.manager._command_gripper_fingers(giver, 'open')
            self._release_pairs_when_clear(giver, candidate.object_id, 'departure claim failed')
            self.context[giver] = None
            self.state[giver] = self.IDLE
            return

        # Open the now-empty gripper as it backs away.
        self.manager._command_gripper_fingers(giver, 'open')

        if self.retreat_skip_motion:
            # TEST MODE: no backing-out motion -- restore the CBF pairs and
            # hand back to teleop right where the giver is, so the QP/CBF is
            # the only thing that can separate the arms if needed.
            self.manager.get_logger().warn(
                '[HANDOVER] event=departure_skipped_by_test_mode arm=%s object=%s '
                'pose=%s action=restore_collision_pairs_and_release_owner_in_place' % (
                    giver, candidate.object_id, self._format_vector(current_pos)))
            self._publish_grasp_state(giver, candidate.object_id, GraspStateUpdate.RELEASED)
            self.context[giver] = None
            self.state[giver] = self.IDLE
            self.manager.release_motion(giver, 'grasp_module')
            return

        if current_pos is None or current_quat is None:
            # No pose feedback: skip the motion, just restore CBF and idle.
            self.manager.get_logger().error(
                '[HANDOVER] event=departure_skipped arm=%s object=%s '
                'reason=missing_pose_feedback' % (giver, candidate.object_id))
            self._release_pairs_when_clear(giver, candidate.object_id, 'no pose feedback')
            self.context[giver] = None
            self.state[giver] = self.IDLE
            self.manager.release_motion(giver, 'grasp_module')
            return

        rotation = Rotation.from_quat(current_quat).as_matrix()
        # Gripper local +X points toward the object (the approach direction);
        # retreat is the reverse, far enough to clear the gripper collision
        # capsule so RELEASED can safely restore the CBF pairs.
        approach_dir_world = rotation[:, 0]
        self.retreat_target[giver] = current_pos - approach_dir_world * self.release_retreat_distance
        self.retreat_start_time[giver] = self.manager.now_seconds()
        self.retreat_origin[giver] = current_pos.copy()
        self._last_retreat_debug[giver] = -float('inf')
        # Keep the giver's own candidate context so RELEASED is published for
        # the correct object_id when the retreat completes.
        self.context[giver] = candidate
        self.state[giver] = self.HANDOVER_DEPART
        command_accepted = self._command_track(
            giver, self.retreat_target[giver], current_quat, self.retreat_speed_mps)
        self.manager.get_logger().info(
            '[HANDOVER] event=departure_started arm=%s object=%s owner=%s '
            'origin=%s target=%s approach_axis=%s distance_m=%.4f '
            'speed_mps=%.3f timeout_s=%.3f command_accepted=%s' % (
                giver, candidate.object_id, self.manager.motion_owner[giver],
                self._format_vector(current_pos),
                self._format_vector(self.retreat_target[giver]),
                self._format_vector(approach_dir_world),
                self.release_retreat_distance, self.retreat_speed_mps,
                self.retreat_timeout, command_accepted))

    def _tick_handover_departure(self, giver: str) -> None:
        """Advance the giver's post-handover retreat; restore CBF on clearance
        or on timeout, whichever comes first.

        RELEASED (which restores both the giver's object collision pair and
        the gripper<->gripper pair relaxed for the transfer) is published
        once the EE is MEASURED at the retreat target, OR once retreat_timeout_s
        elapses without reaching it -- at that point the retreat is given up
        on and the arm is handed back to teleop with collision restored
        regardless of position, so the operator is never left without an
        arm indefinitely.
        """
        elapsed = self.manager.now_seconds() - self.retreat_start_time[giver]
        candidate = self.context[giver]
        actual_pos = getattr(self.manager, f'p_real_{giver}')
        dist = self._retreat_distance(giver, actual_pos)
        retreat_done = dist <= self.retreat_position_tolerance
        timed_out = elapsed >= self.retreat_timeout

        self._log_retreat_progress(
            giver, 'handover_departure', elapsed, actual_pos, dist)
        if not retreat_done and not timed_out:
            return

        completion = 'position_reached' if retreat_done else 'timeout'
        if timed_out and not retreat_done:
            self._glog(giver, 'RETREAT',
                       f'{self.state[giver]} TIMED OUT after {elapsed:.1f}s '
                       f'(dist={dist:.3f}/{self.retreat_position_tolerance:.3f}m) -- '
                       f'giving up and restoring CBF pairs / handing back to teleop anyway.',
                       'warn')
        self.manager.get_logger().info(
            '[HANDOVER] event=departure_complete arm=%s object=%s '
            'completion=%s elapsed_s=%.3f target_error_m=%.4f '
            'actual=%s target=%s action=restore_collision_pairs_and_release_owner' % (
                giver,
                candidate.object_id if candidate is not None else '<none>',
                completion, elapsed, dist, self._format_vector(actual_pos),
                self._format_vector(self.retreat_target[giver])))
        # RELEASED restores the giver's object pairs AND (on the CBF side)
        # the gripper<->gripper pair relaxed for the transfer. On a timeout
        # the gripper may still overlap the object: then the restore waits
        # until it is actually clear (see _release_pairs_when_clear).
        if candidate is not None:
            self._release_pairs_when_clear(
                giver, candidate.object_id, completion,
                trust_clearance=retreat_done)
        self.context[giver] = None
        self.state[giver] = self.IDLE
        self.retreat_target[giver] = None
        self.retreat_origin[giver] = None
        self.manager.release_motion(giver, 'grasp_module')

    def _initiate_release_retreat(self, arm: str, candidate: GraspCandidate) -> None:
        """After a successful detach, back the (now open) gripper straight out
        along its approach axis to a clear standoff, THEN publish RELEASED.

        The object is already detached; ``candidate`` is kept in
        ``self.context[arm]`` only so the correct object_id is published when the
        retreat completes (via :meth:`_tick_abort_retreat`). Deferring RELEASED to
        that point means the CBF restores the gripper<->object collision pair only
        once the gripper capsule no longer overlaps the just-placed object.
        """
        current_pos = getattr(self.manager, f'p_real_{arm}')
        current_quat = getattr(self.manager, f'q_real_{arm}')

        # The object is no longer attached; open the empty gripper as it backs off.
        self.attached[arm] = None
        self.attach_transform[arm] = None
        self.manager._command_gripper_fingers(arm, 'open')

        if self.retreat_skip_motion:
            # TEST MODE: no backing-out motion -- restore the CBF pairs and
            # hand back to teleop right where the arm is, so the QP/CBF is the
            # only thing that can separate the gripper from the object if
            # needed.
            self.manager.get_logger().warn(
                '[RELEASE] event=retreat_skipped_by_test_mode arm=%s object=%s '
                'pose=%s action=restore_collision_pairs_and_release_owner_in_place' % (
                    arm, candidate.object_id, self._format_vector(current_pos)))
            self._publish_grasp_state(arm, candidate.object_id, GraspStateUpdate.RELEASED)
            self.context[arm] = None
            self.state[arm] = self.IDLE
            self.manager.release_motion(arm, 'grasp_module')
            return

        if current_pos is None or current_quat is None:
            # No pose feedback: restore as soon as clearance can be judged.
            self._release_pairs_when_clear(arm, candidate.object_id, 'no pose feedback')
            self.context[arm] = None
            self.state[arm] = self.IDLE
            self.manager.release_motion(arm, 'grasp_module')
            return

        rotation = Rotation.from_quat(current_quat).as_matrix()
        # Gripper local +X points toward the object (approach direction); retreat
        # is the reverse, far enough to clear the gripper collision capsule.
        approach_dir_world = rotation[:, 0]
        self.retreat_target[arm] = current_pos - approach_dir_world * self.release_retreat_distance
        self.retreat_start_time[arm] = self.manager.now_seconds()
        self.retreat_origin[arm] = current_pos.copy()
        self._last_retreat_debug[arm] = -float('inf')
        self.context[arm] = candidate
        self.state[arm] = self.RELEASE_RETREAT
        self._command_track(
            arm, self.retreat_target[arm], current_quat, self.retreat_speed_mps)
        self.manager.get_logger().info(
            f'{arm} released {candidate.object_id}; backing out '
            f'{self.release_retreat_distance:.2f} m before restoring CBF collision pairs.')

    def _initiate_retreat(self, arm: str, reason: str, cause: str = 'ABORT') -> None:
        """Start an abort-retreat: back out along the reverse approach axis.

        Called on timeout or failure during GRASP_ALIGN/FINAL_APPROACH/CLOSE.
        The arm retreats to a clear standoff (away from the object) while
        keeping the CBF gripper<->object pair relaxed to avoid an immediate
        collision violation.

        NOTE: The gripper was never closed during a failed grasp attempt, so
        we do NOT open it here (it's already open). This prevents the Haption
        button toggle from getting out of sync — the next press will correctly
        send 'close' (retry) rather than 'open'.
        """
        candidate = self.context[arm]
        phase = self.state[arm]
        if phase in (self.CLOSE, self.ATTACH):
            # The fingers HAVE been commanded closed by now (unlike a failure
            # during the approach). Leaving them shut would keep this arm
            # clamped on an object the other arm may still hold rigidly, and
            # would drag it along during the retreat. Opening also puts the
            # Haption button toggle back in sync with the physical gripper.
            self.manager._command_gripper_fingers(arm, 'open')
        now = self.manager.now_seconds()
        in_phase = now - self._phase_start[arm] if phase == self._logged_state[arm] else 0.0
        metrics = self._phase_metrics(arm, phase)

        # Retreat far enough along the reverse approach axis to clear the gripper
        # collision capsule from the object, so RELEASED can safely restore the
        # CBF gripper<->object pair when the retreat completes. The pregrasp pose
        # (0.05-0.08 m out) is NOT far enough for the ~0.14 m gripper capsule.
        if candidate is not None:
            axis = self._insertion_axis(candidate)  # unit pregrasp -> grasp (approach)
            self.retreat_target[arm] = (
                np.asarray(candidate.grasp_position, dtype=float)
                - axis * self.release_retreat_distance)
        else:
            # Fallback: just move up by the clearance distance.
            current_pos = getattr(self.manager, f'p_real_{arm}')
            if current_pos is not None:
                self.retreat_target[arm] = (
                    current_pos + self.table_normal * self.release_retreat_distance)
            else:
                self.retreat_target[arm] = None

        self.retreat_start_time[arm] = self.manager.now_seconds()
        current_pos = getattr(self.manager, f'p_real_{arm}')
        self.retreat_origin[arm] = (
            None if current_pos is None else current_pos.copy())
        self._last_retreat_debug[arm] = -float('inf')
        self.state[arm] = self.ABORT_RETREAT

        # Command the retreat motion (back along the reverse approach axis)
        if self.retreat_target[arm] is not None and candidate is not None:
            self._command_track(
                arm, self.retreat_target[arm], candidate.grasp_orientation,
                self.retreat_speed_mps)

        text = (f'cause={cause}  phase={phase}  obj={candidate.object_id if candidate else "-"}'
                f'  after {in_phase:.1f}s')
        if metrics:
            text += f'  blocked_by={self._blocking(metrics)}  | {self._fmt_metrics(metrics)}'
        text += f'  | {reason}  | retreating to {self._format_vector(self.retreat_target[arm])}'
        self._glog(arm, 'ABORT', text, 'warn' if cause == 'TIMEOUT' else 'error')
        self._log_phase_transition(arm)

    def _tick_abort_retreat(self, arm: str) -> None:
        """Advance an abort/release retreat. Clears CBF pairs and hands the
        arm back once the EE is MEASURED at the retreat target, or once
        retreat_timeout_s elapses without reaching it -- whichever comes
        first. A retreat that cannot complete (blocked by a joint limit, a
        contact, etc.) is given up on rather than leaving the arm stuck
        indefinitely; the CBF pairs are restored and the arm handed back to
        teleop regardless of measured position once the timeout fires.
        """
        elapsed = self.manager.now_seconds() - self.retreat_start_time[arm]
        candidate = self.context[arm]
        actual_pos = getattr(self.manager, f'p_real_{arm}')
        dist = self._retreat_distance(arm, actual_pos)
        retreat_done = dist <= self.retreat_position_tolerance
        timed_out = elapsed >= self.retreat_timeout
        self._log_retreat_progress(
            arm, self.state[arm].lower(), elapsed, actual_pos, dist)
        if not retreat_done and not timed_out:
            return

        obj = candidate.object_id if candidate is not None else '-'
        if timed_out and not retreat_done:
            self._glog(arm, 'RETREAT',
                       f'{self.state[arm]} TIMED OUT after {elapsed:.1f}s  obj={obj}  '
                       f'dist={dist:.3f}/{self.retreat_position_tolerance:.3f}m FAIL  '
                       f'-> giving up, restoring CBF pairs, arm back to teleop anyway', 'warn')
        else:
            self._glog(arm, 'RETREAT',
                       f'{self.state[arm]} done in {elapsed:.1f}s  obj={obj}  '
                       f'dist={dist:.3f}/{self.retreat_position_tolerance:.3f}m ok  '
                       f'-> restoring CBF pairs, arm back to teleop')
        # Return the arm to teleop; restore the CBF pairs now if the gripper
        # is clear of the object, otherwise as soon as it is.
        if candidate is not None:
            self._release_pairs_when_clear(
                arm, candidate.object_id,
                'position_reached' if retreat_done else 'timeout',
                trust_clearance=retreat_done)
        self.context[arm] = None
        self.state[arm] = self.IDLE
        self.retreat_target[arm] = None
        self.retreat_origin[arm] = None
        self.manager.release_motion(arm, 'grasp_module')

    @staticmethod
    def _format_vector(value) -> str:
        if value is None:
            return 'none'
        array = np.asarray(value, dtype=float).reshape(-1)
        return '[' + ','.join(f'{item:.4f}' for item in array) + ']'

    def _retreat_distance(self, arm: str, actual_pos) -> float:
        target = self.retreat_target[arm]
        if target is None or actual_pos is None:
            return float('inf')
        return float(np.linalg.norm(np.asarray(actual_pos) - target))

    def _log_retreat_progress(self, arm: str, kind: str, elapsed: float,
                              actual_pos, distance: float) -> None:
        now = self.manager.now_seconds()
        period = max(self.retreat_debug_period, getattr(self, 'log_period', 0.0))
        if now - self._last_retreat_debug[arm] < period:
            return
        self._last_retreat_debug[arm] = now
        origin = self.retreat_origin[arm]
        traveled = (float(np.linalg.norm(np.asarray(actual_pos) - origin))
                    if actual_pos is not None and origin is not None
                    else float('nan'))
        verdict = 'ok' if distance <= self.retreat_position_tolerance else 'FAIL'
        stalled = distance > self.retreat_position_tolerance and elapsed >= self.retreat_timeout
        label = 'STALLED, still retrying' if stalled else self.state[arm]
        self._glog(arm, 'RETREAT',
                   f'{label}  t={elapsed:.1f}/{self.retreat_timeout:.1f}s  '
                   f'dist={distance:.3f}/{self.retreat_position_tolerance:.3f}m {verdict}  '
                   f'traveled={traveled:.3f}m  lead={self._target_lead(arm):.3f}m',
                   'warn' if stalled else 'info')

    def _abort_motion(self, arm: str) -> None:
        self.context[arm] = None
        # NOTE: do NOT open the gripper here — if the grasp never reached CLOSE
        # state, the gripper is already open. Opening again would desync the
        # Haption button toggle (next press would send 'open' instead of 'close').
        if self.attached[arm] is None:
            self.state[arm] = self.IDLE
            self.manager.release_motion(arm, 'grasp_module')

    # -------------------------------------------------------------------------
    # Deferred CBF restore
    # -------------------------------------------------------------------------
    def _arm_clear_of_object(self, arm: str, object_id: str) -> bool:
        """True when the arm's gripper is far enough from the object for the
        CBF gripper<->object pair to be enforced without starting violated.

        The threshold is what a completed retreat achieves (the retreat target
        is ``release_retreat_distance`` from the grasp point, reached within
        ``retreat_position_tolerance``). Unknown geometry counts as clear, so a
        missing pose can never keep the pairs relaxed forever.
        """
        ee = getattr(self.manager, f'p_real_{arm}', None)
        try:
            centre = self._object_position(object_id)
        except (AttributeError, KeyError, TypeError):
            centre = None
        if ee is None or centre is None:
            return True
        threshold = max(0.0, self.release_retreat_distance - self.retreat_position_tolerance)
        return float(np.linalg.norm(np.asarray(ee) - np.asarray(centre))) >= threshold

    def _release_pairs_when_clear(self, arm: str, object_id: str, why: str,
                                  trust_clearance: bool = False) -> None:
        """Publish RELEASED now if clear, else when the gripper gets clear.

        Restoring the gripper<->object pair while the gripper still overlaps
        the object hands the QP a barrier that is already violated: it goes
        infeasible and freezes both arms. The arm is still handed back to the
        operator (no abort); only the collision restore waits, and it happens
        by itself the moment the operator moves the gripper clear.
        """
        if trust_clearance or self._arm_clear_of_object(arm, object_id):
            self._publish_grasp_state(arm, object_id, GraspStateUpdate.RELEASED)
            return
        if not hasattr(self, '_pending_release'):
            self._pending_release = {}
        self._pending_release[(arm, object_id)] = why
        self.manager.get_logger().warn(
            f'[RELEASE] arm={arm} obj={object_id} reason={why}: gripper still within '
            f'{max(0.0, self.release_retreat_distance - self.retreat_position_tolerance):.3f} m '
            'of the object -> control handed back, CBF gripper<->object pairs stay '
            'relaxed until it is clear (restoring now would make the QP infeasible).')

    def _process_pending_releases(self) -> None:
        pending = getattr(self, '_pending_release', None)
        if not pending:
            return
        for (arm, object_id), why in list(pending.items()):
            if self.state[arm] != self.IDLE:
                continue  # a new transaction owns the arm; it will publish its own RELEASED
            if self._arm_clear_of_object(arm, object_id):
                self.manager.get_logger().info(
                    f'[RELEASE] arm={arm} obj={object_id}: gripper is clear -> restoring '
                    f'CBF pairs (deferred after {why}).')
                self._publish_grasp_state(arm, object_id, GraspStateUpdate.RELEASED)

    # -------------------------------------------------------------------------
    # Link-attacher watchdog
    # -------------------------------------------------------------------------
    def _arm_link_watchdog(self, *arms: str) -> dict[str, int]:
        """Start the time budget for a link-attacher call on ``arms``.

        Bumping the epoch also invalidates any earlier in-flight call, so a
        late answer to a call the watchdog already gave up on cannot undo the
        recovery (see _stale_link_callback).
        """
        self._ensure_link_state()
        deadline = self.manager.now_seconds() + self.LINK_SERVICE_TIMEOUT_S
        epochs = {}
        for arm in arms:
            self._link_deadline[arm] = deadline
            self._link_epoch[arm] += 1
            epochs[arm] = self._link_epoch[arm]
        return epochs

    def _ensure_link_state(self) -> None:
        if not hasattr(self, '_link_deadline'):
            self._link_deadline = {'left': None, 'right': None}
            self._link_epoch = {'left': 0, 'right': 0}

    def _stale_link_callback(self, arm: str, epoch, what: str) -> bool:
        self._ensure_link_state()
        if epoch is None or epoch == self._link_epoch[arm]:
            return False
        self.manager.get_logger().warn(
            f'[LINK] ignoring late {what} answer for {arm}: the watchdog already '
            'recovered from that call.')
        return True

    def _check_link_watchdog(self) -> None:
        """Recover when an attach/detach call has gone unanswered too long."""
        self._ensure_link_state()
        now = self.manager.now_seconds()
        stuck = []
        for arm in ('left', 'right'):
            deadline = self._link_deadline[arm]
            if deadline is None:
                continue
            if self.state[arm] not in (self.ATTACH, self.DETACH):
                self._link_deadline[arm] = None
                continue
            if now > deadline:
                stuck.append(arm)
        if stuck:
            self._recover_link_timeout(stuck)

    def _recover_link_timeout(self, stuck: list[str]) -> None:
        """Un-stick arms parked in ATTACH/DETACH by an unanswered service call.

        The physical state is unknown (the call may or may not have taken
        effect), so make it well-defined: ask the attacher to drop the object
        from BOTH end-effectors (best effort), consider it released by every
        arm parked on it, and run the normal release discipline for each --
        open the fingers, back out, and only then restore the CBF pairs.
        """
        involved = [arm for arm in ('left', 'right')
                    if arm in stuck or self.state[arm] in (self.ATTACH, self.DETACH)]
        candidates = {}
        for arm in involved:
            candidate = self.context[arm] or self.attached[arm]
            if candidate is not None:
                candidates[arm] = candidate
        self.manager.get_logger().error(
            f'[LINK] cause=LINK_SERVICE_TIMEOUT arms={involved} '
            f'states={[self.state[a] for a in involved]}: attach/detach unanswered '
            f'for {self.LINK_SERVICE_TIMEOUT_S:.1f}s -> releasing the object from '
            'every arm involved and backing out.')
        for arm in involved:
            self._link_deadline[arm] = None
            self._link_epoch[arm] += 1  # drop any late answer
        if candidates and self.detach_client.service_is_ready():
            for candidate in {c.object_id: c for c in candidates.values()}.values():
                for arm in ('left', 'right'):
                    request = DetachLink.Request()
                    self._fill_link_request(request, arm, candidate)
                    self.detach_client.call_async(request)  # best effort, answer unused
        for arm in involved:
            candidate = candidates.get(arm)
            if candidate is None:
                self.attached[arm] = None
                self.attach_transform[arm] = None
                self.context[arm] = None
                self.state[arm] = self.IDLE
                self.manager._command_gripper_fingers(arm, 'open')
                self.manager.release_motion(arm, 'grasp_module')
                continue
            # A giver that had handed control back to teleop must be claimed
            # again before it can be commanded out of the way.
            self.manager.claim_motion(arm, 'grasp_module')
            self._initiate_release_retreat(arm, candidate)

    def _fail(self, arm: str, message: str, cause: str = 'FAILED') -> None:
        # Initiate a controlled retreat instead of just stopping. The retreat
        # keeps CBF pairs relaxed until the arm is clear. The ABORT line it
        # logs carries the cause.
        self._initiate_retreat(arm, message, cause=cause)

    # =========================================================================
    # GRASP-STATE NOTIFICATION (CBF collision pair management)
    # =========================================================================

    def _get_collision_shape(self, object_id: str) -> tuple[int, list[float]]:
        """Return (shape_type, dimensions) for an object from its registry config.

        shape_type: 0=CYLINDER, 1=BOX, 2=SPHERE
        dimensions: [dim0, dim1, dim2] as half-extents matching GraspStateUpdate.

        Falls back to a small sphere if collision_shape is not configured.
        """
        object_config = self.registry.get(object_id)
        if object_config is None or not isinstance(object_config, dict):
            return (2, [0.03, 0.0, 0.0])  # Fallback: small sphere

        collision_shape = object_config.get('collision_shape', {})
        if not isinstance(collision_shape, dict):
            return (2, [0.03, 0.0, 0.0])

        shape_type_str = str(collision_shape.get('type', 'sphere')).lower()
        raw_dims = collision_shape.get('dimensions', [0.03, 0.0, 0.0])
        dims = [float(d) for d in raw_dims[:3]]
        while len(dims) < 3:
            dims.append(0.0)

        type_map = {'cylinder': 0, 'box': 1, 'sphere': 2}
        shape_type = type_map.get(shape_type_str, 2)

        return (shape_type, dims)

    def _update_attached_object_poses(self) -> None:
        """Publish pose updates for objects currently attached to an arm.

        While an object is ATTACHED, the CBF needs its pose updated every cycle
        so that the collision geometry (object vs other arm, object vs other
        obstacles) stays correct as the grasping arm moves. The object moves
        rigidly with the EE; its live pose is reconstructed from the current
        EE pose composed with the rigid transform captured at attach time
        (see _capture_attach_transform / _attached_object_pose), rather than
        approximated as exactly coincident with the EE origin.
        """
        for arm in ('left', 'right'):
            candidate = self.attached[arm]
            if candidate is None:
                continue
            object_position, object_orientation = self._attached_object_pose(arm)
            if object_position is None or object_orientation is None:
                continue
            # Publish an ATTACHED update with the reconstructed held-object
            # pose so the CBF moves the object geometry to the correct
            # position (and so triago_teleop_arms/held_object_tracker.py has
            # an independently-verifiable pose source, even though it also
            # recomputes the same composition itself from the EE feed).
            self._publish_grasp_state(
                arm, candidate.object_id, GraspStateUpdate.ATTACHED,
                override_position=object_position, override_orientation=object_orientation)

    def _publish_grasp_state(self, arm: str, object_id: str, phase: int,
                             override_position=None, override_orientation=None) -> None:
        """Publish a GraspStateUpdate message to notify the CBF of a phase change.

        The CBF uses this to dynamically relax/restore collision pairs between
        the arm's gripper and the target object during the grasp lifecycle.
        """
        if phase == GraspStateUpdate.RELEASED:
            getattr(self, '_pending_release', {}).pop((arm, object_id), None)
        msg = GraspStateUpdate()
        msg.header.stamp = self.manager.get_clock().now().to_msg()
        msg.arm = arm
        msg.grasp_phase = phase
        msg.object_id = object_id

        # Get collision shape from registry
        shape_type, dims = self._get_collision_shape(object_id)
        msg.shape_type = shape_type
        msg.shape_dimensions = dims

        # Get object pose in base_footprint frame.
        # If override_position/orientation is provided (e.g., for attached objects
        # tracking the EE), use that directly instead of looking up model_states.
        if override_position is not None and override_orientation is not None:
            msg.object_position = [float(override_position[0]), float(override_position[1]),
                                   float(override_position[2])]
            msg.object_orientation = [float(override_orientation[0]), float(override_orientation[1]),
                                      float(override_orientation[2]), float(override_orientation[3])]
        else:
            object_config = self.registry.get(object_id, {})
            model_name = str(object_config.get('gazebo_model', object_id)) if isinstance(object_config, dict) else object_id
            state = self.model_states.get(model_name)
            if state is not None:
                pose = self._world_to_base_pose(*state)
                if pose is not None:
                    position, orientation = pose
                    msg.object_position = [float(position[0]), float(position[1]), float(position[2])]
                    msg.object_orientation = [float(orientation[0]), float(orientation[1]),
                                              float(orientation[2]), float(orientation[3])]
                else:
                    msg.object_position = [0.0, 0.0, 0.0]
                    msg.object_orientation = [0.0, 0.0, 0.0, 1.0]
            else:
                msg.object_position = [0.0, 0.0, 0.0]
                msg.object_orientation = [0.0, 0.0, 0.0, 1.0]

        self.grasp_state_pub.publish(msg)
        # Only log phase transitions, not periodic pose updates.
        if override_position is None:
            names = {GraspStateUpdate.IDLE: 'IDLE', GraspStateUpdate.APPROACHING: 'APPROACHING',
                     GraspStateUpdate.ATTACHED: 'ATTACHED', GraspStateUpdate.RELEASED: 'RELEASED',
                     GraspStateUpdate.HOLDING: 'HOLDING'}
            self._glog(arm, 'ACTION',
                       f'notify CBF {names.get(phase, phase)}  obj={object_id}')

    def _publish_scene_visualization(self) -> None:
        """Publish configured Gazebo scene geometry and live candidate grasp frames."""
        if not self.enabled:
            return
        markers = MarkerArray()
        stamp = self.manager.get_clock().now().to_msg()

        # Scene objects include static geometry such as the table.  /model_states
        # provides the current poses; YAML supplies the geometry unavailable on
        # that topic.
        for scene_index, (scene_id, scene_config) in enumerate(self.scene_registry.items()):
            if not isinstance(scene_config, dict):
                continue
            model = str(scene_config.get('gazebo_model', scene_id))
            world_position, world_orientation = self.model_states.get(
                model, self._fallback_pose(scene_config))
            pose = self._world_to_base_pose(world_position, world_orientation)
            if pose is None:
                continue
            position, orientation = pose
            markers.markers.append(self._object_marker(
                1000 + scene_index, scene_id, scene_config, position, orientation,
                stamp, namespace='gazebo_scene'))

        for object_index, (object_id, object_config) in enumerate(self.registry.items()):
            if not isinstance(object_config, dict):
                continue
            model = str(object_config.get('gazebo_model', object_id))
            state = self.model_states.get(model)
            if state is None:
                continue
            pose = self._world_to_base_pose(*state)
            if pose is None:
                continue
            object_position, object_orientation = pose
            markers.markers.append(self._object_marker(
                object_index * 10, object_id, object_config, object_position, object_orientation,
                stamp, namespace='grasp_objects'))
        self.marker_pub.publish(markers)

    @staticmethod
    def _fallback_pose(config):
        pose = config.get('fallback_pose', {})
        position = np.asarray(pose.get('position', [0.0, 0.0, 0.0]), dtype=float)
        orientation = Rotation.from_euler('xyz', pose.get('rpy', [0.0, 0.0, 0.0])).as_quat()
        return position, orientation

    def _object_marker(self, marker_id, object_id, object_config, position, orientation, stamp,
                       namespace):
        visualization = object_config.get('visualization', {})
        shape = str(visualization.get('shape', 'cube')).lower()
        dimensions = visualization.get('dimensions', [0.04, 0.04, 0.04])
        color = visualization.get('color', [0.7, 0.7, 0.7, 0.65])
        marker = Marker()
        marker.header.frame_id, marker.header.stamp = self.reference_frame, stamp
        marker.ns, marker.id, marker.action = namespace, marker_id, Marker.ADD
        marker.type = Marker.CYLINDER if shape == 'cylinder' else Marker.CUBE
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = position
        marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w = orientation
        if marker.type == Marker.CYLINDER:
            marker.scale.x = marker.scale.y = 2.0 * float(dimensions[0])
            marker.scale.z = float(dimensions[1])
        else:
            marker.scale.x, marker.scale.y, marker.scale.z = dimensions
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
        return marker

    def _transform(self, child_frame, position, orientation, stamp):
        transform = TransformStamped()
        transform.header.frame_id, transform.header.stamp = self.reference_frame, stamp
        transform.child_frame_id = child_frame
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = position
        transform.transform.rotation.x, transform.transform.rotation.y, transform.transform.rotation.z, transform.transform.rotation.w = orientation
        return transform

    @staticmethod
    def _frame_name(object_id, grasp_name):
        safe_object = ''.join(character if character.isalnum() or character == '_' else '_' for character in object_id)
        safe_grasp = ''.join(character if character.isalnum() or character == '_' else '_' for character in grasp_name)
        return f'grasp/{safe_object}/{safe_grasp}'
