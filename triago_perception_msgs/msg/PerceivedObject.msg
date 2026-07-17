# A single perceived object tracked by the perception pipeline.
# See the engineering brief (Section 1.1 / 2) for the design rationale.

# Unique persistent identifier for this track (e.g. "object_17").
# The identifier must not encode the object's current semantic role.
# The SAME string must be used by perception, CBF, grasp module,
# grasp-state updates, visualization, logging and diagnostics.
string object_id

# Optional simulator attachment metadata. Geometry consumers MUST NOT depend on
# these fields. Gazebo ground-truth fills them so the simulation grasp manager
# can call the link-attacher using the physical model/link names; RGB-D and real
# providers leave them empty.
string attachment_model
string attachment_link

# Numeric track ID (monotonically increasing, never reused within a session).
uint32 track_id

# Semantic role: how downstream modules should treat this object.
uint8 ROLE_UNKNOWN = 0
uint8 ROLE_OBSTACLE = 1
uint8 ROLE_GRASPABLE = 2
uint8 role

# Geometric shape type.
uint8 SHAPE_BOX = 0
uint8 SHAPE_CYLINDER = 1
uint8 SHAPE_SPHERE = 2
uint8 SHAPE_UNKNOWN = 3
uint8 shape_type

# Confidence [0.0, 1.0] of the selected primitive model. This is deliberately
# separate from the overall tracking confidence below. A stable track may still
# have an ambiguous primitive and therefore shape_type=SHAPE_UNKNOWN.
float64 shape_confidence

# RMS geometric residual of the selected primitive model in metres.
# SHAPE_UNKNOWN uses -1.0 when no valid primitive residual is available. The
# finite sentinel is safe for DDS, rosbag, CSV export and plotting tools.
float64 shape_fit_rms

# Fraction [0.0, 1.0] of evaluated boundary points accepted as inliers by the
# selected primitive model.
float64 shape_inlier_ratio

# Pose of the object center in the scene's reference frame.
geometry_msgs/Pose pose

# Estimated linear velocity (m/s) in the scene's reference frame.
geometry_msgs/Twist velocity

# Dimensions depend on shape_type:
#   BOX:      [length_x, length_y, length_z] (full extents, NOT half-extents)
#   CYLINDER: [diameter, height]
#   SPHERE:   [diameter]
#   UNKNOWN:  [length_x, length_y, length_z] (conservative bounding box)
float64[] dimensions

# Overall tracking confidence [0.0, 1.0]. 0 = no confidence, 1 = fully trusted.
float64 confidence

# 6x6 pose covariance (row-major, same convention as geometry_msgs/PoseWithCovariance).
# Order: (x, y, z, roll, pitch, yaw).
float64[36] pose_covariance

# Per-dimension variance (same ordering as dimensions[]).
float64[] dimension_variance

# When this object was last directly observed (not predicted/occluded).
builtin_interfaces/Time last_seen

# Track lifecycle state.
uint8 STATE_TENTATIVE = 0
uint8 STATE_CONFIRMED = 1
uint8 STATE_OCCLUDED = 2
uint8 STATE_STALE = 3
uint8 lifecycle_state
