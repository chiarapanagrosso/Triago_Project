# GuidanceGeometry.msg
#
# Local geometry of the learned path, published by the shared-autonomy
# arbitrator for the haptic guidance renderer. One message per arm, in
# base_footprint, replacing guidance_target + guidance_stiffness_scale_* +
# policy_field. The renderer (haption_force_manager) turns it into a wrench.
#
# WHICH path sample `point`/`cov_*` refer to depends on the renderer:
#   RENDERER_IMPEDANCE     look-ahead sample j_g, searched on the integrated
#                          reference x_ref (pose attractor + covariance).
#   RENDERER_VECTOR_FIELD  nearest sample j_p to the RAW operator pose
#                          (tube: tangent + covariance around that point).

std_msgs/Header header

uint8 RENDERER_IMPEDANCE=0
uint8 RENDERER_VECTOR_FIELD=1
uint8 renderer

# False when the model has no orientation channel: point.orientation and the
# angular fields below are then meaningless and the angular guidance is zero.
bool has_orientation

# Path sample the renderer works with.
geometry_msgs/Pose point

# Unit tangent of the path at `point` (zero = direction unknown) and unit
# axis of the local angular twist (zero = unknown). Filled for VECTOR_FIELD.
geometry_msgs/Vector3 tangent
geometry_msgs/Vector3 tangent_ang

# Covariance of the learned distribution at `point` (row-major 3x3):
# position, and orientation in rotation-vector coordinates.
float64[9] cov_lin
float64[9] cov_ang
