# A detected support surface (e.g. a table top).

# Unique identifier for this surface.
string surface_id

# Plane equation coefficients [a, b, c, d] such that ax + by + cz + d = 0.
float64[4] plane_coefficients

# Centroid of the plane inliers in the scene's reference frame.
geometry_msgs/Point centroid

# Upward-pointing normal (sign-oriented to agree with gravity).
geometry_msgs/Vector3 normal

# Orientation of the support-surface frame. Local X is the table U axis,
# local Y is the V axis, and local Z is the upward normal. This makes the
# footprint half-extents below unambiguous to external consumers.
geometry_msgs/Quaternion orientation

# Footprint half-extents along the oriented surface-frame U and V axes.
float64 half_extent_u
float64 half_extent_v

# The table-top height (Z in the scene reference frame), derived from the
# fitted plane equation evaluated at the centroid.
float64 surface_height_m

# Surface confidence [0.0, 1.0].
float64 confidence
