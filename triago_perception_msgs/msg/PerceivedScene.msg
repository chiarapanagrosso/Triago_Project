# The full perceived scene: support surfaces + tracked objects.
# Published on two topics with different QoS:
#   /perception/tracked_scene  — continuous, best-effort (all tracks incl. tentative)
#   /perception/world_snapshot — reliable, transient-local (converged objects only)

std_msgs/Header header

# Monotonically increasing version counter (incremented on every structural
# change: object added/removed/shape changed, NOT on pose-only updates).
uint64 scene_version

# True when the scene meets all convergence criteria (Section 13 of the brief).
bool converged

# True when the perception pipeline considers its data stale (no recent
# cloud, camera failure, etc.).
bool stale

# Which source produced this scene.
# Values: "rgbd", "gazebo_groundtruth", "unknown"
string source

# Detected support surfaces (typically one table; may be multiple in the future).
triago_perception_msgs/SupportSurface[] surfaces

# All tracked objects in the scene.
triago_perception_msgs/PerceivedObject[] objects
