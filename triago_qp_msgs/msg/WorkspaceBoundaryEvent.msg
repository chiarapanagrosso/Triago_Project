# WorkspaceBoundaryEvent.msg

std_msgs/Header header

# Which arm hit the workspace boundary ("left" or "right")
string arm

# Outward boundary normal in header.frame_id (unit vector)
geometry_msgs/Vector3 normal

# Operator velocity component along the outward normal at contact (m/s, intensity)
float64 outward_speed

# Candidate overshoot beyond the boundary before clamping (m)
float64 penetration
