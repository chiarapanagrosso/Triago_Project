# QpTarget.msg

std_msgs/Header header

# Desired spatial configuration
geometry_msgs/Pose pose

# Desired spatial velocity (Feedforward term for the QP)
geometry_msgs/Twist twist

float64 duration