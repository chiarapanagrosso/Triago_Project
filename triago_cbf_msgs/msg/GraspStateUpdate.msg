# GraspStateUpdate.msg
# Communicates grasp-phase transitions from the grasp module to the CBF.
# The CBF uses this to dynamically update collision pairs:
#
# APPROACHING: The gripper is moving toward the target object.
#   -> Relax collision pairs between the grasping arm's gripper and the
#      target object so the QP can drive the end-effector to the object.
#   -> All other collision pairs (other arm vs object, arm vs other objects)
#      remain active.
#
# ATTACHED: The object has been grasped and is rigidly linked to the arm.
#   -> The grasped object must NOT collide with the grasping arm links.
#   -> The grasped object must NOT collide with the other arm or its links.
#   -> The grasped object must still avoid collisions with other world
#      obstacles (table, other objects on the table, placement platform).
#   NOTE: In practice, once attached the object moves with the arm, so
#         self-collision between object and grasping arm is impossible.
#         The constraint that matters is: grasped object vs other arm,
#         and grasped object vs remaining world obstacles.
#
# RELEASED: The object has been detached and placed.
#   -> Restore all original collision pairs for that object.
#   -> The object is again a world obstacle for both arms.
#
# HOLDING: The internal grasp transaction has completed LIFT and entered a
#   stable held state (the grasp module's HOLD state). This is a STRICTLY
#   LATER, more detailed event than ATTACHED: ATTACHED only proves the object
#   has just been rigidly linked to the gripper (the transaction may still be
#   mid-LIFT). HOLDING is the correct signal for anything that must wait for
#   the lift to fully complete before acting (e.g. arming a second arm's
#   handover-approach skill) -- see triago_teleop_arms/handover_task_coordinator.py.
#   -> No CBF collision-pair change: the pairs configured at ATTACHED remain
#      valid; this phase exists purely as a coordination signal for
#      consumers outside the CBF (the CBF ignores it, see cbf_optimizer.cpp).

std_msgs/Header header

# Which arm is performing the action: "left" or "right"
string arm

# Grasp phase constant values:
uint8 IDLE=0
uint8 APPROACHING=1
uint8 ATTACHED=2
uint8 RELEASED=3
uint8 HOLDING=4

# Current grasp phase
uint8 grasp_phase

# Identifier of the target object in the world (matches obstacle name in CBF).
# e.g., "red_cylinder", "green_box"
string object_id

# Primitive collision shape of the object for the CBF to register as obstacle.
# shape_type: 0=CYLINDER, 1=BOX, 2=SPHERE
uint8 SHAPE_CYLINDER=0
uint8 SHAPE_BOX=1
uint8 SHAPE_SPHERE=2
uint8 shape_type

# Shape dimensions:
#   CYLINDER: [radius, half_length]
#   BOX: [half_x, half_y, half_z]
#   SPHERE: [radius, 0, 0]
float64[3] shape_dimensions

# Object pose in world/base_footprint frame (position + quaternion xyzw)
float64[3] object_position
float64[4] object_orientation
