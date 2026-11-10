# triago_cbf_constructor

Collision-avoidance constraints for the QP controller. The node computes,
at 200 Hz, the distance between the robot's links and between the links and
the obstacles in the scene. For every pair closer than a detection horizon,
it builds one linear control-barrier-function (CBF) row on the joint
velocities `u` of the controlled arms:

```
H u <= d        published on /triago/cbf_results, enforced as hard rows by triago_qp_controller
```

The node also follows the grasp module, so that a gripper can touch the
object it grasps and a held object moves with the hand.

## Run it

The node is started by `triago_qp_controller`'s `simulation.launch.py` and
`robot.launch.py`, which also set its parameters. To start it alone, next
to a running `robot_state_publisher`:

```bash
ros2 run triago_cbf_constructor test1_cbf --ros-args -p cbf_safety_margin:=0.03
```

It waits up to 5 s for `/robot_description` when it starts.

## Node and interfaces

Executable `test1_cbf`, node `cbf_constructor_node`.

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `/robot_description` | `std_msgs/String` | URDF (transient local): kinematics and collision geometry. |
| in | `/joint_states` | `sensor_msgs/JointState` | Current configuration. |
| in | `/triago/qp/selected_joint_velocity` | `sensor_msgs/JointState` | The joint velocity the QP used, for the predictive margin. |
| in | `/perception/bounding_boxes` | `visualization_msgs/MarkerArray` | Obstacles in `base_footprint`, from `triago_perception` (RGB-D in reality, `gazebo_groundtruth_obstacles.py` in simulation). |
| in | `/grasp_module/grasp_state` | `triago_cbf_msgs/GraspStateUpdate` | Grasp phases from `triago_teleop_arms`. |
| out | `/triago/cbf_results` | `triago_cbf_msgs/CBFParams` | `H` (row-major in `hb_msg`), `d`, `n_dof` and the number of rows. |
| out | `/triago/cbf_val`, `/triago/freq_cbf` | `std_msgs/Float64` | Closest distance and loop frequency. |
| out | `/triago/debug/capsules`, `/triago/debug/closest_distance` | `visualization_msgs/MarkerArray` | Collision geometry and the closest pair, for RViz. |

## Configuration

ROS parameters; the launch files of `triago_qp_controller` set the first
four.

| Parameter | Meaning |
| --- | --- |
| `cbf_alpha` | Class-K gain α: how fast a pair may approach its margin. Lower is more conservative. |
| `cbf_safety_margin` | Distance [m] that must always remain between two geometries. |
| `cbf_detection_horizon` | Pairs closer than this [m] get a row; farther pairs are ignored. |
| `cbf_k_brake` | Look-ahead time [s] of the predictive margin. |
| `cbf_release_extra_clearance` | Extra clearance [m] needed before the pairs relaxed for a grasp are switched back on. |
| `selected_velocity_timeout` | Age [s] after which the QP velocity is considered missing (approach velocity taken as zero). |

Which robot parts are modelled, and how, is set in the constructor
(`robot_parts_` in `cbf_optimizer.cpp`) and in `buildAutoCapsules`:
- the two arms and the head arm: a chain of capsules along the links. Their
  joints are the constrained ones;
- each gripper: one capsule;
- the torso and the mobile base: boxes.

The loop period (5 ms) is the first argument of the constructor in
`test1_cbf.cpp`.

## How it works

**Geometry.** At start-up the node parses the URDF with Pinocchio, extracts
each chain by its link prefix and builds the collision model. Collision
pairs are then filtered (`defineCollisionPairs`). It drops:
- adjacent links;
- pairs where neither side belongs to a controlled chain;
- pairs within the same group;
- pairs that cannot physically touch, such as the first arm links and the
  torso.

Each box or cylinder on `/perception/bounding_boxes` is added as an
obstacle, or moved if it is already there.

**Constraint rows** (`solveHyperplane`, every tick). For each pair `i` with
distance `h_i` below the detection horizon:
- the nearest points give a normal `n_i`;
- the point Jacobians give the distance gradient `∇h_i = (J_2 - J_1)ᵀ n_i`,
  restricted to the controlled joints.

The row is

```
-∇h_iᵀ u <= α (h_i - m_i),     m_i = safety_margin + k_brake · max(0, -∇h_iᵀ v)
```

where `v` is the velocity the QP selected on the previous tick. The margin
grows with the approach speed, so the robot starts braking earlier when it
moves fast toward an obstacle. Rows are sorted from the closest pair.
Pairs the controlled joints cannot move are left out. With no active pair,
one always-satisfied row is published.

**Grasp coordination** (`graspStateCallback`):
- `APPROACHING`: the pairs between the grasping gripper and the object are
  relaxed. In a handover, the pairs between the two hands are relaxed too.
- `ATTACHED`: the object becomes part of the holding arm; it still avoids
  the other arm and the world. Its pose is updated on every message.
- `RELEASED`: the relaxed pairs are switched back on only when they are
  clear by `cbf_safety_margin + cbf_release_extra_clearance`. Switching
  them on while still in contact would produce an infeasible row.
- `HOLDING` is ignored.

## Dependencies outside rosdep

Pinocchio with HPP-FCL, the same build the QP controller uses.
