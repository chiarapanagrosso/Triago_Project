# triago_perception

Geometric RGB-D reconstruction of a tabletop scene, followed by one elevated
close-inspection view and a frozen world snapshot. The package recognizes
tables, boxes and upright cylinders without a learned model.

The head controller is deliberately not implemented here. `world_explorer.py`
publishes an optical-frame target and an ownership heartbeat; the single QP in
`triago_qp_controller` remains the only node that produces head joint velocity.

## Design

The real-hardware behavior follows the supplied `main_head.py` reference:

1. estimate a stable table and the requested number of objects from the initial
   view;
2. rank objects by confidence and compute their centroid;
3. move once to a permanent, elevated view aimed at that centroid;
4. integrate only while the head is settled;
5. require consecutive stable table/object estimates;
6. publish one transient-local snapshot and stop integrating moving views.

The reference computes its own head posture. Here that responsibility is
replaced by the existing QP target interface, so collision CBFs and joint limits
stay in the same optimization problem.

```text
camera depth/color/points -> throttle
       |                  /throttle_filtering_points/filtered_points
       v
TRIAGo filtering module -> /filtered_cloud
       |
       v
tabletop_perception_node (segment + OBB + persistent tracks)
       |  /perception/table_cloud
       |  /perception/objects_cloud
       |  /perception/internal/{bounding_boxes,tracked_scene}
       v
primitive_classifier (BOX / CYLINDER / UNKNOWN)
       |  /perception/bounding_boxes  ---> CBF
       |  /perception/tracked_scene
       v
world_explorer (one elevated view + settled EMA + convergence)
       |  /qp/head_tracking/target    ---> triago_qp_controller
       |- /perception/world_snapshot  (final latched scene)
       `- /perception/world_snapshot_markers (final latched RViz geometry)
```

`perception.launch.py` derives the camera namespace from the QP environment
configuration and publishes the rate-limited camera cloud on
`/throttle_filtering_points/filtered_points`. This is the trigger/input expected
by TRIAGo's existing filtering module, which publishes `/filtered_cloud` for the
detector. Range/workspace gates are then applied by the detector.

## Run

Build and source the workspace:

```bash
colcon build --packages-select triago_perception --symlink-install
source install/setup.bash
```

For RGB-D exploration in simulation, disable the Gazebo ground-truth obstacle
source so exactly one node owns the canonical CBF topic:

```bash
ros2 launch triago_qp_controller simulation.launch.py \
  start_groundtruth_obstacles:=false
ros2 launch triago_perception world_exploration.launch.py \
  environment:=simulation expected_objects:=3
```

On the robot, after the QP and camera stream are running:

```bash
ros2 launch triago_perception world_exploration.launch.py \
  environment:=real expected_objects:=3
```

`expected_objects` is the number of highest-confidence confirmed objects used
to compute the close-view centroid and the minimum number required before the
world can freeze. Initial close-view planning requires confirmed graspable
tracks but deliberately does not require an initial-view shape classification;
the final frozen world still requires known shapes and the configured shape
confidence. It accepts any integer greater than zero.

Run perception without moving the head:

```bash
ros2 launch triago_perception perception.launch.py environment:=real
```

Run the two optional dashboards:

```bash
ros2 launch triago_perception perception_debug.launch.py
```

Use `shape:=false` or `exploration:=false` to disable one dashboard. Without a
display they write PNG files to `/tmp/triago_perception_debug` (overridable with
`TRIAGO_PERCEPTION_DEBUG_DIR`). This launch starts dashboards only; run
`world_exploration.launch.py` at the same time to provide their input topics.
Each waiting panel reports its current publisher count so a stopped pipeline is
not confused with a plotting failure.

## Ownership and failure behavior

`world_explorer` publishes these lifecycle values:

| State | Head owner | Detector integration |
|---|---|---|
| `WAITING_FOR_TABLE_BELIEF` | `EXPLORING` | enabled while stationary |
| `WAITING_FOR_QP` / `MOVING_TO_VIEW` | `EXPLORING` | disabled |
| `SETTLING_AT_VIEW` | `EXPLORING` | enabled only while stationary |
| `FREEZING` | `EXPLORING` | disabled |
| `RETURNING_HOME` | `EXPLORING` | disabled; frozen estimate is preserved |
| `FROZEN` | `QP` | disabled; snapshot is frozen and the initial camera pose has been restored |
| `ERROR_RETURNING_HOME` | `EXPLORING` | disabled |
| `ERROR` | `QP` | enabled only if the initial view was restored |

The detector's integration heartbeat fails open after
`active_observation.integration_gate_lease_s`. The QP has its own exploration
ownership lease. If the explorer crashes, both mechanisms therefore return to
normal operation automatically.

If the preferred close view stalls or times out, the explorer holds the best
live camera pose instead of aborting. It then uses the `degraded_*` confidence
gates and shorter stable window from `tabletop_perception.yaml`, freezes that
settled estimate, and returns to the initial camera pose before releasing head
ownership.

## ROS interfaces

Core inputs:

| Topic | Type | Consumer |
|---|---|---|
| `/throttle_filtering_points/filtered_points` | `sensor_msgs/msg/PointCloud2` | TRIAGo filtering module |
| `/filtered_cloud` | `sensor_msgs/msg/PointCloud2` | detector |
| camera `CameraInfo` | `sensor_msgs/msg/CameraInfo` | close-view FOV calculation |
| `/joint_states` | `sensor_msgs/msg/JointState` | real-robot settled gate |
| TF world -> camera optical frame | TF | target-error measurement |
| `/qp_debug/head_tracking` | `std_msgs/msg/Float64MultiArray` | optional diagnostics |

Core outputs:

| Topic | Type | Meaning |
|---|---|---|
| `/perception/bounding_boxes` | `visualization_msgs/msg/MarkerArray` | sole canonical RGB-D collision geometry |
| `/perception/tracked_scene` | `triago_perception_msgs/msg/PerceivedScene` | live typed table and object tracks |
| `/perception/world_snapshot` | `triago_perception_msgs/msg/PerceivedScene` | converged transient-local snapshot |
| `/perception/world_snapshot_markers` | `visualization_msgs/msg/MarkerArray` | transient-local RViz rendering of the frozen table and objects |
| `/qp/head_tracking/target` | `geometry_msgs/msg/PoseStamped` | desired optical pose; not a velocity command |
| `/perception/head_control_owner` | `std_msgs/msg/String` | `EXPLORING` or `QP` heartbeat |
| `/perception/world_state` | `std_msgs/msg/String` | exploration state machine |
| `/perception/integration_enabled` | `std_msgs/msg/Bool` | settled-observation gate |

Internal/debug outputs:

| Topic | Purpose |
|---|---|
| `/perception/internal/bounding_boxes` | unclassified detector OBBs; never consumed by the CBF |
| `/perception/internal/tracked_scene` | detector metadata synchronized with those OBBs |
| `/perception/table_cloud` | selected support-plane inliers for debugging |
| `/perception/objects_cloud` | cluster/shape evidence used by the classifier |
| `/perception/shape_debug` | compact classifier JSON for the shape dashboard |
| `/perception/world_exploration_debug` | compact motion/convergence JSON for the exploration dashboard |

Only `primitive_classifier` publishes the canonical RGB-D bounding boxes. It
reports an error if another canonical publisher is active. In simulation, do
not run it together with `gazebo_groundtruth_obstacles.py`.

## Configuration

`config/tabletop_perception.yaml` is the only RGB-D configuration file. Its
three sections match the three runtime nodes:

- `tabletop_perception_node`: range/workspace filtering, plane gates, object
  clustering, OBB estimation, tracking and the integration lease;
- `primitive_classifier`: exact-stamp synchronization, box/cylinder scores,
  confidence gates and hysteresis;
- `world_explorer`: table belief, close-view geometry, QP reach thresholds,
  settled gating and convergence drift limits.

Launch files override only environment-specific frame/topic names from the QP
configuration and the CLI `expected_objects` value. There are no viewpoint
strategy parameters: the supported policy is the reference's single permanent
elevated close view.

## Remaining files and their roles

| File | Role |
|---|---|
| `src/tabletop_perception_node.cpp` | Core PCL detector: preprocesses the cloud, selects one support plane, extracts above/below-table clusters, builds conservative OBBs and maintains persistent tracks. |
| `scripts/primitive_classifier.py` | Synchronizes cloud/OBB/scene frames and classifies graspable tracks as BOX, CYLINDER or UNKNOWN without shrinking collision geometry. |
| `scripts/world_explorer.py` | Implements the reference two-phase acquisition, QP ownership lifecycle, settled-only fusion and final snapshot. |
| `triago_perception/table_explorer.py` | Filters the table belief and computes the one elevated centroid view using camera intrinsics when available. |
| `triago_perception/head_motion_manager.py` | Publishes optical targets, checks live TF reach error and exposes QP diagnostics; it never commands joints. |
| `triago_perception/head_motion_geometry.py` | ROS quaternion, transform and optical look-at math shared by the explorer and classifier. |
| `triago_perception/primitive_shapes.py` | ROS-independent box/cylinder scoring, disjoint point ownership and temporal shape hysteresis. |
| `triago_perception/shape_synchronization.py` | ROS-independent exact-timestamp cache-expiration policy. |
| `scripts/perception_shape_debug_plotter.py` | Optional recognition/reconstruction dashboard. |
| `scripts/world_exploration_debug_plotter.py` | Optional planned-vs-actual view, QP error/slack and convergence dashboard. |
| `scripts/gazebo_groundtruth_obstacles.py` | Optional simulation-only canonical source, including its small SDF primitive parser; retained because `triago_qp_controller/simulation.launch.py` invokes it. |
| `launch/perception.launch.py` | Feeds the TRIAGo filtering module, starts the RGB-D detector/classifier and the required camera TF bridge. |
| `launch/world_exploration.launch.py` | Adds the explorer and imports environment-specific QP frame/joint names. |
| `launch/perception_debug.launch.py` | Starts either or both optional dashboards. |
| `config/tabletop_perception.yaml` | All RGB-D and exploration tuning. |
| `config/groundtruth_obstacles.yaml` | Parameters for the optional Gazebo source. |
| `test/test_primitive_shapes.py` | Protects runtime box/cylinder scoring and overlapping-track point ownership. |
| `test/test_shape_synchronization.py` | Protects exact-stamp buffering, fallback and expiration behavior. |
| `test/test_table_explorer.py` | Protects table locking and elevated centroid-view geometry. |
| `test/test_head_motion_geometry.py` | Protects optical-axis and ROS transform conventions. |
| `CMakeLists.txt` | Builds one C++ node, installs five Python executables and registers only the four live core tests. |
| `package.xml` | Declares runtime/build dependencies. |
| `README.md` | Defines the supported architecture, interfaces, launch commands and this inventory. |
| `triago_perception/__init__.py` | Marks the Python package; contains no runtime behavior. |

The Gazebo source is separate from RGB-D exploration by design. Select
`perception_source:=gazebo_groundtruth` or `none` in `perception.launch.py` to
skip all RGB-D publishers when another source owns the canonical topics.
