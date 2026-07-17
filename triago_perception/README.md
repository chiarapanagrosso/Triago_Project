# triago_perception

Geometric tabletop perception for the TRIAGo bimanual manipulation stack.

The package turns a self-filtered RGB-D point cloud into:

- one selected support surface;
- persistent object identities;
- a single authoritative oriented bounding box (OBB) per object;
- upright BOX/CYLINDER/UNKNOWN primitive labels;
- canonical collision markers for the CBF;
- continuous `PerceivedScene` state and a converged world snapshot;
- live diagnostics for geometry, recognition, convergence, throughput, and latency.

The package supports two mutually exclusive perception sources:

- `rgbd`: the full point-cloud pipeline documented here;
- `gazebo_groundtruth`: the simulation stand-in started elsewhere by the QP
  simulation launch.

Only one source may publish `/perception/bounding_boxes`.

---

## 1. Package architecture

```text
/filtered_cloud
    │
    ▼
tabletop_perception_node  [C++]
    │
    ├─ preprocesses the cloud
    ├─ finds a support plane
    ├─ extracts on-table and below-table object candidates
    ├─ clusters object points
    ├─ estimates one OBB per observation
    └─ tracks persistent objects
    │
    ├─ /perception/table_cloud
    ├─ /perception/objects_cloud
    ├─ /perception/internal/raw_bounding_boxes
    ├─ /perception/internal/table_pose
    └─ /perception/internal/tracked_scene
              │
              ▼
table_footprint_adapter.py
    │
    ├─ splits disconnected coplanar table components
    ├─ selects the main physical table
    ├─ fits the edge-aligned table rectangle
    └─ removes graspable markers outside the selected table
    │
    ├─ /perception/selected_table_cloud
    ├─ /perception/table_pose
    └─ /perception/internal/geometry_bounding_boxes
              │
              ▼
object_shape_adapter.py
    │
    ├─ exact-stamp synchronization of cloud + markers + scene
    ├─ exclusive point ownership between tracks
    ├─ upright BOX/CYLINDER scoring
    ├─ temporal hysteresis
    └─ UNKNOWN fallback when evidence is weak
    │
    ├─ /perception/shape_debug
    ├─ /perception/internal/bounding_boxes
    └─ /perception/internal/shaped_tracked_scene
              │
              ▼
scene_contract_adapter.py
    │
    ├─ stable object_<track_id> namespaces
    ├─ selected-surface metadata
    ├─ canonical convergence
    └─ reliable transient-local snapshot
    │
    ├─ /perception/bounding_boxes
    ├─ /perception/tracked_scene
    └─ /perception/world_snapshot
```

The adapters do not subscribe to or republish `/filtered_cloud`. The upstream
self-filtering and throttling chain remains unchanged.

---

## 2. The C++ perception stage

### 2.1 Preprocessing

`tabletop_perception_node` applies:

```text
NaN/Inf removal
→ sensor-range gate
→ workspace crop
→ voxel downsampling
→ statistical outlier removal
```

Configuration lives under:

```yaml
range:
workspace:
voxel:
outlier_filter:
```

in `config/tabletop_perception.yaml`.

### 2.2 Support-surface detection

The node searches several RANSAC plane candidates and scores them using:

- normal alignment;
- inlier support;
- plausible area;
- plausible height;
- distance from the robot;
- temporal consistency.

RANSAC finds mathematical planes, not connected physical surfaces. Two separate
tables at the same height can therefore enter one raw plane cloud. The downstream
`table_footprint_adapter` corrects this by selecting one connected component.

### 2.3 Object extraction and clustering

Points are retained for clustering when they are:

- inside the raw support footprint and above the table within the configured
  height band; or
- below the support plane and therefore relevant as obstacles.

Unassociated environment points are discarded. Euclidean clustering then
produces per-frame object observations.

### 2.4 One authoritative object OBB

There is one pose/dimension tuple per tracked object. It is used by RViz,
`PerceivedObject`, primitive recognition, and the CBF.

The generated C++ source uses a hybrid horizontal orientation estimator:

```text
strongly rectangular upper hull
    → convex hull + minimum-area rectangle edge yaw

circular / irregular / sparse / degenerate hull
    → PCA fallback
```

The rectangle branch is gated by:

```yaml
objects:
  obb:
    top_band_fraction: 0.20
    min_rectangle_points: 20
    min_rectangularity: 0.86
```

The minimum-area rectangle fixes the camera-density bias that PCA produced for
the square orange box. Cylinders remain on the PCA fallback because their upper
hull rectangularity is below the gate.

The source generator also guarantees that:

- X/Y axes and dimensions are reordered together;
- full denoised-cluster extents are used instead of percentile underfitting;
- object centres use `tracking.position_ema_alpha` to suppress fixed-view depth jitter;
- dimensions grow immediately when the current observation is larger;
- dimension shrinkage remains EMA-filtered;
- equivalent 0/90/180/270-degree rectangle representations are selected
  temporally without separating orientation from dimensions.

The generated source is:

```text
build/triago_perception/generated/tabletop_perception_node.cpp
```

---

## 3. Selected-table correction

`table_footprint_adapter.py` projects raw plane inliers into the support plane,
clusters disconnected 2D components, and selects one physical tabletop.

Selection policy:

1. initial frame: largest valid component;
2. later frames: component nearest the previously selected center;
3. reject small point sets and small-area patches;
4. fit a minimum-area rectangle only to the selected component.

Important parameters:

```yaml
table_footprint_adapter:
  ros__parameters:
    component_selection:
      cluster_tolerance_m: 0.05
      min_points: 100
      min_area_m2: 0.08
      max_center_jump_m: 0.35

    association:
      filter_graspable_markers: true
      footprint_margin_m: 0.03

    fit:
      min_points: 100
      max_points: 12000
      trim_percentile: 1.0
      outward_margin_m: 0.01
```

Debug the selected physical surface in RViz with:

```text
/perception/table_cloud
/perception/selected_table_cloud
```

The raw cloud may still contain multiple coplanar tables. The selected cloud
must contain only the main table.

---

## 4. Primitive shape recognition

`object_shape_adapter.py` classifies only graspable on-table targets in the
current batch. Brown/orange below-table obstacles are passed through as boxes
and will be cleaned up separately.

For each track the adapter:

1. synchronizes object cloud, geometry markers, and tracked scene by exact stamp;
2. assigns each cloud point to at most one OBB;
3. evaluates middle-height side evidence;
4. evaluates upper-hull circularity and rectangularity;
5. scores BOX and CYLINDER hypotheses;
6. applies confidence and score-margin gates;
7. confirms or switches shape using temporal hysteresis;
8. publishes UNKNOWN when evidence remains insufficient.

Current gates:

```yaml
object_shape_adapter:
  ros__parameters:
    fit:
      crop_padding_m: 0.006
      min_points: 50
      side_band_fraction: 0.15
      top_band_fraction: 0.12
      max_cylinder_xy_aspect: 1.35

    selection:
      min_confidence: 0.55
      min_score_margin: 0.12
      confirmation_frames: 2
      switch_frames: 3
      unknown_reset_frames: 3
```

Complete exact-timestamp triples are always processed. Wall time is used only
to expire genuinely incomplete groups:

```yaml
synchronization:
  cache_size: 24
  incomplete_frame_timeout_wall_s: 10.0
  maintenance_period_wall_s: 0.5
```

### Shape debug JSON

`/perception/shape_debug` is a `std_msgs/msg/String` containing compact JSON.
Useful per-track fields include:

```text
track_id
assigned_points
reference_dimensions
box_score
cylinder_score
score_margin
box_inliers
cylinder_inliers
box_rms
cylinder_rms
top_rectangularity
top_circularity
observed_shape
committed_shape
pending_shape
pending_frames
unknown_frames
```

Quick inspection:

```bash
ros2 topic echo /perception/shape_debug --field data
```

---

## 5. Canonical scene contract

`scene_contract_adapter.py` owns the public RGB-D scene topics.

It:

- rewrites `target_<id>` and `obstacle_<id>` to `object_<track_id>`;
- keeps support-surface orientation and extents consistent with the selected
  table marker;
- removes graspable objects outside the selected support surface;
- keeps below-table obstacles available to the CBF;
- evaluates convergence from confirmed-object confidence and geometry drift;
- publishes the converged snapshot using reliable transient-local QoS.

### Public topics

| Topic | Type | Purpose |
|---|---|---|
| `/perception/bounding_boxes` | `visualization_msgs/msg/MarkerArray` | Canonical table and object collision geometry. |
| `/perception/tracked_scene` | `triago_perception_msgs/msg/PerceivedScene` | Continuous normalized scene. |
| `/perception/world_snapshot` | `triago_perception_msgs/msg/PerceivedScene` | Converged, reliable, transient-local scene snapshot. |
| `/perception/table_pose` | `geometry_msgs/msg/PoseStamped` | Selected support-surface pose. |
| `/perception/target_pose` | `geometry_msgs/msg/PoseStamped` | Primary confirmed target pose from the tracker. |
| `/perception/table_cloud` | `sensor_msgs/msg/PointCloud2` | Raw support-plane inliers. |
| `/perception/selected_table_cloud` | `sensor_msgs/msg/PointCloud2` | Connected component selected as the main table. |
| `/perception/objects_cloud` | `sensor_msgs/msg/PointCloud2` | Object candidate points passed to clustering/shape processing. |
| `/perception/shape_debug` | `std_msgs/msg/String` | Per-track shape evidence and hysteresis state. |
| `/perception/scene_stale` | `std_msgs/msg/Bool` | Input-cloud watchdog state. |

### Internal RGB-D topics

| Topic | Producer | Consumer |
|---|---|---|
| `/perception/internal/raw_bounding_boxes` | C++ node | table adapter |
| `/perception/internal/table_pose` | C++ node | table adapter |
| `/perception/internal/tracked_scene` | C++ node | shape adapter |
| `/perception/internal/geometry_bounding_boxes` | table adapter | shape adapter |
| `/perception/internal/bounding_boxes` | shape adapter | scene adapter |
| `/perception/internal/shaped_tracked_scene` | shape adapter | scene adapter |

Do not connect downstream manipulation or safety nodes directly to internal
topics.

---

## 6. Build and launch

### Dependencies

The ROS package depends on:

- PCL and `pcl_conversions`;
- `rclcpp` and `rclpy`;
- `sensor_msgs_py`;
- NumPy;
- Matplotlib;
- `triago_perception_msgs`.

### Clean build

A clean configure is required after changes to the generated C++ OBB source:

```bash
cd ~/YOUR_WORKSPACE
source /opt/ros/$ROS_DISTRO/setup.bash

rm -rf \
  build/triago_perception \
  install/triago_perception

colcon build \
  --packages-select triago_perception_msgs triago_perception \
  --symlink-install \
  --cmake-args -DBUILD_TESTING=ON

source install/setup.bash
```

### RGB-D pipeline

```bash
ros2 launch triago_perception perception.launch.py \
  environment:=simulation \
  perception_source:=rgbd
```

For real hardware:

```bash
ros2 launch triago_perception perception.launch.py \
  environment:=real \
  perception_source:=rgbd \
  publish_camera_tf:=true
```

Use `publish_camera_tf:=true` only when another node is not already publishing
the same camera transforms.

### Ground-truth mode

```bash
ros2 launch triago_perception perception.launch.py \
  environment:=simulation \
  perception_source:=gazebo_groundtruth
```

This deliberately skips the RGB-D nodes. The Gazebo ground-truth publisher is
normally started by the QP simulation launch.

### Active table exploration

The explorer does not start the QP controller. In simulation, start the QP/Gazebo
stack first and disable its ground-truth obstacle source:

```bash
ros2 launch triago_qp_controller simulation.launch.py \
  start_groundtruth_obstacles:=false
```

Then, from another sourced terminal, launch RGB-D perception and the explorer:

```bash
ros2 launch triago_perception world_exploration.launch.py \
  environment:=simulation \
  expected_objects:=3
```

This launch is the RGB-D authority. If the QP simulation launch is running too,
start it with `start_groundtruth_obstacles:=false`; otherwise the ground-truth
and RGB-D nodes both publish `/perception/bounding_boxes` and the CBF receives
conflicting scenes.

For real hardware, `use_sim_time` is selected automatically. Head velocity is
reconstructed from joint positions and EMA-filtered (the hardware velocity
field is not trusted) before point-cloud integration is re-enabled:

```bash
ros2 launch triago_perception world_exploration.launch.py environment:=real
```

During motion, `/perception/integration_enabled` is false. The C++ node keeps
its cloud watchdog alive but does not update its table belief, object tracks, or
convergence state. A scene can only be accepted after the requested camera pose
is reached, the head is stationary, and a new scene has arrived.

The default `close_inspect` strategy follows the real-hardware path in the
uploaded `main_head.py`, generalized to a configurable object count. Phase 1
keeps perception active at the initial framing until `expected_objects` confirmed
graspables are available. Phase 2 ranks them by confidence, fixates their 3D
centroid, and makes one permanent move to an elevated robot-side camera pose. It
does not scan or return to the broad view after the move.

The centroid-to-camera standoff is computed from the largest selected-object
distance from the centroid and the live focal lengths/image dimensions from `CameraInfo`. The
coverage calculation reserves a configurable margin on both image axes. If
camera intrinsics are unavailable, the configured maximum standoff is used,
matching the reference fallback. `fixed_current` remains available as a
no-motion diagnostic.

Within that stationary dwell, the explorer applies a per-track/per-table EMA;
it does not average incompatible views or accumulate raw clouds. It requires 15
consecutive settled updates with at most 5 mm position drift, 3 mm dimension
drift, and 0.05 rad orientation drift for anisotropic boxes, table normal, and
anisotropic table footprint axes. Motion, shape reclassification, or an invalid
scene resets the run. The final snapshot is frozen and live perception
integration remains closed while the explorer is active.

When the number of tabletop objects is known, include it in the completion
gate so a temporarily occluded object cannot be mistaken for a complete world:

```bash
ros2 launch triago_perception world_exploration.launch.py \
  expected_objects:=3 \
  require_known_graspable_shapes:=true
```

`minimum_object_confidence` remains configurable because confidence values are
pipeline-specific; the reference's cylinder-only threshold should not be copied
blindly to boxes and UNKNOWN objects.

Only confirmed tabletop graspables satisfy this count; an under-table obstacle
does not. `minimum_shape_confidence` can add a primitive-fit gate.

Temporary missing table/object observations make the explorer wait; they do not
consume a viewpoint. If the close-inspection QP motion fails, the initial camera
pose is commanded before integration is reopened. If that recovery also fails,
integration remains closed so the last good estimate is not overwritten.

The old multi-pose lateral arc has been removed. Its full-pose targets were not
preflighted and repeatedly produced unreachable, near-base camera positions.
Close-inspection tuning is exposed directly:

```bash
ros2 launch triago_perception world_exploration.launch.py \
  viewpoint_strategy:=close_inspect \
  expected_objects:=3 \
  close_inspect_elevation_deg:=35.0 \
  close_inspect_min_standoff_m:=0.45 \
  close_inspect_max_standoff_m:=0.70 \
  close_inspect_overhang_margin_m:=0.05 \
  close_inspect_fov_margin_fraction:=0.75
```

### Optional OctoMap

```bash
ros2 launch triago_perception perception.launch.py \
  environment:=simulation \
  perception_source:=rgbd \
  start_octomap:=true
```

---

## 7. Live recognition and reconstruction plotter

The package keeps all plotting outside the perception nodes. This mirrors the
reference head architecture: the compute node publishes candidate clouds and
JSON telemetry, while a separate display node subscribes without affecting the
control/perception loop.

Run only the new dashboard:

```bash
ros2 run triago_perception perception_shape_debug_plotter.py
```

Or use the debug launch:

```bash
ros2 launch triago_perception perception_debug.launch.py
```

The debug launch starts both the shape/reconstruction dashboard and the
world-exploration dashboard. Disable the latter when only inspecting shapes:

```bash
ros2 launch triago_perception perception_debug.launch.py \
  start_exploration_debugger:=false
```

Start the existing throughput/latency dashboard at the same time:

```bash
ros2 launch triago_perception perception_debug.launch.py \
  start_pipeline_health:=true
```

### Recognition window

The first window contains:

- selected table points in green;
- the exact object candidate cloud in black;
- input tracked OBBs as dashed orange outlines;
- final canonical BOX/CYLINDER/UNKNOWN geometry as solid outlines;
- per-track annotations with assigned point count, model scores, upper-hull
  rectangularity, and circularity;
- a live bar panel comparing box and cylinder scores against the confidence
  threshold and score-margin requirement.

This answers:

```text
Did the cloud contain the object?
Did the incoming OBB fit it?
Did the final marker change type?
Which score or hysteresis gate blocked the decision?
```

### Reconstruction window

The second window shows the exact canonical geometry consumed downstream in:

- top view: X-Y;
- side view: X-Z;
- front view: Y-Z.

Boxes preserve their marker yaw. Cylinders are drawn with their marker radius
and height. Below-table obstacles remain visible.

### Headless mode

When no `DISPLAY` or `WAYLAND_DISPLAY` is available, the plotter writes:

```text
/tmp/triago_perception_debug/perception_recognition.png
/tmp/triago_perception_debug/perception_reconstruction.png
```

Choose another directory with:

```bash
export TRIAGO_PERCEPTION_DEBUG_DIR=/path/to/debug_frames
ros2 run triago_perception perception_shape_debug_plotter.py
```

### Plotter parameters

```bash
ros2 run triago_perception perception_shape_debug_plotter.py --ros-args \
  -p redraw_period_s:=0.5 \
  -p max_cloud_points:=5000 \
  -p shape_min_confidence:=0.55 \
  -p shape_min_score_margin:=0.12
```

All subscribed topic names are parameters and can be remapped for bag replay.

---

## 8. Other diagnostic tools

| Script | Purpose |
|---|---|
| `perception_shape_debug_plotter.py` | Recognition evidence, shape scores, and 3-view canonical reconstruction. |
| `world_exploration_debug_plotter.py` | Planned vs actual camera poses, QP errors/slacks, head settling, and accepted/failed views. |
| `perception_diagnostics_plotter.py` | Throughput, segmentation counts, object/delete counts, and latency. |
| `perception_convergence_plotter.py` | Object confidence/lifecycle and snapshot convergence. |
| `target_pose_stability_plotter.py` | Target position/yaw stability and orientation flips. |
| `perception_groundtruth_plotter.py` | Simulation accuracy against known ground truth. |

Useful topic-level checks:

```bash
ros2 topic info /perception/bounding_boxes -v
ros2 topic hz /perception/selected_table_cloud
ros2 topic hz /perception/objects_cloud
ros2 topic echo /perception/tracked_scene --once --field objects
ros2 topic echo /perception/shape_debug --field data
```

---

## 9. Tests

Run:

```bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

Main test targets:

```text
test_geometry_conventions
test_scene_contract
test_table_footprint
test_table_components
test_object_geometry
test_debug_plotting
test_cpp_geometry_patch
test_primitive_shapes
test_shape_synchronization
```

`test_debug_plotting` is display-independent. It verifies marker namespace
parsing, quaternion yaw conversion, rotated box footprints, side-view
projection, and deterministic cloud subsampling.

Inspect the generated source contract:

```bash
grep -nE \
  'Hybrid Z-aligned object OBB|minimum_area_rectangle|pca_fallback|EquivalentObb' \
  build/triago_perception/generated/tabletop_perception_node.cpp
```

---

## 10. Debugging workflow

### Object absent from the final scene

Compare persistent IDs through:

```text
/perception/internal/raw_bounding_boxes
→ /perception/internal/geometry_bounding_boxes
→ /perception/shape_debug
→ /perception/internal/shaped_tracked_scene
→ /perception/tracked_scene
```

The first stage where an ID disappears identifies the responsible subsystem.

### Object remains UNKNOWN

Inspect:

```text
assigned_points
box_score
cylinder_score
score_margin
observed_shape
committed_shape
pending_frames
unknown_frames
```

Common causes:

- too few assigned points;
- both model scores below `min_confidence`;
- score difference below `min_score_margin`;
- insufficient consecutive observations for hysteresis.

### Table includes a neighbouring coplanar table

Compare:

```text
/perception/table_cloud
/perception/selected_table_cloud
```

Tune `component_selection.cluster_tolerance_m`, not RANSAC plane distance.

### Bounding box yaw is wrong

Inspect the raw marker first:

```bash
ros2 topic echo /perception/internal/raw_bounding_boxes --once
```

Run the C++ node with debug logs and look for:

```text
Object OBB estimator=minimum_area_rectangle
Object OBB estimator=pca_fallback
```

A strongly rectangular box should use the rectangle estimator. A cylinder
should normally use PCA fallback.

### No shape debug frames

Check all three shape-adapter inputs:

```text
/perception/objects_cloud
/perception/internal/geometry_bounding_boxes
/perception/internal/tracked_scene
```

They must contain matching non-zero sensor stamps.

---

## 11. What is still missing compared with the reference head pipeline

The uploaded head reference combines perception with active head observation.
This package now has a separate `world_explorer` that publishes optical-frame
targets to the QP and gates perception integration while the camera moves.

Still missing:

1. **Kinematic preflight for the close-inspection pose**
   The closer elevated phase and camera-FOV calculation are implemented, and the
   explorer stays at that pose after success. The uploaded reference calls an IK
   helper before moving, but that helper is absent from the supplied dependency
   revision. This package therefore still relies on the QP progress/stall gate
   and return-home recovery instead of a pre-command IK proof.

2. **Reference-equivalent cylinder geometry fitting**
   The reference extracts the visible outer rim and applies a bias-corrected
   circle fit. This package currently uses circle evidence for classification
   but publishes conservative OBB-derived cylinder dimensions. Stationary EMA
   improves repeatability, but exact cylinder-size parity requires a validated
   geometry estimator rather than additional viewpoints.

3. **Task-specific completeness policy**
   The explorer now compares consecutive settled object and table geometry for
   15 frames. `expected_objects` lets a known scene require its expected count,
   but there is no task description that can express requirements such
   as “one box and two cylinders” or reject an unexpected extra object.

4. **Coverage-driven next-best-view scoring**
   Close inspection selects the configured number of strongest objects and its
   camera distance from FOV coverage, but it does not score cylinder arc coverage, visible box faces,
   uncertainty reduction, occlusion, or QP reachability cost.

5. **Operator-gated world load for real hardware**
   The package publishes a converged snapshot automatically. It does not yet
   implement the reference ENTER/topic manual load gate.

6. **Dedicated below-table obstacle modelling**
   Brown/orange obstacle boxes are still inherited from the generic clustering
   path and may include unwanted geometry.

These are the next architectural gaps. The new live dashboard provides the
observability needed to implement and validate them incrementally.

---

## 12. Current known limitations

- The primitive classifier currently targets upright boxes and cylinders.
- Under-table obstacles are not shape-refined.
- Historic cross-view averaging is disabled; convergence uses consecutive
  settled EMA-filtered table/object outputs.
- `close_inspect` has camera-FOV preflight and runtime stall rejection, but no
  pre-command IK service; `fixed_current` remains a no-motion diagnostic.
- The `main_head.py` comparison is source-level only: the uploaded standalone
  file and its dependency checkout are from mismatched revisions and were not
  executable together as supplied.
- `/filtered_cloud` update rate bounds the whole RGB-D pipeline.
- The C++ source correction is generated during CMake configuration, so stale
  build directories can hide source-generator changes.

---

## 13. Relevant implementation notes

Detailed batch records remain available in this package:

```text
IMPLEMENTATION_BATCH_2.md
IMPLEMENTATION_BATCH_3.md
IMPLEMENTATION_BATCH_3_CORRECTION.md
IMPLEMENTATION_BATCH_4.md
IMPLEMENTATION_BATCH_4_DEBUG.md
IMPLEMENTATION_BATCH_4_SYNC_FIX.md
IMPLEMENTATION_BATCH_4_OBB_CORRECTION.md
IMPLEMENTATION_BATCH_4_SOURCE_OBB_FIX.md
IMPLEMENTATION_BATCH_4_MIN_AREA_OBB.md
```

They document the incremental reasoning and validation history. This README is
the current operational description of the package.
