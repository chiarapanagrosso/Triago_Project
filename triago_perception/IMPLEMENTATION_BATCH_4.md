# Perception Extension — Implementation Batch 4

Target branch: `feature/haption-force-manager`

Batch 4 adds conservative upright primitive recognition for graspable RGB-D
objects. It distinguishes boxes and cylinders using the already-published object
point cloud and persistent conservative OBB tracks. Ambiguous evidence remains
`SHAPE_UNKNOWN` and keeps the OBB as collision geometry.

## Fixed integration constraints

The following project constraints remain unchanged:

- `/filtered_cloud` is still the input of `tabletop_perception_node`.
- `/throttle_filtering_points/filtered_points` and the established upstream
  processing chain are unchanged.
- no new publisher or subscriber was added on `/filtered_cloud`;
- `gazebo_groundtruth_obstacles.py` is unchanged;
- all new runtime nodes start only when `perception_source:=rgbd`;
- Batch 3 connected-table selection remains active before shape recognition;
- under-table `ROLE_OBSTACLE` objects are intentionally left as conservative box
  markers in this batch. Their brown-box problem is deferred to a separate fix;
- sphere recognition is not implemented because the current handover scene
  contains upright boxes and cylinders.

## Runtime architecture

```text
/filtered_cloud
      |
      v
+-----------------------------+
| tabletop_perception_node    |
| preprocessing + RANSAC      |
| clustering + tracking       |
| conservative OBBs           |
+-------------+---------------+
              |
              +--> /perception/objects_cloud
              +--> /perception/internal/raw_bounding_boxes
              +--> /perception/internal/tracked_scene
                           |
                           v
+--------------------------------+
| table_footprint_adapter        |
| connected table selection      |
| target/table association       |
+-------------+------------------+
              |
              +--> /perception/internal/geometry_bounding_boxes
                           |
                           v
+--------------------------------+
| object_shape_adapter           |
| per-track OBB point crop       |
| BOX/CYLINDER fitting           |
| confidence + hysteresis        |
| UNKNOWN conservative fallback  |
+-------------+------------------+
              |
              +--> /perception/internal/bounding_boxes
              +--> /perception/internal/shaped_tracked_scene
                           |
                           v
+--------------------------------+
| scene_contract_adapter         |
| stable object IDs              |
| support-surface metadata       |
| canonical convergence          |
+-------------+------------------+
              |
              +--> /perception/bounding_boxes
              +--> /perception/tracked_scene
              +--> /perception/world_snapshot
```

Exactly one node publishes each internal/canonical stage.

## Primitive fitting policy

For each `target_<track_id>` marker:

1. Transform `/perception/objects_cloud` points into the marker's local OBB frame.
2. Keep only points inside the OBB plus `fit.crop_padding_m`.
3. Compute robust X/Y/Z percentile extents.
4. Exclude top and bottom bands while evaluating vertical primitive boundaries.
5. Evaluate a box hypothesis:
   - boundary points should be close to one of four local vertical faces;
   - confidence combines RMS face residual and inlier ratio.
6. Evaluate an upright cylinder hypothesis:
   - fit a circle to middle-band XY points;
   - evaluate radial RMS and radial inlier ratio;
   - require a near-square conservative XY OBB;
   - require fitted diameter to agree with the conservative OBB scale.
7. Select a model only when:
   - winner confidence exceeds `selection.min_confidence`;
   - winner-minus-runner-up score exceeds `selection.min_score_margin`.
8. Apply temporal hysteresis:
   - initial type requires `confirmation_frames` consecutive observations;
   - changing a committed type requires `switch_frames` consecutive observations.
9. When evidence is sparse, weak, tied or unsynchronized:
   - publish `SHAPE_UNKNOWN`;
   - keep a `Marker::CUBE` conservative OBB for collision safety.

Only graspable targets are classified. Obstacle markers pass through unchanged.

## ROS message contract extension

`triago_perception_msgs/msg/PerceivedObject.msg` now includes:

```text
float64 shape_confidence
float64 shape_fit_rms
float64 shape_inlier_ratio
```

These fields are separate from the existing overall track confidence:

- `confidence` describes persistent object tracking quality;
- `shape_confidence` describes primitive-model quality;
- `shape_fit_rms` is the selected geometric residual in metres;
- `shape_inlier_ratio` is the accepted boundary-point fraction.

Shape dimension conventions remain:

```text
BOX:      [length_x, length_y, length_z]
CYLINDER: [diameter, height]
UNKNOWN:  [obb_x, obb_y, obb_z]
```

## Marker conventions

Canonical MarkerArray output uses:

```text
BOX / UNKNOWN -> visualization_msgs/Marker::CUBE
CYLINDER      -> visualization_msgs/Marker::CYLINDER
```

For cylinders:

```text
scale.x = diameter + collision padding
scale.y = diameter + collision padding
scale.z = height   + collision padding
```

The existing CBF callback already interprets `Marker::CYLINDER` as an FCL
cylinder with radius `scale.x / 2` and length `scale.z`; it does not box cylinder
markers.

## Default configuration

```yaml
object_shape_adapter:
  ros__parameters:
    input:
      objects_cloud_topic: /perception/objects_cloud
      bounding_boxes_topic: /perception/internal/geometry_bounding_boxes
      tracked_scene_topic: /perception/internal/tracked_scene

    output:
      bounding_boxes_topic: /perception/internal/bounding_boxes
      tracked_scene_topic: /perception/internal/shaped_tracked_scene

    fit:
      crop_padding_m: 0.012
      min_points: 50
      trim_percentile: 1.0
      side_band_fraction: 0.15
      max_cylinder_xy_aspect: 1.35

    selection:
      min_confidence: 0.50
      min_score_margin: 0.08
      confirmation_frames: 2
      switch_frames: 3

    marker:
      padding_m: 0.005

    synchronization:
      cache_size: 8
      max_sync_age_wall_s: 1.5
      fallback_delay_wall_s: 0.35
```

At approximately 1 Hz simulated input, a new shape normally needs two processed
frames before it changes from UNKNOWN to BOX/CYLINDER.

## Files added

- `triago_perception/primitive_shapes.py`
- `scripts/object_shape_adapter.py`
- `test/test_primitive_shapes.py`
- `IMPLEMENTATION_BATCH_4.md`

## Files updated

- `../triago_perception_msgs/msg/PerceivedObject.msg`
- `config/tabletop_perception.yaml`
- `launch/perception.launch.py`
- `CMakeLists.txt`

## Commits

- `215ff4905a5eeefdc778ef3bc96afb03b7e7a304` — pure primitive fitting and hysteresis;
- `94dc73bf52eddccfe435f1fbddb31cd00bf59198` — initial primitive tests;
- `397ac1fbd2d5f10845213f9c1ae864b8dd9a1096` — shape-quality message fields;
- `7adc9473c7542d8b5f4ca1fd7e0135f9fdebb436` — runtime shape adapter;
- `739cc50a1cd811575cc1fd27e9f05ce6fed88cd3` — shape configuration and internal topics;
- `3857cf7200d7f80e69c3cec0551a60db7a6348f0` — launch integration;
- `a47e08df44ed12a26631909a8f29cdf6d846411e` — installation and pytest registration;
- `083c709404724011441029a682e6cb3ba14798ee` — finalized primitive test imports;
- `9ec36ed61504fc3e073bae6ef5e79f2743569bf3` — finalized residual documentation.

## Dependency-light validation performed

The seven logical primitive test groups were executed against the pure helper:

- noisy partially visible upright cylinder selection;
- elongated box selection;
- square box not forced to cylinder;
- sparse cluster remains UNKNOWN;
- oriented OBB crop and world/local transform;
- initial hysteresis confirmation;
- persistent-evidence type switching.

Result:

```text
7 logical test groups passed
```

The runtime adapter source was also syntax-compiled during implementation.
A full ROS build and Gazebo validation are still required on the ROS workstation.

# Required ROS validation

## 1. Clean build

The message definition changed, so rebuild both message and perception packages:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
rm -rf \
  build/triago_perception \
  build/triago_perception_msgs \
  install/triago_perception \
  install/triago_perception_msgs

colcon build \
  --packages-select triago_perception_msgs triago_perception \
  --symlink-install \
  --cmake-args -DBUILD_TESTING=ON

source install/setup.bash
```

## 2. Unit tests

```bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

Expected test targets include:

```text
test_geometry_conventions
test_scene_contract
test_table_footprint
test_table_components
test_primitive_shapes
```

## 3. Start RGB-D simulation

Terminal 1:

```bash
ros2 launch triago_qp_controller simulation.launch.py \
  world_name:=handover \
  start_groundtruth_obstacles:=false
```

Terminal 2:

```bash
ros2 launch triago_perception perception.launch.py \
  environment:=simulation \
  perception_source:=rgbd \
  start_octomap:=false
```

Expected perception nodes:

```bash
ros2 node list | grep -E \
'tabletop_perception|table_footprint_adapter|object_shape_adapter|scene_contract_adapter'
```

```text
/tabletop_perception_node
/table_footprint_adapter
/object_shape_adapter
/scene_contract_adapter
```

## 4. Verify internal topic ownership

```bash
ros2 topic info /perception/internal/geometry_bounding_boxes -v
ros2 topic info /perception/internal/bounding_boxes -v
ros2 topic info /perception/internal/tracked_scene -v
ros2 topic info /perception/internal/shaped_tracked_scene -v
ros2 topic info /perception/bounding_boxes -v
ros2 topic info /perception/tracked_scene -v
```

Expected:

```text
table_footprint_adapter
  -> /perception/internal/geometry_bounding_boxes

object_shape_adapter
  -> /perception/internal/bounding_boxes
  -> /perception/internal/shaped_tracked_scene

scene_contract_adapter
  -> /perception/bounding_boxes
  -> /perception/tracked_scene
```

Exactly one publisher must exist on each output topic.

## 5. Verify structured primitive output

```bash
ros2 topic echo /perception/tracked_scene --once --field objects
```

Expected box example:

```text
shape_type: 0
shape_confidence: > 0.0
shape_fit_rms: >= 0.0
dimensions: [length, width, height]
```

Expected cylinder example:

```text
shape_type: 1
shape_confidence: > 0.0
shape_fit_rms: >= 0.0
dimensions: [diameter, height]
```

During the first evidence frame, or when evidence is ambiguous:

```text
shape_type: 3
shape_confidence: 0.0
dimensions: [obb_x, obb_y, obb_z]
```

For the current handover scene, the stable result should approach three BOX
objects and two CYLINDER objects on the selected table.

## 6. Verify RViz/CBF Marker types

```bash
ros2 topic echo /perception/bounding_boxes --once
```

`visualization_msgs/Marker` numeric types are:

```text
CUBE:     1
CYLINDER: 3
```

The two cylinder objects should have:

```text
type: 3
scale.x approximately equals scale.y
```

The three boxes and UNKNOWN fallbacks should have `type: 1`.

In RViz, add:

```text
MarkerArray /perception/bounding_boxes
PointCloud2 /perception/objects_cloud
```

Verify that cylinder markers visually follow the cylindrical point clusters and
that box markers remain oriented boxes.

## 7. Verify rates and fallback

```bash
ros2 topic hz /perception/internal/geometry_bounding_boxes --window 30
ros2 topic hz /perception/internal/bounding_boxes --window 30
ros2 topic hz /perception/internal/shaped_tracked_scene --window 30
ros2 topic hz /perception/bounding_boxes --window 30
```

Rates should remain approximately equal to the processed RGB-D frame rate.
If shape synchronization fails, the adapter should warn and publish UNKNOWN OBB
fallback rather than suppressing collision output.

# Tuning rules

Tune only after observing several stable frames.

## Real cylinder remains UNKNOWN

First inspect point count and occlusion. Then, in small steps:

```yaml
selection:
  min_confidence: 0.45
  min_score_margin: 0.05
```

or, if the conservative OBB is slightly anisotropic:

```yaml
fit:
  max_cylinder_xy_aspect: 1.45
```

Do not reduce both aggressively at once because square boxes can become false
cylinders.

## Box is incorrectly classified as a cylinder

Use stricter cylinder/selection gates:

```yaml
fit:
  max_cylinder_xy_aspect: 1.25
selection:
  min_score_margin: 0.12
  switch_frames: 4
```

## Shape flickers

Increase temporal hysteresis without changing geometry thresholds:

```yaml
selection:
  confirmation_frames: 3
  switch_frames: 5
```

## Small object remains UNKNOWN because of sparse points

Reduce only the point gate, while keeping the geometric confidence gates:

```yaml
fit:
  min_points: 35
```

Do not set it below the upstream clustering minimum without a separate sparse-fit
validation.

# Remaining work after Batch 4

1. Validate and tune recognition on recorded/simulated RGB-D point clouds.
2. Diagnose and correct the brown under-table obstacle boxes separately.
3. Connect recognized `PerceivedObject` geometry to the grasp module.
4. Generate grasp candidates from shape and support-surface context.
5. Preserve the exact end-effector-to-object transform during attach and handover.
6. Generalize the learned left-arm trajectory from the post-pick object pose.
