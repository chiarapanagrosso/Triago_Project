# Perception Extension — Implementation Batch 3

Target branch: `feature/haption-force-manager`

This document records the third incremental implementation batch derived from
`PERCEPTION_EXTENSION_ARCHITECTURE.md`. Batch 3 addresses the observed oversized
table footprint while preserving the established RGB-D input chain and Gazebo
ground-truth mode.

## Fixed integration constraints

The following constraints remain unchanged:

- `/filtered_cloud` is still the input of `tabletop_perception_node`.
- The chain triggered by `/throttle_filtering_points/filtered_points` is not
  remapped, replaced or duplicated.
- No new publisher or subscriber was added on `/filtered_cloud`.
- `gazebo_groundtruth_obstacles.py` was not modified.
- The new footprint adapter starts only when `perception_source:=rgbd`.
- Object primitive recognition is not part of this batch. Objects are still
  represented by the existing box estimate until the cylinder/box estimator
  batch.
- Support-plane RANSAC, table inlier extraction, clustering and tracking remain
  owned by the existing C++ node.

---

# 1. Problem addressed

The previous table footprint was computed as percentile-trimmed minimum/maximum
coordinates in a plane basis selected mainly for temporal stability. That basis
was not necessarily aligned with the physical table edges. A rotated rectangular
table therefore produced an enclosing rectangle wider than the actual table.
The configured `0.02 m` outward margin also added `0.04 m` to each full
horizontal dimension.

Batch 3 introduces an edge-aligned minimum-area rectangle fitted directly to the
already-segmented table inlier cloud.

---

# 2. Runtime architecture after Batch 3

```text
/filtered_cloud
      |
      v
+-----------------------------+
| tabletop_perception_node    |
| preprocessing + RANSAC      |
| clustering + tracking       |
+-------------+---------------+
              |
              +--> /perception/table_cloud
              +--> /perception/internal/table_pose
              +--> /perception/internal/raw_bounding_boxes
              +--> /perception/internal/tracked_scene
                         |
                         v
+--------------------------------+
| table_footprint_adapter        |
| convex hull                    |
| minimum-area rectangle         |
| percentile refit               |
| orientation continuity         |
+-------------+------------------+
              |
              +--> /perception/table_pose
              +--> /perception/internal/bounding_boxes
                         |
                         v
+--------------------------------+
| scene_contract_adapter         |
| stable object IDs              |
| surface metadata               |
| canonical convergence          |
+-------------+------------------+
              |
              +--> /perception/bounding_boxes
              +--> /perception/tracked_scene
              +--> /perception/world_snapshot
```

Gazebo ground-truth mode returns from the launch setup before either adapter is
created, so its original publisher and marker geometry remain unchanged.

---

# 3. Change 1 — Pure minimum-area rectangle geometry

File:

- `triago_perception/table_footprint.py`

Commit:

- `1e6607c3923ec9b2c114535b1b61b04865c7c396`

Added pure, ROS-independent geometry functions:

- finite point validation;
- monotonic-chain two-dimensional convex hull;
- minimum-area rectangle evaluation over every hull-edge orientation;
- two-pass robust fitting;
- percentile trimming in the first fitted rectangle basis;
- outward padding applied only after fitting;
- three-dimensional support-plane projection and reconstruction;
- equivalent-orientation selection against a reference U axis;
- quaternion/rotation-matrix conversion helpers.

## Fitting procedure

For each table inlier cloud:

1. normalize the support-plane normal;
2. build an orthonormal support-plane basis;
3. project the 3D table points into that basis;
4. compute the 2D convex hull;
5. evaluate a rectangle aligned with every hull edge;
6. select the rectangle with minimum area;
7. project all points into the selected rectangle basis;
8. remove configured low/high percentile outliers;
9. refit the minimum-area rectangle;
10. apply the configured outward margin;
11. choose the equivalent U/V orientation nearest the previous/reference U axis;
12. reconstruct the center and axes in the scene frame.

Trimming in the fitted basis is important. World-axis percentile trimming is
rotation-dependent and can clip valid corners or preserve the wrong extremes
when the table is rotated.

---

# 4. Change 2 — Synthetic geometry tests

File:

- `test/test_table_footprint.py`

Commit:

- `3ddd21470c0991f50e73fbdca18a7f8c5da21250`

Tests cover:

- recovery of a rotated rectangle's length and width;
- rejection of an isolated distant boundary outlier;
- application of outward margin after fitting;
- fitting on a tilted three-dimensional support plane;
- orthonormal/right-handed reconstructed axes;
- quaternion/rotation round trip;
- rejection of collinear/degenerate input.

The critical synthetic checks were also evaluated during implementation: a
`1.00 m x 0.50 m` rectangle with one distant outlier refitted to the original
`1.00 m x 0.50 m` dimensions after trimming.

---

# 5. Change 3 — RGB-D table footprint adapter

File:

- `scripts/table_footprint_adapter.py`

Commit:

- `ec96eb1d77e8ef307b37a4d1b9a831d43fa886cc`

The adapter subscribes to:

```text
/perception/table_cloud
/perception/internal/table_pose
/perception/internal/raw_bounding_boxes
```

It publishes:

```text
/perception/table_pose
/perception/internal/bounding_boxes
```

## Runtime behavior

- The table cloud and table pose are cached by their common sensor timestamp.
- Raw MarkerArray messages are held briefly until a matching pose/cloud pair is
  available.
- The table marker named `table_bbox` is replaced with the refined center,
  orientation, length and width.
- Existing marker thickness is preserved.
- All object ADD/DELETE markers pass through unchanged.
- The corrected table pose uses the same edge-aligned orientation and center.
- The table marker receives the table-pose timestamp because legacy raw markers
  currently have a zero stamp.

## Safety fallback

The adapter must never suppress collision geometry. If any of the following
occurs:

- too few table points;
- missing synchronized pose/cloud input;
- malformed point data;
- degenerate convex hull;
- invalid quaternion or fit;
- `fit.enabled=false`;

the original MarkerArray is forwarded unchanged. A wall-clock timer prevents a
missing synchronization input from blocking the canonical collision topic.
Repeated fallback warnings are throttled for readable logs.

---

# 6. Change 4 — RGB-D launch routing

File:

- `launch/perception.launch.py`

Commit:

- `51828bf1326d849d80e7370a052062df83b4b524`

The C++ node now remaps:

```text
perception/bounding_boxes
  -> /perception/internal/raw_bounding_boxes

perception/table_pose
  -> /perception/internal/table_pose

perception/tracked_scene
  -> /perception/internal/tracked_scene

perception/world_snapshot
  -> /perception/internal/world_snapshot
```

`table_footprint_adapter` converts the raw table geometry and publishes
`/perception/internal/bounding_boxes`. `scene_contract_adapter` remains the only
publisher of canonical `/perception/bounding_boxes`.

The launch function creates both adapters only in RGB-D mode.

---

# 7. Change 5 — Footprint parameters

File:

- `config/tabletop_perception.yaml`

Commit:

- `2be6a249c11b86bca39012c65f4e96d7b0087b51`

Added:

```yaml
table_footprint_adapter:
  ros__parameters:
    input:
      table_cloud_topic: /perception/table_cloud
      table_pose_topic: /perception/internal/table_pose
      bounding_boxes_topic: /perception/internal/raw_bounding_boxes

    output:
      table_pose_topic: /perception/table_pose
      bounding_boxes_topic: /perception/internal/bounding_boxes

    fit:
      enabled: true
      min_points: 100
      max_points: 12000
      trim_percentile: 1.0
      outward_margin_m: 0.01

    synchronization:
      cache_size: 8
      max_sync_age_wall_s: 1.0
      fallback_delay_wall_s: 0.25
```

## Parameter meaning

- `min_points`: prevents unstable hull fitting from sparse plane detections;
- `max_points`: bounds fitting cost with deterministic sampling;
- `trim_percentile`: removes low/high edge outliers in the fitted basis;
- `outward_margin_m`: collision padding applied after fitting;
- `cache_size`: maximum timestamped cloud/pose frames retained;
- `max_sync_age_wall_s`: prevents using an old common pose/cloud pair;
- `fallback_delay_wall_s`: maximum delay before forwarding raw geometry.

The new `0.01 m` margin increases each full table dimension by `0.02 m`. The
legacy C++ footprint margin remains unchanged because it still gates internal
object association in this batch.

---

# 8. Change 6 — Build and dependency wiring

Files:

- `CMakeLists.txt`
- `package.xml`

Commits:

- `c5f073b1171e4dcfc32a2cf7e629b6c945aa92cf`
- `555e8885f7ed8f71066ceb8c2a0c4d43f8d99d41`

Added:

- installation of `table_footprint_adapter.py`;
- pytest registration for `test_table_footprint.py`;
- runtime dependency on `sensor_msgs_py`;
- comments describing the shared pure geometry module.

---

# 9. Intentional non-changes and limitations

## `/filtered_cloud`

No launch argument, remapping, publisher, subscriber or processing stage related
to `/filtered_cloud` was changed.

## Gazebo ground truth

No Gazebo-ground-truth source file or configuration was modified. The footprint
adapter does not run in ground-truth mode.

## Object primitive recognition

Objects are still reported as boxes. Upright-cylinder/box hypothesis fitting and
shape hysteresis remain Batch 4.

## Internal object-association footprint

The existing C++ node still uses its legacy percentile rectangle to decide
whether non-plane points are inside the table footprint before clustering. Batch
3 corrects the downstream table pose, support-surface extents and CBF table
marker, but it does not yet replace that internal association gate.

This separation is deliberate: changing the clustering input and collision
geometry in the same batch would make regressions harder to isolate. Once the
canonical rectangle is validated, a later refactor can move the same pure
geometry policy into the C++ support-surface detector or publish the refined
footprint back to the extraction stage.

## Possible one-frame surface metadata lag

`scene_contract_adapter` caches the latest corrected table marker. Because marker
and scene topics are delivered independently, the support-surface metadata can
occasionally use the previous frame's table marker. The table is expected to be
static, so this does not change geometry materially. Exact timestamp matching can
be added if moving support surfaces are introduced later.

---

# 10. Required validation

Run all commands after checking out `feature/haption-force-manager`.

## 10.1 Clean build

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
```

Expected:

- both packages build;
- `table_footprint_adapter.py` is installed under
  `install/triago_perception/lib/triago_perception/`;
- `triago_perception.table_footprint` imports successfully.

## 10.2 Unit tests

```bash
source install/setup.bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

Expected:

- `test_geometry_conventions` passes;
- `test_scene_contract` passes;
- `test_table_footprint` passes;
- zero failures are reported.

Direct geometry test:

```bash
python3 -m pytest \
  src/Triago_Project/triago_perception/test/test_table_footprint.py -v
```

Run this direct command only after adding the package source root to
`PYTHONPATH`, or use the registered `colcon test` target.

## 10.3 Start RGB-D simulation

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

Expected nodes:

```bash
ros2 node list | grep -E \
  'tabletop_perception|table_footprint_adapter|scene_contract_adapter'
```

```text
/tabletop_perception_node
/table_footprint_adapter
/scene_contract_adapter
```

## 10.4 Verify topic ownership

```bash
ros2 topic info /perception/internal/raw_bounding_boxes -v
ros2 topic info /perception/internal/bounding_boxes -v
ros2 topic info /perception/bounding_boxes -v
ros2 topic info /perception/internal/table_pose -v
ros2 topic info /perception/table_pose -v
```

Expected:

- raw bounding boxes: publisher `tabletop_perception_node`, subscriber
  `table_footprint_adapter`;
- refined internal boxes: publisher `table_footprint_adapter`, subscriber
  `scene_contract_adapter`;
- canonical boxes: publisher `scene_contract_adapter`, subscriber CBF;
- internal table pose: publisher `tabletop_perception_node`, subscriber
  `table_footprint_adapter`;
- canonical table pose: publisher `table_footprint_adapter`;
- exactly one publisher exists on canonical `/perception/bounding_boxes`.

## 10.5 Compare raw and refined table dimensions

Capture one raw frame:

```bash
ros2 topic echo \
  /perception/internal/raw_bounding_boxes \
  --once
```

Capture one canonical frame:

```bash
ros2 topic echo \
  /perception/bounding_boxes \
  --once
```

For the marker with:

```text
ns: table_bbox
id: 0
```

compare:

```text
pose.position
pose.orientation
scale.x
scale.y
```

Expected:

- corrected X/Y axes align with the visible table edges;
- corrected scale is closer to the known Gazebo table length/width;
- full scale includes only `2 * outward_margin_m = 0.02 m` configured padding;
- table marker thickness remains unchanged.

## 10.6 RViz visual check

Use:

```text
Fixed Frame: base_footprint
```

Add:

- PointCloud2 `/perception/table_cloud`;
- MarkerArray `/perception/internal/raw_bounding_boxes`;
- MarkerArray `/perception/bounding_boxes`;
- Pose `/perception/internal/table_pose`;
- Pose `/perception/table_pose`.

Use different display colors/alpha for raw and canonical marker arrays.

Expected:

- raw table rectangle may remain larger;
- canonical table rectangle should align with table edges;
- canonical center should lie near the center of the inlier footprint;
- canonical pose axes should be stable across stationary frames.

## 10.7 Check output continuity

```bash
ros2 topic hz /perception/internal/raw_bounding_boxes --window 30
ros2 topic hz /perception/internal/bounding_boxes --window 30
ros2 topic hz /perception/bounding_boxes --window 30
```

Expected:

- all three rates are approximately equal;
- no long canonical output gaps are introduced by synchronization;
- fallback warnings do not repeat during a healthy stationary run.

## 10.8 Verify support-surface consistency

```bash
ros2 topic echo /perception/tracked_scene --once --field surfaces
ros2 topic echo /perception/bounding_boxes --once
```

For `table_bbox`, verify approximately:

```text
surface.half_extent_u == table_marker.scale.x / 2
surface.half_extent_v == table_marker.scale.y / 2
surface.orientation == table_marker.pose.orientation
```

Equivalent U/V axis swaps are acceptable when accompanied by matching swapped
half extents.

## 10.9 Exercise the safety fallback

Temporarily set:

```yaml
table_footprint_adapter:
  ros__parameters:
    fit:
      min_points: 1000000
```

Restart perception.

Expected:

- the adapter warns that legacy geometry is being published;
- `/perception/internal/bounding_boxes` continues publishing;
- `/perception/bounding_boxes` continues publishing;
- CBF does not lose all obstacles.

Restore `min_points: 100` after the test.

## 10.10 Gazebo ground-truth regression

Run the normal ground-truth configuration without the RGB-D launch, or use
`perception_source:=gazebo_groundtruth`.

```bash
ros2 node list | grep -E \
  'table_footprint_adapter|scene_contract_adapter'
ros2 topic info /perception/bounding_boxes -v
```

Expected:

- neither RGB-D adapter is running;
- `gazebo_groundtruth_obstacles` remains the canonical publisher;
- ground-truth marker names, types and dimensions are unchanged.

---

# 11. Batch 3 acceptance criteria

Batch 3 is accepted when:

1. all package tests pass;
2. the three-stage topic ownership is correct;
3. canonical table dimensions are closer to the known simulation dimensions
   than raw dimensions;
4. canonical table orientation aligns with the physical table edges;
5. canonical table marker, table pose and support-surface metadata agree;
6. raw/refined/canonical MarkerArray rates remain approximately equal;
7. fallback mode preserves continuous collision output;
8. Gazebo ground-truth mode remains unchanged.

---

# 12. Recommended Batch 4

Implement object primitive recognition as the next isolated batch:

1. conservative unknown OBB hypothesis;
2. constrained upright-cylinder estimator;
3. upright minimum-area box estimator;
4. geometric confidence metrics;
5. shape selection with enter/stay thresholds and winner margin;
6. shape hysteresis across frames;
7. cylinder Marker publication using diameter/height dimensions;
8. unit tests with synthetic box and cylinder point clouds.
