# Perception Extension — Object OBB Geometry Correction

Target branch: `feature/haption-force-manager`

## 1. Problem confirmed from simulation

Tracks 15 and 16 were present at every perception stage and received enough shape
points, but their incoming oriented bounding boxes did not fully enclose the object
cloud:

- one OBB had a misplaced horizontal orientation;
- another OBB underestimated width and length;
- the shape classifier then compared the points with incorrect reference faces and
  dimensions, producing `SHAPE_UNKNOWN`.

This is an upstream geometry problem, not a missing-track problem and not primarily a
shape-confidence threshold problem.

## 2. Root cause in the legacy C++ tracker

The C++ tracker computes every cluster OBB with horizontal PCA and percentile-trimmed
extents. It then updates tracking state in three independent operations:

1. dimensions are exponentially averaged;
2. the new orientation axes may be swapped to keep the longest dimension on X;
3. for near-square objects, yaw is declared unobservable and the previous orientation
   is retained.

Two geometry-contract failures can result:

- orientation axes can be swapped without applying the same permutation to the
  dimensions;
- near-square PCA axes can rotate between observations while dimensions continue to
  be averaged, even though the published orientation remains frozen.

Consequently, the published orientation and dimensions may no longer describe the
same local coordinate frame. Percentile trimming and EMA can additionally make the
box smaller than the visible cloud.

## 3. Runtime correction

The public `object_shape_adapter.py` executable now repairs invalid target OBBs before
primitive classification.

For each target track:

1. object-cloud points are assigned to the nearest tracked center;
2. assignment does not use the potentially incorrect OBB orientation or dimensions;
3. the current OBB containment ratio is measured;
4. correction runs only when enough points exist and containment is below the gate;
5. a minimum-area upright rectangle orientation is fitted from the visible cloud;
6. the visible cloud and all eight previous OBB corners are projected into that new
   frame;
7. the final extents enclose both sets plus a small outward margin;
8. the corrected marker pose/dimensions and `PerceivedObject` geometry are passed to
   the unchanged primitive classifier.

The previous OBB corners affect only final extents, not orientation estimation. This
prevents a bad prior orientation from biasing the corrected axes while preserving all
previously published collision volume.

## 4. Default parameters

The runtime wrapper declares these defaults:

```yaml
geometry_correction:
  enabled: true
  association_max_distance_m: 0.12
  min_points: 40
  outward_margin_m: 0.002
  trigger_containment_ratio: 0.985
```

Meaning:

- points farther than 12 cm from every target center are ignored by geometry repair;
- at least 40 assigned points are required;
- correction adds 2 mm on every side;
- an OBB is repaired when it contains less than 98.5% of its assigned points.

Already-correct targets are not refitted.

## 5. New diagnostics

Every `/perception/shape_debug` track record now also contains:

```text
geometry_assigned_points
geometry_pre_containment
geometry_post_containment
geometry_corrected
geometry_corrected_dimensions
```

Expected behavior for the two problematic tracks:

```json
{
  "track_id": 15,
  "geometry_pre_containment": 0.70,
  "geometry_post_containment": 1.0,
  "geometry_corrected": true,
  "geometry_corrected_dimensions": [0.06, 0.06, 0.07]
}
```

The exact values depend on the current point cloud. The important acceptance criteria
are:

- `geometry_post_containment` is approximately `1.0`;
- the RViz marker encloses the visible points;
- primitive scoring uses the corrected reference dimensions;
- good tracks with `geometry_pre_containment >= 0.985` report
  `geometry_corrected: false`.

## 6. Tests

New pure test target:

```text
test_object_geometry
```

It verifies:

- nearest-center association does not depend on a bad OBB;
- a rotated cloud overrides a wrong prior orientation;
- all visible points are enclosed;
- all previous OBB corners remain enclosed;
- previous collision volume cannot shrink;
- equivalent axis representations follow temporal orientation history;
- underfit boxes produce a low containment ratio.

## 7. Build

```bash
cd ~/YOUR_WORKSPACE/src/Triago_Project
git checkout feature/haption-force-manager
git pull

cd ~/YOUR_WORKSPACE
source /opt/ros/$ROS_DISTRO/setup.bash

rm -rf build/triago_perception install/triago_perception

colcon build \
  --packages-select triago_perception \
  --symlink-install \
  --cmake-args -DBUILD_TESTING=ON

source install/setup.bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

## 8. Simulation validation

Capture diagnostics:

```bash
timeout 45s ros2 topic echo \
  /perception/shape_debug \
  --field data \
  > /tmp/triago_shape_geometry_debug.txt
```

Inspect tracks 15 and 16:

```bash
grep -o '{[^{}]*"track_id":15[^{}]*}' \
  /tmp/triago_shape_geometry_debug.txt | tail -5

grep -o '{[^{}]*"track_id":16[^{}]*}' \
  /tmp/triago_shape_geometry_debug.txt | tail -5
```

Also inspect the parameters:

```bash
ros2 param get /object_shape_adapter geometry_correction.enabled
ros2 param get /object_shape_adapter geometry_correction.trigger_containment_ratio
ros2 param get /object_shape_adapter geometry_correction.outward_margin_m
```

Expected:

```text
Boolean value is: True
Double value is: 0.985
Double value is: 0.002
```

## 9. Scope

This correction does not change:

- `/filtered_cloud` or upstream filtering;
- table connected-component selection;
- shape confidence thresholds;
- shape hysteresis;
- Gazebo ground-truth mode;
- brown under-table obstacle handling;
- CBF marker consumption.

It repairs target OBB geometry immediately before primitive classification and
canonical publication.
