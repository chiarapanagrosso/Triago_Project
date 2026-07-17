# Perception Extension Implementation Progress

Target branch: `feature/haption-force-manager`

This file records incremental implementation batches derived from
`PERCEPTION_EXTENSION_ARCHITECTURE.md`. Each batch lists the exact changes,
intentional non-changes, and suggested verification steps.

## Fixed integration constraints

The following constraints apply to every batch unless explicitly revised by the
project owner:

- The established `/filtered_cloud` launch chain is not modified.
- `tabletop_perception_node` continues to subscribe to `/filtered_cloud`.
- The upstream `/throttle_filtering_points/filtered_points` chain remains the
  source that triggers the existing filtered-cloud processing.
- Gazebo ground-truth perception remains available and is not redesigned unless
  a minimal compatibility change becomes strictly necessary.
- Changes are implemented directly on `feature/haption-force-manager`.

---

## Batch 1 — Shared primitive types and geometry conventions

Status: implemented, not yet connected to `tabletop_perception_node` runtime logic.

### Change 1: internal perception data types

File:

- `include/triago_perception/perception_types.hpp`

Added:

- `PrimitiveShape`, whose values match `PerceivedObject.shape_type`;
- `SupportSurfaceFrame`, with an explicit surface pose whose axes are U, V and
  the upward normal;
- `ShapeHypothesis`, containing pose, full dimensions, fit metrics, confidence
  and validity;
- `ClusterObservation`, containing cylinder, box, unknown and selected
  hypotheses for a cluster.

Dimension convention:

- box/unknown: `[length_x, length_y, length_z]`;
- cylinder: `[diameter, diameter, height]`;
- sphere: `[diameter, diameter, diameter]`.

Reason:

This creates the explicit frame-level representation required before the
current monolithic node is split into shape estimators and a shape selector.
Keeping one internal full-dimension convention prevents silent factor-of-two
errors between perception, Marker, CBF and grasp messages.

Commit:

- `daeabd293edca0c36922a9859084974d8006dd29`

### Change 2: common shape-estimator interface

File:

- `include/triago_perception/shape_estimator.hpp`

Added the abstract `ShapeEstimator` interface. Implementations receive an
immutable cluster and a support-surface frame, and return a `ShapeHypothesis`.
An estimator must return `valid=false` when its geometric model does not explain
the cluster.

Reason:

Cylinder, box and unknown estimators can now be implemented and tested
independently without immediately restructuring the working node.

Commit:

- `0aab8cc0575dce7c7c2254729217d1890e837413`

### Change 3: centralized geometry conversions

File:

- `include/triago_perception/geometry_conventions.hpp`

Added:

- `makeStableObjectId(track_id)`, producing `object_<track_id>`;
- finite, positive full-dimension validation;
- conversion from internal dimensions to `PerceivedObject.dimensions`;
- conversion to `visualization_msgs/Marker.scale` convention;
- conversion to `GraspStateUpdate.shape_type` convention;
- conversion to `GraspStateUpdate.shape_dimensions`, including full-to-half
  extent and diameter-to-radius conversion;
- explicit rejection of `UNKNOWN` as a grasp shape.

Reason:

The repository currently uses three different dimension conventions:

1. perception messages use full extents or diameter/height;
2. Marker uses full extents or diameter/height;
3. `GraspStateUpdate` uses half extents or radius/half-length.

The new functions provide one reviewable conversion boundary instead of
repeating those conversions in multiple nodes.

Commit:

- `d45465956e5ca8185295820c059c7baa5ec7d2eb`

### Change 4: geometry-convention unit tests

File:

- `test/test_geometry_conventions.cpp`

Tests cover:

- stable role-independent object ID formatting;
- cylinder diameter/height conversion;
- cylinder radius/half-length grasp conversion;
- box full-to-half extent conversion;
- rejection of `UNKNOWN` as graspable geometry;
- rejection of NaN dimensions.

Commit:

- `52c01b579584f6afd40d974865342eb643a4791f`

### Change 5: build and install wiring

Files:

- `CMakeLists.txt`
- `package.xml`

Changes:

- install public headers;
- expose the include directory to the C++ node;
- add an `ament_cmake_gtest` target for the conversion tests;
- declare `ament_cmake_gtest` as a test dependency.

Commits:

- `3801ffe7bfacec198cb2f29c23ba83b3645ef325`
- `1090d702c1f5184571ee604fc5b105a2099bdf84`

### Change 6: stable-ID message documentation

File:

- `../triago_perception_msgs/msg/PerceivedObject.msg`

The `object_id` example is now `object_17`, and the message explicitly states
that the identifier must not encode semantic role.

This is documentation only. The live node still uses its existing role-prefixed
namespace until a later focused integration batch replaces it with
`makeStableObjectId()`.

Commit:

- `7738ed50a09b488e25baac2bbdd5d62dd3c468bf`

---

## Intentional non-changes in Batch 1

- No launch file was changed.
- No topic name or remapping was changed.
- `/filtered_cloud` was not changed.
- `gazebo_groundtruth_obstacles.py` was not changed.
- `tabletop_perception_node.cpp` runtime behavior was not changed.
- CBF runtime behavior was not changed.
- Grasp runtime behavior was not changed.

This batch is deliberately foundational so that later behavior changes can use
shared, tested conventions.

---

## Suggested tests for Batch 1

Run from the ROS 2 workspace root after checking out
`feature/haption-force-manager`.

### 1. Clean package build

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
rm -rf build/triago_perception build/triago_perception_msgs \
       install/triago_perception install/triago_perception_msgs
colcon build \
  --packages-select triago_perception_msgs triago_perception \
  --symlink-install \
  --cmake-args -DBUILD_TESTING=ON
```

Expected result:

- both packages build successfully;
- public headers are installed under
  `install/triago_perception/include/triago_perception/`;
- no new warnings are emitted from the new headers or test target.

### 2. Unit tests

```bash
source install/setup.bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

Expected result:

- `test_geometry_conventions` passes all tests;
- `colcon test-result` reports zero failures.

The test can also be run directly after building:

```bash
./build/triago_perception/test_geometry_conventions
```

### 3. Header installation smoke test

```bash
test -f install/triago_perception/include/triago_perception/perception_types.hpp
test -f install/triago_perception/include/triago_perception/shape_estimator.hpp
test -f install/triago_perception/include/triago_perception/geometry_conventions.hpp
```

Expected result: all commands exit with status zero.

### 4. RGB-D launch regression

Launch the normal RGB-D simulation configuration used by the project and check:

```bash
ros2 node info /tabletop_perception_node
ros2 topic info /filtered_cloud -v
ros2 topic hz /filtered_cloud
ros2 topic echo /perception/tracked_scene --once
```

Expected result:

- `tabletop_perception_node` still subscribes to `/filtered_cloud`;
- the established upstream publisher chain is unchanged;
- tracked-scene and bounding-box behavior is identical to the pre-batch branch,
  because the new interfaces are not wired into runtime code yet.

### 5. Gazebo ground-truth regression

Launch with the existing ground-truth perception mode and check:

```bash
ros2 topic info /perception/bounding_boxes -v
ros2 topic echo /perception/bounding_boxes --once
```

Expected result:

- `gazebo_groundtruth_obstacles.py` remains the selected publisher;
- cube/cylinder markers are still published using the previous model names;
- no new dependency on `PerceivedScene` has been introduced in ground-truth
  mode.

---

## Next small integration batch

Recommended next changes:

1. include `geometry_conventions.hpp` in `tabletop_perception_node.cpp`;
2. replace role-prefixed track namespaces with `makeStableObjectId()`;
3. require a configurable minimum confirmed-object count before convergence;
4. populate support-surface half extents and measured confidence;
5. add focused tests or a small pure helper for convergence criteria before
   changing the callback.

These changes should remain independent of the `/filtered_cloud` launch chain
and should not require modifying Gazebo ground-truth perception.
