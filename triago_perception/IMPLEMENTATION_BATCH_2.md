# Perception Extension — Implementation Batch 2

Target branch: `feature/haption-force-manager`

This document records the second incremental implementation batch derived from
`PERCEPTION_EXTENSION_ARCHITECTURE.md`. It describes every changed file, the
reason for each change, intentional non-changes, and the tests required before
the batch is considered validated in simulation.

## Fixed integration constraints

The following project constraints remain unchanged:

- `/filtered_cloud` is still the input of `tabletop_perception_node`.
- The chain triggered by `/throttle_filtering_points/filtered_points` is not
  remapped, replaced or duplicated.
- No new publisher was added on `/filtered_cloud`.
- `gazebo_groundtruth_obstacles.py` was not modified.
- The scene contract adapter is started only when
  `perception_source:=rgbd`; Gazebo ground-truth mode skips it.
- Object primitive recognition is not part of this batch. Objects still use
  the current box estimate until the cylinder/box estimator batch.
- The table-footprint estimator is not replaced in this batch. The current
  footprint is exposed correctly, but the observed width overestimation still
  requires a minimum-area rectangle or equivalent boundary-fit improvement.

---

## Change 1 — Simulation watchdog threshold

File:

- `config/tabletop_perception.yaml`

Change:

```yaml
watchdog:
  max_cloud_timeout_s: 4.5
  check_rate_hz: 2.0
```

Reason:

Timestamp measurements on `/filtered_cloud` showed a nominal simulated interval
near 1 second with occasional gaps up to approximately 3.2 simulated seconds.
The previous 3.0-second threshold therefore produced false stale transitions.
The new 4.5-second threshold leaves margin for measured scheduling jitter while
still detecting several missed nominal frames.

The timeout is measured with the node ROS clock. In simulation,
`environment:=simulation` sets `use_sim_time=true`, so the timeout is expressed
in simulated seconds and is not directly scaled by Gazebo wall-clock RTF.

Commit:

- `a2c44873793c5ed14d144b4177c9264eb1088623`

---

## Change 2 — Pure scene-contract policy module

File:

- `triago_perception/scene_contract.py`

Added:

- `stable_object_id(track_id)` producing `object_<track_id>`;
- `TrackedSample`, the minimal object state used for convergence;
- `ConvergenceSettings` and `ConvergenceResult`;
- `ConvergenceGate`, a stateful convergence evaluator;
- `support_surface_confidence`, a conservative observable confidence estimate.

Convergence behavior:

- requires a configurable minimum number of confirmed objects;
- rejects stale scenes;
- rejects confirmed objects below the confidence threshold;
- requires the same confirmed track-ID set across stable frames;
- checks position and dimension drift;
- increments `scene_version` only when entering a new converged epoch;
- clears temporal history after stale or incomplete scenes.

Reason:

The previous implementation could converge with zero confirmed objects because
"all confirmed objects are confident" is vacuously true for an empty set. The
policy is kept free of ROS imports so it can be tested without Gazebo or rclpy.

Commit:

- `64deb8941a0f509e8bbab4d57f7844e68c514699`

---

## Change 3 — RGB-D scene contract adapter

File:

- `scripts/scene_contract_adapter.py`

The adapter subscribes to:

```text
/perception/internal/tracked_scene
/perception/internal/bounding_boxes
/perception/scene_stale
```

and publishes the canonical downstream topics:

```text
/perception/tracked_scene
/perception/world_snapshot
/perception/bounding_boxes
```

Added behavior:

1. Every `PerceivedObject.object_id` becomes `object_<track_id>`.
2. Legacy RGB-D Marker namespaces `target_<id>` and `obstacle_<id>` become
   `object_<id>` for both ADD and DELETE actions.
3. `PerceivedObject.role` remains the semantic role and is not encoded in the
   permanent identifier.
4. The table Marker supplies the support-surface orientation and U/V
   half-extents.
5. Surface confidence is no longer unconditionally 1.0. The initial adapter
   estimate combines normal alignment, valid footprint size and temporal
   footprint stability.
6. Canonical convergence uses `ConvergenceGate`.
7. The canonical world snapshot is reliable and transient-local.
8. A stale watchdog transition immediately republishes the last canonical scene
   with `stale=true` and `converged=false`.

Reason for using an adapter:

The current C++ node is a large monolithic implementation. The architecture
plan already calls for separate `scene_builder` and `marker_adapter`
responsibilities. Routing only scene/Marker output through this adapter avoids a
high-risk rewrite of working point-cloud preprocessing while establishing the
new downstream contract in a small, testable component.

Commit:

- `28243db009cde839733087972525ee5b6c95bcb0`

---

## Change 4 — Complete support-surface message orientation

File:

- `../triago_perception_msgs/msg/SupportSurface.msg`

Added:

```text
geometry_msgs/Quaternion orientation
```

Convention:

- local X = support-surface U axis;
- local Y = support-surface V axis;
- local Z = upward normal.

This makes `half_extent_u` and `half_extent_v` usable by external consumers.

Commit:

- `3fca278e660400935f0f2cd8933cac5a4ed5c5d1`

---

## Change 5 — RGB-D launch routing

File:

- `launch/perception.launch.py`

In RGB-D mode, only these outputs from `tabletop_perception_node` are remapped:

```text
perception/bounding_boxes -> /perception/internal/bounding_boxes
perception/tracked_scene  -> /perception/internal/tracked_scene
perception/world_snapshot -> /perception/internal/world_snapshot
```

`scene_contract_adapter.py` then publishes the canonical equivalents.

The following are deliberately not remapped or changed:

- `/filtered_cloud`;
- `/perception/table_cloud`;
- `/perception/objects_cloud`;
- `/perception/table_pose`;
- `/perception/target_pose`;
- `/perception/scene_stale`.

When `perception_source` is `gazebo_groundtruth` or `none`, the launch function
returns before creating either RGB-D node. This preserves the existing Gazebo
source.

Commit:

- `2d1c144ca171028559b2667a90a2c09d29608f57`

---

## Change 6 — Adapter configuration

File:

- `config/tabletop_perception.yaml`

Added a `scene_contract_adapter` parameter section containing internal/canonical
topic names and convergence policy parameters.

Default:

```yaml
convergence:
  min_confirmed_objects: 1
  min_object_confidence: 0.60
  max_position_drift_m: 0.01
  max_dimension_drift_m: 0.01
  stable_frames_required: 5
```

For the fixed handover scene, set `min_confirmed_objects: 5` to require all
three boxes and both cylinders to be confirmed before publishing a snapshot.
Keep the default at 1 when object count is not known in advance.

Commit:

- `cc7f8e4814cd3ba804331468d4aceeeed73764dc`

---

## Change 7 — Unit tests

File:

- `test/test_scene_contract.py`

Tests cover:

- stable object-ID formatting;
- prevention of empty-scene convergence;
- required stable-frame count;
- stale-scene reset;
- position-drift reset;
- configurable minimum confirmed-object count;
- non-constant support-surface confidence.

Local dependency-free result during implementation:

```text
7 passed
```

Commit:

- `fc41bd1b7f73ddbe48d453f52dea0818600e2f1c`

---

## Change 8 — Build and package wiring

Files:

- `CMakeLists.txt`
- `package.xml`

Added:

- installation of `scene_contract_adapter.py`;
- `ament_cmake_pytest` discovery;
- `test_scene_contract` pytest target;
- the corresponding package test dependency.

Commits:

- `713a4753f6e279729ad0d378dc57c925acebe8ec`
- `812816940174280bd2e584962e0348a7970c2287`

---

## Change 9 — Diagnostics compatibility

File:

- `scripts/perception_diagnostics_plotter.py`

The tracking panel now accepts:

- canonical `object_<id>` Marker namespaces;
- legacy `target_<id>` and `obstacle_<id>` namespaces.

For canonical RGB-D markers, the existing marker colors are used only for the
diagnostic target/obstacle count. The permanent ID remains role-independent.

Commit:

- `d9ea26befb93e9040d2609ef73d0d7d34c6c1997`

---

# Required validation

Run all commands after checking out `feature/haption-force-manager`.

## 1. Clean build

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
- `SupportSurface` contains `orientation`;
- `scene_contract_adapter.py` is installed under
  `install/triago_perception/lib/triago_perception/`.

## 2. Unit tests

```bash
source install/setup.bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

Expected:

- `test_geometry_conventions` passes;
- `test_scene_contract` passes;
- zero failures are reported.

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

Expected nodes:

```bash
ros2 node list | grep -E 'tabletop_perception|scene_contract_adapter'
```

```text
/tabletop_perception_node
/scene_contract_adapter
```

## 4. Verify internal/canonical topic ownership

```bash
ros2 topic info /perception/internal/bounding_boxes -v
ros2 topic info /perception/bounding_boxes -v
ros2 topic info /perception/internal/tracked_scene -v
ros2 topic info /perception/tracked_scene -v
```

Expected:

- internal bounding boxes: publisher `tabletop_perception_node`, subscriber
  `scene_contract_adapter`;
- canonical bounding boxes: publisher `scene_contract_adapter`, subscriber CBF;
- internal tracked scene: publisher `tabletop_perception_node`, subscriber
  `scene_contract_adapter`;
- canonical tracked scene: publisher `scene_contract_adapter`;
- exactly one publisher exists on canonical `/perception/bounding_boxes`.

## 5. Verify stable IDs

```bash
ros2 topic echo /perception/tracked_scene --once --field objects
```

Expected object fields:

```text
object_id: object_10
track_id: 10
role: 1 or 2
```

The same ID must not change when role changes.

```bash
ros2 topic echo /perception/bounding_boxes --once
```

Expected object Marker namespaces:

```text
ns: object_10
ns: object_11
```

The table Marker remains `table_bbox`.

## 6. Verify support-surface metadata

```bash
ros2 topic echo /perception/tracked_scene --once --field surfaces
```

Expected:

- `orientation.w` is nonzero for the table basis quaternion;
- `half_extent_u > 0`;
- `half_extent_v > 0`;
- `confidence` is within `[0, 1]` and is not an unconditional hard-coded value.

This test verifies message completeness, not footprint accuracy. Compare the
Marker against Gazebo geometry separately; the minimum-area footprint estimator
is still pending.

## 7. Verify convergence policy

Monitor:

```bash
ros2 topic echo /perception/tracked_scene \
  --field converged
```

Then:

```bash
ros2 topic echo /perception/world_snapshot \
  --once \
  --qos-durability transient_local \
  --qos-reliability reliable
```

For the handover-scene count test, change:

```yaml
scene_contract_adapter:
  ros__parameters:
    convergence:
      min_confirmed_objects: 5
```

restart perception, and verify that no canonical snapshot is published until
five objects are confirmed and stable.

## 8. Verify watchdog behavior

```bash
ros2 param get /tabletop_perception_node watchdog.max_cloud_timeout_s
ros2 topic echo /perception/scene_stale
```

Expected parameter:

```text
Double value is: 4.5
```

With the measured 1.1–3.2 simulated-second intervals, stale should normally stay
false. Pause or stop the upstream cloud publisher and verify that stale becomes
true after approximately 4.5 simulated seconds.

## 9. Verify diagnostics

```bash
ros2 run triago_perception perception_diagnostics_plotter.py
ros2 run triago_perception perception_convergence_plotter.py
```

Expected:

- tracked-object counts remain nonzero with `object_<id>` namespaces;
- canonical scene confidence/lifecycle plots update;
- marker DELETE churn remains near zero in a stationary scene.

## 10. Gazebo ground-truth regression

Start simulation with its default ground-truth publisher and do not start RGB-D
perception, or launch perception with `perception_source:=gazebo_groundtruth`.

Verify:

```bash
ros2 node list | grep scene_contract_adapter
ros2 topic info /perception/bounding_boxes -v
```

Expected:

- `scene_contract_adapter` is absent;
- `gazebo_groundtruth_obstacles` remains the canonical MarkerArray publisher;
- ground-truth marker namespaces and geometry remain unchanged.

---

# Remaining work after Batch 2

1. Implement upright-cylinder estimation and box estimation.
2. Add confidence-based shape selection with hysteresis.
3. Publish cylinder Marker types and dimensions for the two cylinders.
4. Replace the current table U/V footprint rectangle with a minimum-area
   rectangle or equivalent edge-aware fit.
5. Connect perceived-scene objects to the grasp module in RGB-D mode.
6. Preserve the exact end-effector-to-object transform during attach/handover.
