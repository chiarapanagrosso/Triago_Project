# Perception Extension — Batch 3 Correction

Target branch: `feature/haption-force-manager`

This correction addresses a limitation discovered during simulation validation of
Batch 3: the support-plane RANSAC output can contain points from two physically
disconnected tables when both tabletops are coplanar. A convex hull and a
minimum-area rectangle fitted to all those points necessarily bridge the empty
space between the tables and produce an oversized footprint.

## Fixed integration constraints

The correction preserves the existing project constraints:

- `/filtered_cloud` remains the input of `tabletop_perception_node`.
- `/throttle_filtering_points/filtered_points` and the established upstream
  processing chain are unchanged.
- No new publisher or subscriber was added on `/filtered_cloud`.
- `gazebo_groundtruth_obstacles.py` is unchanged.
- The correction runs only when `perception_source:=rgbd`.
- Support-plane RANSAC, raw table-inlier extraction, clustering and tracking
  remain in the existing C++ node.
- Shape classification is still outside Batch 3; object primitives remain the
  current box representation until the following batch.

## Root cause

RANSAC estimates a mathematical plane, not one connected physical surface. Two
separate tables can satisfy the same plane equation when their heights and
normals are similar. The raw `/perception/table_cloud` can therefore look like:

```text
main table points                  neighbouring table points
##################                 ############
                  < empty gap >
```

The original Batch 3 algorithm then performed:

```text
all coplanar points -> one convex hull -> one minimum-area rectangle
```

A convex hull connects the outer boundary of both patches and ignores the empty
gap, so the resulting rectangle is oversized even though its orientation is
correct.

## Corrected runtime policy

The corrected RGB-D path performs:

```text
/perception/table_cloud
        |
        v
project points into support-plane U/V coordinates
        |
        v
radius-connected components in 2D
        |
        +--> reject components below point-count/area gates
        |
        +--> first frame: choose largest valid component
        |
        +--> following frames: choose nearest component to previous center
        |
        v
fit robust minimum-area rectangle to selected component only
        |
        +--> /perception/selected_table_cloud
        +--> /perception/table_pose
        +--> /perception/internal/bounding_boxes
```

The canonical scene adapter then removes only `ROLE_GRASPABLE` objects outside
the selected table footprint before convergence and snapshot publication.
`ROLE_OBSTACLE` objects are retained regardless of table association because
below-table geometry remains safety-relevant to the CBF.

## Change 1 — Pure connected-component selector

File:

- `triago_perception/table_components.py`

Added:

- deterministic radius-connected components in 2D using a uniform grid;
- point-count and minimum-area component gates;
- initial largest-valid-component selection;
- temporal nearest-component selection with a maximum center jump;
- point-in-oriented-footprint testing used by marker and scene association.

The helper has no ROS dependencies and can be tested with synthetic point sets.

Commit:

- `b20ab049124e1b249413702e5323d05eea9cd7a6`

## Change 2 — Component-selection tests

File:

- `test/test_table_components.py`

Tests cover:

- splitting two coplanar rectangles separated by a wide gap;
- selecting the largest valid component on initialization;
- retaining the previous component through temporal continuity;
- rejecting tiny coplanar patches;
- confirming selected points do not include the neighbouring table;
- oriented-footprint membership with an association margin.

Dependency-light validation performed during implementation:

```text
5 passed
```

Commit:

- `4f6cb42a452d33d43a1b289ea5c67fb8a64bf0b1`

## Change 3 — Corrected table footprint adapter

File:

- `scripts/table_footprint_adapter.py`

New behavior:

1. Decodes the existing `/perception/table_cloud`.
2. Projects points using `/perception/internal/table_pose`.
3. Selects one connected physical tabletop.
4. Fits the minimum-area rectangle only to that component.
5. Publishes the selected inlier component on
   `/perception/selected_table_cloud` for RViz diagnosis.
6. Rewrites only the `table_bbox` marker geometry.
7. Removes legacy `target_<id>` ADD markers outside the selected footprint.
8. Keeps `obstacle_<id>` markers unchanged.
9. Emits explicit DELETE markers for targets that were previously published but
   are no longer associated with the selected table.
10. Uses the last valid footprint to keep fallback-frame association consistent.

Fallback behavior is intentionally conservative: synchronization or fitting
failures do not suppress the MarkerArray.

Commit:

- `72929f85b1ff65d37310389c00387e6e0a2892f1`

## Change 4 — Canonical scene association

File:

- `scripts/scene_contract_adapter.py`

New behavior:

- caches the corrected selected-table marker;
- removes `ROLE_GRASPABLE` objects outside the selected footprint;
- retains all non-graspable obstacles;
- applies filtering before convergence evaluation;
- prevents neighbouring-table objects from contributing to
  `min_confirmed_objects`;
- prevents those objects from entering `/perception/world_snapshot`;
- replaces the old cross-table surface centroid and height with the selected
  component marker center;
- continues using stable role-independent object IDs.

Commit:

- `f6c5adb3fd0106814998eb90f71534ee2e6ffd08`

## Change 5 — Configuration

File:

- `config/tabletop_perception.yaml`

Default correction parameters:

```yaml
table_footprint_adapter:
  ros__parameters:
    component_selection:
      enabled: true
      cluster_tolerance_m: 0.05
      min_points: 100
      min_area_m2: 0.08
      max_center_jump_m: 0.35

    association:
      filter_graspable_markers: true
      footprint_margin_m: 0.03

    output:
      selected_table_cloud_topic: /perception/selected_table_cloud

scene_contract_adapter:
  ros__parameters:
    association:
      filter_graspables_outside_surface: true
      footprint_margin_m: 0.03
```

Parameter interpretation:

- `cluster_tolerance_m` must be larger than normal table-cloud point spacing but
  smaller than the gap between physical tables;
- `min_points` and `min_area_m2` reject noise and small coplanar patches;
- `max_center_jump_m` prevents the selected table from switching to another
  valid component between frames;
- `footprint_margin_m` allows object centers slightly beyond the fitted edge due
  to perception noise.

Commit:

- `da0c26cd225cb3cbe2f513206425b94d6c09ffb9`

## Change 6 — Build/test registration

File:

- `CMakeLists.txt`

Added the `test_table_components` pytest target. The existing Python package
installation automatically installs `table_components.py`.

Commit:

- `43f0f62e674dbd01eaf243de4b845c93b81b9de0`

# Required validation

## 1. Clean build and tests

```bash
cd ~/YOUR_WORKSPACE/src/Triago_Project
git checkout feature/haption-force-manager
git pull

cd ~/YOUR_WORKSPACE
source /opt/ros/$ROS_DISTRO/setup.bash

rm -rf build/triago_perception install/triago_perception

colcon build \
  --packages-select triago_perception_msgs triago_perception \
  --symlink-install \
  --cmake-args -DBUILD_TESTING=ON

source install/setup.bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

Expected Python test targets include:

```text
test_scene_contract
test_table_footprint
test_table_components
```

## 2. Start RGB-D simulation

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

Expected RGB-D nodes:

```text
/tabletop_perception_node
/table_footprint_adapter
/scene_contract_adapter
```

## 3. Diagnose component separation in RViz

Use fixed frame `base_footprint` and display:

```text
PointCloud2  /perception/table_cloud
PointCloud2  /perception/selected_table_cloud
MarkerArray  /perception/internal/raw_bounding_boxes
MarkerArray  /perception/bounding_boxes
```

Expected:

- `/perception/table_cloud` may still contain both coplanar tables;
- `/perception/selected_table_cloud` contains only the main table;
- the canonical `table_bbox` encloses only the selected cloud;
- the empty gap and neighbouring table do not enlarge the rectangle.

## 4. Verify component and output rates

```bash
ros2 topic hz /perception/table_cloud --window 30
ros2 topic hz /perception/selected_table_cloud --window 30
ros2 topic hz /perception/internal/bounding_boxes --window 30
ros2 topic hz /perception/bounding_boxes --window 30
```

The rates should remain approximately equal. A missing selected-cloud stream
indicates component selection or synchronization fallback.

## 5. Verify object association

Compare raw and canonical scenes:

```bash
ros2 topic echo /perception/internal/tracked_scene --once --field objects
ros2 topic echo /perception/tracked_scene --once --field objects
```

Expected:

- raw internal tracks may still include objects from the neighbouring table;
- canonical objects include graspables only from the selected table;
- below-table obstacles remain present;
- convergence counts only canonical selected-table objects.

Compare markers:

```bash
ros2 topic echo /perception/internal/raw_bounding_boxes --once
ros2 topic echo /perception/bounding_boxes --once
```

Targets outside the selected table should be absent from canonical ADD markers.
When a previously published target leaves the selected component, a DELETE marker
must be emitted.

## 6. Parameter tuning

If one physical table is fragmented into several components, increase:

```yaml
component_selection:
  cluster_tolerance_m: 0.06
```

If two tables are still merged, decrease it, for example:

```yaml
component_selection:
  cluster_tolerance_m: 0.03
```

The tolerance should remain clearly below the measured inter-table gap.

If the wrong table is selected on the first frame, the default policy is choosing
the component with the most points. That initial policy can later be extended
with an expected table-center parameter if the scene contains a larger but
irrelevant coplanar surface.

# Remaining boundary

The monolithic C++ node still performs raw clustering before this correction and
can therefore maintain internal tracks for the neighbouring table. Those tracks
are deliberately filtered at the canonical marker/scene boundary in this batch,
which is the interface consumed by CBF, convergence and future perception-driven
grasp planning.

Moving connected-component selection into the C++ point-extraction stage would
reduce unnecessary internal clustering work, but it is not required for correct
canonical behavior and would be a higher-risk rewrite of the working monolithic
pipeline.
