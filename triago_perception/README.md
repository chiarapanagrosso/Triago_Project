# triago_perception

Builds the scene the robot works in: the table, and the objects on and
around it, with their poses, sizes and shapes (box or cylinder). It publishes
the scene in two forms:
- `/perception/bounding_boxes`: collision geometry for the CBF
  (`triago_cbf_constructor`);
- `/perception/tracked_scene` and `/perception/world_snapshot`: a typed
  scene (`triago_perception_msgs/PerceivedScene`) for the grasp module and
  the ProDMP reference generator.

There are two sources, and exactly one may run at a time:

- **Gazebo ground truth** (`gazebo_groundtruth_obstacles.py`). The simulation
  default: it reads the primitives of the world SDF and their live poses.
- **RGB-D pipeline.** A geometric pipeline on the head camera's point cloud,
  with no learned model. An optional explorer moves the head once to a
  close, elevated view of the table, waits for a stable estimate and
  freezes it.

```text
/<camera>/depth/color/points ─ throttle ─> /throttle_filtering_points/filtered_points
                                                   │  (TRIAGo filtering module)
                                                   v
                                            /filtered_cloud
                                                   │
                                   tabletop_perception_node   table plane, clusters, OBBs, tracks
                                                   │  /perception/objects_cloud
                                                   │  /perception/internal/{bounding_boxes,tracked_scene}
                                                   v
                                      primitive_classifier.py   BOX / CYLINDER / UNKNOWN
                                                   │  /perception/bounding_boxes  ──> CBF
                                                   │  /perception/tracked_scene
                                                   v
                                         world_explorer.py   close view, convergence, snapshot
                                                   │  /qp/head_tracking/target  ──> triago_qp_controller
                                                   └  /perception/world_snapshot (+ _markers)
```

The explorer never commands the head joints. It publishes a desired camera
pose, and the QP in `triago_qp_controller` moves the head, under the same
joint limits and collision constraints as the arms.

## Run it

**Simulation, ground truth** (default). `triago_qp_controller`'s
`simulation.launch.py` starts `gazebo_groundtruth_obstacles.py`; nothing else
is needed.

**Simulation, RGB-D.** Switch the ground truth off, then start the pipeline
with the explorer:

```bash
ros2 launch triago_qp_controller simulation.launch.py start_groundtruth_obstacles:=false
ros2 launch triago_perception world_exploration.launch.py environment:=simulation expected_objects:=3
```

**Robot.** After the QP and the camera are running:

```bash
ros2 launch triago_perception world_exploration.launch.py environment:=real expected_objects:=3
```

To run the RGB-D pipeline without moving the head, use
`perception.launch.py` with the same `environment`.

| Launch | Argument | Default | Purpose |
| --- | --- | --- | --- |
| both | `environment` | `simulation` | `simulation` or `real`. Selects the QP config whose camera, frame and head-joint names are reused, and `use_sim_time`. |
| both | `publish_camera_tf` | `false` | On the robot, publish the camera mount transform from the QP config (`camera_mount_*`). In simulation a fixed link-to-optical transform is always published. |
| `world_exploration` | `expected_objects` | `2` | Number of objects the close view is centred on, and the minimum number in the frozen world. |
| `perception` | `throttle_rate` | `10.0` | Maximum rate [Hz] of the cloud fed to the filtering module. |
| `perception` | `perception_source` | `rgbd` | `rgbd` starts the pipeline; `gazebo_groundtruth` or `none` start nothing, for when another node owns the topics. |

**Dashboards.** Two optional matplotlib windows: the shape classifier and the
exploration (planned vs. actual view, QP error, convergence).

```bash
ros2 launch triago_perception perception_debug.launch.py   # shape:=false or exploration:=false to drop one
```

They only plot; run them next to the pipeline. Without a display they write
PNG files to `/tmp/triago_perception_debug` (or `$TRIAGO_PERCEPTION_DEBUG_DIR`).

## Nodes and interfaces

### `tabletop_perception_node` (C++)

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `/filtered_cloud` | `sensor_msgs/PointCloud2` | Camera cloud after the filtering module. |
| in | `/perception/integration_enabled` | `std_msgs/Bool` | From the explorer: false while the camera moves. |
| out | `/perception/table_cloud` | `sensor_msgs/PointCloud2` | Points of the selected table plane. |
| out | `/perception/objects_cloud` | `sensor_msgs/PointCloud2` | Points of the object clusters. |
| out | `/perception/internal/bounding_boxes` | `visualization_msgs/MarkerArray` | Table and object OBBs, before classification. |
| out | `/perception/internal/tracked_scene` | `triago_perception_msgs/PerceivedScene` | Table and object tracks, same stamp as the boxes. |

### `primitive_classifier.py`

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | the three detector outputs above | | Matched by exact timestamp. |
| out | `/perception/bounding_boxes` | `visualization_msgs/MarkerArray` | Collision geometry for the CBF: boxes and cylinders. |
| out | `/perception/tracked_scene` | `triago_perception_msgs/PerceivedScene` | Live scene with shape types. |
| out | `/perception/shape_debug` | `std_msgs/String` | JSON for the shape dashboard. |

It warns if more than one node publishes `/perception/bounding_boxes`.

### `world_explorer.py`

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `/perception/tracked_scene` | `PerceivedScene` | Classified scene. |
| in | `/<camera>/color/camera_info` | `sensor_msgs/CameraInfo` | Field of view for the close-view distance. |
| in | `/joint_states` | `sensor_msgs/JointState` | Head velocity, to know when the head is still (robot only). |
| in | TF world → camera optical frame | | Actual camera pose. |
| in | `/qp_debug/head_tracking`, `/arm_head_joint_space_controller_vel/joint_velocity_cmd` | `std_msgs/Float64MultiArray` | QP head diagnostics, for the dashboard. |
| out | `/qp/head_tracking/target` | `geometry_msgs/PoseStamped` | Desired camera optical pose. |
| out | `/perception/head_control_owner` | `std_msgs/String` | `EXPLORING` or `QP`, every tick. |
| out | `/perception/world_state` | `std_msgs/String` | Current state (table below). |
| out | `/perception/integration_enabled` | `std_msgs/Bool` | Lets the detector integrate only while the head is settled. |
| out | `/perception/world_snapshot`, `/perception/world_snapshot_markers` | `PerceivedScene`, `MarkerArray` | The frozen world, transient local. |
| out | `/perception/world_exploration_debug` | `std_msgs/String` | JSON for the exploration dashboard. |

### `gazebo_groundtruth_obstacles.py`

| | Topic | Type | Notes |
| --- | --- | --- | --- |
| in | `/model_states` | `gazebo_msgs/ModelStates` | Live poses, including the robot's. |
| out | `/perception/bounding_boxes` | `visualization_msgs/MarkerArray` | Collision geometry for the CBF. |
| out | `/perception/tracked_scene` | `PerceivedScene` | The scene, at `publish_rate_hz`. |
| out | `/perception/world_snapshot`, `/perception/world_snapshot_markers` | `PerceivedScene`, `MarkerArray` | Same scene, transient local. |

All poses are in `base_footprint`.

## Configuration

- **`config/tabletop_perception.yaml`:** the RGB-D pipeline, one section per
  node:
  - `tabletop_perception_node`: range and workspace crop, voxel and outlier
    filters, plane search and scoring, object height band, clustering, OBB
    fit, tracking, cloud watchdog, integration-gate lease;
  - `primitive_classifier`: fit, decision thresholds and hysteresis
    (`selection.*`), synchronization cache;
  - `world_explorer`: reach tolerances and timeouts, head-stillness gate,
    table-belief filter, close-view geometry (`close_inspect_*`), confidence
    gates, convergence (`required_stable_fused_updates`,
    `max_fused_*_drift_*`), and the looser `degraded_*` gates.

  The launch files override only the frame, topic and joint names (taken
  from the QP config) and `expected_objects`.
- **`config/groundtruth_obstacles.yaml`:** the ground-truth node. The world
  SDF path is set by `simulation.launch.py` from `world_name`.

## How it works

**Detector** (`tabletop_perception_node`). On each cloud:
1. transform to `base_footprint`, crop by range and workspace, voxel-filter
   and remove outliers;
2. find up to `plane.max_candidates` near-horizontal planes with RANSAC and
   keep the best one. The score combines normal alignment, size, height,
   distance from the robot and agreement with the previous frame;
3. keep the points above the table (inside its footprint, within a height
   band) and below it, and cluster them;
4. fit an oriented box to each cluster: on-table clusters are *graspable*,
   below-table ones *obstacles*;
5. match clusters to existing tracks (nearest predicted position, gated),
   smooth pose and size, and confirm a track after `confirmation_hits`
   frames.

While `/perception/integration_enabled` is false, clouds are ignored, so a
moving camera never blurs the estimate. If that topic stops arriving for
`integration_gate_lease_s`, the detector integrates again.

**Classifier** (`primitive_classifier.py`, scoring in
`triago_perception/primitive_shapes.py`). For each graspable track, it
scores a box and an upright cylinder against the track's points. It uses two
cues: the side points at mid height, and the outline of the top band. A
shape is committed only above `min_confidence`, with a margin over the other
shape, after a few agreeing frames. UNKNOWN evidence clears it again. The
classification never moves the tracked box. A box keeps the tracked
dimensions. A cylinder gets a diameter equal to the box's longer side and at
least the box's height.

**Explorer** (`world_explorer.py`, geometry in
`triago_perception/table_explorer.py`, QP interface in
`triago_perception/head_motion_manager.py`):

| State | Head owner | Detector integrates |
| --- | --- | --- |
| `WAITING_FOR_TABLE_BELIEF` | `EXPLORING` | while the head is still |
| `WAITING_FOR_QP`, `MOVING_TO_VIEW` | `EXPLORING` | no |
| `SETTLING_AT_VIEW` | `EXPLORING` | while the head is still |
| `FREEZING`, `RETURNING_HOME`, `ERROR_RETURNING_HOME` | `EXPLORING` | no |
| `FROZEN` | `QP` | no |
| `ERROR` | `QP` | only if the head got back to its initial pose |

1. From the initial view, it waits for a stable table and for
   `expected_objects` confirmed graspable objects. Shapes are not needed
   yet.
2. It plans one elevated view, aimed at the centre of those objects. The
   distance comes from the camera's field of view.
3. It sends the view to the QP and waits until the camera is within
   tolerance and still.
4. It fuses the settled scenes. Once `required_stable_fused_updates`
   consecutive scenes agree within the drift limits, with known shapes, it
   publishes the snapshot.
5. It returns the camera to its initial pose and hands the head back to the
   QP (`FROZEN`).

If the view cannot be reached (timeout, or the error stops shrinking), the
explorer holds the current camera pose instead. It then converges with the
`degraded_*` gates. On an error, it tries to return the head home first.

The QP follows the camera target only while `/perception/head_control_owner`
is `EXPLORING` and the target is fresh. If the explorer dies, both the QP and
the detector fall back to normal operation on their own.

**Ground truth** (`gazebo_groundtruth_obstacles.py`). For every model of the
world SDF whose first link has a box, cylinder or sphere collision, it
publishes that primitive at the model's live pose, in the robot's frame.
Static models are obstacles; the others are graspable.

## Dependencies outside rosdep

- The RGB-D pipeline needs TRIAGo's point-cloud filtering module (PAL
  software, not in this workspace). It turns
  `/throttle_filtering_points/filtered_points` into `/filtered_cloud`.
- `triago_qp_controller` must be installed: the launch files read its
  `qp_controller_sim.yaml` / `qp_controller_real.yaml`.
