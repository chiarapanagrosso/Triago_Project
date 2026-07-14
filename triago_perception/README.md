# triago_perception

Generalized geometric perception package for the bimanual TIAGo teleoperation stack.  
Builds a reliable representation of the external workspace from RGB-D point clouds, provides consistent object identities to the CBF and grasping systems, and produces confidence/uncertainty information suitable for safety-critical collision avoidance.

## Architecture

```
/filtered_cloud (PointCloud2, ~1-2 Hz)
        │
        ▼
┌─────────────────────────────────────────────────────────┐
│            tabletop_perception_node (C++)                │
│                                                         │
│  Preprocessing pipeline (Phase 2)                       │
│    NaN/Inf removal → range filter → workspace crop      │
│    → voxel downsample → statistical outlier removal     │
│                                                         │
│  Support-surface detection (Phase 2)                    │
│    Multi-candidate RANSAC, gated + scored, robust       │
│    footprint, plane-equation table height               │
│                                                         │
│  Above-plane object filtering (Phase 2)                 │
│    Signed distance to plane, height band, footprint     │
│    polygon → on-table / below-table / unassociated      │
│                                                         │
│  Euclidean clustering + robust OBB (Phase 2)            │
│    Percentile-trimmed extents, Z-aligned PCA            │
│                                                         │
│  Temporal tracker (Phase 3)                             │
│    One-to-one greedy sorted assignment, constant-       │
│    velocity prediction, EMA-filtered dimensions,        │
│    orientation stabilization, lifecycle states,          │
│    per-object confidence                                │
│                                                         │
│  Trusted scene interface (Phase 4)                      │
│    PerceivedScene/PerceivedObject messages,              │
│    convergence monitor, world_snapshot, rescan service   │
│                                                         │
└──────────┬──────────┬──────────┬──────────┬─────────────┘
           │          │          │          │
           ▼          ▼          ▼          ▼
  /perception/   /perception/  /perception/  /perception/
  bounding_boxes tracked_scene world_snapshot request_snapshot
  (MarkerArray)  (PerceivedScene) (PerceivedScene) (Service)
       │               │              │
       ▼               ▼              ▼
   CBF controller   Arbitrator/   Late-joining
   (unchanged)      diagnostics   consumers
```

## Published topics

| Topic | Type | QoS | Description |
|-------|------|-----|-------------|
| `/perception/bounding_boxes` | `visualization_msgs/MarkerArray` | Best-effort | Object bounding boxes consumed by the CBF. Each object has a unique `marker.ns` (`target_<id>` / `obstacle_<id>`). |
| `/perception/tracked_scene` | `triago_perception_msgs/PerceivedScene` | Best-effort | Full tracked scene (all tracks including TENTATIVE). Published every frame. |
| `/perception/world_snapshot` | `triago_perception_msgs/PerceivedScene` | Reliable, transient-local | Converged scene snapshot (CONFIRMED tracks only). Published only when convergence criteria are met. |
| `/perception/target_pose` | `geometry_msgs/PoseStamped` | Best-effort | Pose of the primary confirmed target (ProDMP attractor). |
| `/perception/table_pose` | `geometry_msgs/PoseStamped` | Best-effort | Table centroid + plane-equation-derived surface height. |
| `/perception/table_cloud` | `sensor_msgs/PointCloud2` | Best-effort | Table plane inlier points. |
| `/perception/objects_cloud` | `sensor_msgs/PointCloud2` | Best-effort | Non-table object points (after above-plane filtering). |
| `/perception/scene_stale` | `std_msgs/Bool` | Best-effort | `true` when no cloud received within timeout. |

## Services

| Service | Type | Description |
|---------|------|-------------|
| `/perception/request_snapshot` | `triago_perception_msgs/srv/RequestSnapshot` | Resets convergence and forces re-acquisition of a new world snapshot. |

## Subscribed topics

| Topic | Type | Description |
|-------|------|-------------|
| `/filtered_cloud` | `sensor_msgs/PointCloud2` | Input point cloud (already self-filtered upstream). Configurable via `cloud_topic` param. |

## Parameters

All parameters are in `config/tabletop_perception.yaml`. Key groups:

| Group | Purpose |
|-------|---------|
| `range.*` | Radial distance filter (min/max from sensor origin) |
| `workspace.*` | Axis-aligned crop box in the target frame |
| `voxel.*` | Voxel grid downsampling |
| `outlier_filter.*` | Statistical outlier removal |
| `plane.*` | Constrained support-plane detection (normal, height, area gates; candidate scoring weights; robust footprint) |
| `objects.*` | Above-plane object filtering (height band, footprint margin) |
| `clustering.*` | Euclidean cluster extraction |
| `tracking.*` | Assignment gate, lifecycle (confirmation hits, missed frames/seconds), EMA alphas, orientation degeneracy threshold |
| `convergence.*` | World-snapshot convergence criteria |
| `watchdog.*` | Cloud-stream timeout detection |

## Launch

```bash
# Real point-cloud pipeline (starts tabletop_perception_node)
ros2 launch triago_perception perception.launch.py environment:=simulation perception_source:=rgbd

# Gazebo ground-truth (skips perception node; assumes gazebo_groundtruth_obstacles.py is running separately)
ros2 launch triago_perception perception.launch.py environment:=simulation perception_source:=gazebo_groundtruth
```

The `perception_source` argument ensures only one node publishes on `/perception/bounding_boxes` at a time.

## Message package: triago_perception_msgs

Separate `ament_cmake` package with:
- `msg/PerceivedObject.msg` — per-object: identity, role, shape, pose, velocity, dimensions, confidence, covariance, lifecycle
- `msg/SupportSurface.msg` — per-surface: plane coefficients, centroid, normal, footprint extents, height, confidence
- `msg/PerceivedScene.msg` — full scene: header, version, converged/stale flags, source, surfaces[], objects[]
- `srv/RequestSnapshot.srv` — reset convergence and re-acquire

Build order: `triago_perception_msgs` must be built before `triago_perception`.

## Development phases

### Phase 1: correctness (complete)
- Unique object identity (`marker.ns = "target_<id>"` / `"obstacle_<id>"`)
- CBF respects marker.type (CYLINDER/SPHERE/BOX), updates dimensions, handles DELETE/DELETEALL
- Parameterized topics/frames/thresholds
- Cloud watchdog (`/perception/scene_stale`)
- Single-source launch guard (`perception_source` arg)
- Degenerate geometry rejection (zero/NaN dimensions)
- Frame validation in CBF

### Phase 2: frame-level geometry (complete)
- Full preprocessing pipeline (NaN/range/crop/voxel/outlier)
- Constrained, scored multi-candidate support-plane detection
- Robust table footprint (percentile-trimmed, plane-equation height)
- Above-plane object filtering (signed distance, height band, footprint polygon)
- Robust OBB (percentile-trimmed extents)

### Phase 3: temporal reliability (complete)
- One-to-one greedy sorted assignment (replaces nearest-neighbor)
- Constant-velocity prediction
- EMA-filtered dimensions (replaces grow-only)
- Orientation stabilization (axis-sort, hemisphere consistency, degeneracy detection)
- Track lifecycle (TENTATIVE → CONFIRMED → OCCLUDED → STALE → DELETED)
- TENTATIVE tracks NOT published to CBF
- Per-object confidence score
- Time-based + frame-based expiration

### Phase 4: trusted scene interface (complete)
- `triago_perception_msgs` package (PerceivedScene, PerceivedObject, SupportSurface, RequestSnapshot)
- `/perception/tracked_scene` (continuous, all tracks)
- `/perception/world_snapshot` (reliable, transient-local, converged only)
- Convergence monitor (position/dimension drift, confidence threshold, stable-frame count)
- `/perception/request_snapshot` service
- **Bugfix:** the per-object confidence formula originally assumed a 5Hz
  input rate (inherited from Phase-1 code comments); at the actual ~1Hz
  `/filtered_cloud` rate this capped confidence at ~0.2 forever, so the
  scene could never converge. Fixed to be rate-independent
  (`consecutive_hits / (2 * confirmation_hits)`).
- Convergence defaults relaxed for ~1Hz operation: `min_object_confidence`
  0.60, `max_position_drift_m`/`max_dimension_drift_m` 0.01, `stable_frames_required` 5.
- New plotter: `perception_convergence_plotter.py` (see Diagnostics below).

### Phase 5: generalization (planned)
- Shape-estimator plugin interface (cylinder, box, sphere, unknown/conservative)
- Multi-support-surface handling
- Known-object / unknown-object association modes

### Phase 6: active observation (planned)
- Head viewpoint manager
- Settled-head gate (no convergence during motion)
- Optional multi-view scan + object-level fusion

### Phase 7: unify manipulation (planned)
- Grasp module consumes PerceivedScene
- Remove real-operation dependence on Gazebo /model_states
- Shared object IDs across perception, CBF, and grasp state

## Diagnostics / plotters

| Script | Purpose |
|--------|---------|
| `perception_diagnostics_plotter.py` | Pipeline health: throughput (Hz), segmentation point counts, tracked object/obstacle counts + DELETE churn, end-to-end latency. |
| `perception_groundtruth_plotter.py` | Accuracy vs hard-coded ground truth (position error, dimensions, table height, object counts, yaw). |
| `target_pose_stability_plotter.py` | Attractor pose stability: position/yaw jitter, PCA flip detection. |
| `perception_convergence_plotter.py` | **(Phase 4)** Debugging `/perception/world_snapshot` not publishing: scene-level `converged` flag over time, per-object `confidence` over time (with the 0.60 threshold line), per-object `lifecycle_state` over time, and a live text summary identifying the lowest-confidence object and why it's blocking convergence. Subscribes only to `/perception/tracked_scene`. |

`confidence` and `lifecycle_state` are NOT separate topics — they are per-object fields inside `PerceivedObject`, itself nested inside `PerceivedScene.objects[]` on `/perception/tracked_scene` (continuous) or `/perception/world_snapshot` (converged only). To inspect them without a plotter: `ros2 topic echo /perception/tracked_scene --field objects`. `lifecycle_state` is a `uint8`: 0=TENTATIVE, 1=CONFIRMED, 2=OCCLUDED, 3=STALE.

## Known limitations (current state)

- **Two adjacent tables merge into one plane** — multi-surface support is Phase 5.
- **All objects reported as BOX shape** — shape estimator plugins are Phase 5.
- **No head-motion gate** — perception doesn't suppress convergence during camera motion (Phase 6).
- **Bounding box precision** — partially viewpoint-dependent; OBB from single-view PCA has inherent limitations. Multi-view fusion (Phase 6) and shape-specific estimators (Phase 5) will improve this.
- **`/filtered_cloud` arrives at ~1 Hz** — perception update rate is bounded by the upstream cloud source, not this node.
