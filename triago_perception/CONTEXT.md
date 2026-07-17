# Context: triago_perception development

> For AI agents and developers working on this package. Keep this updated
> as implementation progresses.

**Last updated:** 2026-07-14 (after Phase 4 completion)  
**Branch:** `feature/perception` (may also appear as `feature/perception-phase1-correctness` on the remote)  
**Engineering brief:** `Documentation_API_EN.pdf` (root of the repo) is unrelated; the perception brief is a separate document provided to the AI agent at the start of this work — it is NOT committed to the repo.

---

## 1. What this package does

`triago_perception` is the **generalized geometric perception node** for the bimanual TIAGo teleoperation stack. It:
- Consumes a pre-filtered RGB-D point cloud (`/filtered_cloud`)
- Detects the support surface (table) and objects on/below it
- Tracks objects over time with persistent identity
- Publishes bounding boxes for the CBF (collision avoidance) and target poses for the shared-autonomy arbitrator (ProDMP attractor)
- Publishes a typed `PerceivedScene` message for downstream consumers

## 2. Key files

| File | Role |
|------|------|
| `src/tabletop_perception_node.cpp` | The entire perception pipeline (single-node architecture, ~1500 lines) |
| `config/tabletop_perception.yaml` | All tunable parameters (preprocessing, plane detection, clustering, tracking, convergence, watchdog) |
| `launch/perception.launch.py` | Launch file with `perception_source` and `environment` args |
| `scripts/gazebo_groundtruth_obstacles.py` | Simulation stand-in: publishes GT obstacles from Gazebo `/model_states` |
| `scripts/perception_diagnostics_plotter.py` | Live 4-panel Matplotlib dashboard |
| `scripts/perception_groundtruth_plotter.py` | Accuracy dashboard vs hard-coded GT |
| `scripts/target_pose_stability_plotter.py` | PCA yaw-flip / jitter dashboard |
| `triago_perception/sdf_world_parser.py` | Python utility: parses `.world` SDF files for obstacle discovery |

## 3. Related packages

| Package | Relationship |
|---------|-------------|
| `triago_perception_msgs` | Message definitions consumed/produced by this node |
| `triago_cbf_constructor` | Consumes `/perception/bounding_boxes` in `obstacleCallback` — keys obstacles by `marker.ns` |
| `triago_teleop_arms` | Grasp module: currently uses Gazebo `/model_states` for object poses; Phase 7 will migrate it to PerceivedScene |
| `triago_qp_controller` | Contains camera config (frame names, mount transforms) and the simulation launch that starts `gazebo_groundtruth_obstacles.py` |

## 4. Critical design constraints

1. **Identity contract:** `marker.ns` in the bounding-boxes MarkerArray IS the object's unique ID. The CBF and grasp module both key on it. Never use a fixed namespace for multiple objects.
2. **Single-source rule:** Only ONE node may publish `/perception/bounding_boxes` at a time. The `perception_source` launch arg enforces this; the node also does a runtime duplicate-publisher check.
3. **TENTATIVE tracks are NOT published** to the CBF. Only CONFIRMED/OCCLUDED/STALE objects become safety geometry.
4. **`/filtered_cloud` already excludes robot self-points** upstream — no self-filter in this node.
5. **CBF shape handling:** The CBF (Phase 1 fix) now respects `marker.type` — CUBE→Box, CYLINDER→Cylinder, SPHERE→Sphere. Currently all objects are published as CUBE; Phase 5's shape estimators will use CYLINDER/SPHERE where appropriate.
6. **Grow-only dimensions are gone** (Phase 3). Dimensions are now EMA-filtered. For safety geometry, the CBF should eventually apply `d_safe = d_filtered + margin + k*sqrt(variance)` (Phase 4+ convergence-aware inflation, not yet implemented in the CBF).

## 5. Current pipeline flow (in `cloudCallback`)

```
1. TF transform cloud to base_footprint
2. preprocessCloud():
     NaN/Inf removal → range filter → workspace crop
     → voxel downsample → outlier removal
3. findSupportSurface():
     Up to max_candidates RANSAC planes, gated by normal/height/area/inliers,
     scored by alignment/count/area/height/distance/temporal-consistency.
     Returns best-scoring gate-passing candidate.
4. Extract table inliers via distance-to-plane; compute robust footprint.
5. Above-plane object filtering:
     Signed distance to plane → height band + footprint polygon test
     → on-table / below-table / unassociated (dropped).
6. Euclidean clustering on filtered object points.
7. Per-cluster OBB: 2D PCA, percentile-trimmed extents.
8. One-to-one greedy sorted assignment to existing tracks (with velocity prediction).
9. Track update: EMA dimensions, orientation stabilization, lifecycle state machine.
10. Publish: MarkerArray (CBF), PerceivedScene (tracked_scene + world_snapshot),
    target_pose, table_pose, clouds.
11. Convergence evaluation → publish world_snapshot if converged.
```

## 6. Parameter tuning notes

- **Table not found?** Check `plane.min_height_m` / `max_height_m` (table must be 0.3–1.3m high by default), `plane.distance_threshold_m` (tighter = fewer inliers = may fail `min_inlier_count`).
- **Objects not detected?** Check `objects.min_height_above_plane_m` (8mm default — points closer to the table are ignored), `clustering.min_points` (30 default).
- **Too many phantom objects?** Increase `tracking.confirmation_hits` (default 3).
- **Dimensions unstable?** Decrease `tracking.dimension_ema_alpha` (slower smoothing).
- **Convergence never reached?** Relax `convergence.max_position_drift_m` / `max_dimension_drift_m` (default 5mm — may be too tight at 1 Hz with EMA still settling). Or increase `convergence.max_cloud_age_s`.
- **Watchdog stale spam?** Increase `watchdog.max_cloud_timeout_s` (default 3.0s, tuned for ~1 Hz with ~2s gaps).

## 7. Build order

```bash
colcon build --packages-select triago_perception_msgs
source install/setup.bash
colcon build --packages-select triago_perception triago_cbf_constructor
```

## 8. What remains (Phases 5–7)

| Phase | Summary | Key deliverables |
|-------|---------|-----------------|
| 5 | Generalization | Shape-estimator plugin interface (cylinder/box/sphere/unknown), multi-support-surface, known/unknown object modes |
| 6 | Active observation | `head_viewpoint_manager` node, settled-head gate, optional multi-view scan + object-level fusion |
| 7 | Unify manipulation | Grasp module consumes PerceivedScene, remove Gazebo `/model_states` dependence for real operation, shared IDs across perception/CBF/grasp |

## 9. Testing checklist

After any modification, verify:
- [ ] `colcon build --packages-select triago_perception_msgs triago_perception triago_cbf_constructor` compiles
- [ ] `ros2 launch triago_perception perception.launch.py perception_source:=rgbd environment:=simulation` starts without error
- [ ] Table is found (green marker in RViz)
- [ ] Objects above table are tracked (red markers, unique namespaces)
- [ ] `/perception/tracked_scene` echoes with populated `objects[]`
- [ ] No stale/recovered spam in console (watchdog timeout > actual cloud gap)
- [ ] Simulation with `perception_source:=gazebo_groundtruth` (via separate launch) still works correctly
- [ ] CBF receives unique collision objects (not all collapsed into one)

## 10. Conventions

- **C++17**, PCL, Eigen, TF2. Single-file node (will be refactored into separate headers if/when it exceeds ~2000 lines).
- **Parameter naming:** nested dotted names matching YAML structure (e.g. `plane.max_iterations` → `plane: max_iterations:` in YAML).
- **Marker namespace = object identity.** Format: `"target_<track_id>"` or `"obstacle_<track_id>"` (the `trackNamespace()` helper).
- **No raw `git push`** — use the Kiro `push_to_remote` tool (injects auth).
- **Remote branch naming:** `feature/perception-phase1-correctness` is the push target used by the agent (due to gateway auth constraints); the user's local is `feature/perception`.
