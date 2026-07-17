# Context: triago_perception development

> For AI agents and developers working on this package. Keep this updated
> as implementation progresses.

**Last updated:** 2026-07-17 (active-observation safety/debug pass)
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
| `launch/world_exploration.launch.py` | RGB-D pipeline plus belief-driven QP head exploration |
| `scripts/world_explorer.py` | Table belief, two-phase close inspection, settled-cloud gate, convergence/freezing |
| `triago_perception/next_best_view.py` | Table filtering, fixed-current diagnostic, and FOV-aware elevated close view |
| `triago_perception/head_motion_manager.py` | QP optical-pose target interface, TF convergence, QP diagnostics |
| `scripts/world_exploration_debug_plotter.py` | Planned/actual pose, QP slack, stall, and scene-acceptance dashboard |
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
5. **CBF shape handling:** The CBF respects `marker.type` — CUBE→Box, CYLINDER→Cylinder, SPHERE→Sphere. The shape adapter currently publishes upright boxes, cylinders, and conservative UNKNOWN cubes.
6. **Grow-only dimensions are gone** (Phase 3). Dimensions are now EMA-filtered. For safety geometry, the CBF should eventually apply `d_safe = d_filtered + margin + k*sqrt(variance)` (Phase 4+ convergence-aware inflation, not yet implemented in the CBF).

## 5. Current pipeline flow (in `cloudCallback`)

```
1. If `/perception/integration_enabled` is false, update the transport watchdog
   but do not update the table, tracks, or convergence state.
2. TF transform cloud to base_footprint
3. preprocessCloud():
     NaN/Inf removal → range filter → workspace crop
     → voxel downsample → outlier removal
4. findSupportSurface():
     Up to max_candidates RANSAC planes, gated by normal/height/area/inliers,
     scored by alignment/count/area/height/distance/temporal-consistency.
     Returns best-scoring gate-passing candidate.
5. Extract table inliers via distance-to-plane; compute robust footprint.
6. Above-plane object filtering:
     Signed distance to plane → height band + footprint polygon test
     → on-table / below-table / unassociated (dropped).
7. Euclidean clustering on filtered object points.
8. Per-cluster OBB: hybrid minimum-area rectangle / PCA fallback.
9. One-to-one greedy sorted assignment to existing tracks (with velocity prediction).
10. Track update: EMA position/dimensions, orientation stabilization, lifecycle state machine.
11. Publish internal geometry/scenes; adapters select the connected table,
    classify box/cylinder/unknown, normalize IDs, and publish canonical outputs.
12. Publish: MarkerArray (CBF), PerceivedScene (tracked_scene + world_snapshot),
    target_pose, table_pose, clouds.
13. Convergence evaluation → publish world_snapshot if converged.
```

## 6. Parameter tuning notes

- **Table not found?** Check `plane.min_height_m` / `max_height_m` (table must be 0.3–1.3m high by default), `plane.distance_threshold_m` (tighter = fewer inliers = may fail `min_inlier_count`).
- **Objects not detected?** Check `objects.min_height_above_plane_m` (8mm default — points closer to the table are ignored), `clustering.min_points` (30 default).
- **Too many phantom objects?** Increase `tracking.confirmation_hits` (default 3).
- **Dimensions unstable?** Decrease `tracking.dimension_ema_alpha` (slower smoothing).
- **Convergence never reached?** For active exploration, relax
  `max_fused_position_drift_m` / `max_fused_dimension_drift_m` from the
  reference-style 5mm/3mm defaults or reduce the 15-frame requirement. The
  canonical scene adapter has its own convergence settings.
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
| 5 | Generalization | Box/cylinder/unknown adapter is active; native C++ estimators, sphere and multi-support-surface remain |
| 6 | Active observation | `world_explorer`, QP target interface, settled-cloud gate, reference-style two-phase close inspection, and snapshot freezing are active; pre-command IK proof remains unavailable |
| 7 | Unify manipulation | Grasp module consumes PerceivedScene, remove Gazebo `/model_states` dependence for real operation, shared IDs across perception/CBF/grasp |

### Reference-head comparison

The uploaded `main_head.py` real-hardware path is deliberately conservative. It
does not use its scan or raw point-cloud accumulation for the accurate path.
Instead it first dwells at a broad upper view, optionally switches once to a
closer elevated view after an IK and camera-FOV check, then remains at that good
view. Perception and convergence advance only while joint-position-derived head
velocity is low; object estimates come from per-frame tracker filtering and
consecutive settled-frame stability rather than an average of all historic views.

This is a source-level design comparison, not a runnable A/B validation: the
standalone `main_head.py` and the uploaded dependency checkout are from
mismatched revisions (the main references configuration/API symbols absent from
the accompanying modules).

The current explorer now follows the reference's real-hardware two-phase policy
by default. `viewpoint_strategy:=close_inspect` uses the initial framing until
the CLI-configured `expected_objects` count is available, ranks those tracks by
confidence, then makes one permanent elevated move aimed at their centroid.
Standoff is computed from their full spread and live camera intrinsics, with a maximum-distance fallback
when `CameraInfo` is unavailable. At that final dwell, object and table geometry
are EMA-filtered and must remain stable for 15 consecutive settled updates
(5 mm position, 3 mm dimensions, plus orientation for anisotropic boxes and the
table footprint/normal) before freezing. A configurable
shared `expected_objects` gate prevents a known multi-object world from being
frozen while a tabletop graspable is temporarily missing; under-table obstacles
do not satisfy the count. It does not integrate a return motion after
convergence, and it keeps perception integration closed while the frozen
explorer is active. Head ownership itself returns to the QP. If exploration
fails, integration is reopened only after the initial pose has been recovered; failed recovery
leaves integration closed to protect the last good estimate.

The failed `lateral_arc` strategy and its five geometric candidates were removed.
`fixed_current` remains as a no-motion diagnostic. The uploaded reference checks
the close pose with an IK helper, but that helper is absent from the supplied
dependency revision; this implementation therefore uses FOV preflight plus the
existing QP progress/stall and return-home safety path.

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
- **Marker namespace = object identity.** Internal C++ output may use `target_<id>` / `obstacle_<id>`; canonical output rewrites both to role-independent `object_<track_id>`.
- **No raw `git push`** — use the Kiro `push_to_remote` tool (injects auth).
- **Remote branch naming:** `feature/perception-phase1-correctness` is the push target used by the agent (due to gateway auth constraints); the user's local is `feature/perception`.
