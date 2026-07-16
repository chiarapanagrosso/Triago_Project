# Perception-Driven Environment Reconstruction and Grasp Integration

## Implementation architecture for `feature/haption-force-manager`

**Repository:** `chiarapanagrosso/Triago_Project`  
**Target branch:** `feature/haption-force-manager`  
**Integration baseline:** merge commit `9b6ecfd46f041c8a3e07edfe30e05107a62700c5`  
**Merge pull request:** #14, `feature/perception-phase1-correctness` into `feature/haption-force-manager`  
**Document status:** implementation design and migration plan

---

## 1. Purpose

The objective is to extend the merged TRIAGo architecture so that the environment can be reconstructed from the head RGB-D point cloud and used for both:

1. collision geometry in the CBF/QP collision-avoidance stack; and
2. generation of object-specific pre-grasp and grasp poses for the existing grasp state machine.

The target environment is a tabletop scene containing one table and multiple upright cylindrical and parallelepipedal objects. Gazebo ground-truth perception remains available as an independent feature and is not redesigned unless a small compatibility change becomes strictly necessary.

The implementation should build on the current `triago_perception` architecture rather than replacing it. The merged branch already provides preprocessing, table-plane detection, object clustering, robust oriented bounding boxes, tracking, confidence, lifecycle management, converged scene snapshots, and CBF marker publication. The main work is therefore to complete primitive recognition, make the tracked scene authoritative for grasp generation, and coordinate the perception and grasp lifecycles.

---

## 2. Fixed constraints and non-goals

### 2.1 `/filtered_cloud` chain is an invariant

The existing point-cloud launch chain must not be changed.

- `tabletop_perception_node` continues to subscribe to `/filtered_cloud`.
- `/filtered_cloud` continues to be produced by the established upstream processing triggered from `/throttle_filtering_points/filtered_points`.
- This extension must not remap the perception node directly to the throttled camera topic.
- This extension must not add a second publisher on `/filtered_cloud`.
- This extension must not change which point categories the existing upstream filter includes or excludes.
- The perception package treats `/filtered_cloud` as an authoritative input contract and does not own that contract.

Any additional debug clouds introduced by this work must use new topics under `/perception/debug/*`; they must never be fed back into `/filtered_cloud`.

### 2.2 Gazebo ground-truth perception remains unchanged initially

`gazebo_groundtruth_obstacles.py` and the existing `perception_source` selection remain available as they are.

The first implementation should not require Gazebo ground truth to publish `PerceivedScene`. In ground-truth mode, the existing MarkerArray-based path can continue to feed the CBF and the current SDF/model-state grasp path can continue to operate.

The new RGB-D architecture must be added alongside this legacy mode:

- `perception_source:=gazebo_groundtruth`: existing behavior;
- `perception_source:=rgbd`: point-cloud reconstruction, dynamic grasp objects, and perception-driven grasp poses.

A later unification of Gazebo and RGB-D onto one scene message is optional and is not required to achieve the requested behavior.

### 2.3 Existing grasp transaction behavior should be retained

The following existing mechanisms should remain:

- pre-grasp, alignment, final approach, close, attach, lift, hold, detach, retreat and release phases;
- continuous lateral cylinder manifold;
- discrete box grasp solver;
- top-down grasp solver;
- collision-pair coordination through `GraspStateUpdate`;
- simulation attachment/detachment through the IFRA link-attacher backend;
- handover transfer sequencing.

The required change is to replace SDF-derived grasp geometry and Gazebo-derived object poses with perceived geometry and perceived poses when RGB-D mode is selected.

### 2.4 Primitive geometry is preferred over arbitrary meshes

For the known scene family, the collision representation should use fitted primitives:

- oriented box for the table slab;
- FCL cylinder for cylindrical objects;
- oriented FCL box for parallelepipeds;
- conservative oriented box for unclassified objects.

Arbitrary triangle-mesh reconstruction is not necessary for these shapes and would introduce unstable geometry, high update cost, and excessive collision-query complexity.

---

## 3. Post-merge baseline

The merged `feature/haption-force-manager` branch contains the following useful foundation.

### 3.1 `triago_perception`

The current perception node already implements:

- exact-time TF transformation of `PointCloud2` into `base_footprint`;
- range, workspace, voxel and statistical-outlier filtering;
- constrained multi-candidate RANSAC support-surface detection;
- robust table footprint estimation;
- above-plane filtering;
- Euclidean clustering;
- percentile-trimmed, Z-aligned PCA oriented bounding boxes;
- one-to-one temporal track assignment;
- constant-velocity prediction;
- dimension filtering and orientation stabilization;
- lifecycle states from tentative to deleted;
- scene confidence and convergence;
- `/perception/tracked_scene` and `/perception/world_snapshot`;
- `/perception/bounding_boxes` for the existing CBF.

### 3.2 `triago_perception_msgs`

The current messages already express:

- a persistent object identifier;
- role, shape type, pose, velocity and dimensions;
- confidence and covariance;
- lifecycle state;
- support surfaces;
- source, staleness and convergence at scene level.

### 3.3 CBF collision construction

The CBF obstacle callback already:

- validates frame and geometry;
- supports cube, cylinder and sphere markers;
- creates FCL primitives;
- updates pose and geometry dimensions;
- handles `DELETE` and `DELETEALL`;
- protects grasp-managed objects from tracker deletion;
- dynamically adds robot-object collision pairs.

This means the RGB-D perception pipeline can initially keep the current MarkerArray adapter without a large CBF refactor.

### 3.4 Grasp module

The current grasp module already includes shape-aware grasp solvers and a mature transaction state machine. Its limiting assumption is that the object registry and object pose come from the SDF and Gazebo `/model_states`. The new design changes that assumption only in RGB-D mode.

---

## 4. Required end-state architecture

```text
Established upstream cloud chain
/throttle_filtering_points/filtered_points
                |
                | existing processing, unchanged
                v
          /filtered_cloud
                |
                v
+----------------------------------------------+
| tabletop_perception_node                     |
|                                              |
| table segmentation                           |
| cluster extraction                           |
| cylinder / box / unknown primitive fitting  |
| temporal tracking and uncertainty            |
| ownership-aware object lifecycle             |
+-----------+-------------------+--------------+
            |                   |
            |                   +--> /perception/bounding_boxes
            |                         MarkerArray, CBF-compatible
            |
            +--> /perception/tracked_scene
            +--> /perception/world_snapshot
                         |
                         v
              +------------------------+
              | GraspModuleManager     |
              | perception scene cache |
              | dynamic grasp models   |
              | candidate ranking      |
              +-----------+------------+
                          |
                          v
                 existing grasp FSM
                          |
                          +--> QP targets
                          +--> gripper commands
                          +--> GraspStateUpdate
                          |
                          v
                 CBF ownership updates
```

There are two intentionally separate operational modes.

### RGB-D mode

```text
/perception/world_snapshot and /perception/tracked_scene
        -> grasp object cache
        -> dynamic shape-specific grasp solvers
        -> existing grasp state machine

/perception/bounding_boxes
        -> existing CBF obstacle callback
```

### Gazebo ground-truth mode

```text
gazebo_groundtruth_obstacles.py
        -> /perception/bounding_boxes
        -> existing CBF obstacle callback

SDF + /model_states
        -> existing grasp registry and state machine
```

This preserves the ground-truth feature and minimizes risk while RGB-D grasp integration is developed.

---

## 5. Gap analysis

| Area | Current implementation | Required implementation |
|---|---|---|
| Shape recognition | Every cluster becomes a box | Fit cylinder, box and unknown hypotheses; select with confidence and hysteresis |
| Object identity | String ID depends on role prefix (`target_` or `obstacle_`) | Role-independent stable ID such as `object_17` |
| Table message | Plane and extents exist, but the in-plane orientation is not fully reusable by external consumers | Publish support-surface orientation or explicit U/V axes |
| Object uncertainty | Dimension variance exists; pose covariance is not meaningfully populated | Estimate position, orientation and dimension uncertainty from residuals and temporal history |
| Confidence | Dominated by lifecycle and dimension stability | Include geometric fit, visible coverage, support consistency and temporal stability |
| Convergence | May converge without the required scene content | Require a support surface and configurable minimum confirmed object count |
| Collision output | Object marker is always a cube | Publish marker type and dimensions from the selected primitive |
| Grasp source | SDF registry and Gazebo model states | PerceivedScene object cache in RGB-D mode |
| Simulation attachment | Object ID is also Gazebo model name | Separate perception ID from simulation backend model/link identity |
| Attached pose | Object pose approximated as EE pose | Preserve the measured `T_ee_object` transform |
| Released object | A newly seen cluster may receive a new track ID | Ownership-aware track retention and release re-acquisition |
| Active observation | No head-motion integration gate or multi-view fusion | Optional later phase using a separate active-view manager |

---

## 6. Perception package refactor

The current single C++ node should be decomposed before adding substantial shape fitting. Keeping everything in one file will make testing and tuning difficult.

### 6.1 Proposed file structure

```text
triago_perception/
  include/triago_perception/
    perception_types.hpp
    cloud_preprocessor.hpp
    support_surface_detector.hpp
    cluster_extractor.hpp
    shape_estimator.hpp
    cylinder_estimator.hpp
    box_estimator.hpp
    unknown_estimator.hpp
    shape_selector.hpp
    track_manager.hpp
    confidence_estimator.hpp
    scene_builder.hpp
    marker_adapter.hpp
    ownership_manager.hpp
  src/
    tabletop_perception_node.cpp
    cloud_preprocessor.cpp
    support_surface_detector.cpp
    cluster_extractor.cpp
    cylinder_estimator.cpp
    box_estimator.cpp
    unknown_estimator.cpp
    shape_selector.cpp
    track_manager.cpp
    confidence_estimator.cpp
    scene_builder.cpp
    marker_adapter.cpp
    ownership_manager.cpp
```

This is a refactor of responsibilities, not a rewrite of the working preprocessing and tracking logic.

### 6.2 Internal data types

Introduce explicit frame-level observations and tracked primitive state.

```cpp
struct ShapeHypothesis {
    uint8_t shape_type;
    Eigen::Isometry3f pose;
    Eigen::Vector3f full_dimensions;
    double fit_rms;
    double inlier_ratio;
    double visible_coverage;
    double support_error;
    double confidence;
    bool valid;
};

struct ClusterObservation {
    pcl::PointCloud<pcl::PointXYZ>::ConstPtr cloud;
    Eigen::Vector3f centroid;
    ShapeHypothesis cylinder;
    ShapeHypothesis box;
    ShapeHypothesis unknown;
    ShapeHypothesis selected;
};
```

`full_dimensions` should use one internal convention:

- box: `[length_x, length_y, length_z]`;
- cylinder: `[diameter, diameter, height]` internally, converted to the two-element ROS convention when publishing `PerceivedObject`;
- unknown: OBB full side lengths.

All conversions to Marker and `GraspStateUpdate` should be centralized.

---

## 7. Support-surface reconstruction

### 7.1 Keep the current table-plane detector

The constrained, scored, multi-candidate plane detector is appropriate and should remain the primary table detector.

### 7.2 Complete the support-surface message

The current surface message contains a centroid, normal and half extents, but half extents are meaningless to another component without the in-plane basis. Add one of the following:

Preferred:

```text
geometry_msgs/Quaternion orientation
```

where local X is the table U axis, local Y is the V axis, and local Z is the upward normal.

Alternative:

```text
geometry_msgs/Vector3 u_axis
geometry_msgs/Vector3 v_axis
```

Populate `half_extent_u` and `half_extent_v` on every scene publication.

### 7.3 Table collision slab

Publish the table collision geometry as an oriented cube marker:

- center XY: robust plane footprint center;
- center Z: table top minus half the configured slab thickness;
- orientation: support-surface orientation;
- scale X/Y: full robust footprint dimensions plus collision inflation;
- scale Z: configured slab thickness.

Recommended parameters:

```yaml
table_collision:
  enabled: true
  thickness_m: 0.06
  footprint_padding_m: 0.015
  vertical_padding_m: 0.005
```

The table marker should use a permanent namespace such as `surface_table_0`.

### 7.4 Table confidence

Replace the hard-coded surface confidence with a score derived from:

- normal alignment;
- plane inlier ratio;
- footprint area plausibility;
- plane residual;
- temporal normal drift;
- temporal height drift.

---

## 8. Object primitive recognition

### 8.1 Common cluster preparation

For each above-plane Euclidean cluster:

1. retain the original base-frame point cloud;
2. transform points into the table basis;
3. compute robust vertical minimum and maximum percentiles;
4. reject clusters with invalid or implausible height;
5. compute the current OBB as the conservative fallback;
6. evaluate cylinder and box hypotheses on the same points.

The table-basis transform avoids assuming that the support surface is perfectly horizontal.

### 8.2 Cylinder estimator

The expected cylinders are upright relative to the support surface. The estimator should therefore use a constrained upright-cylinder model rather than an unconstrained six-DOF cylinder fit.

Algorithm:

1. Express each point in the table basis `(u, v, n)`.
2. Remove points within a small margin of the table plane.
3. Fit a 2D circle to `(u, v)` using RANSAC.
4. Refine center and radius with robust least squares over circle inliers.
5. Estimate bottom and top from trimmed percentiles along `n`.
6. Set the cylinder axis to the table normal.
7. Set the center to the fitted circle center and midpoint of bottom/top.
8. Calculate fit metrics.

Required metrics:

- radial RMS residual;
- radial inlier ratio;
- visible angular arc coverage;
- vertical coverage;
- estimated radius and height;
- bottom-to-table support error;
- radius and height plausibility.

Suggested confidence:

```text
cylinder_confidence =
    radial_fit_quality
  * inlier_quality
  * arc_coverage_quality
  * vertical_coverage_quality
  * support_quality
  * dimension_plausibility
```

Suggested initial gates:

```yaml
shape.cylinder:
  enabled: true
  radius_min_m: 0.01
  radius_max_m: 0.10
  height_min_m: 0.02
  height_max_m: 0.35
  radial_rms_max_m: 0.008
  min_inlier_ratio: 0.45
  min_arc_coverage: 0.25
  support_tolerance_m: 0.015
```

The values must be tuned from recorded scene bags.

### 8.3 Box estimator

Use an upright oriented-box model constrained by the support surface.

Algorithm:

1. Project points onto the table plane.
2. Compute the 2D convex hull.
3. Find the minimum-area bounding rectangle.
4. Estimate bottom and top from robust normal-axis percentiles.
5. Reconstruct the 3D pose from the rectangle axes and table normal.
6. Calculate point-to-face residuals.
7. Evaluate visible face coverage and support consistency.

The minimum-area rectangle should replace PCA as the final box orientation, although PCA can remain an initialization and degeneracy diagnostic.

Required metrics:

- face residual RMS;
- point fraction near expected faces;
- footprint rectangularity;
- visible-face coverage;
- support error;
- dimension plausibility.

Suggested parameters:

```yaml
shape.box:
  enabled: true
  dimension_min_m: 0.01
  dimension_max_m: 0.40
  face_rms_max_m: 0.010
  min_rectangularity: 0.65
  support_tolerance_m: 0.015
```

### 8.4 Unknown/conservative estimator

Every valid cluster must produce an unknown OBB hypothesis. It is the fallback when cylinder and box confidence are insufficient.

Unknown objects:

- remain collision obstacles;
- receive uncertainty inflation;
- are not considered graspable by default;
- can later transition to cylinder or box when evidence improves.

### 8.5 Shape selection and hysteresis

Do not change shape type from frame to frame using a simple maximum score. Add hysteresis.

Example policy:

```text
Select CYLINDER when:
  cylinder_confidence >= enter_threshold
  and cylinder_confidence - box_confidence >= margin

Retain CYLINDER while:
  cylinder_confidence >= stay_threshold

Equivalent policy for BOX.
Otherwise select UNKNOWN.
```

Recommended starting values:

```yaml
shape.selection:
  enter_confidence: 0.75
  stay_confidence: 0.60
  winner_margin: 0.12
  confirmation_frames: 3
```

For a cylinder, yaw is unobservable and should not be updated from noisy point-cloud PCA. Preserve a deterministic orientation whose local Z is the cylinder axis. For a near-square box, use equivalent-orientation matching to preserve temporal continuity.

---

## 9. Tracking and stable identity

### 9.1 Role-independent IDs

Change the permanent track ID string from role-prefixed names to:

```text
object_<track_id>
```

Examples:

```text
object_10
object_11
```

Role is carried only by `PerceivedObject.role`.

This prevents an object identifier from changing when its position relative to the table causes its role classification to change.

### 9.2 Association cost

Extend track assignment beyond centroid distance.

```text
cost =
    w_position  * normalized_position_distance
  + w_dimension * normalized_dimension_distance
  + w_shape     * shape_mismatch_penalty
  + w_velocity  * prediction_residual
```

Use hard gates before evaluating the weighted cost.

Suggested parameters:

```yaml
tracking:
  assignment_position_gate_m: 0.12
  assignment_dimension_gate_ratio: 0.50
  shape_mismatch_penalty: 0.50
  weight_position: 1.0
  weight_dimension: 0.35
  weight_shape: 0.40
  weight_velocity: 0.20
```

Greedy sorted assignment is acceptable for a small tabletop scene, although the Hungarian algorithm is a later option if object count grows.

### 9.3 Shape and dimension filtering

Maintain separate filtered state for each shape:

- position EMA or Kalman state;
- velocity estimate;
- box dimensions;
- cylinder diameter and height;
- shape confidence;
- orientation.

Only update parameters that are observable for the selected shape.

### 9.4 Covariance

Populate `pose_covariance` from temporal innovations and geometric residuals.

At minimum:

- XYZ variance from recent observation-to-track residuals;
- yaw variance from orientation residuals for boxes;
- large yaw variance for cylinders because yaw is unobservable;
- large roll/pitch variance if the model assumes upright objects rather than observing tilt.

Never publish an all-zero covariance for a noisy point-cloud estimate.

---

## 10. Confidence and convergence

### 10.1 Separate quality components internally

Maintain:

- detection confidence;
- shape confidence;
- pose confidence;
- dimension confidence;
- temporal confidence;
- support confidence.

Publish a single overall confidence to existing consumers, but expose the components on a diagnostics topic.

```text
overall_confidence =
    geometric_confidence
  * temporal_confidence
  * support_confidence
  * lifecycle_factor
```

### 10.2 Diagnostics topic

Add:

```text
/perception/debug/object_metrics
```

The message may be a custom array or a temporary JSON/string diagnostic during development. It should contain per object:

- object ID;
- selected shape;
- all hypothesis scores;
- fit RMS;
- inlier ratio;
- coverage;
- pose drift;
- dimension drift;
- lifecycle;
- overall confidence.

### 10.3 Convergence requirements

Add explicit scene-content requirements:

```yaml
convergence:
  require_support_surface: true
  min_surface_confidence: 0.75
  min_confirmed_objects: 1
  expected_object_count: -1
  min_object_confidence: 0.70
  max_position_drift_m: 0.01
  max_dimension_drift_m: 0.01
  max_shape_changes_in_window: 0
  stable_frames_required: 5
```

`expected_object_count: -1` means the count is not known. For controlled experiments it can be set to the expected number.

The snapshot must not converge when no support surface or no required confirmed objects exist.

### 10.4 Uncertainty policy

Use uncertainty differently for safety and manipulation.

For collision avoidance:

```text
low confidence -> retain object and inflate geometry
```

For grasping:

```text
low confidence -> do not make the object executable
```

Suggested collision inflation:

```text
inflation = base_padding
          + covariance_gain * position_sigma
          + dimension_gain * dimension_sigma
```

---

## 11. CBF collision integration

### 11.1 Keep `/perception/bounding_boxes` as the first integration contract

The current CBF supports primitive markers, so no direct `PerceivedScene` subscription is initially required.

The perception marker adapter should publish:

| Perceived shape | Marker type | Marker dimensions |
|---|---|---|
| Cylinder | `Marker.CYLINDER` | X/Y = inflated diameter, Z = inflated height |
| Box | `Marker.CUBE` | full inflated side lengths |
| Unknown | `Marker.CUBE` | conservative inflated OBB |
| Table | `Marker.CUBE` | oriented slab |

Use `object_id` as `marker.ns` so CBF identity matches grasp identity.

### 11.2 Marker lifecycle

The adapter must:

- publish `ADD` for confirmed and permitted occluded tracks;
- publish `DELETE` exactly once when a track is removed;
- preserve marker ID and namespace across pose updates;
- avoid publishing tentative objects as safety geometry unless a separate conservative policy is configured;
- continue to publish the table independently of object count.

### 11.3 Stale scene behavior

The watchdog should not immediately erase the world when the camera stream becomes stale.

Recommended policy:

1. retain the last confirmed geometry;
2. increase a stale inflation margin after a timeout;
3. prevent new autonomous grasp starts;
4. optionally request a rescan;
5. require a new converged snapshot before reducing inflation.

### 11.4 Minimal CBF changes

Only small CBF changes are recommended initially:

- parameterize the geometry-dimension update threshold instead of using a fixed 1 cm value;
- optionally parameterize the expected frame;
- log scene source and staleness if an auxiliary status subscription is added;
- retain the existing grasp-managed-object protection.

A direct `PerceivedScene` CBF subscriber can be considered later, but is not necessary for the first complete architecture.

---

## 12. Grasp-module integration

### 12.1 Add object-source selection

Add:

```yaml
grasp_module:
  object_source: sdf
```

Allowed values:

- `sdf`: current Gazebo behavior, unchanged;
- `perception`: dynamic object geometry and pose from `PerceivedScene`;
- `auto`: use perception when a valid converged scene is available, otherwise use SDF only in simulation.

For controlled development, use explicit `sdf` or `perception` rather than `auto`.

### 12.2 Add a perception scene cache

Create a helper class, for example:

```text
triago_teleop_arms/perceived_scene_cache.py
```

Responsibilities:

- subscribe to `/perception/tracked_scene`;
- subscribe to `/perception/world_snapshot` with compatible QoS;
- index objects by `object_id`;
- expose latest pose, shape, dimensions, confidence and lifecycle;
- expose support surface information;
- mark data stale;
- reject objects below grasp thresholds;
- preserve the last executable snapshot until a rescan or structural scene change.

The grasp module should use the converged snapshot to create an executable object set, and the live tracked scene to update poses within bounded drift limits.

### 12.3 Dynamic grasp object model

Replace SDF-derived geometric entries with a runtime object model in perception mode.

```python
@dataclass
class RuntimeGraspObject:
    object_id: str
    shape_type: int
    position: np.ndarray
    orientation: np.ndarray
    dimensions: np.ndarray
    confidence: float
    lifecycle_state: int
    source_stamp: float
    support_surface_id: str | None
    backend_model: str | None = None
    backend_link: str | None = None
```

### 12.4 Reuse the current solvers

For a cylinder:

- diameter = `dimensions[0]`;
- height = `dimensions[1]`;
- radius = diameter / 2;
- cylinder axis = object local Z;
- valid lateral grasp height range = `[-height/2 + margin, height/2 - margin]`;
- grasp radial offset should be derived from measured radius and gripper geometry.

For a box:

- use full X/Y/Z dimensions from perception;
- generate lateral grasps on four faces;
- generate top-down grasps;
- reject faces whose approach path crosses the table or a nearby object.

For an unknown object:

- do not generate an executable grasp by default;
- optionally show a non-executable visualization candidate for diagnostics.

### 12.5 Candidate ranking

Rank candidates using:

```text
score =
    perception_confidence
  * reachability_score
  * clearance_score
  * aperture_score
  * orientation_change_score
  * approach_alignment_score
```

Hard reject before scoring when:

- scene is stale;
- object is tentative or stale;
- confidence is below threshold;
- object dimensions exceed gripper aperture;
- approach intersects the support surface;
- pre-grasp or grasp pose is outside workspace limits;
- candidate is blocked by another perceived object.

### 12.6 Object selection

The existing single `/perception/target_pose` is not sufficient for multiple objects.

Add an explicit selection contract. A minimal approach is:

```text
/grasp_module/select_object
```

with a service request containing:

```text
string object_id
string arm
```

The service should verify that the object exists in the executable snapshot and that at least one feasible candidate is available.

Alternative UI inputs may select the nearest graspable object to the active end effector, but the selected `object_id` must always be explicit inside the state machine.

---

## 13. Simulation attachment without using ground truth for grasp geometry

In RGB-D simulation mode, the link-attacher still needs a Gazebo model and link name. That backend requirement is separate from perception.

### 13.1 Keep SDF metadata only for the simulation backend

The SDF parser may continue to supply:

- Gazebo model name;
- Gazebo link name;
- static/dynamic property;
- primitive type and nominal dimensions for backend association.

It must not supply the grasp pose, perceived pose or runtime collision size in perception mode.

### 13.2 Perception-to-Gazebo association

Add a simulation-only association layer:

```text
SimulationObjectAssociation
```

At object selection or grasp locking time:

1. obtain the selected perceived object's base-frame pose and shape;
2. transform current Gazebo dynamic model poses into `base_footprint`;
3. filter models by compatible shape and approximate dimensions;
4. select the nearest unassigned model;
5. store `(backend_model, backend_link)` in the grasp context;
6. continue using the perception `object_id` for CBF and grasp-state identity.

This use of `/model_states` is only an attachment backend lookup. It must not be used to improve or replace the perceived pose used by grasp planning.

### 13.3 Ground-truth mode remains unchanged

When `object_source:=sdf`, the current model name remains the object ID and no association layer is needed.

---

## 14. Grasp ownership and attached-object pose

### 14.1 Preserve the object-to-EE transform

At successful attachment, compute:

```text
T_ee_object = inverse(T_world_ee) * T_world_object
```

Store this transform in the grasp context.

While attached:

```text
T_world_object = T_world_ee * T_ee_object
```

Publish the resulting object pose through `GraspStateUpdate.ATTACHED`.

Do not approximate the object center as exactly equal to the end-effector pose.

### 14.2 Perception ownership input

The perception node should subscribe to `/grasp_module/grasp_state`.

On `APPROACHING`:

- keep the track active;
- do not change ownership yet.

On `ATTACHED`:

- mark the track as externally owned by the stated arm;
- do not delete it when visual observations disappear;
- accept the attached pose update as the authoritative pose;
- stop using occluded camera measurements that are inconsistent with the attached pose.

On `RELEASED`:

- seed the track at the released pose;
- enter a reacquisition grace period;
- associate new camera clusters to this retained track before creating a new ID;
- return to normal visual tracking after successful reacquisition.

This prevents duplicate collision objects and ID changes after a pick, handover or placement.

### 14.3 Handover

During handover:

- keep the same `object_id`;
- transfer ownership from giver to receiver only after attachment succeeds;
- recompute or preserve the correct receiver `T_ee_object` transform at transfer;
- continue publishing the attached object pose for CBF collision checks;
- keep the current collision-pair relaxation and restoration sequence.

---

## 15. Active observation and multi-view fusion

This is valuable but should follow stable single-view shape fitting and grasp integration.

### 15.1 Separate active-view node

Introduce a separate node rather than embedding head control in the perception node:

```text
triago_perception/active_view_manager
```

Inputs:

- tracked scene;
- per-object fit/coverage metrics;
- head joint state and velocity;
- camera pose;
- rescan requests.

Outputs:

- head target or head velocity command;
- `/perception/integration_enabled`;
- active-view phase and diagnostics.

### 15.2 Integration gate

Only fuse a point-cloud frame into the multi-view model when:

- head velocity is below a threshold;
- TF at the cloud timestamp is available;
- camera pose covariance or transform age is acceptable;
- the support surface is consistent with the existing map.

This transfers the most important reliability idea from the provided `main_head.py`: do not accumulate point clouds while the sensor is moving.

### 15.3 Multi-view object fusion

Maintain a small track-local voxel map rather than one unlimited global cloud.

For each confirmed track:

- crop points around predicted object geometry;
- transform into the track frame;
- integrate into a bounded voxel set;
- refit primitive geometry from the fused points;
- measure cylinder arc coverage or box face coverage;
- discard old observations when the object moves.

### 15.4 View selection

Prioritize:

- the object with the lowest shape confidence;
- the cylinder with the lowest angular coverage;
- the box with the least observed face coverage;
- the table edge with the weakest footprint support.

Suggested phases:

```text
SEARCH_TABLE -> OBSERVE_SCENE -> REFINE_WEAKEST -> HOLD_AND_CONVERGE
```

The existing snapshot service should reset both convergence and active-view state.

---

## 16. Configuration changes

Add parameters without changing the existing cloud topic wiring.

```yaml
tabletop_perception_node:
  ros__parameters:
    # Existing and unchanged
    cloud_topic: /filtered_cloud
    target_frame: base_footprint

    shape:
      cylinder:
        enabled: true
        radius_min_m: 0.01
        radius_max_m: 0.10
        height_min_m: 0.02
        height_max_m: 0.35
        radial_rms_max_m: 0.008
        min_inlier_ratio: 0.45
        min_arc_coverage: 0.25
        support_tolerance_m: 0.015
      box:
        enabled: true
        dimension_min_m: 0.01
        dimension_max_m: 0.40
        face_rms_max_m: 0.010
        min_rectangularity: 0.65
        support_tolerance_m: 0.015
      selection:
        enter_confidence: 0.75
        stay_confidence: 0.60
        winner_margin: 0.12
        confirmation_frames: 3

    collision:
      base_padding_m: 0.005
      covariance_gain: 2.0
      dimension_variance_gain: 1.0
      stale_extra_padding_m: 0.02

    table_collision:
      enabled: true
      thickness_m: 0.06
      footprint_padding_m: 0.015

    convergence:
      require_support_surface: true
      min_surface_confidence: 0.75
      min_confirmed_objects: 1
      expected_object_count: -1
      min_object_confidence: 0.70
      max_shape_changes_in_window: 0

    ownership:
      grasp_state_topic: /grasp_module/grasp_state
      release_reacquisition_timeout_s: 3.0
      attached_visual_gate_m: 0.10
```

Grasp-module additions:

```yaml
grasp_module:
  object_source: sdf
  tracked_scene_topic: /perception/tracked_scene
  world_snapshot_topic: /perception/world_snapshot
  min_perception_confidence: 0.75
  allow_occluded_objects: false
  reject_stale_scene: true
  selection_service: /grasp_module/select_object
  simulation_association:
    enabled: true
    max_position_error_m: 0.12
    max_dimension_error_ratio: 0.50
```

The default should remain `object_source: sdf` until RGB-D grasp tests are passing, preserving existing simulation behavior.

---

## 17. Required source changes by package

### 17.1 `triago_perception_msgs`

Necessary:

- extend `SupportSurface.msg` with orientation or U/V axes;
- document all dimension conventions;
- consider adding `support_surface_id` and `shape_confidence` to `PerceivedObject` if these cannot be carried on a diagnostics topic;
- keep existing scene source, staleness, confidence and lifecycle fields.

### 17.2 `triago_perception`

Necessary:

- split the node into testable components;
- add cylinder, box and unknown estimators;
- add shape selection hysteresis;
- change permanent IDs to role-independent IDs;
- populate surface extents/orientation and pose covariance;
- strengthen convergence requirements;
- publish primitive-specific markers;
- publish table slab collision geometry;
- subscribe to grasp-state ownership updates;
- add release re-acquisition;
- add shape and confidence diagnostics.

Not necessary:

- changing `/filtered_cloud` wiring;
- changing the upstream point-cloud chain;
- replacing PCL;
- adding general mesh reconstruction.

### 17.3 `triago_cbf_constructor`

Necessary or strongly recommended:

- parameterize the geometry update threshold;
- verify table marker collision pairs and namespaces;
- preserve shape-aware FCL construction and grasp-managed deletion protection.

Not necessary initially:

- replacing MarkerArray with a direct `PerceivedScene` subscriber;
- changing Gazebo ground-truth publication.

### 17.4 `triago_teleop_arms`

Necessary:

- add `object_source` mode;
- add `PerceivedSceneCache`;
- construct runtime grasp objects from perception;
- instantiate existing cylinder/box/top-down solvers from measured dimensions;
- add explicit object selection;
- separate perception identity from simulation backend identity;
- store and propagate `T_ee_object`;
- publish ownership transitions with the perception ID;
- gate grasp start on confidence, lifecycle and staleness.

### 17.5 Launch and configuration

Necessary:

- pass `grasp_module.object_source` according to selected operating mode;
- ensure RGB-D perception and Gazebo ground-truth are not both authoritative on `/perception/bounding_boxes`;
- leave the established `/filtered_cloud` chain unchanged;
- add optional diagnostics and active-view nodes only through new launch arguments.

### 17.6 Gazebo ground-truth scripts

No change is required for the initial implementation.

A minimal future change is allowed only if a shared object-source parameter must be exposed consistently, but ground-truth geometry generation itself should remain unchanged.

---

## 18. Implementation sequence

### Phase 0 - completed integration baseline

- Merge `feature/perception-phase1-correctness` into `feature/haption-force-manager`.
- Resulting merge commit: `9b6ecfd46f041c8a3e07edfe30e05107a62700c5`.

### Phase 1 - correctness and message completion

1. Convert IDs to role-independent `object_<id>` names.
2. Populate support-surface extents and orientation.
3. Populate non-zero pose covariance.
4. Require table and minimum object content for convergence.
5. Centralize dimension conversions.
6. Add tests for identity, dimensions and convergence.

Exit criterion: the current OBB-only pipeline publishes a complete, stable scene contract without changing its point-cloud input.

### Phase 2 - primitive fitting

1. Extract the current OBB code into `UnknownEstimator`.
2. Implement upright cylinder fitting.
3. Implement minimum-area-rectangle box fitting.
4. Implement shape scoring and hysteresis.
5. Publish cylinder and box markers.
6. Add shape-specific debug markers and metrics.

Exit criterion: cylinders and boxes are correctly classified and measured in recorded bags and Gazebo camera scenes.

### Phase 3 - uncertainty and convergence

1. Add geometric quality components.
2. Estimate pose covariance and dimension variance.
3. Add uncertainty-based collision inflation.
4. Strengthen convergence and stale policies.

Exit criterion: a world snapshot is published only when the required table and objects are stable and sufficiently confident.

### Phase 4 - perception-driven grasp candidates

1. Add `object_source` and scene cache.
2. Build runtime grasp objects.
3. Feed measured cylinder and box dimensions to existing solvers.
4. Add explicit object selection and candidate ranking.
5. Gate execution on confidence and scene freshness.

Exit criterion: pre-grasp and grasp poses are generated without using SDF geometry or Gazebo pose in RGB-D mode.

### Phase 5 - simulation attachment backend

1. Add perception-to-Gazebo association.
2. Store backend model/link separately from perception ID.
3. Verify attach, detach and recovery paths.

Exit criterion: RGB-D-generated grasp candidates can complete the existing Gazebo attachment transaction.

### Phase 6 - ownership and handover synchronization

1. Store `T_ee_object` at attach.
2. Update attached pose accurately.
3. Integrate `GraspStateUpdate` into the perception tracker.
4. Preserve IDs through pick, handover and release.
5. Reacquire released objects without duplicates.

Exit criterion: one object keeps one ID from table detection through right-arm pick, left-arm handover and final placement.

### Phase 7 - active observation and fusion

1. Add settled-head integration gate.
2. Add per-track fused clouds.
3. Add coverage metrics.
4. Add active-view manager.
5. Revalidate convergence with multi-view estimates.

Exit criterion: dimensions and shape confidence improve across viewpoints without cloud smearing during head motion.

---

## 19. Testing strategy

### 19.1 Unit tests

- circle fit with full, half and quarter arcs;
- cylinder rejection for boxes and random clusters;
- minimum-area box rectangle;
- shape-selection hysteresis;
- dimension convention conversions;
- support-surface orientation serialization;
- association cost and ID continuity;
- convergence with zero objects, tentative objects and stale clouds;
- grasp candidate construction from perceived dimensions;
- `T_ee_object` propagation.

### 19.2 Component tests with recorded bags

Record:

- `/filtered_cloud`;
- TF;
- joint states;
- current perception outputs.

Test scenes:

- one cylinder;
- two cylinders close together;
- one box;
- mixed cylinder and box;
- partial occlusion;
- object close to table edge;
- object moved between snapshots;
- head motion during acquisition.

### 19.3 Gazebo camera tests

Use Gazebo model states only for offline error calculation, not estimator feedback.

Measure:

- table height and footprint error;
- object center error;
- cylinder radius and height error;
- box dimensions and yaw error;
- shape classification;
- false positives;
- ID switches;
- convergence time;
- collision-marker conservativeness;
- grasp success and handover success.

### 19.4 End-to-end scenarios

1. Start in Gazebo ground-truth mode and verify no regression.
2. Start in RGB-D mode and verify only the RGB-D node publishes `/perception/bounding_boxes`.
3. Detect table and multiple objects.
4. Wait for a converged snapshot.
5. Select one object by ID.
6. Generate and visualize pre-grasp/grasp candidates.
7. Pick with the right arm.
8. Preserve object collision geometry while attached.
9. Handover to the left arm.
10. Place on the table.
11. Reacquire the released object with the same ID.

---

## 20. Acceptance criteria

Initial engineering targets for the controlled tabletop scene:

| Metric | Target |
|---|---:|
| Table normal error | less than 2 degrees |
| Table height error | less than 10 mm |
| Object center error | less than 15 mm |
| Cylinder radius error | less than 7 mm |
| Cylinder/box height error | less than 10 mm |
| Box yaw error for non-square footprint | less than 5 degrees |
| Primitive classification accuracy | greater than 95% |
| ID switches in static scene | 0 |
| Duplicate IDs after release | 0 |
| Invalid/zero collision geometries | 0 |
| New grasp starts on stale scene | 0 |
| Gazebo ground-truth regression | 0 |

These values are initial targets and should be revised using the real camera noise and gripper tolerances.

---

## 21. Risks and mitigations

### Single-view dimension underestimation

Mitigation: conservative unknown OBB, uncertainty inflation, then multi-view fusion.

### Cylinder/box ambiguity

Mitigation: simultaneous hypotheses, fit metrics, winner margin and temporal hysteresis.

### Nearby objects merging into one cluster

Mitigation: tighter Euclidean clustering, table-plane 2D separation, optional region-growing or split hypotheses.

### Track ID changes during grasp occlusion

Mitigation: perception subscribes to grasp ownership, retains attached tracks and seeds release re-acquisition.

### CBF duplication between tracker and grasp state

Mitigation: one stable perception ID, existing grasp-managed deletion protection, explicit ownership state.

### Gazebo attachment requiring ground-truth model identity

Mitigation: simulation-only backend association; never use the backend pose for grasp generation.

### Perception confidence becoming over-optimistic

Mitigation: include geometric residuals and coverage, publish covariance, validate against bags and Gazebo truth offline.

### Excessive scope in one change

Mitigation: implement in the staged order above and keep Gazebo ground-truth mode as a regression reference.

---

## 22. Final recommendation

Implement the extension incrementally on `feature/haption-force-manager` from the merged baseline.

The minimum complete architecture is:

1. keep the established `/filtered_cloud` chain untouched;
2. complete stable scene identity and message fields;
3. add cylinder, box and unknown primitive estimators;
4. publish primitive-specific CBF markers with uncertainty inflation;
5. add a perception-backed object source to the existing grasp module;
6. keep SDF/model-state usage only for the unchanged ground-truth mode and for simulation attachment metadata;
7. preserve object identity and geometry through attach, handover and release;
8. add active observation only after the single-view pipeline and end-to-end grasp flow are stable.

This approach reuses the strongest existing components, avoids unnecessary Gazebo changes, and creates a direct path from the camera point cloud to both safe collision constraints and executable grasp poses.
