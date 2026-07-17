# Perception Extension — Batch 4 Debug Correction

Target branch: `feature/haption-force-manager`

This correction replaces the first Batch 4 primitive recognizer after simulation
showed that its classifications and fitted geometry were unreliable.

## 1. Confirmed defects in the first implementation

The original runtime behavior had four structural problems. They could not be
fixed safely by tuning only `min_confidence` or `min_score_margin`.

### 1.1 Partial observations changed collision geometry

The old fitter recomputed object center and dimensions from whichever surfaces
were visible in the current RGB-D frame. A partially visible box or cylinder
could therefore shrink and move toward the camera-facing surfaces.

The corrected policy separates classification from geometry:

- the persistent C++ tracked OBB remains the pose and dimension reference;
- visible points decide only `BOX`, `CYLINDER`, or `UNKNOWN`;
- classification never shrinks or translates the marker;
- a cylinder marker conservatively circumscribes the current OBB.

### 1.2 Collision padding was applied twice

The C++ target marker already includes `0.005 m` padding on every side. The first
shape adapter added another `0.005 m` on every side.

The new default is:

```yaml
marker:
  additional_padding_m: 0.0
```

A second margin remains configurable but is no longer applied accidentally.

### 1.3 Overlapping target crops shared points

Independent OBB crops allowed one depth point to contribute to multiple nearby
objects. This could make two tracks receive nearly identical shape evidence.

The corrected adapter performs one global ownership pass. Every point is assigned
to at most one containing OBB using normalized local distance.

### 1.4 A wrong committed type survived indefinitely

The old hysteresis kept the current type through every `UNKNOWN` observation. A
single early wrong decision could therefore remain forever.

The corrected state machine clears a committed shape after three consecutive
weak/UNKNOWN frames:

```yaml
selection:
  unknown_reset_frames: 3
```

## 2. Corrected evidence model

The new classifier combines independent side and top-surface evidence.

### Middle-height evidence

For the visible middle-height band:

- BOX score: distance to the persistent OBB's four vertical faces;
- CYLINDER score: residual of a circular-side fit;
- a cylinder fit is rejected when its XY aspect, fitted diameter, or fitted center
  is incompatible with the tracked OBB.

The box boundary is no longer recomputed from the same point set being scored.
This removes the old self-fulfilling fit in which almost any cloud could produce
a low box residual.

### Upper-band evidence

The upper visible band is projected into the horizontal object frame and reduced
to a convex hull.

Two metrics are computed:

- `top_circularity = 4*pi*area/perimeter^2`;
- `top_rectangularity = hull_area/minimum_rectangle_area`.

Ideal behavior:

| Shape | Circularity | Rectangularity |
|---|---:|---:|
| disk/cylinder top | near `1.0` | near `pi/4 = 0.785` |
| rectangular box top | lower | near `1.0` |

The final confidence combines side residual quality, top-hull shape, OBB aspect,
and circle-center plausibility.

## 3. Runtime diagnostics

New topic:

```text
/perception/shape_debug
```

Message type:

```text
std_msgs/msg/String
```

The payload is compact JSON with one record per target. Example:

```json
{
  "stamp_ns": 1784220618110227842,
  "source_point_count": 2100,
  "tracks": [
    {
      "track_id": 12,
      "assigned_points": 410,
      "reference_dimensions": [0.102, 0.099, 0.121],
      "top_circularity": 0.94,
      "top_rectangularity": 0.80,
      "box_score": 0.21,
      "cylinder_score": 0.83,
      "score_margin": 0.62,
      "observed_shape": "CYLINDER",
      "committed_shape": "CYLINDER"
    }
  ]
}
```

Important fields:

- `assigned_points`: points owned exclusively by this track;
- `side_points`, `top_points`: evidence counts;
- `top_circularity`, `top_rectangularity`: top-hull cues;
- `box_score`, `cylinder_score`: model confidences;
- `box_rms`, `cylinder_rms`: residuals in metres;
- `score_margin`: winning score minus losing score;
- `observed_shape`: current-frame decision before hysteresis;
- `committed_shape`: shape sent downstream;
- `pending_shape`, `pending_frames`, `unknown_frames`: hysteresis state.

## 4. Default debug configuration

```yaml
object_shape_adapter:
  ros__parameters:
    fit:
      crop_padding_m: 0.006
      min_points: 50
      trim_percentile: 1.0
      side_band_fraction: 0.15
      top_band_fraction: 0.12
      max_cylinder_xy_aspect: 1.35

    selection:
      min_confidence: 0.55
      min_score_margin: 0.12
      confirmation_frames: 2
      switch_frames: 3
      unknown_reset_frames: 3

    marker:
      additional_padding_m: 0.0

    diagnostics:
      enabled: true
      topic: /perception/shape_debug
```

These are conservative starting values. Parameter tuning should be based on the
published evidence rather than visual marker type alone.

## 5. Validation

Rebuild because `PerceivedObject.msg` remains part of the Batch 4 contract:

```bash
rm -rf \
  build/triago_perception \
  build/triago_perception_msgs \
  install/triago_perception \
  install/triago_perception_msgs

colcon build \
  --packages-select triago_perception_msgs triago_perception \
  --symlink-install \
  --cmake-args -DBUILD_TESTING=ON

source install/setup.bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

The updated `test_primitive_shapes` suite covers:

- visible half-cylinder plus top disk;
- elongated rectangular box;
- square box versus cylinder ambiguity;
- sparse UNKNOWN fallback;
- oriented crop transformation;
- disjoint ownership for overlapping OBBs;
- initial confirmation and persistent switching;
- reset to UNKNOWN after weak evidence.

## 6. Simulation capture procedure

Start the existing RGB-D simulation, then run:

```bash
ros2 topic echo /perception/shape_debug --field data
```

To save a compact sample:

```bash
timeout 45s ros2 topic echo \
  /perception/shape_debug \
  --field data \
  > /tmp/triago_shape_debug.txt
```

Also capture canonical objects and markers:

```bash
ros2 topic echo /perception/tracked_scene --once --field objects
ros2 topic echo /perception/bounding_boxes --once
```

## 7. How to interpret bad results

### `assigned_points < 50`

The classifier cannot operate. Inspect crop alignment and object-cloud density.
Do not reduce `min_points` before verifying the crop visually.

### Both scores low

The visible cloud does not support either primitive. Keeping `UNKNOWN` is correct.
Inspect top/side counts and OBB alignment.

### Scores nearly tied

`score_margin < 0.12` deliberately produces `UNKNOWN`. Compare circularity and
rectangularity before changing the margin.

### A box receives high cylinder score

Check:

- `top_circularity` should normally be lower than a cylinder;
- `top_rectangularity` should normally be close to `1.0`;
- `cylinder_rms` and `cylinder_inliers` reveal whether only a short edge/arc is
  driving the circle fit.

### A cylinder receives high box score

Check whether the tracked OBB dimensions or orientation are wrong. Box side
residuals are measured against that reference. Also inspect whether the top band
contains enough points to produce circularity near `1.0`.

## 8. Preserved boundaries

This debug correction does not change:

- `/filtered_cloud` or its upstream chain;
- support-plane detection;
- the corrected connected tabletop component;
- C++ object clustering/tracking;
- Gazebo ground-truth perception;
- under-table obstacle handling.

The CBF already replaces its FCL geometry pointer when the marker type changes
under one stable object ID, so no CBF modification is required for this correction.
