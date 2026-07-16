# Batch 4 — Original C++ OBB Geometry Fix

Target branch: `feature/haption-force-manager`

This change removes the need for downstream object-geometry repair. The C++
`tabletop_perception_node` again owns one authoritative object OBB used by:

- RViz markers;
- `PerceivedObject.pose` and `dimensions`;
- primitive shape recognition;
- CBF/FCL collision geometry.

The shape adapter still classifies BOX/CYLINDER/UNKNOWN, but it no longer changes
object position, orientation or dimensions.

## 1. Root cause of the wrong orientation

The original observation fit performs a 2-D PCA. Eigen's
`SelfAdjointEigenSolver` returns eigenvectors in ascending eigenvalue order. For
an elongated object this normally gives:

```text
local X = short horizontal axis
local Y = long horizontal axis
dimensions = [short, long, height]
```

Later, the tracking update tries to enforce "longest axis is X" by rotating the
orientation axes:

```cpp
if (trk.dimensions.x() < trk.dimensions.y()) {
    rot.col(0) = rot.col(1);
    rot.col(1) = -old_col0;
}
```

It did **not** swap `dimensions.x()` and `dimensions.y()` at the same time.
The published tuple consequently became:

```text
orientation X = long physical direction
orientation Y = short physical direction
dimensions X = short extent
dimensions Y = long extent
```

This is a 90-degree pose/dimension contract error. A marker can still contain
some or all points, but its long side is applied along the wrong local axis.
This explains the visibly misplaced box orientation.

## 2. Root cause of dimension underestimation

Two independent operations could make the box smaller than the cluster.

### 2.1 Percentile trimming

Object extents used the 1st and 99th percentiles in each projected axis. The
preprocessing pipeline had already applied voxel filtering and statistical
outlier removal, so this second trimming step removed legitimate object-boundary
samples. The computed OBB was therefore allowed to exclude approximately the
outer two percent of points on every axis.

The corrected source uses full `minmax_element` extents of the denoised cluster.

### 2.2 Symmetric dimension EMA

The tracker used:

```cpp
tracked = alpha * observed + (1 - alpha) * previous;
```

When the current observation was larger than the old estimate, the filtered box
remained smaller for several frames. The corrected policy is:

```cpp
ema = alpha * observed + (1 - alpha) * previous;
tracked = max(ema, observed);
```

Growth is immediate, so the one published box contains the current cluster.
Shrinkage remains smoothed to avoid frame-to-frame jitter.

## 3. Corrected geometry contract

Each cluster observation is normalized before tracking:

1. Estimate its PCA frame and full denoised-cluster extents.
2. When local X/Y axes are reordered, swap X/Y dimensions in the same block.
3. Normalize the quaternion.
4. Pass this coherent pose/dimension tuple into tracking.
5. Update orientation only when horizontal anisotropy exceeds the configured
   degeneracy threshold.
6. Update dimensions with immediate growth and filtered shrinkage.

The previous `orientation_degeneracy_threshold: 0.15` froze yaw for track 15,
whose measured XY anisotropy was only about 6–7 percent. The corrected value is:

```yaml
tracking:
  orientation_degeneracy_threshold: 0.02
```

Only footprints whose horizontal dimensions are effectively indistinguishable
now retain the previous yaw.

## 4. Why source generation is used

CMake generates the compiled C++ source from
`src/tabletop_perception_node.cpp` using:

```text
triago_perception/cpp_geometry_patch.py
```

The transformation is intentionally fail-fast: configuration stops if any of
the three expected legacy source blocks no longer matches. This avoids silently
compiling an unpatched node after future edits.

The generated file is:

```text
build/triago_perception/generated/tabletop_perception_node.cpp
```

The installed executable is unchanged:

```text
install/triago_perception/lib/triago_perception/tabletop_perception_node
```

## 5. One box, not two

The old Python correction is disabled explicitly:

```yaml
object_shape_adapter:
  ros__parameters:
    geometry_correction:
      enabled: false
```

After this change:

```text
C++ coherent tracked OBB
        |
        +--> RViz
        +--> structured scene
        +--> shape classifier reference geometry
        +--> CBF/FCL marker geometry
```

There is no cloud-only visualization box and no separate collision box.

## 6. Tests

`test_cpp_geometry_patch` reads the actual legacy C++ source and verifies that
the generated source:

- removes `kObbTrimPercentile` from object OBB fitting;
- uses full cluster `minmax_element` extents;
- swaps dimensions together with horizontal axes;
- removes the old independent tracking-stage axis rotation;
- uses `ema_dimensions.cwiseMax(obs.dimensions)`;
- fails loudly if source markers drift and the patch no longer applies.

## 7. Build and validation

A clean build is required because the C++ source is generated during CMake
configuration:

```bash
rm -rf build/triago_perception install/triago_perception

colcon build \
  --packages-select triago_perception \
  --symlink-install \
  --cmake-args -DBUILD_TESTING=ON

source install/setup.bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

Inspect the generated source:

```bash
grep -nE \
  'Full observed extents|Orientation and dimensions are one tuple|cwiseMax' \
  build/triago_perception/generated/tabletop_perception_node.cpp
```

Expected: all three corrected blocks are present.

Confirm that downstream geometry replacement is disabled:

```bash
ros2 param get /object_shape_adapter geometry_correction.enabled
```

Expected:

```text
Boolean value is: False
```

In `/perception/shape_debug`, all tracks should report:

```json
"geometry_correction_enabled": false,
"geometry_corrected": false
```

The marker seen in RViz is then the C++ source-corrected OBB itself.
