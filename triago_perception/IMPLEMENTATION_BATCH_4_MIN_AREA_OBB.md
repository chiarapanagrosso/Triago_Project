# Batch 4 correction: edge-aligned object yaw

## Problem

The previous source correction fixed a real X/Y tuple bug: the C++ tracker could
rotate the horizontal axes without swapping their associated dimensions. That
fixed the elongated black box.

The orange box exposed a different issue. Its true footprint is exactly
`0.05 x 0.05 m`, but the original C++ observation orientation came from PCA.
PCA estimates the direction of maximum **sample spread**. Under partial
single-camera visibility, the visible top and side samples are not distributed
symmetrically, so the covariance axis can be several degrees away from the
physical box edges.

The recorded `orange_obb_debug` bag showed:

- full-cloud PCA edge error: approximately 6-10 degrees;
- upper-band minimum-area rectangle edge error: approximately 0.19 degrees;
- orange upper-hull rectangularity: approximately 0.951.

The cloud therefore contains enough edge information. The error originates in
the PCA yaw estimator, not TF, tracking identity, clustering, or the downstream
shape adapter.

## Implemented estimator

The generated C++ node now computes one authoritative upright OBB per cluster.

1. Find the full cluster Z range.
2. Select the upper 20 percent of the measured height.
3. Project those points into XY.
4. Compute a monotonic-chain convex hull.
5. Test every hull edge as a rectangle axis and retain the minimum-area
   enclosing rectangle.
6. Compute `rectangularity = hull_area / rectangle_area`.
7. Use the rectangle axes only when:
   - at least 20 orientation samples are available;
   - the hull is non-degenerate;
   - rectangularity is at least 0.86.
8. Otherwise retain the PCA fallback.
9. Once axes are selected, project the **full denoised cluster** onto them for
   the final center and dimensions.

No second OBB is created. The resulting pose and dimensions remain the single
geometry used by RViz, `PerceivedObject`, primitive recognition, and CBF.

## Why the other objects are protected

The gate was checked against the uploaded scene:

| Cluster kind | Upper-hull rectangularity | Selected estimator |
|---|---:|---|
| orange square box | about 0.951 | minimum-area rectangle |
| black elongated box | about 0.996 | minimum-area rectangle |
| other box-like cluster | about 0.894 | minimum-area rectangle |
| cylinder 1 | about 0.810 | PCA fallback |
| cylinder 2 | about 0.772 | PCA fallback |

The threshold `0.86` lies between the recorded box and cylinder groups. Circular
objects are therefore not forced into an arbitrary rectangle orientation.
Sparse or degenerate upper hulls also fall back automatically.

For a square box, 0, 90, 180, and 270 degrees are physically equivalent. During
tracking the code evaluates all four equivalent representations and chooses the
one closest to the previous orientation. A 90-degree axis change swaps X/Y
dimensions in the same operation, preserving the OBB contract and avoiding
visual flips.

## Parameters

```yaml
objects:
  obb:
    top_band_fraction: 0.20
    min_rectangle_points: 20
    min_rectangularity: 0.86
```

### Tuning guidance

- Lowering `min_rectangularity` makes the rectangle branch less selective and
  increases the risk that circular or irregular clusters receive arbitrary yaw.
- Raising it can send partially visible boxes back to PCA.
- `top_band_fraction` should remain large enough to contain several top-surface
  rows after the 5 mm voxel filter, while excluding most vertical-side density.

The current values are derived from the uploaded scene rather than guessed.

## Build and tests

A clean configure is required because the final C++ source is generated during
CMake configuration.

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

The source-patch regression target is:

```text
test_cpp_geometry_patch
```

Inspect the generated source:

```bash
grep -nE \
  'Hybrid Z-aligned object OBB|minimum_area_rectangle|pca_fallback|EquivalentObb' \
  build/triago_perception/generated/tabletop_perception_node.cpp
```

## Runtime verification

Start perception with C++ debug logs enabled:

```bash
ros2 launch triago_perception perception.launch.py \
  perception_source:=rgbd \
  --ros-args --log-level tabletop_perception_node:=debug
```

The C++ node logs one line per observed cluster:

```text
Object OBB estimator=minimum_area_rectangle ... rectangularity=0.95 ...
```

For the orange box, expect `minimum_area_rectangle`. For both cylinders, expect
`pca_fallback`.

Check the raw marker because it is the earliest authoritative geometry:

```bash
ros2 topic echo /perception/internal/raw_bounding_boxes --once
```

The orange marker should have an edge-equivalent yaw close to 0, 90, 180, or
270 degrees. Its unpadded internal dimensions should remain close to
`0.05 x 0.05 x 0.08 m`; the raw RViz marker itself includes the existing 5 mm
padding on every side.
