# Perception Extension — Batch 4 Synchronization Fix

Target branch: `feature/haption-force-manager`

This correction addresses the dominant failure visible in the first
`/perception/shape_debug` capture: most exact-timestamp frames were discarded as
`"synchronized shape inputs exceeded max age"` before primitive recognition ran.

## Root cause

The object-shape adapter already synchronized these three inputs by the exact ROS
sensor timestamp:

- `/perception/objects_cloud`;
- `/perception/internal/geometry_bounding_boxes`;
- `/perception/internal/tracked_scene`.

After finding a complete timestamp triple, the old code applied a second wall-age
test. Slow Gazebo real-time factor and the table/scene adapter chain often made the
first message wait more than `1.5 s`, so a coherent frame was replaced by UNKNOWN
fallback output.

This prevented the two consecutive classified frames required by shape hysteresis.

## Corrected invariant

```text
same ROS timestamp on cloud + markers + scene
                    |
                    v
              always classify
```

Wall time is no longer allowed to invalidate a complete exact-stamp triple.

Wall time is used only for groups where one or more matching streams never arrive.

## Runtime layout

The existing classifier remains unchanged and is installed as:

```text
object_shape_adapter_base.py
```

A small synchronized subclass is installed under the existing public executable
name:

```text
object_shape_adapter.py
```

Therefore `perception.launch.py` and the node name remain unchanged. The subclass
overrides only:

- `_try_process_key()`;
- `_flush_expired_frames()`.

Point ownership, primitive scoring, hysteresis, markers, scenes and diagnostics
continue to use the existing Batch-4 implementation.

## Incomplete-frame policy

New pure module:

```text
triago_perception/shape_synchronization.py
```

For each timestamp group:

1. **Complete cloud + markers + scene**: process immediately, regardless of age.
2. **Markers + scene, cloud missing beyond timeout**: publish UNKNOWN-OBB fallback.
3. **Any other incomplete combination beyond timeout**: drop it because no coherent
   marker/scene output can be formed.
4. **Recent incomplete group**: retain it and wait for the missing stream.

## Configuration

```yaml
object_shape_adapter:
  ros__parameters:
    synchronization:
      cache_size: 24
      incomplete_frame_timeout_wall_s: 10.0
      maintenance_period_wall_s: 0.5
```

`incomplete_frame_timeout_wall_s` does **not** apply to complete timestamp triples.

The larger cache safely covers the observed low-rate simulation pipeline while
remaining bounded.

## Regression tests

New test target:

```text
test_shape_synchronization
```

It verifies:

- a complete exact-stamp frame is processed even after very long wall latency;
- recent incomplete frames remain buffered;
- marker+scene groups eventually produce fallback when cloud is missing;
- single-stream groups expire without incoherent output;
- complete-frame status takes precedence over old arrival times;
- non-positive timeouts are rejected.

## Build and test

```bash
rm -rf build/triago_perception install/triago_perception

colcon build \
  --packages-select triago_perception_msgs triago_perception \
  --symlink-install \
  --cmake-args -DBUILD_TESTING=ON

source install/setup.bash
colcon test --packages-select triago_perception
colcon test-result --verbose
```

Confirm the installed runtime files:

```bash
ls -l install/triago_perception/lib/triago_perception/object_shape_adapter*.py
```

Expected:

```text
object_shape_adapter.py       # synchronized public executable
object_shape_adapter_base.py  # existing classifier implementation
```

## Simulation acceptance check

Launch the existing RGB-D simulation, then capture:

```bash
timeout 45s ros2 topic echo \
  /perception/shape_debug \
  --field data \
  > /tmp/triago_shape_debug_sync_fixed.txt
```

The old reason must disappear:

```bash
grep -c 'synchronized shape inputs exceeded max age' \
  /tmp/triago_shape_debug_sync_fixed.txt
```

Expected:

```text
0
```

Count successful fitted frames:

```bash
grep -c '"status":"fit"' /tmp/triago_shape_debug_sync_fixed.txt
```

There should now be consecutive fitted frames, allowing `confirmation_frames: 2`
to commit BOX or CYLINDER decisions.

A fallback can still occur after ten wall seconds when a matching object cloud is
actually missing. Its reason begins with:

```text
incomplete exact-stamp frame timeout
```

That fallback is intentional and indicates a genuinely incomplete timestamp group,
not slow processing of a complete frame.
