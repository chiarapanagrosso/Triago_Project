# triago_perception_msgs

The scene seen by the robot: the table and the objects on it, as used by the
CBF, the grasp module and the handover.

| Message | Topic | Published by | Used by |
| --- | --- | --- | --- |
| `PerceivedScene`: support surfaces and tracked objects, with a version counter and `converged` / `stale` flags | `/perception/internal/tracked_scene` | `tabletop_perception_node` (RGB-D) | `primitive_classifier` |
| | `/perception/tracked_scene` (live) | `primitive_classifier`, or `gazebo_groundtruth_obstacles` in simulation | `world_explorer`, the grasp module, `handover_task_coordinator` |
| | `/perception/world_snapshot` (frozen, transient-local) | `world_explorer`, or `gazebo_groundtruth_obstacles` in simulation | the grasp module, `handover_task_coordinator`, `prodmp_reference_generator` (pick goal) |
| `PerceivedObject`: one tracked object: id, role, primitive shape and its fit quality, pose, velocity, dimensions, confidence, lifecycle state | inside `PerceivedScene` | | |
| `SupportSurface`: one table top: plane, centroid, normal, oriented half-extents, height | inside `PerceivedScene` | | |
| `RequestSnapshot` (service) | none | none | none |

`PerceivedObject.object_id` is the same string everywhere (perception, CBF,
grasp module, `GraspStateUpdate`). `dimensions` are full extents and depend on
`shape_type`; see the comments in `PerceivedObject.msg`.
