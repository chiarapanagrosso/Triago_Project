# triago_shared_autonomy_msgs

The message that tells the arbitrator which learned trajectory to follow.

| Message | Topic | Published by | Used by |
| --- | --- | --- | --- |
| `ProDMPGeneralization`: start, goal, goal orientation and duration of the ProDMP rollout, the frame the arbitrator keeps it in, and a `generation_id` | `/prodmp/generalization/<arm>` | `prodmp_reference_generator` (one per arm) | `shared_autonomy_arbitrator` |

The message carries only these inputs: the arbitrator rebuilds the mean and
covariance of the trajectory from them and the same `.npz` model the
generator loaded.

- `trajectory_frame`: `TRAJECTORY_FRAME_BASE` for the pick arm,
  `TRAJECTORY_FRAME_OBJECT` for the handover receiver, whose trajectory moves
  with the held object. The start, goal and `anchor_pose` are always in
  `header.frame_id` (`base_footprint`).
- `generation_id`: increases with every new rollout. The arbitrator ignores a
  repeated id with the same `header.stamp` (a redelivery) and rejects one
  with a different stamp.
- `preserve_arbitration_state`: `false` resets the arbitrator's state for
  that arm (the normal case).
- `anchor_id`, `candidate_id`, `anchor_pose`: object frame only: the held
  object, the grasp candidate of the active skill, and the object pose the
  start and goal were computed from.

It is published transient-local, so a restarted arbitrator gets the last one
of each arm.
