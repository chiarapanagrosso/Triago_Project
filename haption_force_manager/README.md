# Haption force manager

`haption_force_manager` owns haptic-force policy. It combines joystick
centering, optional feedback, and released-deadman hold into one final wrench
for the Virtuose bridge. It is normally started by `triago_teleop_arms`
(use `teleop_arms_robot.launch.py` on the real robot, or
`teleop_arms_sim.launch.py` in the Gazebo simulation):

```bash
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch feedback:=pose_error
```

Feedback is off by default. Choose exactly one type:

- `qp_residual`: damping feedback from the difference between QP output twist
  and requested target twist.
- `pose_error`: virtual spring feedback from the difference between real and
  target end-effector pose.
- `workspace_boundaries`: forwards and scales per-arm workspace/CBF wrenches
  supplied by the QP stack.
- `pulse_only`: one-shot vibration pulse on a workspace-boundary hit event
  (`teleop/workspace_boundary_event`); no continuous force.
- `trajectory_guidance`: spring toward the ProDMP mean `mu(s)` published by
  `prodmp_processing`'s reference generator, with a covariance-derived
  stiffness scale.
- `blended_guidance`: spring toward `shared_autonomy_arbitrator`'s blended
  reference (pair with `mode:=shared guidance_mode:=haptic_and_blending`).

`trajectory_guidance` and `blended_guidance` read topics
(`/arbitrator/guidance_target/<arm>`, `/arbitrator/blended_reference/<arm>`,
and the associated stiffness-scale topics) that
`shared_autonomy_arbitrator`'s current implementation does not publish yet —
see that package's README. Selecting either strategy today will not produce
force feedback until that topic wiring is added.

It can also run independently:

```bash
ros2 launch haption_force_manager haption_feedback.launch.py strategy:=pose_error
```

All endpoints, rates, gains, low-pass filters, and limits are in
`config/haption_feedback.yaml`. The force router is the only publisher of
`virtuose/force_cmd`; it accepts separate joystick and external-feedback
requests, combines them, and caps the final wrench. Topics are relative by
default, so the package works under ROS namespaces. A feedback wrench is zero
until the selected active arm and the strategy's required input messages are
available.
When used with `haption_clutch`, feedback is automatically disabled while the
clutch button is held and resumes when it is released.

External feedback can be used with `haption_joystick`: the joystick spring and
the selected feedback strategy publish separate inputs, which the force router
combines and limits before commanding the bridge.

## Build order

This package depends on the shared `triago_qp_msgs` interfaces (notably
`WorkspaceBoundaryEvent`, used by the boundary-hit pulse overlay). Always rebuild
`triago_qp_msgs` before `haption_force_manager` so the generated headers are
available; a plain `colcon build` honours this automatically because the
`triago_qp_msgs` dependency is declared in `package.xml` and `CMakeLists.txt`,
which places it earlier in the topological build order.

## In-progress refactor: composable clutch shared-autonomy feedback

This package is being refactored from a "one strategy = one complete force
equation" design into a component-oriented design (`W_sync` + optional
`W_guide`), so a `clutch_shared_autonomy` strategy can support a clean
C/CF/CB/CFB factorial shared-autonomy experiment without duplicating force
equations. This section will be replaced by full architecture documentation
once the refactor lands; until then, see `CONTEXT.md` in this directory for
the full design rationale, invariants, and current progress. If you are an
agent picking up this work, **read `CONTEXT.md` first**.
