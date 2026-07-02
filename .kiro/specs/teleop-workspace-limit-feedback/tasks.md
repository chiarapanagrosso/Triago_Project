# Implementation Plan

- [x] 1. Add the shared `WorkspaceBoundaryEvent` message to `triago_qp_msgs`
  - Create `triago_qp_msgs/msg/WorkspaceBoundaryEvent.msg` with fields
    `std_msgs/Header header`, `string arm`, `geometry_msgs/Vector3 normal`,
    `float64 outward_speed`, `float64 penetration`.
  - Register it in `rosidl_generate_interfaces` in `triago_qp_msgs/CMakeLists.txt`
    alongside `QpTarget.msg`/`QpState.msg` (deps `std_msgs`, `geometry_msgs`).
  - Build `triago_qp_msgs` and confirm the message type is generated for Python and C++.
  - _Requirements: 8.1, 8.2_

- [x] 2. Implement the `WorkspaceRegion` geometry in `triago_teleop_arms`
  - [x] 2.1 Create `WorkspaceRegion` (shell ∩ box) with `contains`, `project`,
        `outward_normal`, and `signed_margin`, plus constructor validation
        (`reach_min_m < reach_max_m`, at least one reach positive, `box_min ≤ box_max`).
    - _Requirements: 2.1, 2.5_
  - [x] 2.2 Write unit tests for interior/exterior/box-only/shell-only/combined cases
        and for the validation errors.
    - _Requirements: 2.1, 2.5_
  - [x] 2.3 [PBT] Write a property test (hypothesis) asserting
        `contains(project(p))`, `project(p)==p` for interior `p`, and
        `project(project(p))==project(p)` over random points.
    - _Requirements: 1.2, 1.3_

- [x] 3. Implement the `WorkspaceLimiter` clamp + event logic
  - [x] 3.1 Create `WorkspaceLimiter.project` returning `ClampResult` (clamped position,
        outward-normal-removed velocity, rising-edge hit flag, normal, outward_speed,
        penetration) with hysteresis + debounce and the last-interior-point fallback.
    - _Requirements: 1.1, 1.5, 3.1, 3.2, 4.1, 4.3, 4.4_
  - [x] 3.2 Write unit tests for rising-edge detection, hysteresis re-arm, debounce, the
        degenerate-geometry fallback, and outward-velocity removal / tangent preservation.
    - _Requirements: 1.5, 3.1, 3.2, 4.1, 4.3, 4.4_
  - [x] 3.3 [PBT] Write a property test asserting that after any clamp the published
        twist satisfies `dot(v, n) <= 0`, and that the clamped step is never longer than
        the free step.
    - _Requirements: 3.1, 3.3_

- [x] 4. Declare the workspace parameter contract in `TargetManager`
  - Add the `workspace.*` group to `_declare_parameters` with defaults that preserve
    behaviour (`workspace.enabled: false`), including per-arm shoulder/reach/box,
    `workspace.frame`, and the `workspace.event.*` group.
  - Validate `workspace.frame == visualization.frame_id` at startup (fail with a clear
    error otherwise) and construct one `WorkspaceLimiter` per arm.
  - _Requirements: 2.2, 2.4, 2.5_

- [x] 5. Integrate clamping and event emission into the control loop
  - [x] 5.1 In the TELEOP branch of `_update_arm`, when `workspace.enabled` is true, run
        the candidate through the arm's `WorkspaceLimiter`, use the clamped position and
        tangent velocity for the published `QpTarget`, and leave the legacy path
        untouched when disabled. Clamp the init seed once in `real_pose_callback`.
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 2.3, 3.3_
  - [x] 5.2 Add `_publish_boundary_event(arm, result)` publishing
        `triago_qp_msgs/WorkspaceBoundaryEvent` on `workspace.event.topic`, gated by
        `workspace.event.enabled`; create the publisher in `__init__`.
    - _Requirements: 4.1, 4.2, 4.5_
  - [x] 5.3 Write an integration-style node test that drives the reference into a wall and
        asserts every published target is inside the region and exactly one event fires
        per contact.
    - _Requirements: 1.2, 4.1, 4.3_

- [x] 6. Add estimated workspace defaults to the teleop config files
  - Add the `workspace.*` block (disabled by default) with the estimated TIAGo dual-arm
    values to `config/robot.yaml` and `config/grasp_sim.yaml`, with comments pointing to
    `haption_workspace_mapper.py` and the `arm_*_1_link` TF lookup for calibration.
  - _Requirements: 2.2, 2.6_

- [x] 7. Wire `haption_force_manager` to depend on `triago_qp_msgs`
  - Add the `triago_qp_msgs` dependency to `haption_force_manager/package.xml` and
    `CMakeLists.txt` and include the generated header where the base subscribes.
  - _Requirements: 8.3, 8.4_

- [x] 8. Add the pulse overlay to `HapticStrategyBase`
  - [x] 8.1 Add the `feedback.pulse.*` parameters, a subscription to
        `feedback.pulse.event_topic` (`WorkspaceBoundaryEvent`), and `on_boundary_event`
        gating (enabled, active-arm match, feedback enabled, retrigger interval) that
        (re)starts a pulse with intensity-scaled, capped amplitude.
    - _Requirements: 5.3, 7.1, 7.2, 7.3, 7.4_
  - [x] 8.2 Add `compute_pulse_force_haption(t)` (damped sinusoid, zero outside
        `[0, duration]`, self-clamped to `pulse.max_force_n`, zero torque) and, in
        `timer_callback`, sum it with the frame-rotated continuous feedback and clamp the
        sum to `feedback.max_force_n` before publishing on `virtuose/external_force_cmd`.
    - _Requirements: 5.1, 5.2, 5.4, 6.1, 6.2, 6.3_
  - [x] 8.3 [PBT] Write a property/randomised test asserting
        `||f_fb + f_pulse|| <= feedback.max_force_n` for random feedback/trigger/intensity
        inputs and that the pulse force is zero after `duration_s`.
    - _Requirements: 5.2, 6.2, 6.3_

- [x] 9. Add the `pulse_only` strategy
  - Create a `PulseOnlyStrategy` (`compute_feedback_force` returns zero) and register it
    in `feedback_node.cpp` so `feedback:=pulse_only` selects the vibration with no
    continuous feedback.
  - _Requirements: 6.4_

- [x] 10. Add pulse configuration and disabled-by-default behaviour
  - Add the `feedback.pulse.*` block (`enabled: false`) to
    `haption_force_manager/config/haption_feedback.yaml`, ensuring the published wrench
    is unchanged when the pulse is disabled.
  - _Requirements: 5.5, 7.2_

- [x] 11. Wire launch arguments and end-to-end verification
  - [x] 11.1 Ensure the teleop and feedback launch files pass through `workspace.*` and
        `feedback.pulse.*` (and accept `feedback:=pulse_only`), loading the event topic
        consistently on both sides.
    - _Requirements: 4.2, 6.4_
  - [x] 11.2 Add an integration test that runs a feedback strategy with the pulse enabled,
        asserts `virtuose/force_cmd` never exceeds `router.max_force_n` during a pulse, and
        confirms the pulse is suppressed while the clutch is held.
    - _Requirements: 6.1, 6.3, 7.1, 7.2_
