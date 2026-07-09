# Context: `feature/shared-autonomy-arbitrator`

> Living working-doc for Kiro + the developer. Keep this updated as we implement.
> Branch: `feature/shared-autonomy-arbitrator` (open PR
> [#1](https://github.com/chiarapanagrosso/Triago_Project/pull/1)).
> Repo root in sandbox: `/projects/sandbox/Triago_Project`.

_Last updated: 2026-07-08._

---

## 0. TL;DR

This branch adds a **shared-autonomy arbitration layer** for the bimanual TIAGo
teleoperation stack. A human teleoperates via a Haption device; a learned
**ProDMP** trajectory distribution provides an autonomous reference. The
`shared_autonomy_arbitrator` node blends the two based on **confidence** and
renders **covariance-scaled haptic guidance** on the handle. It sits between the
teleop `target_manager` and the QP controller.

```
Haption device -> target_manager (teleop.mode='shared')
                     |  publishes QpTarget(pose+twist)
                     v
              /teleop/target_state/<arm>
                     |
                     v
        +-------------------------------+
        |  shared_autonomy_arbitrator    |
        |  (ProDMP dist + confidence)    |
        +-------------------------------+
         |                            |
         v                            v
  /qp/target_state/<arm>     /arbitrator/blended_reference/<arm>
   -> QP controller               -> blended_guidance strategy (haptic)
         |
         v
  /arbitrator/guidance_target/<arm>
   -> trajectory_guidance strategy (covariance-scaled haptic)
```

## 1. Recent feature: input blending + `blended_guidance` haptic support

- Arbitrator now ALWAYS integrates `v_cmd` and publishes on
  `/arbitrator/blended_reference/<arm>` (new topic/param).
- QP forwarding still gated by `guidance_mode`.
- New `BlendedGuidanceStrategy` (`feedback:=blended_guidance`): constant-stiffness
  proportional spring toward the blended command (NOT covariance-scaled).
- Run config: `mode:=shared` + `guidance_mode: haptic_and_blending` +
  `feedback:=blended_guidance`.

## 2. Working log

- 2026-07-08: Initial branch analysis; created context file.
- 2026-07-08: Implemented blended_reference publisher in arbitrator + new
  blended_guidance_strategy.hpp + config/launch wiring. Pushed directly to
  feature/shared-autonomy-arbitrator.
