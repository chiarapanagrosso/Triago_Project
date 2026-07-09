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


### Feature: human-confidence (C_H) decomposition diagnostics

Problem: C_H is a single opaque number; a low value can't be interpreted (real
operator deviation vs over-tight covariance tube at the terminal phase).

- Arbitrator publishes `/arbitrator/confidence_debug_{lin,ang}`
  (Float64MultiArray, 11 floats): [euclidean_err, M_D, M_Da, C_H, sigma_rms,
  err_xyz(3), std_xyz(3)]. Native units (m for lin, rad for ang).
- New plotter `live_plotter_confidence_debug` (entry point + package module)
  decodes it: M_D/M_Da + C_H over time; ||error|| vs tube sigma_rms; per-axis
  |err_i|/std_i; and a text summary telling the story.
- Also: `scripts/debug_replay_prodmp_as_human.py` replays the ProDMP mean as the
  human input to validate C_H in isolation (expect M_D->0, C_H->1).

Confirmed math (q=15, same 2cm offset): 2mm tube -> M_D=10, C_H=0.51; 2cm tube
-> M_D=1, C_H=0.94. So a collapsing C_H at the terminal phase is the tight tube
amplifying a small offset, NOT necessarily a bad operator. Likely fix (future):
regularize Sigma with a floor eigenvalue before inversion, and/or verify phase
alignment (j*) at the terminal phase.

- 2026-07-08: Added C_H decomposition publishers + live_plotter_confidence_debug
  + debug_replay_prodmp_as_human. Python py_compile clean.
