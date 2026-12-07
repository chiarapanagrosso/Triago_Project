# triago_cbf_msgs

Messages between the collision-avoidance CBF, the grasp module and the
shared-autonomy handover.

| Message | Topic | Published by | Used by |
| --- | --- | --- | --- |
| `CBFParams`: the collision constraints `Hb · u ≤ db` (`Hb` row-major, `num_constraints × n_dof`) and the CBF gain | `/triago/cbf_results` | `cbf_constructor_node` | `qp_controller_node` |
| `GraspStateUpdate`: grasp phase of one arm (`IDLE`, `APPROACHING`, `ATTACHED`, `RELEASED`, `HOLDING`) with the object's id, shape and pose | `/grasp_module/grasp_state` | the grasp module in `target_manager` | `cbf_constructor_node` (updates the collision pairs), `shared_autonomy_arbitrator`, `handover_task_coordinator`, `held_object_tracker`, `pick_assistance_gate`, `data_recorder_node` |
| `HandoverSkillActivation`: arms or resets the receiver arm's handover skill, with the object, the two arms and the locked grasp candidate | `handover/left_skill_command` | `handover_task_coordinator` | the receiver's `prodmp_reference_generator`, the grasp module |
| `HandoverSkillReady`: the arbitrator has built the receiver's object-frame trajectory for this object and candidate | `/handover/left_skill_ready` | `shared_autonomy_arbitrator` | `handover_task_coordinator` |
| `CBFVision` | none | none | none |

`HOLDING` comes after `ATTACHED`, once the lift is complete. It changes no
collision pairs: the CBF treats it like `ATTACHED` when it detects a
handover, and the handover coordinator waits for it before arming the
receiver.
`HandoverSkillActivation` and `HandoverSkillReady` are published
transient-local, so a node that starts late still gets the last one.
