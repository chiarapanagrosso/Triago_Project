# triago_qp_msgs

Messages of the QP controller's interface: the reference each arm must track,
the measured hand poses, and the learned-path geometry used by the haptic
guidance.

| Message | Topic | Published by | Used by |
| --- | --- | --- | --- |
| `QpTarget`: desired pose, feedforward twist, `duration` | `/qp/target_state/<arm>` | `target_manager` (pure mode), `shared_autonomy_arbitrator` (shared mode), `send_target` | `qp_controller_node`; also `target_manager`, `haption_manager_node`, `data_recorder_node`, the `triago_dashboard` plotters, `haption_force_diagnostics.py` |
| | `/teleop/target_state/<arm>` | `target_manager` (shared mode) | `shared_autonomy_arbitrator`, `haption_manager_node` |
| `QpState`: measured pose and twist of both hands and the head | `/qp_debug/ee_real` | `qp_controller_node` | `target_manager`, `shared_autonomy_arbitrator`, `prodmp_reference_generator`, `handover_task_coordinator`, `haption_manager_node`, `send_target`, `data_recorder_node`, the `triago_dashboard` plotters, `haption_force_diagnostics.py` |
| `GuidanceGeometry`: the learned-path sample the guidance works on, its tangent and covariance, and the renderer | `/arbitrator/guidance_geometry/<arm>` | `shared_autonomy_arbitrator` | `haption_manager_node` |

`QpTarget.duration` is the length of the motion in seconds: `send_target`
sets it, the arbitrator fills it with the learned trajectory's duration, and
`static_plotter` uses it to size its recording.
