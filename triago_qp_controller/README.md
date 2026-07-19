# triago_qp_controller

Whole-body QP controller tracking arm and head targets under CBF constraints.

## Dual simulation and hardware design

The package belongs to one dual-runtime stack. In simulation, Gazebo publishes the canonical scene and collision geometry. On the real robot, the RGB-D pipeline publishes the same `PerceivedScene` contract. The QP, CBF, teleoperation, Haption feedback, shared autonomy and experiment manager are common to both. Simulation uses `use_sim_time:=true`; hardware uses the wall clock.

## Build

```bash
colcon build --packages-select triago_qp_controller --symlink-install
source install/setup.bash
```

## Run

```bash
ros2 launch triago_qp_controller simulation.launch.py world_name:=handover
ros2 launch triago_qp_controller robot.launch.py use_vision:=true
```

List installed tools with `ros2 pkg executables triago_qp_controller`. Launch files are in `launch/`, configuration in `config/`, and non-installed diagnostics can be inspected with `python3 path/to/script.py --help`.
