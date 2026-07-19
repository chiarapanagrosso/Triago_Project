# shared_autonomy_arbitrator

Blends operator commands with ProDMP references using confidence-dependent authority.

## Dual simulation and hardware design

The package belongs to one dual-runtime stack. In simulation, Gazebo publishes the canonical scene and collision geometry. On the real robot, the RGB-D pipeline publishes the same `PerceivedScene` contract. The QP, CBF, teleoperation, Haption feedback, shared autonomy and experiment manager are common to both. Simulation uses `use_sim_time:=true`; hardware uses the wall clock.

## Build

```bash
colcon build --packages-select shared_autonomy_arbitrator --symlink-install
source install/setup.bash
```

## Run

```bash
ros2 run shared_autonomy_arbitrator arbitrator_node
```

List installed tools with `ros2 pkg executables shared_autonomy_arbitrator`. Launch files are in `launch/`, configuration in `config/`, and non-installed diagnostics can be inspected with `python3 path/to/script.py --help`.
