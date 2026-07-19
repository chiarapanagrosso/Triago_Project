# haption_force_manager

Composes bounded synchronization, workspace and learned-trajectory feedback for the Haption device.

## Dual simulation and hardware design

The package belongs to one dual-runtime stack. In simulation, Gazebo publishes the canonical scene and collision geometry. On the real robot, the RGB-D pipeline publishes the same `PerceivedScene` contract. The QP, CBF, teleoperation, Haption feedback, shared autonomy and experiment manager are common to both. Simulation uses `use_sim_time:=true`; hardware uses the wall clock.

## Build

```bash
colcon build --packages-select haption_force_manager --symlink-install
source install/setup.bash
```

## Run

```bash
ros2 launch haption_force_manager haption_feedback.launch.py
```

List installed tools with `ros2 pkg executables haption_force_manager`. Launch files are in `launch/`, configuration in `config/`, and non-installed diagnostics can be inspected with `python3 path/to/script.py --help`.
