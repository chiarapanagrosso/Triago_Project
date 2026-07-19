# prodmp_processing

Records demonstrations, extracts ProDMP models and generates generalized shared-autonomy references.

## Dual simulation and hardware design

The package belongs to one dual-runtime stack. In simulation, Gazebo publishes the canonical scene and collision geometry. On the real robot, the RGB-D pipeline publishes the same `PerceivedScene` contract. The QP, CBF, teleoperation, Haption feedback, shared autonomy and experiment manager are common to both. Simulation uses `use_sim_time:=true`; hardware uses the wall clock.

## Build

```bash
colcon build --packages-select prodmp_processing --symlink-install
source install/setup.bash
```

## Run

```bash
ros2 run prodmp_processing data_recorder_node --ros-args -p arm:=right -p output_dir:=/path/to/demos
ros2 run prodmp_processing extractor_node --ros-args -p arm:=right -p demo_dir:=/path/to/demos
ros2 launch prodmp_processing prodmp_reference.launch.py arm:=right
```

List installed tools with `ros2 pkg executables prodmp_processing`. Launch files are in `launch/`, configuration in `config/`, and non-installed diagnostics can be inspected with `python3 path/to/script.py --help`.
