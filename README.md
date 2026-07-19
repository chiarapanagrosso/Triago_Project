# TRIAGo Project

ROS 2 software for the TRIAGo dual-arm mobile manipulator. The repository is implemented as one **dual-runtime architecture**: only the perception source changes between simulation and hardware.

```text
Gazebo ground truth OR RGB-D reconstruction
        -> canonical PerceivedScene and collision geometry
        -> CBF constructor -> whole-body QP
Haption -> teleoperation -> optional ProDMP arbitration
        -> haptic guidance / command blending
        -> experiment manager and human feedback
```

## Build

```bash
rosdep install --from-paths . --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

## Canonical simulation run

Gazebo perception + QP + Haption teleoperation with or without assistance + human feedback:

```bash
# Terminal 1
ros2 launch triago_qp_controller simulation.launch.py world_name:=handover

# Terminal 2: no assistance
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  world_name:=handover strategy:=haption_clutch mode:=pure feedback:=none

# Terminal 2 alternative: force guidance and blending
ros2 launch triago_teleop_arms teleop_arms_sim.launch.py \
  world_name:=handover strategy:=haption_clutch condition:=CFB \
  guidance_renderer:=vector_field

# Terminal 3
ros2 run triago_experiment_manager experiment_manager
```

## Canonical real-robot run

RGB-D perception + QP + Haption teleoperation with or without assistance + human feedback:

```bash
# Terminal 1
ros2 launch triago_qp_controller robot.launch.py use_vision:=true

# Terminal 2
ros2 launch triago_perception world_exploration.launch.py \
  environment:=real expected_objects:=3

# Terminal 3: no assistance
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch mode:=pure feedback:=none

# Terminal 3 alternative: force guidance and blending
ros2 launch triago_teleop_arms teleop_arms_robot.launch.py \
  strategy:=haption_clutch condition:=CFB guidance_renderer:=vector_field

# Terminal 4
ros2 run triago_experiment_manager experiment_manager
```

Wait for `/perception/world_snapshot` before perception-dependent grasping. `C`, `CF`, `CB` and `CFB` select baseline, force guidance, command blending, or both. The `.npz` models under `prodmp_processing/data/left` and `data/right` are required runtime assets and remain versioned. Generated figures, reports, videos and bags are ignored.

## Packages

- [`haption_force_manager`](haption_force_manager/README.md): Composes bounded synchronization, workspace and learned-trajectory feedback for the Haption device.
- [`haption_interface`](haption_interface/README.md): Low-level ROS 2 bridge for the Haption Virtuose device.
- [`prodmp_processing`](prodmp_processing/README.md): Records demonstrations, extracts ProDMP models and generates generalized shared-autonomy references.
- [`shared_autonomy_arbitrator`](shared_autonomy_arbitrator/README.md): Blends operator commands with ProDMP references using confidence-dependent authority.
- [`triago_cbf_constructor`](triago_cbf_constructor/README.md): Constructs collision and joint-limit control-barrier constraints for the QP.
- [`triago_cbf_msgs`](triago_cbf_msgs/README.md): Message definitions for CBF, grasp and handover coordination.
- [`triago_dashboard`](triago_dashboard/README.md): Live and offline plotting tools for control, perception and shared-autonomy experiments.
- [`triago_experiment_manager`](triago_experiment_manager/README.md): Participant, condition, trial, rosbag and human-feedback manager.
- [`triago_perception`](triago_perception/README.md): Provides the canonical scene from Gazebo ground truth or RGB-D reconstruction.
- [`triago_perception_msgs`](triago_perception_msgs/README.md): Typed table, object and scene messages shared by both perception backends.
- [`triago_qp_controller`](triago_qp_controller/README.md): Whole-body QP controller tracking arm and head targets under CBF constraints.
- [`triago_qp_msgs`](triago_qp_msgs/README.md): Target, state, workspace and diagnostic messages for the QP stack.
- [`triago_shared_autonomy_msgs`](triago_shared_autonomy_msgs/README.md): Messages exchanged by ProDMP generation, arbitration and haptic guidance.
- [`triago_teleop_arms`](triago_teleop_arms/README.md): Haption, joypad, keyboard and RViz arm teleoperation with grasp and handover coordination.
