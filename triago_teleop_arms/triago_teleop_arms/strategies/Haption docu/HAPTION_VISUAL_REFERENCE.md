# Haption Integration - Visual Reference Guide

## System Architecture Diagram

```
╔════════════════════════════════════════════════════════════════════════╗
║                         HAPTION TELEOPERATION SYSTEM                  ║
╚════════════════════════════════════════════════════════════════════════╝

┌─────────────────────────────────────────────────────────────────────┐
│                      HAPTION HARDWARE SIDE                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────────────┐                                           │
│  │ Haption Virtuose 6D  │                                           │
│  │ (Physical Device)    │                                           │
│  └──────────┬───────────┘                                           │
│             │                                                        │
│             │ (Network: 127.0.0.1:53210)                            │
│             ↓                                                        │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  haption_interface (C++ Package)                             │  │
│  │  ┌────────────────────────────────────────────────────────┐  │  │
│  │  │ virtuose_server_node (IMPEDANCE mode)                 │  │  │
│  │  │                                                        │  │  │
│  │  │ • VirtuoseAPI wrapper                                 │  │  │
│  │  │ • Reads device pose (150 Hz)                          │  │  │
│  │  │ • Reads device velocity (150 Hz)                      │  │  │
│  │  │ • Publishes ROS 2 topics                              │  │  │
│  │  └────────────────────────────────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────────────────┘  │
│             │                                                        │
└─────────────┼────────────────────────────────────────────────────────┘
              │
              │ ROS 2 Topics
              ├─→ virtuose/pose (Pose)            [150 Hz]
              └─→ virtuose/velocity (Twist)       [150 Hz]
                 virtuose/button (Bool)           [on change]
                 virtuose/force_cmd (Wrench)      [commanded]


┌─────────────────────────────────────────────────────────────────────┐
│                      ROBOT INTEGRATION SIDE                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │  triago_teleop_arms (Python Package)                        │  │
│  │  ┌────────────────────────────────────────────────────────┐ │  │
│  │  │ TargetManager Node (100 Hz Control Loop)             │ │  │
│  │  │                                                        │ │  │
│  │  │ ┌──────────────────────────────────────────────────┐ │ │  │
│  │  │ │ HaptionStrategyBase                            │ │ │  │
│  │  │ │ • Coordinate frame transformation              │ │ │  │
│  │  │ │ • Velocity subscription                        │ │ │  │
│  │  │ │ • State management                             │ │ │  │
│  │  │ └──────────────────────────────────────────────────┘ │ │  │
│  │  │                                                        │ │  │
│  │  │ ┌──────────────────┬──────────────────────────────┐   │ │  │
│  │  │ │ HaptionDirect    │ HaptionClutch              │   │ │  │
│  │  │ │                  │                            │   │ │  │
│  │  │ │ Real-time        │ Clutch-based              │   │ │  │
│  │  │ │ integration      │ + Button subscription      │   │ │  │
│  │  │ └──────────────────┴──────────────────────────────┘   │ │  │
│  │  │                                                        │ │  │
│  │  │ Also supports:                                         │ │  │
│  │  │ • JoypadStrategy                                       │ │  │
│  │  │ • KeyboardStrategy                                     │ │  │
│  │  │ • RVizStrategy                                         │ │  │
│  │  └────────────────────────────────────────────────────────┘ │  │
│  └──────────────────────────────────────────────────────────────┘  │
│             │                                                        │
└─────────────┼────────────────────────────────────────────────────────┘
              │
              │ ROS 2 Topics
              ├─→ /qp/target_state/right (QpTarget)   [100 Hz]
              ├─→ /qp/target_state/left (QpTarget)    [100 Hz]
              ├─→ /visualization_marker/* (Markers)   [100 Hz]
              └─→ /gripper_*/controller/... (Trajectory) [on cmd]


┌─────────────────────────────────────────────────────────────────────┐
│                      QP CONTROLLER & ROBOT                          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  triago_qp_controller                                                │
│  ├── Subscribes: /qp/target_state/[left|right] (QpTarget)          │
│  ├── Solves: QP optimization problem                                │
│  └── Publishes: Motor commands to TRIAGo actuators                  │
│                                                                      │
│  TRIAGo Robot                                                        │
│  ├── Two 7-DOF arms                                                  │
│  ├── Parallel grippers                                               │
│  └── Mobile base                                                     │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Control Flow: Direct Mode

```
USER MOVES HAPTION DEVICE
          ↓
┌─────────────────────────────────────┐
│ haption_interface (150 Hz)          │
│ • Reads: pose[7], velocity[6]       │
│ • Publishes: virtuose/velocity      │
└──────────────┬──────────────────────┘
               ↓
        ┌──────────────────────────────────────────────┐
        │ HaptionStrategyDirect.velocity_callback()    │
        │ ┌────────────────────────────────────────┐   │
        │ │ Transform coordinates:                 │   │
        │ │ v_cmd[0] = -msg.linear.x * K_trans     │   │
        │ │ v_cmd[1] = -msg.linear.y * K_trans     │   │
        │ │ v_cmd[2] =  msg.linear.z * K_trans     │   │
        │ │                                        │   │
        │ │ w_cmd[0] = -msg.angular.x * K_rot      │   │
        │ │ w_cmd[1] = -msg.angular.y * K_rot      │   │
        │ │ w_cmd[2] =  msg.angular.z * K_rot      │   │
        │ └────────────────────────────────────────┘   │
        └──────────────┬───────────────────────────────┘
                       ↓
        ┌──────────────────────────────────────────────┐
        │ TargetManager.control_loop() (100 Hz)        │
        │                                              │
        │ for strategy in strategies:                  │
        │     strategy.control_loop()                  │
        │         ↓                                    │
        │     HaptionStrategyDirect.control_loop()    │
        │     ┌────────────────────────────────────┐  │
        │     │ Integrate velocities:              │  │
        │     │ ref_pos += v_cmd * dt              │  │
        │     │ ref_rot *= Delta_R(w_cmd * dt)     │  │
        │     │                                    │  │
        │     │ Send to manager:                   │  │
        │     │ set_goal_pose(ref_pos, ref_rot)    │  │
        │     │ set_teleop_velocity(v_cmd, w_cmd)  │  │
        │     └────────────────────────────────────┘  │
        └──────────────┬───────────────────────────────┘
                       ↓
        ┌──────────────────────────────────────────────┐
        │ TargetManager Internal Logic                │
        │ • Trajectory generation (Min-Jerk)         │
        │ • Position/velocity publishing             │
        │ • Marker visualization                     │
        └──────────────┬───────────────────────────────┘
                       ↓
        ┌──────────────────────────────────────────────┐
        │ Publish: /qp/target_state/right (QpTarget)  │
        └──────────────┬───────────────────────────────┘
                       ↓
        ┌──────────────────────────────────────────────┐
        │ QP Controller                               │
        │ • Solves optimization                       │
        │ • Sends motor commands                      │
        └──────────────┬───────────────────────────────┘
                       ↓
                ROBOT ARM MOVES
```

---

## Control Flow: Clutch Mode

```
USER MOVES HAPTION DEVICE          USER PRESSES CLUTCH BUTTON
          ↓                                    ↓
    ┌─────────────────┐            ┌──────────────────────────┐
    │virtuose/velocity│            │  virtuose/button (Bool)  │
    └────────┬────────┘            └──────────┬───────────────┘
             ↓                                 ↓
    velocity_callback()           button_callback()
             ↓                                 ↓
    Store: v_cmd, w_cmd           clutch_engaged = True


             ↓ ─────────────────────────────── ↓
    
    TargetManager.control_loop() (100 Hz)
    │
    └─→ for strategy in strategies:
            strategy.control_loop()
            │
            └─→ HaptionStrategyClutch.control_loop()
                
                IF clutch_engaged == False:
                │   pub_v = v_cmd
                │   pub_w = w_cmd
                │   (continue teleoperation)
                ELSE:
                    pub_v = [0, 0, 0]
                    pub_w = [0, 0, 0]
                    (freeze robot)
                
                Send: set_teleop_velocity(pub_v, pub_w)
                
                ↓
            
            [Result: Robot freezes, user can reposition hand]
            
            [User releases button: clutch_engaged = False]
            
            [Robot resumes following hand movements]
```

---

## Mode Selection Flow

```
┌────────────────────────────────┐
│  User Action                   │
├────────────────────────────────┤
│  Option 1: CLI Demo Script     │
│  $ python haption_demo.py      │
│    --mode {direct|clutch}      │
└────────┬───────────────────────┘
         ↓
┌────────────────────────────────┐
│  Argument Parser               │
└────────┬───────────────────────┘
         ↓
┌────────────────────────────────┐
│  Option 2: ROS 2 Launch        │
│  ros2 launch ...               │
│  mode:={direct|clutch}         │
└────────┬───────────────────────┘
         ↓
┌────────────────────────────────┐
│  Option 3: Programmatic        │
│  HaptionStrategyFactory        │
│  .create_strategy('clutch')    │
└────────┬───────────────────────┘
         ↓
┌────────────────────────────────┐
│ HaptionStrategyFactory         │
│ • Validates mode name          │
│ • Returns strategy instance    │
└────────┬───────────────────────┘
         ↓
    HaptionStrategy
    (Direct or Clutch)
         ↓
    TargetManager
    .add_strategy()
         ↓
    ✓ Ready for operation
```

---

## Coordinate Transformation Visualization

```
HAPTION FRAME (Operator's Perspective)
═══════════════════════════════════════

        Up (Z+)
           ↑
           │
    [User] └─→ Back (X+)
           ┌
         Y+ (Right)


TRIAGO FRAME (Robot's Perspective)
═════════════════════════════════════

        Up (Z+)
           ↑
           │
    [Robot]→ Forward (X+)
         ┌
       Y+ (Left)


TRANSFORMATION (180° rotation around Z-axis)
══════════════════════════════════════════════

Haption X (back)    →  -1 × → TRIAGo X (inverted = forward) ✓
Haption Y (right)   →  -1 × → TRIAGo Y (inverted = left)   ✓
Haption Z (up)      →   1 × → TRIAGo Z (unchanged = up)    ✓

Implementation:
    v_triago[0] = -v_haption[0]
    v_triago[1] = -v_haption[1]
    v_triago[2] =  v_haption[2]
```

---

## Class Hierarchy Diagram

```
┌─────────────────────────────┐
│   InputStrategy (ABC)       │
│ (Abstract Base from         │
│  triago_teleop_arms)        │
└────────────┬────────────────┘
             │
    ┌────────┼────────┬─────────────┐
    │        │        │             │
    ↓        ↓        ↓             ↓
    
Joypad   Keyboard  RViz      HaptionStrategyBase (NEW)
Strategy Strategy Strategy   │
                             ├─ Common functionality
                             ├─ Coordinate transforms
                             └─ State management
                             
                             ┌─────────┬─────────┐
                             ↓         ↓
                        HaptionDirect  HaptionClutch
                        (Direct mode)  (Clutch mode)


STRATEGY PATTERN BENEFITS
═════════════════════════

✓ Easy to add new input methods
✓ Each strategy independent
✓ Code reuse via base classes
✓ Runtime strategy switching
✓ Multiple simultaneous strategies
```

---

## Data Type Conversion

```
haption_interface Output       HaptionStrategy Processing         TargetManager Input
════════════════════════════   ══════════════════════════════════  ═════════════════════

geometry_msgs/Twist                     
  linear.x                    velocity_callback()              set_teleop_velocity()
  linear.y         ────→      • Apply K_trans scaling    ───→  float: vx, vy, vz
  linear.z                    • Apply K_rot scaling            float: wx, wy, wz
  angular.x                   • Invert X and Y                  
  angular.y                   • Store in v_cmd, w_cmd      (Called at 100 Hz)
  angular.z                                                

geometry_msgs/Pose                    
  position.x                  (Optional reference)             (Used for initialization)
  position.y        ────→     (State tracking)           ───→  
  position.z                  (Not actively used yet)         
  orientation.*                                                


TARGET OUTPUT FORMAT (QpTarget → QP Controller)
═══════════════════════════════════════════════

QpTarget Message Structure:
┌─────────────────────────────┐
│ position: Point3D           │  ← From integrated v_cmd
│ orientation: Quaternion     │  ← From integrated w_cmd (rotation)
│ linear_velocity: Vector3    │  ← From v_cmd (feedforward)
│ angular_velocity: Vector3   │  ← From w_cmd (feedforward)
└─────────────────────────────┘
         ↓
   QP Controller
```

---

## Frequency Synchronization

```
haption_interface
    ├─ Publishes at: 150 Hz
    │  (every 6.67 ms)
    │
    ├─ ROS subscription buffers messages
    │
    └─→ HaptionStrategy subscribers
        ├─ Receive async (as published)
        │
        └─→ Store in v_cmd, w_cmd variables
            
            ↓
            
        TargetManager.control_loop()
        ├─ Executes at: 100 Hz
        │  (every 10 ms)
        │
        └─→ Reads v_cmd, w_cmd
            ├─ Uses latest available values
            │
            └─→ Integrates and publishes QpTarget
                ├─ Publishes at: 100 Hz
                │  (every 10 ms)
                │
                └─→ QP Controller receives
                    └─ Computes motor commands


RESULT: Haption data (150 Hz) → Smoothed through TargetManager (100 Hz)
        ✓ No data loss, interpolation handled by ROS buffering
        ✓ Frequency mismatch is handled gracefully
        ✓ Latest velocity always available
```

---

## Integration Sequence Diagram

```
Time ─────→

User              haption_interface  HaptionStrategy    TargetManager   QP Controller
 │                       │                   │                │              │
 │                       │                   │                │              │
 │─ Moves Haption ──→    │                   │                │              │
 │                       │                   │                │              │
 │                   [150 Hz cycle]          │                │              │
 │                       │                   │                │              │
 │                       ├─ Read device state│                │              │
 │                       │                   │                │              │
 │                       ├─ Publish Twist ──→ velocity_callback()            │
 │                       │                   │                │              │
 │                       │                   ├─ Transform     │              │
 │                       │                   │                │              │
 │                       │                   ├─ Store v_cmd ──┤              │
 │                       │                   │     w_cmd      │              │
 │                       │                   │                │              │
 │          (150 Hz updates continue)        │    [100 Hz loop triggers]    │
 │                       │                   │    at 10ms     │              │
 │                       │                   │   intervals    │              │
 │                       │                   │                │              │
 │                       │                   │            strategy.
 │                       │                   │            control_loop() ←──┤
 │                       │                   │                │              │
 │                       │                   │            ├─ Integrate      │
 │                       │                   │            │   velocities    │
 │                       │                   │            │                 │
 │                       │                   │            ├─ Call           │
 │                       │                   │            │ set_teleop_     │
 │                       │                   │            │ velocity()      │
 │                       │                   │            │                 │
 │                       │                   │            ├─ Update targets │
 │                       │                   │            │                 │
 │                       │                   │            ├─ Publish       │
 │                       │                   │            │ QpTarget   ─────→ Solve QP
 │                       │                   │            │                 │
 │                       │                   │            │                 ├─ Compute
 │                       │                   │            │                 │ motor cmd
 │                       │                   │            │                 │
 │          (continues)  │                   │            │                 ├─ Send to
 │                       │                   │            │                 │ actuators
 │                       │                   │            │                 │
 │                       │                   │            │                 │
 │ ◄──── Robot arm moves ◄──────────────────────────────────────────────────┤
 │
 ↓

(Cycle repeats: 150 Hz device → 100 Hz teleoperation → Robot motion)
```

---

## File Organization

```
workspace/
├── src/
│   ├── haption_interface/
│   │   ├── src/
│   │   │   └── virtuose_server_node.cpp        [IMPEDANCE mode]
│   │   │   └── virtuose_server_node_VIRTMECH.cpp
│   │   └── scripts/
│   │       └── [utilities]
│   │
│   └── triago_teleop_arms/
│       ├── triago_teleop_arms/
│       │   ├── target_manager.py               [Core - needs small update]
│       │   └── strategies/
│       │       ├── __init__.py                 [UPDATED]
│       │       ├── base_strategy.py            [Existing]
│       │       ├── joypad_strategy.py          [Existing]
│       │       ├── keyboard_strategy.py        [Existing]
│       │       ├── rviz_strategy.py            [Existing]
│       │       │
│       │       ├── haption_strategy_base.py    [NEW] ⭐
│       │       ├── haption_strategy_direct.py  [NEW] ⭐
│       │       ├── haption_strategy_clutch.py  [NEW] ⭐
│       │       └── haption_strategy_factory.py [NEW] ⭐
│       │
│       ├── scripts/
│       │   └── haption_demo.py                 [NEW] ⭐
│       │
│       └── launch/
│           └── haption_teleop.launch.py        [NEW] ⭐
│
└── [Root documentation files] ⭐
    ├── HAPTION_INTEGRATION_SUMMARY.md
    ├── HAPTION_STRATEGY_INTEGRATION.md
    ├── HAPTION_STRATEGY_IMPLEMENTATION.md
    ├── TARGETMANAGER_INTEGRATION.md
    ├── VIRTUOSE_SERVERS_COMPARISON.md
    ├── HAPTION_INTEGRATION_ANALYSIS.md
    └── ...
```

---

This visual reference should help you understand the complete integration architecture!

