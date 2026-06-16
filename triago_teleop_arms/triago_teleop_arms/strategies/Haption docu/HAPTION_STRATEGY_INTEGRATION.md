# Haption Strategy Integration Guide

## Overview

The Haption strategies integrate Haption Virtuose 6D device teleoperation into the `triago_teleop_arms` package using the Strategy Pattern. This provides clean integration with existing teleoperation infrastructure.

---

## Architecture

### New Files Created

```
triago_teleop_arms/
├── triago_teleop_arms/strategies/
│   ├── haption_strategy_base.py          # Base class with common logic
│   ├── haption_strategy_direct.py        # Direct teleoperation mode
│   ├── haption_strategy_clutch.py        # Clutch-based teleoperation mode
│   ├── haption_strategy_factory.py       # Factory for strategy selection
│   └── __init__.py                       # Updated with new exports
├── scripts/
│   └── haption_demo.py                   # Demo launcher script
└── launch/
    └── haption_teleop.launch.py          # ROS 2 launch file
```

### System Flow

```
haption_interface (IMPEDANCE mode)
    ↓
    virtuose/pose (Pose)        virtuose/velocity (Twist)
    ↓                           ↓
┌───────────────────────────────────────────┐
│   TargetManager (100 Hz)                  │
│   ┌─────────────────────────────────────┐ │
│   │ HaptionStrategy (Base)              │ │
│   ├─────────────────────────────────────┤ │
│   │ • Coordinate frame transformation   │ │
│   │ • Velocity/pose subscription        │ │
│   └─────────────────────────────────────┘ │
│   ┌─────────────────────────────────────┐ │
│   │ HaptionStrategyDirect OR Clutch     │ │
│   ├─────────────────────────────────────┤ │
│   │ • Velocity integration              │ │
│   │ • Position interpolation            │ │
│   │ • Clutch engagement (optional)      │ │
│   └─────────────────────────────────────┘ │
└───────────────────────────────────────────┘
    ↓
    QpTarget
    ↓
QP Controller
    ↓
TRIAGo Arms
```

---

## Modes

### DIRECT Mode (`HaptionStrategyDirect`)

**When to use:** Intuitive, continuous teleoperation where the robot constantly follows the operator's hand.

**Behavior:**
- Subscribes to `virtuose/velocity` (Twist messages at 150 Hz)
- Integrates velocities to generate target positions
- Applies coordinate frame transformation (180° Z-axis rotation)
- Continuously sends target commands to TargetManager
- No clutch/hold mechanism

**Advantages:**
- ✅ Intuitive real-time control
- ✅ Minimal latency
- ✅ Direct 1:1 mapping between hand and tool

**Disadvantages:**
- ❌ Operator must maintain hand position while adjusting grip
- ❌ Difficult for large movements requiring hand repositioning

### CLUTCH Mode (`HaptionStrategyClutch`)

**When to use:** Precise teleoperation where the operator needs to reposition their hand without affecting the robot.

**Behavior:**
- Subscribes to `virtuose/velocity` and `virtuose/button`
- **Clutch engaged (button pressed):** Robot freezes in place, zero velocity sent
- **Clutch released (button released):** Normal teleoperation resumes
- Same coordinate transformation as Direct mode
- Allows operator to reposition hand while robot stays stationary

**Advantages:**
- ✅ Can reposition hand without affecting robot
- ✅ Better for large workspace movements
- ✅ More precise control (operator can use full arm)

**Disadvantages:**
- ❌ Requires clutch button on device
- ❌ Less intuitive (two-step control process)

---

## Usage

### Method 1: Using Demo Script

```bash
# Direct teleoperation
cd /home/cpanagro/exchange/ros2_ws
python src/triago_teleop_arms/scripts/haption_demo.py --mode direct

# Clutch-based teleoperation
python src/triago_teleop_arms/scripts/haption_demo.py --mode clutch

# List available modes
python src/triago_teleop_arms/scripts/haption_demo.py --list-modes

# Dual input: Haption (clutch) + Joypad
python src/triago_teleop_arms/scripts/haption_demo.py --mode clutch --with-joypad
```

### Method 2: Using ROS 2 Launch

```bash
# Direct teleoperation
ros2 launch triago_teleop_arms haption_teleop.launch.py mode:=direct

# Clutch-based teleoperation
ros2 launch triago_teleop_arms haption_teleop.launch.py mode:=clutch
```

### Method 3: Programmatic Usage

```python
from triago_teleop_arms.target_manager import TargetManager
from triago_teleop_arms.strategies import HaptionStrategyFactory

# Initialize TargetManager
target_manager = TargetManager()

# Create Haption strategy (choose mode)
strategy = HaptionStrategyFactory.create_strategy('clutch')

# Add strategy to manager
target_manager.add_strategy(strategy)

# Start control loop
rclpy.spin(target_manager)
```

### Method 4: Combining Multiple Strategies

```python
from triago_teleop_arms.target_manager import TargetManager
from triago_teleop_arms.strategies import (
    HaptionStrategyDirect,
    JoypadStrategy,
    KeyboardStrategy
)

target_manager = TargetManager()

# Add multiple strategies (they work independently)
haption = HaptionStrategyDirect()
joypad = JoypadStrategy()
keyboard = KeyboardStrategy()

target_manager.add_strategy(haption)
target_manager.add_strategy(joypad)
target_manager.add_strategy(keyboard)

# User can switch between them at runtime
rclpy.spin(target_manager)
```

---

## Configuration Parameters

### Coordinate Frame Transformation

Both strategies apply the same coordinate transformation:

```python
K_trans = 1.0  # Translational scale factor (velocity)
K_rot = 1.0    # Rotational scale factor (angular velocity)
```

**To adjust workspace scaling:**

Edit `haption_strategy_base.py`:
```python
self.K_trans = 0.5  # Half speed for more precision
self.K_rot = 0.8    # Slower rotation
```

Or modify during runtime:
```python
strategy.K_trans = 0.5
strategy.K_rot = 0.8
```

### Task Dimension

```python
self.task_dim = 6.0  # Full 6D control (position + orientation)
# self.task_dim = 5.0  # Free rotation around approach axis (alternative)
```

### Control Frequency

```python
self.freq = 150.0  # Hz (matched to haption_interface frequency)
self.dt = 1.0 / self.freq  # Time step
```

---

## Coordinate Frame Transformation

### Haption vs TRIAGo Frames

The transformation accounts for the different physical arrangements:

```
Haption Frame (Operator Side):          TRIAGo Frame (Robot Side):
  X: toward operator (back)        →      X: away from operator (forward)
  Y: to operator's right            →      Y: to operator's left
  Z: up (common)                  →      Z: up (common)
```

### Implementation

Achieved by **inverting X and Y components** of velocities:

```python
v_transformed[0] = -v_haption[0]  # X inverted
v_transformed[1] = -v_haption[1]  # Y inverted
v_transformed[2] =  v_haption[2]  # Z unchanged

w_transformed[0] = -w_haption[0]  # Angular X inverted
w_transformed[1] = -w_haption[1]  # Angular Y inverted
w_transformed[2] =  w_haption[2]  # Angular Z unchanged
```

This is equivalent to a **180° rotation around the Z-axis**.

---

## ROS Topics

### Subscriptions

| Topic | Message Type | Source | Frequency | Purpose |
|-------|--------------|--------|-----------|---------|
| `virtuose/velocity` | `geometry_msgs/Twist` | `haption_interface` | 150 Hz | Device velocity/angular velocity |
| `virtuose/pose` | `geometry_msgs/Pose` | `haption_interface` | 150 Hz | Device pose (optional, for reference) |
| `virtuose/button` | `std_msgs/Bool` | `haption_interface` | On change | Clutch button state (clutch mode only) |
| `/qp_debug/ee_real` | `triago_qp_msgs/QpState` | QP Controller | 100 Hz | Current robot end-effector state |

### Publications

| Topic | Message Type | Frequency | Purpose |
|-------|--------------|-----------|---------|
| `/qp/target_state/right` | `triago_qp_msgs/QpTarget` | 100 Hz | Target commands to QP controller |
| `/visualization_marker/right` | `visualization_msgs/Marker` | 100 Hz | RViz visualization markers |

---

## Important Notes

### Clutch Mode Requirements

The clutch mode requires the `virtuose_server_node` to publish a button state on the `virtuose/button` topic.

**Current Status:** The provided `virtuose_server_node.cpp` does NOT publish this topic.

**Solutions:**

1. **Modify haption_interface** to add button publisher:
   ```cpp
   // In virtuose_server_node.cpp
   button_pub_ = this->create_publisher<std_msgs::msg::Bool>("virtuose/button", 10);
   
   // In TimerCallback()
   int button_state = 0;
   virtGetButton(VC, &button_state);
   std_msgs::msg::Bool btn_msg;
   btn_msg.data = (button_state != 0);
   button_pub_->publish(btn_msg);
   ```

2. **Use external button mapping** via Joy messages from a gamepad

3. **Disable clutch** and use direct mode as fallback

---

## Troubleshooting

### "Waiting for initial TRIAGo pose..."

**Problem:** Strategy won't start
**Cause:** TargetManager hasn't received initial pose from QP controller
**Solution:** Ensure QP controller is running and `/qp_debug/ee_real` is being published

```bash
ros2 topic echo /qp_debug/ee_real
```

### "Failed to subscribe to clutch button"

**Problem:** Clutch mode doesn't engage/release
**Cause:** `virtuose/button` topic not published
**Solution:** See "Clutch Mode Requirements" above

### Robot moves very slowly/quickly

**Problem:** Teleoperation response doesn't match expectations
**Cause:** `K_trans` or `K_rot` scaling factors
**Solution:** Adjust parameters in strategy initialization:

```python
strategy.K_trans = 1.5  # Make it faster
strategy.K_rot = 0.8    # Make rotation slower
```

### Jerky or delayed motion

**Problem:** Teleoperation not smooth
**Cause:** Frequency mismatch between haption_interface (150 Hz) and TargetManager (100 Hz)
**Solution:** This is expected due to different frequencies. Add interpolation if needed.

---

## Integration Checklist

- [ ] `haption_interface/virtuose_server_node` running (IMPEDANCE mode)
- [ ] QP Controller running and publishing `/qp_debug/ee_real`
- [ ] Strategy mode selected (direct or clutch)
- [ ] For clutch mode: Button publisher active on `virtuose/button`
- [ ] TargetManager initialized with Haption strategy
- [ ] RViz showing visualization markers (optional)
- [ ] Test with low speed first before full-speed operation

---

## Implementation Details

### Velocity Integration

The strategy integrates 6D velocities to generate target poses:

```python
# Position integration (simple Euler)
p_new = p_old + v * dt

# Rotation integration (using axis-angle representation)
w_hat = Rotation.from_rotvec(w * dt)
R_new = w_hat * R_old  # Left multiplication = global frame
```

### Coordinate Frame Mapping

The transformation is applied in the `velocity_callback()` method of the base class, which all subclasses inherit. This ensures consistency across all strategies.

---

## Future Enhancements

- [ ] Add force feedback from robot to haptic device
- [ ] Implement workspace boundaries (soft limits)
- [ ] Add acceleration profiles for smoother motion
- [ ] Support dual-arm control (left + right)
- [ ] Gripper integration with haptic feedback
- [ ] Performance optimization (reduce latency)

