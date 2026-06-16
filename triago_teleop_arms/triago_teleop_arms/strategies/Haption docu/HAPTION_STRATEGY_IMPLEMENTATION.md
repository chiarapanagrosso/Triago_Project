# Haption Strategy Implementation Comparison

## File Structure

```
NEW HAPTION INTEGRATION
================================================================================

triago_teleop_arms/
├── triago_teleop_arms/
│   └── strategies/
│       ├── __init__.py                          [UPDATED]
│       ├── base_strategy.py                     [EXISTING]
│       ├── joypad_strategy.py                   [EXISTING]
│       ├── keyboard_strategy.py                 [EXISTING]
│       ├── rviz_strategy.py                     [EXISTING]
│       │
│       ├── haption_strategy_base.py             [NEW] ⭐
│       │   └── Abstract base with common logic
│       │
│       ├── haption_strategy_direct.py           [NEW] ⭐
│       │   └── Direct velocity integration
│       │
│       ├── haption_strategy_clutch.py           [NEW] ⭐
│       │   └── Clutch-based with engagement
│       │
│       └── haption_strategy_factory.py          [NEW] ⭐
│           └── Factory for mode selection
│
├── scripts/
│   └── haption_demo.py                          [NEW] ⭐
│       └── Demo launcher with CLI
│
└── launch/
    └── haption_teleop.launch.py                 [NEW] ⭐
        └── ROS 2 launch configuration
```

---

## Strategy Class Hierarchy

```
InputStrategy (Abstract Base)
    │
    ├── JoypadStrategy
    ├── KeyboardStrategy
    ├── RVizStrategy
    │
    └── HaptionStrategyBase (NEW) ⭐
            │
            ├─── Common functionality:
            │    • Coordinate transformation
            │    • Velocity/Pose subscriptions
            │    • State management
            │
            ├── HaptionStrategyDirect (NEW) ⭐
            │   └── Implementation:
            │       • Velocity integration
            │       • Real-time position tracking
            │
            └── HaptionStrategyClutch (NEW) ⭐
                └── Implementation:
                    • Velocity integration
                    • Clutch button engagement
                    • Freeze-on-engage logic
```

---

## Direct vs Clutch Comparison

### Code Structure

**HaptionStrategyDirect**
```
init_strategy()
    └─ Subscribe to virtuose/velocity
    └─ Initialize reference pose from TargetManager
    
velocity_callback()
    └─ Apply coordinate transformation
    └─ Store in self.v_cmd, self.w_cmd
    
control_loop()
    └─ Integrate velocities continuously
    └─ Send target to TargetManager
    └─ Always active (no hold)
```

**HaptionStrategyClutch**
```
init_strategy()
    └─ Subscribe to virtuose/velocity
    └─ Subscribe to virtuose/button ⭐ ADDED
    └─ Initialize reference pose from TargetManager
    
velocity_callback()
    └─ Apply coordinate transformation
    └─ Store in self.v_cmd, self.w_cmd
    
button_callback() ⭐ NEW
    └─ Update self.clutch_engaged state
    └─ Log clutch transitions
    
control_loop()
    └─ IF clutch_engaged:
    │   └─ Send zero velocity (freeze)
    └─ ELSE:
        └─ Integrate velocities normally
        └─ Send target to TargetManager
```

### Behavior Comparison

| Scenario | Direct | Clutch |
|----------|--------|--------|
| **Normal Operation** | Robot follows hand continuously | Robot follows hand when released |
| **Button Pressed** | No effect (no button subscription) | Robot freezes, velocities = 0 |
| **Hand Repositioning** | Robot moves during reposition | Robot stays still during reposition |
| **Use Case** | Small workspace, intuitive control | Large workspace, precise positioning |

---

## Data Flow Comparison

### Direct Mode

```
virtuose/velocity (150 Hz)
    ↓
velocity_callback()
    └─ Transform coordinates
    └─ Store: v_cmd, w_cmd
    ↓
TargetManager control_loop (100 Hz)
    └─ Call: haption_strategy.control_loop()
        └─ Integrate velocities
        └─ Generate target pose
        └─ Call: manager.set_teleop_velocity()
            └─ CONTINUOUS integration
    ↓
QpTarget → QP Controller
```

### Clutch Mode

```
virtuose/velocity (150 Hz)           virtuose/button (async)
    ↓                                   ↓
velocity_callback()                 button_callback()
    └─ Transform coordinates        └─ Update clutch_engaged
    └─ Store: v_cmd, w_cmd          └─ Log state change
    ↓                                   ↓
TargetManager control_loop (100 Hz)
    └─ Call: haption_strategy.control_loop()
        └─ IF clutch_engaged:
        │   └─ pub_v = [0, 0, 0]
        │   └─ pub_w = [0, 0, 0]
        └─ ELSE:
            └─ Integrate velocities
            └─ Generate target pose
            └─ pub_v = v_cmd
            └─ pub_w = w_cmd
        └─ Call: manager.set_teleop_velocity(pub_v, pub_w)
    ↓
QpTarget → QP Controller
```

---

## Key Implementation Details

### Shared Base Class (`HaptionStrategyBase`)

**Purpose:** Avoid code duplication by sharing common logic

**Provided Methods:**
```python
def init_strategy(manager)
    └─ Setup subscriptions to virtuose/velocity and virtuose/pose

def velocity_callback(msg)
    └─ Apply coordinate transformation
    └─ Store transformed velocities

def pose_callback(msg)
    └─ Store reference pose (optional)

def transform_velocity_to_triago_frame()
    └─ Helper to get transformed velocities

def get_logger()
    └─ Proxy to manager's logger
```

**Subclass Responsibilities:**

HaptionStrategyDirect:
- Implement `control_loop()` with continuous integration

HaptionStrategyClutch:
- Implement `button_callback()` for clutch engagement
- Implement `control_loop()` with conditional integration based on clutch state

### Coordinate Transformation

Applied once in `HaptionStrategyBase.velocity_callback()`:

```python
# Haption Base (X: back, Y: right) → TRIAGo Base (X: forward, Y: left)
self.v_cmd[0] = -msg.linear.x * self.K_trans   # X inverted
self.v_cmd[1] = -msg.linear.y * self.K_trans   # Y inverted
self.v_cmd[2] =  msg.linear.z * self.K_trans   # Z unchanged

self.w_cmd[0] = -msg.angular.x * self.K_rot    # Angular X inverted
self.w_cmd[1] = -msg.angular.y * self.K_rot    # Angular Y inverted
self.w_cmd[2] =  msg.angular.z * self.K_rot    # Angular Z unchanged
```

This transformation is:
- ✅ Applied at the source (consistent across both strategies)
- ✅ Equivalent to 180° rotation around Z-axis
- ✅ Matches proven implementation from `haption_teleoperation` package

---

## Integration with TargetManager

### How Strategies are Called

```python
class TargetManager(Node):
    def __init__(self):
        self.strategies = []
        self.timer = self.create_timer(0.01, self.control_loop)  # 100 Hz
    
    def add_strategy(self, strategy):
        strategy.init_strategy(self)
        self.strategies.append(strategy)
    
    def control_loop(self):
        for strategy in self.strategies:
            strategy.control_loop()  # Called at 100 Hz
```

### Calling Manager Methods from Strategy

HaptionStrategy can call these manager methods:

```python
# Set velocity directly (bypasses trajectory generation)
self.manager.set_teleop_velocity('right', vx, vy, vz, wx, wy, wz)

# Set goal pose (uses Min-Jerk trajectory generation)
self.manager.set_goal_pose('right', x, y, z, qx, qy, qz, qw)

# Control gripper
self.manager.move_gripper('right', 'open')
self.manager.move_gripper('right', 'close')

# Get logger
self.manager.get_logger().info("message")

# Access current state
self.manager.p_curr_right  # Current position
self.manager.q_curr_right  # Current orientation (quaternion)
```

---

## Factory Pattern Implementation

### HaptionStrategyFactory

**Purpose:** Provide a clean interface for creating strategies

```python
# Usage
strategy = HaptionStrategyFactory.create_strategy('direct')
# or
strategy = HaptionStrategyFactory.create_strategy('clutch')

# List available modes
modes = HaptionStrategyFactory.get_available_modes()
# → ['direct', 'clutch']

# Print information
HaptionStrategyFactory.print_modes(logger)
```

**Benefits:**
- ✅ Extensible (easy to add new modes)
- ✅ Error handling (validates mode names)
- ✅ Discoverable (list available modes)
- ✅ Decoupled (caller doesn't need to import specific classes)

---

## Launch and Demo Scripts

### haption_demo.py

**Features:**
- CLI argument parsing for mode selection
- Optional Joypad strategy addition
- Optional Keyboard strategy addition
- Combination of multiple input strategies
- Clear logging and status messages

**Usage:**
```bash
# Direct mode
python haption_demo.py --mode direct

# Clutch mode with joypad
python haption_demo.py --mode clutch --with-joypad

# List available modes
python haption_demo.py --list-modes
```

### haption_teleop.launch.py

**Features:**
- ROS 2 launch file for automated startup
- Parameterized mode selection
- Namespace support for multi-instance
- Debug logging options

**Usage:**
```bash
ros2 launch triago_teleop_arms haption_teleop.launch.py mode:=direct
ros2 launch triago_teleop_arms haption_teleop.launch.py mode:=clutch namespace:=teleop_1
```

---

## Testing Strategies

### Direct Mode Testing

```python
def test_direct_strategy():
    manager = TargetManager()
    strategy = HaptionStrategyDirect()
    manager.add_strategy(strategy)
    
    # Simulate velocity input
    msg = Twist()
    msg.linear.x = 0.1
    msg.linear.y = 0.0
    msg.linear.z = 0.0
    
    strategy.velocity_callback(msg)
    # Check: v_cmd[0] should be -0.1 (transformed)
    assert strategy.v_cmd[0] == -0.1 * strategy.K_trans
```

### Clutch Mode Testing

```python
def test_clutch_strategy():
    manager = TargetManager()
    strategy = HaptionStrategyClutch()
    manager.add_strategy(strategy)
    
    # Simulate clutch engagement
    button_msg = Bool(data=True)
    strategy.button_callback(button_msg)
    assert strategy.clutch_engaged == True
    
    # During control_loop with clutch engaged
    # Should send zero velocity
```

---

## Comparison with Original haption_teleoperation

| Aspect | Original | New Strategy |
|--------|----------|--------------|
| **Location** | Separate package | Integrated into triago_teleop_arms |
| **Framework** | Standalone nodes | Strategy pattern within TargetManager |
| **Output** | Float64MultiArray to custom topics | QpTarget to QP controller |
| **Gripper Control** | Manual scripting | Integrated via TargetManager |
| **Mode Selection** | Different launch files | Parameter/Factory selection |
| **Device Switching** | Requires restart | Runtime strategy switching |
| **Compatibility** | QP controller dependent on custom interface | Native QpTarget messages |

---

## Advantages of New Implementation

✅ **Cleaner Architecture**
- Integrated into proven TargetManager framework
- Strategy pattern allows easy addition of new input methods

✅ **Better Code Reuse**
- Shared base class prevents duplication
- Common coordinate transformation logic

✅ **Flexible Mode Selection**
- Factory pattern for runtime selection
- Multiple strategies can coexist

✅ **Native QP Controller Integration**
- Uses QpTarget messages (standard interface)
- Gripper control included

✅ **Easier Maintenance**
- Changes to TargetManager benefit all strategies
- Centralized transformation logic

✅ **Tested Pattern**
- Joypad, Keyboard, and RViz strategies already use this pattern
- Proven, production-ready architecture

