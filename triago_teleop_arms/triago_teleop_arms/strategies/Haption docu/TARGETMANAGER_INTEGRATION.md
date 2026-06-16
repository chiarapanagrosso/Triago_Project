# TargetManager Integration Requirements

## Summary

The `HaptionStrategy` classes are designed to work with the existing `TargetManager` architecture without requiring any modifications to the core TargetManager code. However, to fully activate the strategy's `control_loop()`, a small integration point needs to be added.

---

## What's Required

### 1. **Strategy Control Loop Integration** (REQUIRED)

The `HaptionStrategy.control_loop()` method needs to be called by TargetManager's main loop.

**Current TargetManager code** (target_manager.py):
```python
def __init__(self):
    # ... other initialization ...
    self.strategies = []
    self.timer = self.create_timer(self.dt, self.control_loop)

def add_strategy(self, strategy: InputStrategy):
    strategy.init_strategy(self)
    self.strategies.append(strategy)

def control_loop(self):
    # Main control loop at 100 Hz
    # ... existing logic ...
```

**What needs to be added:**

In the `control_loop()` method, after the existing logic, add:

```python
def control_loop(self):
    # ... existing TargetManager logic (publish markers, etc.) ...
    
    # NEW: Call strategy control loops (for Haption and other advanced strategies)
    for strategy in self.strategies:
        if hasattr(strategy, 'control_loop') and callable(getattr(strategy, 'control_loop')):
            strategy.control_loop()
```

**OR, more explicitly:**

```python
def control_loop(self):
    # ... existing TargetManager logic ...
    
    # NEW: Update strategies
    self._update_strategies()

def _update_strategies(self):
    """Call control_loop on all strategies that have it."""
    for strategy in self.strategies:
        try:
            strategy.control_loop()
        except Exception as e:
            self.get_logger().error(f"Error in strategy control loop: {e}")
```

---

### 2. **Verify Strategy Interface** (ALREADY EXISTS)

The `add_strategy()` method already exists and works correctly:

```python
def add_strategy(self, strategy: InputStrategy):
    strategy.init_strategy(self)
    self.strategies.append(strategy)
```

✅ **This is already compatible** with HaptionStrategy.

---

## Current TargetManager Status

### What's Already Available

```python
# Methods available for strategies to call:
self.manager.set_teleop_velocity(arm, vx, vy, vz, wx, wy, wz)
self.manager.set_goal_pose(arm, x, y, z, qx, qy, qz, qw)
self.manager.move_gripper(arm, 'open'|'close')
self.manager.add_strategy(strategy)
self.manager.get_logger()

# Properties available for strategies to read:
self.manager.p_curr_right, self.manager.p_curr_left
self.manager.q_curr_right, self.manager.q_curr_left
self.manager.v_curr_right, self.manager.v_curr_left
self.manager.w_curr_right, self.manager.w_curr_left
self.manager.mode_right, self.manager.mode_left
```

✅ **All of these already exist and are fully functional.**

---

## Detailed Integration Changes

### Location: `triago_teleop_arms/triago_teleop_arms/target_manager.py`

### Current code (lines ~430-447):
```python
def control_loop(self):
    """Main control loop executed at 100Hz."""
    if not self.is_initialized:
        return
    
    now = time.time()
    
    # Update all strategy inputs (existing strategies like Joypad call this)
    # ... existing logic for position/trajectory generation ...
    
    # Publish states
    self._publish_target_states()
    self._publish_markers()
```

### Add after existing logic:
```python
def control_loop(self):
    """Main control loop executed at 100Hz."""
    if not self.is_initialized:
        return
    
    now = time.time()
    
    # Update all strategy inputs (existing strategies like Joypad call this)
    # ... existing logic for position/trajectory generation ...
    
    # Publish states
    self._publish_target_states()
    self._publish_markers()
    
    # NEW: Update advanced strategies (e.g., Haption)
    # These strategies use TargetManager methods to send commands
    self._update_advanced_strategies()

def _update_advanced_strategies(self):
    """Call control_loop on strategies that manage their own integration."""
    for strategy in self.strategies:
        if hasattr(strategy, 'control_loop'):
            try:
                strategy.control_loop()
            except Exception as e:
                self.get_logger().error(
                    f"[STRATEGY ERROR] {strategy.__class__.__name__}: {e}",
                    throttle_duration_sec=2.0
                )
```

---

## Alternative: Simpler Implementation

If adding a new method seems intrusive, this inline version works too:

```python
def control_loop(self):
    """Main control loop executed at 100Hz."""
    if not self.is_initialized:
        return
    
    now = time.time()
    
    # ... existing TargetManager logic ...
    
    # Publish states
    self._publish_target_states()
    self._publish_markers()
    
    # Call control_loop on advanced strategies
    for strategy in self.strategies:
        if hasattr(strategy, 'control_loop'):
            strategy.control_loop()
```

---

## Backward Compatibility

✅ **This change is 100% backward compatible:**

- Existing strategies (Joypad, Keyboard, RViz) don't have `control_loop()` methods
- The `hasattr()` check ensures they're unaffected
- No existing functionality is modified
- Only new strategies with `control_loop()` will be called

---

## Testing the Integration

### Quick Test Script

```python
import rclpy
from triago_teleop_arms.target_manager import TargetManager
from triago_teleop_arms.strategies import HaptionStrategyDirect

rclpy.init()

# Create manager
manager = TargetManager()

# Add strategy
strategy = HaptionStrategyDirect()
manager.add_strategy(strategy)

# Run briefly
print("Running for 5 seconds...")
for i in range(500):  # 100 Hz * 5 seconds
    manager.control_loop()
    rclpy.spin_once(manager, timeout_sec=0.01)

print("Test complete!")
rclpy.shutdown()
```

### Expected Behavior

1. HaptionStrategy initializes
2. Subscribes to `virtuose/velocity` and `virtuose/pose`
3. Every TargetManager cycle, calls `strategy.control_loop()`
4. Strategy sends commands via `manager.set_teleop_velocity()`
5. TargetManager publishes QpTarget messages

---

## Summary of Changes Needed

| File | Changes | Complexity | Status |
|------|---------|-----------|--------|
| `target_manager.py` | Add `_update_advanced_strategies()` method call in `control_loop()` | ⭐ Very Simple | Ready |
| All other files | No changes needed | - | ✅ Complete |

---

## Implementation Checklist

- [ ] Identify `control_loop()` method in `target_manager.py` (line ~430)
- [ ] Add strategy control loop calls (see code above)
- [ ] Test with HaptionStrategyDirect
- [ ] Test with HaptionStrategyClutch
- [ ] Verify no regression with existing strategies
- [ ] Document the change in code comments

---

## Next Steps After Integration

1. **Copy the new strategy files** to the workspace
2. **Update TargetManager** with the control loop integration
3. **Test with demo script:** `python haption_demo.py --mode direct`
4. **Verify with ROS topics:** `ros2 topic echo /qp/target_state/right`
5. **Validate robot motion** with Haption device

---

## Questions & Answers

**Q: Will this break existing strategies?**
A: No. Existing strategies (Joypad, Keyboard) don't have `control_loop()` methods, so the `hasattr()` check will skip them.

**Q: What if a strategy's `control_loop()` throws an error?**
A: The try/except catches it and logs the error without crashing the main loop.

**Q: Can multiple strategies run simultaneously?**
A: Yes! The loop calls `control_loop()` on all strategies. They share the TargetManager's `set_teleop_velocity()` method, so the last one to update "wins" that cycle. This is intentional.

**Q: What's the performance impact?**
A: Minimal. We're adding a loop and method calls. HaptionStrategy `control_loop()` is lightweight (just velocity integration and one method call).

