from sensor_msgs.msg import Joy
from .base_strategy import InputStrategy

class JoypadStrategy(InputStrategy):
    def init_strategy(self, manager):
        self.manager = manager
        def parameter(name, default):
            manager.declare_parameter(name, default)
            return manager.param(name)
        self.sub = self.manager.create_subscription(Joy, parameter('joypad.topic', 'joy'), self.joy_cb, 10)
        self.max_vel = float(parameter('joypad.max_speed_mps', 0.2))
        self.deadzone = float(parameter('joypad.deadzone', 0.05))
        self.axes = [int(value) for value in parameter('joypad.axes.linear_xyz', [1, 0, 4])]
        self.left_enable_button = int(parameter('joypad.buttons.left_enable', 4))
        self.right_enable_button = int(parameter('joypad.buttons.right_enable', 5))
        self.left_rotation_axis = int(parameter('joypad.axes.left_rotation_modifier', 2))
        self.right_rotation_axis = int(parameter('joypad.axes.right_rotation_modifier', 5))
        self.open_button = int(parameter('joypad.buttons.open_gripper', 0))
        self.close_button = int(parameter('joypad.buttons.close_gripper', 2))
        
        self.manager.get_logger().info(
            "\n[JOYPAD STRATEGY ACTIVE]\n"
            "  HOLD [LB] -> Control LEFT Arm\n"
            "  HOLD [RB] -> Control RIGHT Arm\n"
            "  HOLD [LT]/[RT] as modifier -> Send Angular Velocities\n"
            "  AXES: [Left Stick] X/Y-axis (or Roll/Pitch) | [Right Stick] Z-axis (or Yaw)\n"
        )

    def apply_curve(self, raw_value):
        """Applies deadzone and a cubic curve for high precision on small movements"""
        if abs(raw_value) < self.deadzone:
            return 0.0
        return (raw_value ** 3) * self.max_vel

    def joy_cb(self, msg: Joy):
        # Safety check: ensure the controller has enough axes/buttons
        if len(msg.axes) <= max(*self.axes, self.left_rotation_axis, self.right_rotation_axis) or len(msg.buttons) <= max(self.left_enable_button, self.right_enable_button, self.open_button, self.close_button):
            return

        left_enabled = msg.buttons[self.left_enable_button] == 1
        right_enabled = msg.buttons[self.right_enable_button] == 1
        # A single held shoulder button expresses operator intent. If both are
        # held, preserve the previous selection while retaining the existing
        # independent dual-arm command behaviour below.
        if left_enabled and not right_enabled:
            self.manager.set_active_arm('left', source='joypad')
        elif right_enabled and not left_enabled:
            self.manager.set_active_arm('right', source='joypad')

        # Axis Mapping 
        val_x, val_y, val_z = (self.apply_curve(msg.axes[index]) for index in self.axes)

      
   

        # ==========================================
        # INDEPENDENT LOGIC FOR LEFT ARM
        # ==========================================
        if left_enabled:
            if msg.axes[self.left_rotation_axis] < 0.0:
                self.manager.set_teleop_velocity('left', 0.0, 0.0, 0.0, val_x, val_y, val_z)
            else:
                self.manager.set_teleop_velocity('left', val_x, val_y, val_z, 0.0, 0.0, 0.0)
                
            if msg.buttons[self.open_button] == 1:
                self.manager.request_gripper('left', 'open', source='joypad')
            elif msg.buttons[self.close_button] == 1:
                self.manager.request_gripper('left', 'close', source='joypad')
        else:
            # Instant release: acts as a natural watchdog
            if self.manager.mode_left == 'TELEOP':
                self.manager.set_teleop_velocity('left', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


        # ==========================================
        # INDEPENDENT LOGIC FOR RIGHT ARM
        # ==========================================
        if right_enabled:
            if msg.axes[self.right_rotation_axis] < 0.0:
                self.manager.set_teleop_velocity('right', 0.0, 0.0, 0.0, val_x, val_y, val_z)
            else:
                self.manager.set_teleop_velocity('right', val_x, val_y, val_z, 0.0, 0.0, 0.0)
                
            if msg.buttons[self.open_button] == 1:
                self.manager.request_gripper('right', 'open', source='joypad')
            elif msg.buttons[self.close_button] == 1:
                self.manager.request_gripper('right', 'close', source='joypad')
        else:
            # Instant release: acts as a natural watchdog
            if self.manager.mode_right == 'TELEOP':
                self.manager.set_teleop_velocity('right', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
