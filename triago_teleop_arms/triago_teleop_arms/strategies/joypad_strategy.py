from sensor_msgs.msg import Joy
from .base_strategy import InputStrategy

class JoypadStrategy(InputStrategy):
    def init_strategy(self, manager):
        self.manager = manager
        self.sub = self.manager.create_subscription(Joy, '/joy', self.joy_cb, 10)
        
        # Driving parameters
        self.max_vel = 0.2  # m/s
        self.deadzone = 0.05 # Ignore stick values below 5% (anti-drift)
        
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
        if len(msg.axes) < 8 or len(msg.buttons) < 6:
            return

        # Axis Mapping 
        val_x = self.apply_curve(msg.axes[1]) # Left Stick: Front/Back -> X-axis
        val_y = self.apply_curve(msg.axes[0]) # Left Stick: Left/Right -> Y-axis
        val_z = self.apply_curve(msg.axes[4]) # Right Stick: Up/Down -> Z-axis

        # Triggers for angular mode (usually axes 2 for LT and 5 for RT, resting at 1.0, pulled is -1.0)
        lt_pressed = msg.axes[2] < 0.0
        rt_pressed = msg.axes[5] < 0.0

        # ==========================================
        # INDEPENDENT LOGIC FOR LEFT ARM
        # ==========================================
        if msg.buttons[4] == 1: # LB (Left Bumper) button pressed
            if lt_pressed:
                self.manager.set_teleop_velocity('left', 0.0, 0.0, 0.0, val_x, val_y, val_z)
            else:
                self.manager.set_teleop_velocity('left', val_x, val_y, val_z, 0.0, 0.0, 0.0)
                
            if msg.buttons[0] == 1: # Button [A] to Open Left Gripper
                self.manager.move_gripper('left', 'open')
            elif msg.buttons[2] == 1: # Button [X] to Close Left Gripper
                self.manager.move_gripper('left', 'close')
        else:
            # Instant release: acts as a natural watchdog
            if self.manager.mode_left == 'TELEOP':
                self.manager.set_teleop_velocity('left', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


        # ==========================================
        # INDEPENDENT LOGIC FOR RIGHT ARM
        # ==========================================
        if msg.buttons[5] == 1: # RB (Right Bumper) button pressed
            if rt_pressed:
                self.manager.set_teleop_velocity('right', 0.0, 0.0, 0.0, val_x, val_y, val_z)
            else:
                self.manager.set_teleop_velocity('right', val_x, val_y, val_z, 0.0, 0.0, 0.0)
                
            if msg.buttons[0] == 1: # Button [A] to Open Right Gripper
                self.manager.move_gripper('right', 'open')
            elif msg.buttons[2] == 1: # Button [X] to Close Right Gripper
                self.manager.move_gripper('right', 'close')
        else:
            # Instant release: acts as a natural watchdog
            if self.manager.mode_right == 'TELEOP':
                self.manager.set_teleop_velocity('right', 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

            