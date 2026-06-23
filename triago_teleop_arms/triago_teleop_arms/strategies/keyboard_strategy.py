import sys
import select
import termios
import tty
import threading
import atexit
from .base_strategy import InputStrategy

class KeyboardStrategy(InputStrategy):
    def init_strategy(self, manager):
        self.manager = manager
        manager.declare_parameter('keyboard.max_speed_mps', 0.2)
        manager.declare_parameter('keyboard.watchdog_timeout_s', 0.2)
        self.max_vel = float(manager.param('keyboard.max_speed_mps'))
        self.watchdog_timeout_ns = int(float(manager.param('keyboard.watchdog_timeout_s')) * 1e9)
        
        # KEYBOARD BINDINGS FOR LEFT ARM (WASD + QE)
        self.left_bindings = {
            'q': ( 1.0,  0.0,  0.0, 0.0, 0.0, 0.0), # Front
            'e': (-1.0,  0.0,  0.0, 0.0, 0.0, 0.0), # Back
            'a': ( 0.0,  1.0,  0.0, 0.0, 0.0, 0.0), # Left
            'd': ( 0.0, -1.0,  0.0, 0.0, 0.0, 0.0), # Right
            'w': ( 0.0,  0.0,  1.0, 0.0, 0.0, 0.0), # Up
            's': ( 0.0,  0.0, -1.0, 0.0, 0.0, 0.0), # Down
            'z': ( 0.0,  0.0,  0.0, 1.0, 0.0, 0.0), # Roll +
            'c': ( 0.0,  0.0,  0.0,-1.0, 0.0, 0.0), # Roll -
            'x': ( 0.0,  0.0,  0.0, 0.0, 1.0, 0.0), # Pitch +
            'v': ( 0.0,  0.0,  0.0, 0.0,-1.0, 0.0), # Pitch -
            't': ( 0.0,  0.0,  0.0, 0.0, 0.0, 1.0), # Yaw +
            'g': ( 0.0,  0.0,  0.0, 0.0, 0.0,-1.0), # Yaw -
        }
        

        # KEYBOARD BINDINGS FOR RIGHT ARM (Arrows + OL)
        self.right_bindings = {
            'o': ( 1.0,  0.0,  0.0, 0.0, 0.0, 0.0), # Front
            'l': (-1.0,  0.0,  0.0, 0.0, 0.0, 0.0), # Back
            '\x1b[D': ( 0.0,  1.0,  0.0, 0.0, 0.0, 0.0), # Left
            '\x1b[C': ( 0.0, -1.0,  0.0, 0.0, 0.0, 0.0), # Right
            '\x1b[A': ( 0.0,  0.0,  1.0, 0.0, 0.0, 0.0), # Up
            '\x1b[B': ( 0.0,  0.0, -1.0, 0.0, 0.0, 0.0), # Down
            'u': ( 0.0,  0.0,  0.0, 1.0, 0.0, 0.0), # Roll +
            'j': ( 0.0,  0.0,  0.0,-1.0, 0.0, 0.0), # Roll -
            'i': ( 0.0,  0.0,  0.0, 0.0, 1.0, 0.0), # Pitch +
            'k': ( 0.0,  0.0,  0.0, 0.0,-1.0, 0.0), # Pitch -
            'y': ( 0.0,  0.0,  0.0, 0.0, 0.0, 1.0), # Yaw +
            'h': ( 0.0,  0.0,  0.0, 0.0, 0.0,-1.0), # Yaw -
        }

        # Init Watchdog Timer to stop robot at button release
        self.last_key_left = manager.get_clock().now()
        self.last_key_right = manager.get_clock().now()
        self.manager.create_timer(0.1, self.watchdog_timer)

        self.fd = sys.stdin.fileno()
        # Save standard settings to restore later
        self.original_settings = termios.tcgetattr(self.fd)
        # Register atexit to guarantee terminal restoration even if ROS 2 crashes
        atexit.register(self.restore_terminal)

        # Apply cbreak mode PERMANENTLY for the life of the node:
        # Disable ICANON (buffered input) and ECHO (printing typed keys).
        # We explicitly LEAVE OPOST enabled so ROS 2 logs format correctly (\r\n).
        new_settings = termios.tcgetattr(self.fd)
        new_settings[3] = new_settings[3] & ~(termios.ICANON | termios.ECHO)
        termios.tcsetattr(self.fd, termios.TCSANOW, new_settings)
        
        # Start a separate thread to read the keyboard without blocking ROS 2
        self.thread = threading.Thread(target=self.keyboard_loop)
        self.thread.daemon = True
        self.thread.start()
        
        self.manager.get_logger().info(
            "Keyboard Strategy Active\n"
            "LEFT ARM:  [W/S] Z-axis | [A/D] Y-axis | [Q/E] X-axis\n"
            "RIGHT ARM: [↑/↓] Z-axis | [←/→] Y-axis | [O/L] X-axis\n"
        )
    
    def restore_terminal(self):
        """Restores the terminal to its standard state safely."""
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.original_settings)

    def get_key(self):
        # Reads a single character from stdin with a timeout. If it's an escape character, reads the next 2 chars for arrow keys.
        rlist, _, _ = select.select([sys.stdin], [], [], 0.1) # Timeout di 0.1s
        if rlist:
            key = sys.stdin.read(1)
            if key == '\x1b':
                rlist2, _, _ = select.select([sys.stdin], [], [], 0.05)
                if rlist2:
                    key += sys.stdin.read(1)
                rlist3, _, _ = select.select([sys.stdin], [], [], 0.05)
                if rlist3:
                    key += sys.stdin.read(1)
            termios.tcflush(self.fd, termios.TCIFLUSH)
            return key
        return ''

    def keyboard_loop(self):
        #Infinite loop in background to read keyboard input
        while True:
            key = self.get_key()
            
            if key == '\x03': # CTRL+C to exit
                break
            if not key:
                continue

            if len(key) == 1 and key.isalpha():
                key = key.lower()
            
            if key in self.left_bindings:
                vx, vy, vz, wx, wy, wz = self.left_bindings[key]
                self.manager.set_teleop_velocity('left', vx * self.max_vel, vy * self.max_vel, vz * self.max_vel, wx * self.max_vel, wy * self.max_vel, wz * self.max_vel)
                self.last_key_left = self.manager.get_clock().now() # Reset watchdog
                
            if key in self.right_bindings:
                vx, vy, vz, wx, wy, wz = self.right_bindings[key]
                self.manager.set_teleop_velocity('right', vx * self.max_vel, vy * self.max_vel, vz * self.max_vel, wx * self.max_vel, wy * self.max_vel, wz * self.max_vel)
                self.last_key_right = self.manager.get_clock().now() # Reset watchdog
            
            # ========================================================
            # GRIPPER CONTROLS (Discrete actions)
            # ========================================================
            
            # Left Gripper: 'r' to Open, 'f' to Close
            if key == 'r':
                self.manager.request_gripper('left', 'open', source='keyboard')
            elif key == 'f':
                self.manager.request_gripper('left', 'close', source='keyboard')
                
            # Right Gripper: 'p' to Open, 'm' to Close
            elif key == 'p':
                self.manager.request_gripper('right', 'open', source='keyboard')
            elif key == 'm':
                self.manager.request_gripper('right', 'close', source='keyboard')


    def watchdog_timer(self):
        #Stop arms if no key is detected for more than 0.2 seconds
        now = self.manager.get_clock().now()
        if (now - self.last_key_left).nanoseconds > self.watchdog_timeout_ns:
            if self.manager.mode_left == 'TELEOP':
                self.manager.set_teleop_velocity('left', 0.0, 0.0, 0.0)
        if (now - self.last_key_right).nanoseconds > self.watchdog_timeout_ns:
            if self.manager.mode_right == 'TELEOP':
                self.manager.set_teleop_velocity('right', 0.0, 0.0, 0.0)
