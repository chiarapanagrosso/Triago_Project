#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Wrench

import tkinter as tk
from tkinter import ttk
import threading

class VirtuoseForcePublisher(Node):
    def __init__(self):
        super().__init__('virtuose_force_gui')
        self.publisher_ = self.create_publisher(Wrench, 'virtuose/force_cmd', 10)
        
        # Internal state variables for the 6 DoF commands
        self.fx = 0.0
        self.fy = 0.0
        self.fz = 0.0
        self.tx = 0.0
        self.ty = 0.0
        self.tz = 0.0

        # Publish the state to the C++ node at 50 Hz
        self.timer = self.create_timer(0.02, self.publish_force)

    def publish_force(self):
        msg = Wrench()
        msg.force.x = self.fx
        msg.force.y = self.fy
        msg.force.z = self.fz
        msg.torque.x = self.tx
        msg.torque.y = self.ty
        msg.torque.z = self.tz
        self.publisher_.publish(msg)

class ForceGUI:
    def __init__(self, ros_node):
        self.ros_node = ros_node
        
        # Setup main window
        self.root = tk.Tk()
        self.root.title("Virtuose Impedance Controller")
        self.root.geometry("400x500")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Style and Layout
        style = ttk.Style()
        style.configure("TFrame", padding=10)
        style.configure("TLabel", font=("Arial", 10))
        
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Define safety limits (Based on max_force = 2.5N from your initial Python script)
        self.limit_f = 3.0
        self.limit_t = 0.5

        # Dictionaries to hold Tkinter variables and slider widgets
        self.vars = {}
        self.sliders = {}

        # ----------------- Force Section -----------------
        lbl_force = ttk.Label(main_frame, text="Forces (Newtons)", font=("Arial", 12, "bold"))
        lbl_force.pack(pady=(10, 5))
        
        self.create_slider(main_frame, 'Force X', 'fx', self.limit_f)
        self.create_slider(main_frame, 'Force Y', 'fy', self.limit_f)
        self.create_slider(main_frame, 'Force Z', 'fz', self.limit_f)

        ttk.Separator(main_frame, orient='horizontal').pack(fill='x', pady=15)

        # ----------------- Torque Section -----------------
        lbl_torque = ttk.Label(main_frame, text="Torques (Nm)", font=("Arial", 12, "bold"))
        lbl_torque.pack(pady=(5, 5))
        
        self.create_slider(main_frame, 'Torque X', 'tx', self.limit_t)
        self.create_slider(main_frame, 'Torque Y', 'ty', self.limit_t)
        self.create_slider(main_frame, 'Torque Z', 'tz', self.limit_t)

        # ----------------- Safety Reset Button -----------------
        btn_reset = ttk.Button(main_frame, text="EMERGENCY ZERO", command=self.reset_to_zero)
        btn_reset.pack(pady=20, fill=tk.X)

    def create_slider(self, parent, label_text, var_name, limit):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)
        
        lbl = ttk.Label(frame, text=label_text, width=10)
        lbl.pack(side=tk.LEFT)

        var = tk.DoubleVar(value=0.0)
        self.vars[var_name] = var

        # Command is triggered every time the slider moves
        slider = ttk.Scale(frame, from_=-limit, to=limit, orient=tk.HORIZONTAL, variable=var, command=lambda val, n=var_name: self.update_ros_node(n, val))
        slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        self.sliders[var_name] = slider

        val_lbl = ttk.Label(frame, text="0.00", width=5)
        val_lbl.pack(side=tk.LEFT)
        
        # Store label in a safe way to update it later
        setattr(self, f"lbl_{var_name}", val_lbl)

    def update_ros_node(self, var_name, value):
        val_float = float(value)
        # Update the label text to show 2 decimal places
        getattr(self, f"lbl_{var_name}").config(text=f"{val_float:.2f}")
        # Update the ROS node internal state
        setattr(self.ros_node, var_name, val_float)

    def reset_to_zero(self):
        """Immediately sets all sliders and ROS commands to 0.0"""
        for var_name, var in self.vars.items():
            var.set(0.0)
            self.update_ros_node(var_name, 0.0)

    def on_closing(self):
        """Safe shutdown handler"""
        self.reset_to_zero()
        self.root.destroy()

def main(args=None):
    rclpy.init(args=args)
    ros_node = VirtuoseForcePublisher()

    # Spin ROS 2 in a background thread
    spin_thread = threading.Thread(target=rclpy.spin, args=(ros_node,), daemon=True)
    spin_thread.start()

    # Run Tkinter GUI on the main thread
    gui = ForceGUI(ros_node)
    gui.root.mainloop()

    # Cleanup after GUI is closed
    ros_node.destroy_node()
    rclpy.shutdown()
    spin_thread.join()

if __name__ == '__main__':
    main()