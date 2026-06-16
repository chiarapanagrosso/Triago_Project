#!/usr/bin/env python3
"""
Example script demonstrating Haption teleoperation integration with TRIAGo.

This script shows how to:
1. Initialize the TargetManager
2. Create a Haption strategy (direct or clutch mode)
3. Start teleoperation with optional gripper control

Usage:
    # Direct teleoperation mode
    python haption_demo.py --mode direct
    
    # Clutch-based teleoperation mode
    python haption_demo.py --mode clutch
    
    # List available modes
    python haption_demo.py --list-modes
"""

import sys
import argparse
import rclpy
from rclpy.node import Node

# Import target manager and strategies
sys.path.insert(0, '/home/cpanagro/exchange/ros2_ws/src/triago_teleop_arms')
from triago_teleop_arms.target_manager import TargetManager
from triago_teleop_arms.strategies import (
    HaptionStrategyFactory,
    JoypadStrategy,
    KeyboardStrategy,
    HaptionStrategyDirect,
    HaptionStrategyClutch,
)


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='TRIAGo Teleoperation with Haption Device',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Direct teleoperation
  python haption_demo.py --mode direct
  
  # Clutch-based teleoperation
  python haption_demo.py --mode clutch
  
  # List all strategies
  python haption_demo.py --list-modes
  
  # Dual input: Joypad + Haption (clutch mode)
  python haption_demo.py --mode clutch --with-joypad
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='direct',
        choices=['direct', 'clutch'],
        help='Haption teleoperation mode (default: direct)'
    )
    
    parser.add_argument(
        '--list-modes',
        action='store_true',
        help='List available modes and exit'
    )
    
    parser.add_argument(
        '--with-joypad',
        action='store_true',
        help='Enable both Haption and Joypad strategies simultaneously'
    )
    
    parser.add_argument(
        '--with-keyboard',
        action='store_true',
        help='Enable both Haption and Keyboard strategies simultaneously'
    )
    
    args = parser.parse_args()
    
    # List modes if requested
    if args.list_modes:
        print("\n" + "="*70)
        print("AVAILABLE HAPTION STRATEGIES")
        print("="*70)
        print("\n  DIRECT MODE")
        print("  -----------")
        print("  Description: Direct velocity integration")
        print("  Behavior: Robot follows your hand movements in real-time")
        print("  Best for: Intuitive, continuous teleoperation")
        print("\n  CLUTCH MODE")
        print("  -----------")
        print("  Description: Velocity integration with clutch engagement")
        print("  Behavior: Hold clutch button to freeze robot and reposition hand")
        print("  Best for: Precise control with hand repositioning")
        print("\n" + "="*70 + "\n")
        return
    
    # Initialize ROS 2
    rclpy.init()
    
    try:
        # Create and initialize TargetManager
        print("[INFO] Initializing TRIAGo TargetManager...")
        target_manager = TargetManager()
        
        # Create Haption strategy
        print(f"[INFO] Creating Haption strategy: {args.mode.upper()}")
        try:
            haption_strategy = HaptionStrategyFactory.create_strategy(args.mode)
            target_manager.add_strategy(haption_strategy)
            print(f"✓ Haption {args.mode} strategy activated")
        except Exception as e:
            print(f"✗ Failed to create Haption strategy: {e}")
            return
        
        # Optionally add Joypad strategy
        if args.with_joypad:
            print("[INFO] Adding Joypad strategy...")
            try:
                joypad_strategy = JoypadStrategy()
                target_manager.add_strategy(joypad_strategy)
                print("✓ Joypad strategy activated")
            except Exception as e:
                print(f"✗ Failed to add Joypad strategy: {e}")
        
        # Optionally add Keyboard strategy
        if args.with_keyboard:
            print("[INFO] Adding Keyboard strategy...")
            try:
                keyboard_strategy = KeyboardStrategy()
                target_manager.add_strategy(keyboard_strategy)
                print("✓ Keyboard strategy activated")
            except Exception as e:
                print(f"✗ Failed to add Keyboard strategy: {e}")
        
        print("\n" + "="*70)
        print("TELEOPERATION SYSTEM READY")
        print("="*70)
        print("\nActive Strategies:")
        print("  • Haption (mode: {})".format(args.mode.upper()))
        if args.with_joypad:
            print("  • Joypad")
        if args.with_keyboard:
            print("  • Keyboard")
        print("\n" + "="*70 + "\n")
        
        # Start the control loop
        print("[INFO] Starting control loop (Ctrl+C to exit)...\n")
        rclpy.spin(target_manager)
        
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down...")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
    finally:
        rclpy.shutdown()
        print("[INFO] Shutdown complete.")


if __name__ == '__main__':
    main()
