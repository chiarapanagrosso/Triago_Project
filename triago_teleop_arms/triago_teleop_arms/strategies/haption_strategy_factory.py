"""
Haption Strategy Factory - Allows users to select teleoperation mode.

Provides utilities for initializing the appropriate Haption strategy
(Direct or Clutch mode) based on user preference or node parameters.
"""

import sys
from rclpy.node import Node
from .haption_strategy_direct import HaptionStrategyDirect
from .haption_strategy_clutch import HaptionStrategyClutch
from .haption_strategy_joystick import HaptionStrategyJoystick


class HaptionStrategyFactory:
    """Factory class for creating Haption teleoperation strategies."""
    
    MODES = {
        'direct': HaptionStrategyDirect,
        'clutch': HaptionStrategyClutch,
        'joystick': HaptionStrategyJoystick,
    }
    
    @staticmethod
    def create_strategy(mode: str = 'direct'):
        """
        Create a Haption strategy based on the specified mode.
        
        Args:
            mode (str): Teleoperation mode - 'direct', 'clutch' or 'joystick'
                       Default: 'direct'
        
        Returns:
            HaptionStrategyBase: Instance of the requested strategy
        
        Raises:
            ValueError: If mode is not recognized
        
        Example:
            strategy = HaptionStrategyFactory.create_strategy('clutch')
            target_manager.add_strategy(strategy)
        """
        mode_lower = mode.lower().strip()
        
        if mode_lower not in HaptionStrategyFactory.MODES:
            available = ', '.join(HaptionStrategyFactory.MODES.keys())
            raise ValueError(
                f"Unknown Haption strategy mode: '{mode}'\n"
                f"Available modes: {available}"
            )
        
        return HaptionStrategyFactory.MODES[mode_lower]()
    
    @staticmethod
    def get_available_modes():
        """
        Get list of available Haption teleoperation modes.
        
        Returns:
            list: List of mode names
        """
        return list(HaptionStrategyFactory.MODES.keys())
    
    @staticmethod
    def print_modes(logger=None):
        """
        Print available Haption teleoperation modes.
        
        Args:
            logger: Optional ROS logger for output
        """
        modes_info = {
            'direct': 'Direct velocity integration - Robot follows your hand in real-time',
            'clutch': 'Clutch-based control - Hold button to freeze robot and reposition hand',
            'joystick': 'Joystick-based control - Use joystick for precise robot control',
        }
        
        message = "\n" + "="*70 + "\n"
        message += "AVAILABLE HAPTION TELEOPERATION MODES\n"
        message += "="*70 + "\n"
        
        for mode, description in modes_info.items():
            message += f"\n  • {mode.upper()}\n"
            message += f"    {description}\n"
        
        message += "\n" + "="*70 + "\n"
        
        if logger:
            logger.info(message)
        else:
            print(message)


def get_haption_strategy_from_args(args=None):
    """
    Helper function to parse command-line arguments or ROS parameters
    and return the appropriate Haption strategy.
    
    Args:
        args: Optional list of arguments (for testing)
    
    Returns:
        HaptionStrategyBase: Instance of the requested strategy
    
    Usage:
        # From command line: python launch_script.py --haption-mode clutch
        strategy = get_haption_strategy_from_args()
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Launch TRIAGo teleoperation with Haption device',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Direct teleoperation mode
  python launch_script.py --haption-mode direct
  
  # Clutch-based teleoperation mode
  python launch_script.py --haption-mode clutch
        """
    )
    
    parser.add_argument(
        '--haption-mode',
        type=str,
        default='direct',
        choices=HaptionStrategyFactory.get_available_modes(),
        help='Haption teleoperation mode (default: direct)'
    )
    
    parser.add_argument(
        '--list-modes',
        action='store_true',
        help='List available Haption teleoperation modes and exit'
    )
    
    parsed_args = parser.parse_args(args)
    
    if parsed_args.list_modes:
        HaptionStrategyFactory.print_modes()
        sys.exit(0)
    
    strategy = HaptionStrategyFactory.create_strategy(parsed_args.haption_mode)
    print(f"[INFO] Selected Haption strategy: {parsed_args.haption_mode}")
    
    return strategy


