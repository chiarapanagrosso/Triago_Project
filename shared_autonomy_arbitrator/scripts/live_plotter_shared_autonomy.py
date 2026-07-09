#!/usr/bin/env python3

"""
live_plotter_shared_autonomy.py (script entry point)

Thin forwarder to the package implementation
``shared_autonomy_arbitrator.live_plotter_shared_autonomy``. The real plotter
lives in the package module (that is the console_scripts entry point in
setup.py); this script exists only so the tool can also be run directly from
the installed scripts/ directory without duplicating (and drifting from) the
implementation.

Run either of:
  ros2 run shared_autonomy_arbitrator live_plotter_shared_autonomy --arm right
  python3 <install>/scripts/live_plotter_shared_autonomy.py --arm right
"""
from shared_autonomy_arbitrator.live_plotter_shared_autonomy import main

if __name__ == '__main__':
    main()
