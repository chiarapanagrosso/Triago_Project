#!/usr/bin/env python3

"""Static experiment plotter that starts recording when the node starts."""

import rclpy

from triago_dashboard.static_plotter import TriagoExperimentLogger


class NoTargetExperimentLogger(TriagoExperimentLogger):
    """Run the static plotter without using target messages as a trigger."""

    def __init__(self):
        super().__init__(start_immediately=True)


def main(args=None):
    """Run the no-target static experiment logger."""
    rclpy.init(args=args)
    node = NoTargetExperimentLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
