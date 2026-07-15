"""Rating-reset transition for the TRIAGo experiment manager.

Finish keeps the completed trial's ratings visible and editable during the
post-trial phase. A successfully started next recording clears the post-trial
target and resets all rating sliders to the configured neutral/default value
without modifying the previously saved trial.
"""

from __future__ import annotations

import threading

import rclpy
from rclpy.executors import SingleThreadedExecutor

from triago_experiment_manager.experiment_manager import ExperimentEventNode
from triago_experiment_manager.experiment_manager_ranking_refined import (
    ExperimentApp as FinalExperimentApp,
)


class ExperimentApp(FinalExperimentApp):
    """Reset post-trial ratings only when the next trial actually starts."""

    def _start_trial(self) -> None:
        previous_trial = self.last_completed_trial
        super()._start_trial()

        # Do nothing when preflight was cancelled or rosbag failed to start.
        if self.current_trial is None or not self.bag_manager.running:
            return

        # Detach the previous trial before changing slider variables. The rating
        # trace callbacks otherwise would persist the reset value into that trial.
        self.last_completed_trial = None
        self.last_completed_trial_dir = None
        self.last_completed_events_path = None

        default_rating = int(self.study_config['post_trial_ratings']['default'])
        for variable in self.rating_vars.values():
            variable.set(default_rating)

        # The legacy text field is hidden, but clear its backing variable too so
        # no stale value can leak into a later workflow revision.
        self.trial_notes.set('')
        self._set_post_trial_controls(False)

        if previous_trial is not None:
            self.status_text.set(
                self.status_text.get()
                + f' Post-trial ratings reset to {default_rating} for the new trial.'
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ExperimentEventNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    import tkinter as tk

    root = tk.Tk()
    ExperimentApp(root, node)
    try:
        root.mainloop()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()
