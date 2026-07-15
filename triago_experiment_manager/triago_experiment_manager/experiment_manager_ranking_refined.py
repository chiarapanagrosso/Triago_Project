"""Ranking workflow refinement for the TRIAGo experiment manager.

Participants may update a provisional best-to-worst modality ranking between
completed trials. The ranking cannot be saved as final until the randomized
session is complete.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import rclpy
from rclpy.executors import SingleThreadedExecutor
import threading

from triago_experiment_manager.experiment_manager import ExperimentEventNode
from triago_experiment_manager.experiment_manager_refactored import (
    ExperimentApp as RefactoredExperimentApp,
)


class ExperimentApp(RefactoredExperimentApp):
    """Allow provisional ranking edits between trials, but final save only at end."""

    def _set_ranking_controls(self, enabled: bool) -> None:
        """Set ranking controls according to the current experiment phase.

        ``enabled=True`` is used after the final trial and enables both ranking
        edits and final save. ``enabled=False`` may still allow provisional
        Move Up/Move Down edits when at least one trial has completed and no
        trial is currently recording; Save remains disabled in that phase.
        """
        session_complete = (
            self.metadata is not None
            and self.current_trial is None
            and self._current_pending_trial() is None
        )
        provisional_editing = (
            self.metadata is not None
            and self.current_trial is None
            and self.last_completed_trial is not None
            and not session_complete
        )

        for button in self._ranking_buttons:
            text = str(button.cget('text'))
            if text == 'Save Session Ranking':
                button.configure(state='normal' if session_complete and enabled else 'disabled')
            else:
                allow_edit = (session_complete and enabled) or provisional_editing
                button.configure(state='normal' if allow_edit else 'disabled')

    def _move_ranking(self, delta: int) -> None:
        """Allow ranking edits after any completed trial, but never during recording."""
        if self.current_trial is not None or self.last_completed_trial is None:
            return
        selection = self.ranking_list.curselection()
        if not selection:
            return
        index = selection[0]
        new_index = index + delta
        if new_index < 0 or new_index >= self.ranking_list.size():
            return
        value = self.ranking_list.get(index)
        self.ranking_list.delete(index)
        self.ranking_list.insert(new_index, value)
        self.ranking_list.selection_set(new_index)
        self.ranking_saved = False
        self.status_text.set(
            'Provisional modality ranking updated. Continue adjusting it between '
            'trials; final Save unlocks after the last scheduled trial.'
        )

    def _finish_trial(self, outcome: str) -> None:
        super()._finish_trial(outcome)
        if outcome in ('success', 'failure') and self.last_completed_trial is not None:
            if self._current_pending_trial() is not None:
                self._set_ranking_controls(False)
                self.status_text.set(
                    f'Trial saved with outcome: {outcome}. Add post-trial ratings '
                    'and notes now. You may also update the provisional modality '
                    'ranking with Move Up/Move Down. Final Save remains locked '
                    'until the last scheduled trial.'
                )
            else:
                self._set_ranking_controls(True)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ExperimentEventNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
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
