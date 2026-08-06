"""Local-only TRIAGo experiment manager GUI.

This entry point intentionally has no Google Forms dependency in its GUI state
machine. Participant metadata, the post-trial questionnaire, iterative ranking,
and participant reports are all handled locally.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk

import rclpy
from rclpy.executors import SingleThreadedExecutor

from triago_experiment_manager.experiment_manager import ExperimentEventNode
from triago_experiment_manager.experiment_manager_questionnaire import (
    ExperimentApp as QuestionnaireExperimentApp,
)
from triago_experiment_manager.questionnaire_report import (
    generate_participant_report,
)
from triago_experiment_manager.report_viewer import open_participant_report


class ExperimentApp(QuestionnaireExperimentApp):
    """Complete local GUI with participant and questionnaire panels."""

    def __init__(self, root: tk.Tk, node: ExperimentEventNode) -> None:
        self._report_refresh_job: str | None = None
        self._report_button: ttk.Button | None = None
        super().__init__(root, node)
        self.root.title("TRIAGo Experiment Manager — Local questionnaire")
        self._install_report_button()

    def _install_report_button(self) -> None:
        participant_frame = next(
            (
                widget
                for widget in self._walk_widgets(self.root)
                if isinstance(widget, ttk.LabelFrame)
                and str(widget.cget("text")) == "Participant"
            ),
            None,
        )
        if participant_frame is None:
            return
        self._report_button = ttk.Button(
            participant_frame,
            text="Open Participant Report",
            command=self._open_report,
            state="disabled",
        )
        self._report_button.grid(
            row=6,
            column=0,
            columnspan=3,
            sticky="ew",
            padx=4,
            pady=(8, 3),
        )

    def _participant_report_path(self):
        if self.metadata is None or self.metadata.participant_dir is None:
            return None
        return self.metadata.participant_dir / "participant_report.html"

    def _regenerate_report(self, *, update_status: bool = False) -> None:
        if self.metadata is None or self.metadata.participant_dir is None:
            return
        try:
            path = generate_participant_report(self.metadata.participant_dir)
        except Exception as exc:
            self.status_text.set(f"Participant report generation failed: {exc}")
            return
        if self._report_button is not None:
            self._report_button.configure(state="normal")
        if update_status:
            self.status_text.set(f"Participant report updated: {path}")

    def _schedule_report_refresh(self) -> None:
        if self.metadata is None or self.metadata.participant_dir is None:
            return
        if self._report_refresh_job is not None:
            try:
                self.root.after_cancel(self._report_refresh_job)
            except tk.TclError:
                pass
        self._report_refresh_job = self.root.after(
            250,
            self._run_scheduled_report_refresh,
        )

    def _run_scheduled_report_refresh(self) -> None:
        self._report_refresh_job = None
        self._regenerate_report()

    def _open_report(self) -> None:
        path = self._participant_report_path()
        if path is None:
            return
        if not path.exists():
            self._regenerate_report()
        if not path.exists():
            messagebox.showerror(
                "Report unavailable",
                "The participant report could not be generated.",
                parent=self.root,
            )
            return
        try:
            mode = open_participant_report(self.root, path)
        except OSError as exc:
            messagebox.showerror("Report unavailable", str(exc), parent=self.root)
            return
        if mode == "browser":
            self.status_text.set(f"Participant report opened in browser: {path}")
        else:
            self.status_text.set(
                f"Participant report opened in the built-in viewer: {path}"
            )

    def _create_session(self) -> None:
        super()._create_session()
        if self.metadata is not None and self.metadata.participant_dir is not None:
            self._regenerate_report()

    def _finish_trial(self, outcome: str) -> None:
        super()._finish_trial(outcome)
        self._regenerate_report()

    def _save_post_trial_questionnaire(self) -> None:
        was_pending = self.last_completed_trial is not None
        super()._save_post_trial_questionnaire()
        if was_pending and self.questionnaire_confirmed:
            self._regenerate_report()

    def _on_rating_var_changed(self, *_args) -> None:
        had_post_trial_target = self.last_completed_trial is not None
        super()._on_rating_var_changed(*_args)
        if had_post_trial_target:
            self._schedule_report_refresh()

    def _add_note(self) -> None:
        before = (
            None
            if self.last_completed_trial is None
            else list(self.last_completed_trial.get("post_trial_notes", []))
        )
        super()._add_note()
        after = (
            None
            if self.last_completed_trial is None
            else list(self.last_completed_trial.get("post_trial_notes", []))
        )
        if before != after:
            self._regenerate_report()

    def _save_ranking(self, show_message: bool) -> None:
        super()._save_ranking(show_message)
        if self.ranking_saved:
            self._regenerate_report(update_status=not show_message)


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


if __name__ == "__main__":
    main()
