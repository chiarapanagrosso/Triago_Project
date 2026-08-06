"""Operator-only Google Forms entry point for the TRIAGo experiment GUI.

The Google variant deliberately hides the local participant-data panel and the
local post-trial questionnaire. Those two participant-facing interactions are
handled through token-bound Google Forms. Trial control, recording, schedule,
iterative ranking, final ranking confirmation, health checks, and reports remain
available to the experimenter.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk

import rclpy
from rclpy.executors import SingleThreadedExecutor

from triago_experiment_manager.experiment_manager import ExperimentEventNode
from triago_experiment_manager.experiment_manager_report import (
    ExperimentApp as ReportExperimentApp,
)


class ExperimentApp(ReportExperimentApp):
    """Report-enabled operator GUI backed by Google Forms."""

    def __init__(self, root: tk.Tk, node: ExperimentEventNode) -> None:
        self._google_banner: ttk.LabelFrame | None = None
        self._banner_intake_button: ttk.Button | None = None
        self._banner_current_button: ttk.Button | None = None
        self._banner_report_button: ttk.Button | None = None
        super().__init__(root, node)
        self._configure_operator_only_layout()
        self._install_google_banner()
        self._announce_google_configuration()
        self._schedule_initial_intake_qr()

    def _configure_operator_only_layout(self) -> None:
        """Hide participant-facing controls that Google Forms replaces."""
        for widget in self._walk_widgets(self.root):
            if not isinstance(widget, ttk.LabelFrame):
                continue
            text = str(widget.cget("text"))
            if text == "Participant":
                widget.grid_remove()
            elif text.startswith("Post-trial questionnaire"):
                widget.grid_remove()
            elif text == "Session and recording":
                # Fill the top row after removing the participant frame.
                widget.grid_configure(
                    row=0,
                    column=0,
                    columnspan=2,
                    sticky="nsew",
                    padx=0,
                    pady=(0, 6),
                )

    def _install_google_banner(self) -> None:
        enabled_text = "ENABLED" if self.google_enabled else "DISABLED"
        self.root.title(
            f"TRIAGo Experiment Manager — Google Forms {enabled_text}"
        )

        existing_children = list(self.root.winfo_children())
        before_widget = existing_children[0] if existing_children else None

        banner = ttk.LabelFrame(
            self.root,
            text=f"Google Forms / QR workflow — {enabled_text}",
            padding=8,
        )
        self._google_banner = banner
        pack_options = {
            "fill": tk.X,
            "padx": 10,
            "pady": (10, 0),
        }
        if before_widget is not None:
            pack_options["before"] = before_widget
        banner.pack(**pack_options)
        banner.columnconfigure(3, weight=1)

        intake_enabled = bool(
            self._form_spec("intake").get("enabled", False)
        )
        self._banner_intake_button = ttk.Button(
            banner,
            text="Show Participant Intake QR",
            command=self._issue_intake_form,
            state=(
                "normal"
                if self.google_enabled and intake_enabled
                else "disabled"
            ),
        )
        self._banner_intake_button.grid(
            row=0,
            column=0,
            sticky="w",
            padx=(0, 6),
        )

        self._banner_current_button = ttk.Button(
            banner,
            text="Show Current / Pending QR",
            command=self._show_pending_google_form,
            state="normal" if self.google_enabled else "disabled",
        )
        self._banner_current_button.grid(
            row=0,
            column=1,
            sticky="w",
            padx=(0, 6),
        )

        self._banner_report_button = ttk.Button(
            banner,
            text="Open Participant Report",
            command=self._open_report,
            state="disabled",
        )
        self._banner_report_button.grid(
            row=0,
            column=2,
            sticky="w",
            padx=(0, 10),
        )

        ttk.Label(
            banner,
            textvariable=self._google_status_text,
            justify="left",
            wraplength=760,
        ).grid(row=0, column=3, sticky="ew")

        ttk.Label(
            banner,
            text=(
                "Participant metadata and post-trial ratings are collected "
                "through Google Forms. The GUI remains the authority for trial "
                "state, recording, iterative ranking, and imported data."
            ),
            justify="left",
            wraplength=1100,
        ).grid(
            row=1,
            column=0,
            columnspan=4,
            sticky="w",
            pady=(6, 0),
        )

        ttk.Label(
            banner,
            text=f"Configuration: {self.google_forms_config_path}",
            justify="left",
        ).grid(
            row=2,
            column=0,
            columnspan=4,
            sticky="w",
            pady=(4, 0),
        )

    def _regenerate_report(self, *, update_status: bool = False) -> None:
        super()._regenerate_report(update_status=update_status)
        path = self._participant_report_path()
        if (
            self._banner_report_button is not None
            and path is not None
            and path.exists()
        ):
            self._banner_report_button.configure(state="normal")

    def _show_google_window(self, context: dict) -> None:
        """Display a QR window without offering the local questionnaire."""
        super()._show_google_window(context)
        if context.get("kind") != "post_trial":
            return
        if self._google_window is None or not self._google_window.winfo_exists():
            return
        for widget in self._walk_widgets(self._google_window):
            if (
                isinstance(widget, ttk.Button)
                and str(widget.cget("text")) == "Use Local GUI Fallback"
            ):
                widget.destroy()

    def _announce_google_configuration(self) -> None:
        intake_enabled = bool(
            self._form_spec("intake").get("enabled", False)
        )
        post_trial_enabled = bool(
            self._form_spec("post_trial").get("enabled", False)
        )
        ranking_enabled = bool(
            self._form_spec("final_ranking").get("enabled", False)
        )
        print(
            "[triago_experiment_manager] Google Forms operator GUI:"
            f" path={self.google_forms_config_path};"
            f" enabled={self.google_enabled};"
            f" intake={intake_enabled};"
            f" post_trial={post_trial_enabled};"
            f" final_ranking={ranking_enabled};"
            " local_participant_panel=False;"
            " local_questionnaire=False",
            flush=True,
        )

    def _schedule_initial_intake_qr(self) -> None:
        intake_enabled = bool(
            self._form_spec("intake").get("enabled", False)
        )
        if (
            self.google_enabled
            and intake_enabled
            and not self.intake_complete
        ):
            self.root.after(400, self._issue_intake_form)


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
