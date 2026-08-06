"""Visible entry point for the Google Forms-enabled TRIAGo experiment GUI.

This wrapper keeps the complete report/questionnaire/counterbalancing behavior,
but makes the Google Forms state unmistakable at startup. When participant
intake is enabled, its QR window opens automatically after the Tk GUI is ready.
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
    """Report-enabled manager with a visible Google Forms startup surface."""

    def __init__(self, root: tk.Tk, node: ExperimentEventNode) -> None:
        self._google_banner: ttk.LabelFrame | None = None
        self._banner_intake_button: ttk.Button | None = None
        self._banner_current_button: ttk.Button | None = None
        super().__init__(root, node)
        self._install_google_banner()
        self._announce_google_configuration()
        self._schedule_initial_intake_qr()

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
        banner.columnconfigure(2, weight=1)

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
            padx=(0, 10),
        )

        ttk.Label(
            banner,
            textvariable=self._google_status_text,
            justify="left",
            wraplength=900,
        ).grid(row=0, column=2, sticky="ew")

        ttk.Label(
            banner,
            text=f"Configuration: {self.google_forms_config_path}",
            justify="left",
        ).grid(
            row=1,
            column=0,
            columnspan=3,
            sticky="w",
            pady=(6, 0),
        )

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
            "[triago_experiment_manager] Google Forms configuration:"
            f" path={self.google_forms_config_path};"
            f" enabled={self.google_enabled};"
            f" intake={intake_enabled};"
            f" post_trial={post_trial_enabled};"
            f" final_ranking={ranking_enabled}",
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
            # Wait until all Tk widgets have been laid out, then display the
            # intake QR without requiring the operator to find a hidden button.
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
