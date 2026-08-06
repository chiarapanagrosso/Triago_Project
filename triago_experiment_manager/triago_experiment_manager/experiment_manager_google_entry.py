"""Operator-only Google Forms entry point for the TRIAGo experiment GUI.

The Google variant deliberately hides the local participant-data panel and the
local post-trial questionnaire. Those participant-facing interactions are
handled through token-bound Google Forms displayed in a persistent QR section
inside the main window. Trial control, recording, schedule, iterative ranking,
final ranking confirmation, health checks, and reports remain available to the
experimenter.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, ttk
import webbrowser

import rclpy
from rclpy.executors import SingleThreadedExecutor

from triago_experiment_manager.experiment_manager import ExperimentEventNode
from triago_experiment_manager.experiment_manager_report import (
    ExperimentApp as ReportExperimentApp,
)


class ExperimentApp(ReportExperimentApp):
    """Report-enabled operator GUI backed by inline Google Forms QR codes."""

    def __init__(self, root: tk.Tk, node: ExperimentEventNode) -> None:
        self._google_banner: ttk.LabelFrame | None = None
        self._banner_intake_button: ttk.Button | None = None
        self._banner_current_button: ttk.Button | None = None
        self._banner_report_button: ttk.Button | None = None
        self._inline_qr_frame: ttk.LabelFrame | None = None
        self._inline_qr_link = tk.StringVar(master=root, value="")
        super().__init__(root, node)
        self._configure_operator_only_layout()
        self._install_google_banner()
        self._announce_google_configuration()
        self._schedule_initial_intake_qr()

    def _configure_operator_only_layout(self) -> None:
        """Replace participant-facing local controls with an inline QR panel."""
        participant_frame = None
        session_frame = None

        for widget in self._walk_widgets(self.root):
            if not isinstance(widget, ttk.LabelFrame):
                continue
            text = str(widget.cget("text"))
            if text == "Participant":
                participant_frame = widget
            elif text == "Session and recording":
                session_frame = widget
            elif text.startswith("Post-trial questionnaire"):
                widget.grid_remove()

        if participant_frame is not None:
            parent = participant_frame.master
            participant_frame.grid_remove()
            self._inline_qr_frame = ttk.LabelFrame(
                parent,
                text="Current Google Form",
                padding=8,
            )
            self._inline_qr_frame.grid(
                row=0,
                column=0,
                sticky="nsew",
                padx=(0, 6),
                pady=(0, 6),
            )
            self._inline_qr_frame.columnconfigure(0, weight=1)
            self._render_inline_idle(
                "Waiting to generate the participant-intake form."
            )

        if session_frame is not None:
            session_frame.grid_configure(
                row=0,
                column=1,
                columnspan=1,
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
            text="Generate Participant Intake QR",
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
            text="Refresh Current QR",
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
                "through the inline Google Form shown below. The GUI remains "
                "the authority for trial state, recording, iterative ranking, "
                "and imported data."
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

    def _clear_inline_qr(self) -> None:
        if self._inline_qr_frame is None:
            return
        for widget in self._inline_qr_frame.winfo_children():
            widget.destroy()
        self._google_qr_image = None
        self._inline_qr_link.set("")

    def _render_inline_idle(self, message: str) -> None:
        if self._inline_qr_frame is None:
            return
        self._clear_inline_qr()
        ttk.Label(
            self._inline_qr_frame,
            text="No Google Form is currently pending",
            font=("TkDefaultFont", 13, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(2, 8))
        ttk.Label(
            self._inline_qr_frame,
            text=message,
            wraplength=470,
            justify="left",
        ).grid(row=1, column=0, sticky="w")

    def _show_google_window(self, context: dict) -> None:
        """Render the active Google Form inside the main GUI."""
        if self._inline_qr_frame is None:
            return

        self._clear_inline_qr()
        self._google_window = None

        ttk.Label(
            self._inline_qr_frame,
            text=str(context["title"]),
            font=("TkDefaultFont", 14, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))
        ttk.Label(
            self._inline_qr_frame,
            text=str(context["instructions"]),
            wraplength=470,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(0, 8))

        next_row = 2
        ranking = context.get("ranking")
        if ranking:
            ranking_text = "\n".join(
                f"{index}. {label}"
                for index, label in enumerate(ranking, start=1)
            )
            ttk.Label(
                self._inline_qr_frame,
                text="Copy this ranking exactly:\n" + ranking_text,
                font=("TkDefaultFont", 11, "bold"),
                justify="left",
            ).grid(row=next_row, column=0, sticky="w", pady=(2, 8))
            next_row += 1

        try:
            import qrcode
            from PIL import ImageTk

            image = qrcode.make(context["url"])
            image.thumbnail((330, 330))
            self._google_qr_image = ImageTk.PhotoImage(image)
            ttk.Label(
                self._inline_qr_frame,
                image=self._google_qr_image,
            ).grid(row=next_row, column=0, pady=6)
        except ImportError:
            ttk.Label(
                self._inline_qr_frame,
                text=(
                    "QR rendering dependencies are missing. Use Open Form or "
                    "Copy Link below, or install qrcode and Pillow."
                ),
                wraplength=470,
                justify="left",
            ).grid(row=next_row, column=0, sticky="w", pady=12)
        next_row += 1

        self._inline_qr_link.set(str(context["url"]))
        ttk.Entry(
            self._inline_qr_frame,
            textvariable=self._inline_qr_link,
            state="readonly",
        ).grid(row=next_row, column=0, sticky="ew", pady=(4, 6))
        next_row += 1

        actions = ttk.Frame(self._inline_qr_frame)
        actions.grid(row=next_row, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(
            actions,
            text="Open Form",
            command=lambda: webbrowser.open(str(context["url"])),
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(
            actions,
            text="Copy Link",
            command=lambda: self._copy_google_link(str(context["url"])),
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            actions,
            text="Check Now",
            command=lambda: self._schedule_google_poll(0),
        ).pack(side=tk.LEFT, padx=4)
        if context.get("kind") == "final_ranking":
            ttk.Button(
                actions,
                text="Cancel and Edit Ranking",
                command=self._cancel_final_ranking_form,
            ).pack(side=tk.LEFT, padx=4)
        next_row += 1

        self._google_window_status.set(
            "Waiting for a matching response token..."
        )
        ttk.Label(
            self._inline_qr_frame,
            textvariable=self._google_window_status,
            wraplength=470,
            justify="left",
        ).grid(row=next_row, column=0, sticky="w", pady=(4, 0))

        self._inline_qr_frame.update_idletasks()

    def _cancel_pending_google_form(
        self,
        *,
        close_window: bool = False,
    ) -> None:
        super()._cancel_pending_google_form(close_window=close_window)
        self._render_inline_idle(
            "The previous form was completed or cancelled. The next QR will "
            "appear here automatically when the workflow requires it."
        )

    def _activate_local_questionnaire_fallback(self) -> None:
        """The Google-only GUI intentionally has no local rating controls."""
        self._cancel_pending_google_form()
        self._set_post_trial_controls(False)
        self.status_text.set(
            "The Google Forms GUI has no local questionnaire. Resolve the "
            "Google Form issue or relaunch experiment_manager for the local "
            "questionnaire workflow."
        )
        messagebox.showerror(
            "Google Form required",
            "This operator GUI does not include the local questionnaire. "
            "Resolve the Google Forms connection/configuration, or relaunch "
            "the local GUI with:\n\n"
            "ros2 run triago_experiment_manager experiment_manager",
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
            " qr_surface=inline;"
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
