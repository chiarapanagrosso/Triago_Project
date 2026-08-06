"""Google Forms and QR-code workflow for the TRIAGo experiment manager.

The local GUI remains the authoritative state machine:
- participant intake must be imported before allocating a Latin-square row;
- one Google Form response is imported after each completed trial;
- the ranking is built iteratively in the GUI;
- after the final trial, the participant manually copies that ranking into a
  final Google Form, which must match before the ranking is frozen and saved.

The existing direct-GUI questionnaire remains available as an explicit offline
fallback.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import os
import secrets
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any
import webbrowser

from ament_index_python.packages import get_package_share_directory
import yaml

from triago_experiment_manager.experiment_manager_questionnaire import (
    ExperimentApp as QuestionnaireExperimentApp,
    QUESTIONNAIRE_VERSION,
)
from triago_experiment_manager.google_forms_client import (
    GoogleFormsClient,
    GoogleFormsConfigurationError,
    GoogleFormsError,
    answer_text,
    render_prefilled_url,
    response_matches_token,
    token_sha256,
    utc_rfc3339,
    validate_form_spec,
)
from triago_experiment_manager.metadata_manager import MetadataManager, now_iso


NA_VALUES = {
    "",
    "n/a",
    "na",
    "not applicable",
    "not applicable - no assistance active",
    "not applicable — no assistance active",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def _scale_1_to_7(value: str | None, *, field: str) -> int:
    if value is None:
        raise ValueError(f"Missing required response: {field}.")
    try:
        parsed = int(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{field} must be an integer from 1 to 7.") from exc
    if not 1 <= parsed <= 7:
        raise ValueError(f"{field} must be between 1 and 7.")
    return parsed


def parse_post_trial_response(
    response: dict[str, Any],
    *,
    question_ids: dict[str, str],
    assistance_active: bool,
) -> dict[str, int | None]:
    """Validate the reduced NASA-TLX/HRI response payload."""
    required = (
        "mental_demand_1_7",
        "physical_demand_1_7",
        "performance_1_7",
        "control_1_7",
        "trust_1_7",
        "smoothness_comfort_1_7",
        "safety_1_7",
    )
    missing_mapping = [
        field for field in required if not str(question_ids.get(field) or "").strip()
    ]
    if missing_mapping:
        raise GoogleFormsConfigurationError(
            "post_trial.questions is missing question IDs for: "
            + ", ".join(missing_mapping)
        )

    result: dict[str, int | None] = {}
    for field in required:
        raw = answer_text(response, question_ids[field])
        if field == "trust_1_7" and not assistance_active:
            if raw is None or raw.strip().lower() in NA_VALUES:
                result[field] = None
                continue
        result[field] = _scale_1_to_7(raw, field=field)
    return result


def parse_intake_response(
    response: dict[str, Any],
    *,
    question_ids: dict[str, str],
    arm_options: list[str],
    experience_options: list[str],
) -> dict[str, Any]:
    """Validate participant information without collecting direct identity."""
    required = (
        "age",
        "teleoperation_arm",
        "robotics_experience",
        "haptics_experience",
    )
    missing_mapping = [
        field for field in required if not str(question_ids.get(field) or "").strip()
    ]
    if missing_mapping:
        raise GoogleFormsConfigurationError(
            "intake.questions is missing question IDs for: "
            + ", ".join(missing_mapping)
        )

    age_raw = answer_text(response, question_ids["age"])
    try:
        age = int(str(age_raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("Age must be a whole number.") from exc
    if not 18 <= age <= 100:
        raise ValueError("Age must be between 18 and 100.")

    arm = str(answer_text(response, question_ids["teleoperation_arm"]) or "").strip()
    if arm not in arm_options:
        raise ValueError(
            "Teleoperation arm must match one configured option: "
            + ", ".join(arm_options)
        )

    robotics = str(
        answer_text(response, question_ids["robotics_experience"]) or ""
    ).strip()
    haptics = str(
        answer_text(response, question_ids["haptics_experience"]) or ""
    ).strip()
    for label, value in (
        ("Robotics experience", robotics),
        ("Haptics experience", haptics),
    ):
        if value not in experience_options:
            raise ValueError(
                f"{label} must match one configured option exactly."
            )

    notes_id = str(question_ids.get("notes") or "").strip()
    notes = answer_text(response, notes_id) if notes_id else None
    return {
        "age": age,
        "teleoperation_arm": arm,
        "robotics_experience": robotics,
        "haptics_experience": haptics,
        "notes": notes or "",
    }


def parse_final_ranking_response(
    response: dict[str, Any],
    *,
    rank_question_ids: list[str],
    modality_labels: list[str],
) -> list[str]:
    """Read rank 1..N and enforce a complete permutation of modalities."""
    if len(rank_question_ids) != len(modality_labels):
        raise GoogleFormsConfigurationError(
            "final_ranking.rank_question_ids must contain one question ID per modality."
        )
    ranking = [
        str(answer_text(response, question_id) or "").strip()
        for question_id in rank_question_ids
    ]
    if any(not value for value in ranking):
        raise ValueError("Every final ranking position must be completed.")
    if len(set(ranking)) != len(ranking):
        raise ValueError("Each modality must be used exactly once in the final ranking.")
    if set(ranking) != set(modality_labels):
        unknown = sorted(set(ranking) - set(modality_labels))
        missing = sorted(set(modality_labels) - set(ranking))
        details = []
        if unknown:
            details.append("unknown: " + ", ".join(unknown))
        if missing:
            details.append("missing: " + ", ".join(missing))
        raise ValueError(
            "Final ranking does not match the study modalities ("
            + "; ".join(details)
            + ")."
        )
    return ranking


class ExperimentApp(QuestionnaireExperimentApp):
    """Experiment manager with optional Google Forms/QR administration."""

    def __init__(self, root: tk.Tk, node) -> None:
        share = Path(get_package_share_directory("triago_experiment_manager"))
        self.google_forms_config_path = share / "config" / "google_forms.yaml"
        raw_config = _load_yaml(self.google_forms_config_path)
        self.google_config = raw_config.get("google_forms") or {}
        self.google_enabled = bool(self.google_config.get("enabled", False))
        self.google_client: GoogleFormsClient | None = None
        if self.google_enabled:
            credentials_file = os.path.expandvars(
                str(self.google_config.get("credentials_file") or "")
            )
            token_file = os.path.expandvars(
                str(self.google_config.get("token_file") or "")
            )
            self.google_client = GoogleFormsClient(
                credentials_file=credentials_file,
                token_file=token_file,
            )

        forms = self.google_config.get("forms") or {}
        intake_enabled = bool((forms.get("intake") or {}).get("enabled", False))
        self.intake_complete = not (self.google_enabled and intake_enabled)
        self.intake_google_metadata: dict[str, Any] | None = None
        self.final_ranking_google_confirmed = False
        self.final_ranking_google_metadata: dict[str, Any] | None = None
        self._pending_google_context: dict[str, Any] | None = None
        self._google_poll_generation = 0
        self._google_poll_busy = False
        self._google_window: tk.Toplevel | None = None
        self._google_qr_image = None
        self._google_window_status = tk.StringVar(master=root, value="")
        self._google_status_text = tk.StringVar(
            master=root,
            value=(
                "Google Forms integration disabled."
                if not self.google_enabled
                else (
                    "Participant intake has not been imported."
                    if intake_enabled
                    else "Google Forms enabled; intake form disabled."
                )
            ),
        )
        self._show_pending_form_button: ttk.Button | None = None
        self._intake_button: ttk.Button | None = None
        self._local_fallback_active = False
        super().__init__(root, node)

    def _form_spec(self, name: str) -> dict[str, Any]:
        return dict(((self.google_config.get("forms") or {}).get(name) or {}))

    def _build_ui(self) -> None:
        super()._build_ui()
        participant_frame = next(
            (
                widget
                for widget in self._walk_widgets(self.root)
                if isinstance(widget, ttk.LabelFrame)
                and str(widget.cget("text")) == "Participant"
            ),
            None,
        )
        if participant_frame is not None:
            self._intake_button = ttk.Button(
                participant_frame,
                text="Show Participant Intake QR",
                command=self._issue_intake_form,
                state=(
                    "normal"
                    if self.google_enabled
                    and self._form_spec("intake").get("enabled", False)
                    else "disabled"
                ),
            )
            self._intake_button.grid(
                row=7,
                column=0,
                columnspan=3,
                sticky="ew",
                padx=4,
                pady=(8, 3),
            )
            ttk.Label(
                participant_frame,
                textvariable=self._google_status_text,
                wraplength=490,
                justify="left",
            ).grid(
                row=8,
                column=0,
                columnspan=3,
                sticky="w",
                padx=4,
                pady=(2, 4),
            )

        ratings_frame = next(
            (
                widget
                for widget in self._walk_widgets(self.root)
                if isinstance(widget, ttk.LabelFrame)
                and str(widget.cget("text")).startswith("Post-trial questionnaire")
            ),
            None,
        )
        if ratings_frame is not None:
            row = len(self.study_config["post_trial_ratings"]["categories"]) + 3
            self._show_pending_form_button = ttk.Button(
                ratings_frame,
                text="Show Current Google Form QR",
                command=self._show_pending_google_form,
                state="disabled",
            )
            self._show_pending_form_button.grid(
                row=row,
                column=0,
                columnspan=4,
                sticky="ew",
                padx=4,
                pady=(6, 4),
            )

    def _google_form_values(self, token: str, **extra: Any) -> dict[str, Any]:
        values = {
            "response_token": token,
            "study_name": self.study_config["study"]["name"],
            "participant_id": self.participant_id.get() or "pending",
            "session_id": (
                self.session.get("session_id")
                if self.session is not None
                else "pending"
            ),
        }
        values.update(extra)
        return values

    def _create_pending_context(
        self,
        *,
        kind: str,
        form_name: str,
        values: dict[str, Any],
        title: str,
        instructions: str,
        ranking: list[str] | None = None,
    ) -> dict[str, Any]:
        spec = self._form_spec(form_name)
        validate_form_spec(form_name, spec)
        token = secrets.token_urlsafe(24)
        values = dict(values)
        values["response_token"] = token
        url = render_prefilled_url(
            str(spec["prefilled_url_template"]),
            values,
        )
        issued = datetime.now(timezone.utc)
        context = {
            "kind": kind,
            "form_name": form_name,
            "spec": spec,
            "token": token,
            "token_sha256": token_sha256(token),
            "url": url,
            "issued_at": utc_rfc3339(issued),
            "submitted_since": utc_rfc3339(issued - timedelta(seconds=10)),
            "title": title,
            "instructions": instructions,
            "ranking": ranking,
            "invalid_response_ids": set(),
        }
        self._google_poll_generation += 1
        context["generation"] = self._google_poll_generation
        self._pending_google_context = context
        return context

    def _issue_intake_form(self) -> None:
        if not self.google_enabled:
            return
        if self.intake_complete:
            messagebox.showinfo(
                "Participant intake",
                "Participant intake has already been imported.",
            )
            return
        if (
            self._pending_google_context is not None
            and self._pending_google_context.get("kind") == "intake"
        ):
            self._show_pending_google_form()
            return
        try:
            context = self._create_pending_context(
                kind="intake",
                form_name="intake",
                values=self._google_form_values(""),
                title="Participant intake",
                instructions=(
                    "The participant completes the intake form once. No name or "
                    "email should be requested. The Latin-square sequence is "
                    "allocated only after this response is imported."
                ),
            )
        except GoogleFormsError as exc:
            messagebox.showerror("Google Forms configuration", str(exc))
            return
        self._google_status_text.set("Waiting for participant intake submission.")
        self._show_google_window(context)
        self._schedule_google_poll(0)

    def _create_session(self) -> None:
        intake_spec = self._form_spec("intake")
        if (
            self.google_enabled
            and intake_spec.get("enabled", False)
            and not self.intake_complete
        ):
            messagebox.showerror(
                "Participant intake required",
                "Import the participant intake Google Form before allocating "
                "the Latin-square sequence.",
            )
            return
        super()._create_session()
        if (
            self.metadata is None
            or self.metadata.participant_dir is None
            or self.metadata.session_dir is None
            or self.intake_google_metadata is None
        ):
            return

        participant_path = self.metadata.participant_dir / "participant.yaml"
        participant = _load_yaml(participant_path)
        participant["google_forms_intake"] = dict(self.intake_google_metadata)
        self.metadata.write_yaml(participant_path, participant)

        if self.session is not None:
            self.session["google_forms_intake"] = dict(
                self.intake_google_metadata
            )
            self.metadata.write_yaml(
                self.metadata.session_dir / "session.yaml",
                self.session,
            )

    def _finish_trial(self, outcome: str) -> None:
        super()._finish_trial(outcome)
        if (
            outcome not in ("success", "failure")
            or self.last_completed_trial is None
            or not self.google_enabled
            or not self._form_spec("post_trial").get("enabled", False)
        ):
            return
        self._issue_post_trial_form()

    def _issue_post_trial_form(self) -> None:
        trial = self.last_completed_trial
        if trial is None:
            return
        self._local_fallback_active = False
        values = self._google_form_values(
            "",
            trial_id=trial.get("trial_id"),
            schedule_trial_id=trial.get("schedule_trial_id"),
            condition=trial.get("condition"),
            renderer=trial.get("renderer") or "none",
            modality=trial.get("label"),
            sequence_position=trial.get("sequence_position"),
            assigned_sequence_id=trial.get("assigned_sequence_id"),
        )
        try:
            context = self._create_pending_context(
                kind="post_trial",
                form_name="post_trial",
                values=values,
                title=f"Post-trial questionnaire — {trial.get('label')}",
                instructions=(
                    "The participant completes the seven 1-7 questions. You may "
                    "prepare the next experimental condition while the manager "
                    "checks for the matching response."
                ),
            )
        except GoogleFormsError as exc:
            messagebox.showerror("Google Forms configuration", str(exc))
            self._activate_local_questionnaire_fallback()
            return

        trial["google_forms_post_trial"] = {
            "status": "pending",
            "form_id": context["spec"]["form_id"],
            "token_sha256": context["token_sha256"],
            "issued_at": context["issued_at"],
        }
        if self.metadata is not None and self.last_completed_trial_dir is not None:
            self.metadata.write_yaml(
                self.last_completed_trial_dir / "trial.yaml",
                trial,
            )
            self._upsert_trial_csv(trial)

        self._set_post_trial_controls(False)
        if self._show_pending_form_button is not None:
            self._show_pending_form_button.configure(state="normal")
        self.questionnaire_status_text.set(
            "Google Form pending. The next trial remains locked until its "
            "response is imported. Use the local GUI only as an explicit fallback."
        )
        self._show_google_window(context)
        self._schedule_google_poll(0)

    def _save_post_trial_questionnaire(self) -> None:
        super()._save_post_trial_questionnaire()
        if not self.questionnaire_confirmed:
            return
        if self.google_enabled and self.last_completed_trial is not None:
            self.last_completed_trial["questionnaire_source"] = (
                "gui_fallback" if self._local_fallback_active else "gui"
            )
            if self.metadata is not None and self.last_completed_trial_dir is not None:
                self.metadata.write_yaml(
                    self.last_completed_trial_dir / "trial.yaml",
                    self.last_completed_trial,
                )
                self._upsert_trial_csv(self.last_completed_trial)
        self._cancel_pending_google_form()
        self._after_google_data_changed()

    def _activate_local_questionnaire_fallback(self) -> None:
        if self.last_completed_trial is None:
            return
        self._local_fallback_active = True
        self._cancel_pending_google_form(close_window=True)
        self._set_post_trial_controls(True)
        self.questionnaire_status_text.set(
            "Local GUI fallback active. Complete the sliders and click "
            "Save Post-Trial Questionnaire."
        )
        self.status_text.set(
            "Google Form bypassed for this trial. The local questionnaire "
            "must be saved before continuing."
        )

    def _save_ranking(self, show_message: bool) -> None:
        if self.last_completed_trial is not None and not self.questionnaire_confirmed:
            messagebox.showerror(
                "Questionnaire required",
                "Save or import the final post-trial questionnaire before "
                "submitting the final ranking.",
            )
            return
        if (
            self.google_enabled
            and self._form_spec("final_ranking").get("enabled", False)
            and self.metadata is not None
            and self.current_trial is None
            and self._current_pending_trial() is None
            and not self.final_ranking_google_confirmed
        ):
            self._issue_final_ranking_form()
            return
        super()._save_ranking(show_message)

    def _issue_final_ranking_form(self) -> None:
        ranking = self._ranking_values()
        values = self._google_form_values("", ranking_count=len(ranking))
        try:
            context = self._create_pending_context(
                kind="final_ranking",
                form_name="final_ranking",
                values=values,
                title="Final modality ranking confirmation",
                instructions=(
                    "The participant manually copies the best-to-worst order "
                    "shown below into the Google Form. The manager validates that "
                    "all modalities appear once and that the submitted order "
                    "matches the GUI."
                ),
                ranking=list(ranking),
            )
        except GoogleFormsError as exc:
            messagebox.showerror("Google Forms configuration", str(exc))
            return
        self._force_ranking_controls_disabled()
        self.status_text.set(
            "Final ranking selected locally. Waiting for the participant to "
            "copy and submit it through the Google Form."
        )
        self._show_google_window(context)
        self._schedule_google_poll(0)

    def _cancel_final_ranking_form(self) -> None:
        context = self._pending_google_context
        if context is None or context.get("kind") != "final_ranking":
            return
        self._cancel_pending_google_form(close_window=True)
        self._set_ranking_controls(True)
        self.status_text.set(
            "Final ranking form cancelled. Adjust the GUI ranking and press "
            "Save Session Ranking to generate a new QR code."
        )

    def _move_ranking(self, delta: int) -> None:
        before = self._ranking_values()
        super()._move_ranking(delta)
        after = self._ranking_values()
        if before != after and self.final_ranking_google_confirmed:
            self.final_ranking_google_confirmed = False
            self.final_ranking_google_metadata = None
            self.ranking_saved = False
            self.status_text.set(
                "Ranking changed after Google confirmation. Submit the final "
                "ranking form again before saving."
            )

    def _show_pending_google_form(self) -> None:
        if self._pending_google_context is None:
            messagebox.showinfo(
                "Google Form",
                "There is no pending Google Form response.",
            )
            return
        self._show_google_window(self._pending_google_context)

    def _show_google_window(self, context: dict[str, Any]) -> None:
        if self._google_window is not None and self._google_window.winfo_exists():
            self._google_window.destroy()

        window = tk.Toplevel(self.root)
        self._google_window = window
        window.title(str(context["title"]))
        window.geometry("760x900")
        window.columnconfigure(0, weight=1)
        ttk.Label(
            window,
            text=context["title"],
            font=("TkDefaultFont", 16, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=16, pady=(16, 6))
        ttk.Label(
            window,
            text=context["instructions"],
            wraplength=700,
            justify="left",
        ).grid(row=1, column=0, sticky="w", padx=16, pady=(0, 10))

        next_row = 2
        ranking = context.get("ranking")
        if ranking:
            ranking_text = "\n".join(
                f"{index}. {label}"
                for index, label in enumerate(ranking, start=1)
            )
            ttk.Label(
                window,
                text="Copy this ranking exactly:\n\n" + ranking_text,
                font=("TkDefaultFont", 12, "bold"),
                justify="left",
            ).grid(row=next_row, column=0, sticky="w", padx=16, pady=8)
            next_row += 1

        try:
            import qrcode
            from PIL import ImageTk

            image = qrcode.make(context["url"])
            image.thumbnail((470, 470))
            self._google_qr_image = ImageTk.PhotoImage(image)
            ttk.Label(window, image=self._google_qr_image).grid(
                row=next_row,
                column=0,
                pady=10,
            )
        except ImportError:
            ttk.Label(
                window,
                text=(
                    "QR rendering dependencies are missing. Open or copy the "
                    "link below, or install qrcode and Pillow."
                ),
                wraplength=680,
            ).grid(row=next_row, column=0, padx=16, pady=20)
        next_row += 1

        link_var = tk.StringVar(master=window, value=context["url"])
        ttk.Entry(window, textvariable=link_var, state="readonly").grid(
            row=next_row,
            column=0,
            sticky="ew",
            padx=16,
            pady=6,
        )
        next_row += 1

        actions = ttk.Frame(window)
        actions.grid(row=next_row, column=0, sticky="ew", padx=16, pady=8)
        ttk.Button(
            actions,
            text="Open Form",
            command=lambda: webbrowser.open(context["url"]),
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            actions,
            text="Copy Link",
            command=lambda: self._copy_google_link(context["url"]),
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            actions,
            text="Check Now",
            command=lambda: self._schedule_google_poll(0),
        ).pack(side=tk.LEFT, padx=4)
        if context["kind"] == "post_trial":
            ttk.Button(
                actions,
                text="Use Local GUI Fallback",
                command=self._activate_local_questionnaire_fallback,
            ).pack(side=tk.LEFT, padx=4)
        elif context["kind"] == "final_ranking":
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
            window,
            textvariable=self._google_window_status,
            wraplength=700,
            justify="left",
        ).grid(row=next_row, column=0, sticky="w", padx=16, pady=(8, 16))
        window.protocol("WM_DELETE_WINDOW", window.destroy)

    def _copy_google_link(self, url: str) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(url)
        self.root.update()
        self._google_window_status.set("Google Form link copied.")

    def _schedule_google_poll(self, delay_ms: int | None = None) -> None:
        if self._pending_google_context is None or not self.google_enabled:
            return
        interval = max(
            1.0,
            float(self.google_config.get("poll_interval_s", 5.0)),
        )
        self.root.after(
            int(interval * 1000) if delay_ms is None else int(delay_ms),
            self._poll_google_response,
        )

    def _poll_google_response(self) -> None:
        context = self._pending_google_context
        if (
            context is None
            or self.google_client is None
            or self._google_poll_busy
        ):
            return
        self._google_poll_busy = True
        generation = int(context["generation"])
        self._google_window_status.set(
            "Checking Google Forms responses..."
        )

        def worker() -> None:
            response = None
            error = None
            try:
                responses = self.google_client.list_responses(
                    str(context["spec"]["form_id"]),
                    submitted_since=str(context["submitted_since"]),
                )
                candidates = [
                    item
                    for item in responses
                    if str(item.get("responseId") or "")
                    not in context["invalid_response_ids"]
                    and response_matches_token(
                        item,
                        token_question_id=str(
                            context["spec"]["token_question_id"]
                        ),
                        expected_token=str(context["token"]),
                    )
                ]
                if candidates:
                    response = max(
                        candidates,
                        key=lambda item: str(
                            item.get("lastSubmittedTime")
                            or item.get("createTime")
                            or ""
                        ),
                    )
            except Exception as exc:
                error = exc
            self.root.after(
                0,
                lambda: self._handle_google_poll_result(
                    generation,
                    response,
                    error,
                ),
            )

        threading.Thread(target=worker, daemon=True).start()

    def _handle_google_poll_result(
        self,
        generation: int,
        response: dict[str, Any] | None,
        error: Exception | None,
    ) -> None:
        self._google_poll_busy = False
        context = self._pending_google_context
        if context is None or int(context["generation"]) != generation:
            return
        if error is not None:
            self._google_window_status.set(
                f"Google Forms check failed: {error}"
            )
            self.status_text.set(
                "Google Forms response check failed. The QR/link remains valid; "
                "use Check Now or the local fallback if needed."
            )
            self._schedule_google_poll()
            return
        if response is None:
            self._google_window_status.set(
                "No matching submission yet. Waiting..."
            )
            self._schedule_google_poll()
            return

        try:
            self._consume_google_response(context, response)
        except (ValueError, GoogleFormsError) as exc:
            response_id = str(response.get("responseId") or "")
            if response_id:
                context["invalid_response_ids"].add(response_id)
            self._google_window_status.set(
                "Submission rejected: "
                + str(exc)
                + " Correct the form and submit it again using the same QR link."
            )
            self.status_text.set(f"Google Form submission rejected: {exc}")
            self._schedule_google_poll()

    def _consume_google_response(
        self,
        context: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        kind = str(context["kind"])
        if kind == "intake":
            self._import_intake_response(context, response)
        elif kind == "post_trial":
            self._import_post_trial_response(context, response)
        elif kind == "final_ranking":
            self._import_final_ranking_response(context, response)
        else:
            raise GoogleFormsConfigurationError(
                f"Unsupported Google Form context: {kind}"
            )

    def _common_response_metadata(
        self,
        context: dict[str, Any],
        response: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "form_id": context["spec"]["form_id"],
            "response_id": response.get("responseId"),
            "token_sha256": context["token_sha256"],
            "issued_at": context["issued_at"],
            "submitted_at": (
                response.get("lastSubmittedTime")
                or response.get("createTime")
            ),
            "imported_at": now_iso(),
        }

    def _import_intake_response(
        self,
        context: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        participant_cfg = self.study_config["participant"]
        payload = parse_intake_response(
            response,
            question_ids=dict(context["spec"].get("questions") or {}),
            arm_options=list(participant_cfg["handedness_options"]),
            experience_options=list(participant_cfg["experience_options"]),
        )
        self.age.set(str(payload["age"]))
        self.handedness.set(payload["teleoperation_arm"])
        self.robotics_experience.set(payload["robotics_experience"])
        self.haptics_experience.set(payload["haptics_experience"])
        self.participant_notes.set(payload["notes"])
        self.intake_complete = True
        self.intake_google_metadata = {
            **self._common_response_metadata(context, response),
            "status": "imported",
            "source": "google_form",
        }
        self._google_status_text.set(
            "Participant intake imported. The Latin-square session can now be created."
        )
        if self._intake_button is not None:
            self._intake_button.configure(state="disabled")
        self._cancel_pending_google_form(close_window=True)
        self.status_text.set(
            "Participant intake imported. Review the pseudonymous fields and "
            "create the session to allocate the next Latin-square sequence."
        )

    def _import_post_trial_response(
        self,
        context: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        if (
            self.last_completed_trial is None
            or self.last_completed_trial_dir is None
            or self.metadata is None
        ):
            raise GoogleFormsError(
                "No completed trial is available for this questionnaire."
            )
        assistance_active = self._trial_has_assistance(
            self.last_completed_trial
        )
        payload = parse_post_trial_response(
            response,
            question_ids=dict(context["spec"].get("questions") or {}),
            assistance_active=assistance_active,
        )
        completed_at = now_iso()
        metadata = self._common_response_metadata(context, response)
        self.last_completed_trial.update({
            "questionnaire_version": QUESTIONNAIRE_VERSION,
            "questionnaire_status": "complete",
            "questionnaire_completed_at": completed_at,
            "questionnaire_source": "google_form",
            "subjective": payload,
            "google_forms_post_trial": {
                **metadata,
                "status": "imported",
                "trust_not_applicable": payload["trust_1_7"] is None,
            },
        })
        self.metadata.write_yaml(
            self.last_completed_trial_dir / "trial.yaml",
            self.last_completed_trial,
        )
        self._upsert_trial_csv(self.last_completed_trial)

        event = self.node.publish_event({
            "event": "POST_TRIAL_QUESTIONNAIRE_IMPORTED",
            "participant_id": self.last_completed_trial.get("participant_id"),
            "session_id": self.last_completed_trial.get("session_id"),
            "trial_id": self.last_completed_trial.get("trial_id"),
            "condition": self.last_completed_trial.get("condition"),
            "renderer": self.last_completed_trial.get("renderer"),
            "label": self.last_completed_trial.get("label"),
            "questionnaire_version": QUESTIONNAIRE_VERSION,
            "google_form_id": metadata["form_id"],
            "google_response_id": metadata["response_id"],
            "responses": payload,
        })
        if self.last_completed_events_path is not None:
            MetadataManager.append_event(
                self.last_completed_events_path,
                event,
            )

        self.questionnaire_confirmed = True
        self._local_fallback_active = False
        self._set_post_trial_controls(False)
        self.note_button.configure(state="normal")
        if self._show_pending_form_button is not None:
            self._show_pending_form_button.configure(state="disabled")
        self.questionnaire_status_text.set(
            f"Google Form questionnaire imported at {completed_at}."
        )
        self._cancel_pending_google_form(close_window=True)

        if self._current_pending_trial() is not None:
            self.start_button.configure(state="normal")
            self._set_ranking_controls(False)
            self.status_text.set(
                "Post-trial Google Form imported. The next assigned condition "
                "is ready, and the provisional ranking may be updated."
            )
        else:
            self.start_button.configure(state="disabled")
            self._set_ranking_controls(True)
            self.status_text.set(
                "Final trial questionnaire imported. Build the final ranking in "
                "the GUI, then press Save Session Ranking to show its Google Form QR."
            )
        self._after_google_data_changed()

    def _import_final_ranking_response(
        self,
        context: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        labels = [condition.label for condition in self.conditions]
        submitted_ranking = parse_final_ranking_response(
            response,
            rank_question_ids=list(
                context["spec"].get("rank_question_ids") or []
            ),
            modality_labels=labels,
        )
        expected_ranking = list(context.get("ranking") or [])
        if submitted_ranking != expected_ranking:
            raise ValueError(
                "Submitted order does not match the current GUI ranking. "
                "Copy the displayed rank exactly."
            )
        if self.metadata is None or self.metadata.session_dir is None:
            raise GoogleFormsError("No active session is available.")

        metadata = {
            **self._common_response_metadata(context, response),
            "status": "confirmed",
            "source": "google_form",
            "ranking": submitted_ranking,
        }
        self.final_ranking_google_confirmed = True
        self.final_ranking_google_metadata = metadata
        self._cancel_pending_google_form(close_window=True)

        super()._save_ranking(False)

        ranking_path = self.metadata.session_dir / "session_ranking.yaml"
        ranking_data = _load_yaml(ranking_path)
        ranking_data["google_forms_confirmation"] = dict(metadata)
        self.metadata.write_yaml(ranking_path, ranking_data)

        if self.session is not None:
            self.session["final_ranking_google_form"] = dict(metadata)
            self.metadata.write_yaml(
                self.metadata.session_dir / "session.yaml",
                self.session,
            )

        self.node.publish_event({
            "event": "FINAL_RANKING_GOOGLE_FORM_CONFIRMED",
            "participant_id": (
                self.session.get("participant_id")
                if self.session is not None
                else None
            ),
            "session_id": (
                self.session.get("session_id")
                if self.session is not None
                else None
            ),
            "google_form_id": metadata["form_id"],
            "google_response_id": metadata["response_id"],
            "ranking": submitted_ranking,
        })
        self.ranking_saved = True
        self._force_ranking_controls_disabled()
        self.status_text.set(
            "Final ranking matches the GUI and has been saved with its Google "
            "Forms confirmation."
        )
        messagebox.showinfo(
            "Final ranking confirmed",
            "The Google Form ranking matches the GUI and the session ranking "
            "has been saved.",
        )
        self._after_google_data_changed()

    def _cancel_pending_google_form(
        self,
        *,
        close_window: bool = False,
    ) -> None:
        self._google_poll_generation += 1
        self._pending_google_context = None
        self._google_poll_busy = False
        if self._show_pending_form_button is not None:
            self._show_pending_form_button.configure(state="disabled")
        if (
            close_window
            and self._google_window is not None
            and self._google_window.winfo_exists()
        ):
            self._google_window.destroy()
        self._google_window = None
        self._google_qr_image = None

    def _after_google_data_changed(self) -> None:
        """Hook used by the report-enabled subclass."""
        return
