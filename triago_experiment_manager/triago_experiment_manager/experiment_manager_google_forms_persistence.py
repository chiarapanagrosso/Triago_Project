"""Persistence and scheduling safeguards for the Google Forms GUI workflow."""

from __future__ import annotations

import csv
from tkinter import messagebox
from typing import Any

from triago_experiment_manager.experiment_manager_google_forms import (
    ExperimentApp as GoogleFormsExperimentApp,
    _load_yaml,
    parse_final_ranking_response,
    parse_intake_response,
)
from triago_experiment_manager.experiment_manager_questionnaire import (
    ExperimentApp as QuestionnaireExperimentApp,
    QUESTIONNAIRE_TRIAL_CSV_FIELDS,
)
from triago_experiment_manager.google_forms_client import GoogleFormsError
from triago_experiment_manager.metadata_manager import now_iso


GOOGLE_FORMS_TRIAL_CSV_FIELDS = [
    *QUESTIONNAIRE_TRIAL_CSV_FIELDS,
    "questionnaire_source",
    "google_form_id",
    "google_response_id",
    "google_submitted_at",
    "questionnaire_imported_at",
    "questionnaire_token_sha256",
]


class ExperimentApp(GoogleFormsExperimentApp):
    """Keep QR polling, provisional ranking and imported metadata auditable."""

    def __init__(self, root, node) -> None:
        self._google_poll_job: str | None = None
        super().__init__(root, node)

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
        super()._import_intake_response(context, response)
        if self.intake_google_metadata is not None:
            self.intake_google_metadata["payload"] = dict(payload)

    @staticmethod
    def _row_from_trial(trial: dict[str, Any]) -> dict[str, Any]:
        subjective = trial.get("subjective") or {}
        google = trial.get("google_forms_post_trial") or {}
        row = {
            field: trial.get(field)
            for field in GOOGLE_FORMS_TRIAL_CSV_FIELDS
        }
        for field in (
            "mental_demand_1_7",
            "physical_demand_1_7",
            "performance_1_7",
            "control_1_7",
            "trust_1_7",
            "smoothness_comfort_1_7",
            "safety_1_7",
        ):
            row[field] = subjective.get(field)
        row.update({
            "questionnaire_source": trial.get("questionnaire_source"),
            "google_form_id": google.get("form_id"),
            "google_response_id": google.get("response_id"),
            "google_submitted_at": google.get("submitted_at"),
            "questionnaire_imported_at": google.get("imported_at"),
            "questionnaire_token_sha256": google.get("token_sha256"),
        })
        return row

    def _upsert_trial_csv(self, trial: dict[str, Any]) -> None:
        if self.metadata is None or self.metadata.session_dir is None:
            return
        path = self.metadata.session_dir / "trials.csv"
        replacement = self._row_from_trial(trial)
        rows: list[dict[str, Any]] = []
        replaced = False
        if path.exists():
            with path.open("r", newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if row.get("trial_id") == str(trial.get("trial_id")):
                        rows.append(replacement)
                        replaced = True
                    else:
                        rows.append({
                            field: row.get(field)
                            for field in GOOGLE_FORMS_TRIAL_CSV_FIELDS
                        })
        if not replaced:
            rows.append(replacement)

        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=GOOGLE_FORMS_TRIAL_CSV_FIELDS,
            )
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)

    def _schedule_google_poll(self, delay_ms: int | None = None) -> None:
        if self._pending_google_context is None or not self.google_enabled:
            return
        if self._google_poll_job is not None:
            try:
                self.root.after_cancel(self._google_poll_job)
            except Exception:
                pass
        interval = max(
            1.0,
            float(self.google_config.get("poll_interval_s", 5.0)),
        )
        delay = int(interval * 1000) if delay_ms is None else int(delay_ms)
        self._google_poll_job = self.root.after(
            delay,
            self._run_scheduled_google_poll,
        )

    def _run_scheduled_google_poll(self) -> None:
        self._google_poll_job = None
        super()._poll_google_response()

    def _cancel_pending_google_form(
        self,
        *,
        close_window: bool = False,
    ) -> None:
        if self._google_poll_job is not None:
            try:
                self.root.after_cancel(self._google_poll_job)
            except Exception:
                pass
            self._google_poll_job = None
        super()._cancel_pending_google_form(close_window=close_window)

    def _issue_final_ranking_form(self) -> None:
        super()._issue_final_ranking_form()
        if (
            self._pending_google_context is not None
            and self._pending_google_context.get("kind") == "final_ranking"
            and self._show_pending_form_button is not None
        ):
            self._show_pending_form_button.configure(state="normal")

    def _move_ranking(self, delta: int) -> None:
        before = self._ranking_values()
        super()._move_ranking(delta)
        after = self._ranking_values()
        if (
            before == after
            or self.metadata is None
            or self.metadata.session_dir is None
        ):
            return

        session_path = self.metadata.session_dir / "session.yaml"
        session_data = _load_yaml(session_path)
        session_data["provisional_modality_ranking"] = list(after)
        session_data["provisional_ranking_updated_at"] = now_iso()
        self.metadata.write_yaml(session_path, session_data)
        self.session = session_data

        self.node.publish_event({
            "event": "PROVISIONAL_RANKING_UPDATED",
            "participant_id": session_data.get("participant_id"),
            "session_id": session_data.get("session_id"),
            "ranking": list(after),
        })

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

        QuestionnaireExperimentApp._save_ranking(self, False)

        ranking_path = self.metadata.session_dir / "session_ranking.yaml"
        ranking_data = _load_yaml(ranking_path)
        ranking_data["google_forms_confirmation"] = dict(metadata)
        self.metadata.write_yaml(ranking_path, ranking_data)

        session_path = self.metadata.session_dir / "session.yaml"
        session_data = _load_yaml(session_path)
        session_data["provisional_modality_ranking"] = list(submitted_ranking)
        session_data["final_ranking_google_form"] = dict(metadata)
        self.metadata.write_yaml(session_path, session_data)
        self.session = session_data

        self.node.publish_event({
            "event": "FINAL_RANKING_GOOGLE_FORM_CONFIRMED",
            "participant_id": session_data.get("participant_id"),
            "session_id": session_data.get("session_id"),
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
