from urllib.parse import parse_qs, urlparse

import pytest

from triago_experiment_manager.experiment_manager_google_forms import (
    parse_final_ranking_response,
    parse_intake_response,
    parse_post_trial_response,
)
from triago_experiment_manager.experiment_manager_google_forms_persistence import (
    ExperimentApp as PersistentGoogleFormsExperimentApp,
    GOOGLE_FORMS_TRIAL_CSV_FIELDS,
)
from triago_experiment_manager.google_forms_client import (
    render_prefilled_url,
    response_matches_token,
)


def _response(values):
    return {
        "responseId": "response-1",
        "answers": {
            question_id: {
                "textAnswers": {"answers": [{"value": value}]}
            }
            for question_id, value in values.items()
            if value is not None
        },
    }


def test_prefilled_url_encodes_token_and_metadata():
    url = render_prefilled_url(
        "https://example.test/viewform?entry.1={response_token}&entry.2={modality}",
        {"response_token": "abc / 123", "modality": "CFB-vector field"},
    )
    query = parse_qs(urlparse(url).query)
    assert query["entry.1"] == ["abc / 123"]
    assert query["entry.2"] == ["CFB-vector field"]


def test_prefilled_url_accepts_google_encoded_braces():
    url = render_prefilled_url(
        "https://example.test/viewform?entry.1=%7Bresponse_token%7D",
        {"response_token": "secret token"},
    )
    assert parse_qs(urlparse(url).query)["entry.1"] == ["secret token"]


def test_response_token_match_uses_api_question_id():
    response = _response({"token-question": "secret-token"})
    assert response_matches_token(
        response,
        token_question_id="token-question",
        expected_token="secret-token",
    )
    assert not response_matches_token(
        response,
        token_question_id="token-question",
        expected_token="other",
    )


def test_intake_response_is_validated_against_study_options():
    response = _response({
        "age": "27",
        "arm": "right",
        "robotics": "4 - Intermediate",
        "haptics": "2 - Beginner",
        "notes": "No previous TRIAGo exposure",
    })
    parsed = parse_intake_response(
        response,
        question_ids={
            "age": "age",
            "teleoperation_arm": "arm",
            "robotics_experience": "robotics",
            "haptics_experience": "haptics",
            "notes": "notes",
        },
        arm_options=["right", "left"],
        experience_options=[
            "2 - Beginner",
            "4 - Intermediate",
        ],
    )
    assert parsed["age"] == 27
    assert parsed["teleoperation_arm"] == "right"
    assert parsed["notes"] == "No previous TRIAGo exposure"


POST_TRIAL_IDS = {
    "mental_demand_1_7": "mental",
    "physical_demand_1_7": "physical",
    "performance_1_7": "performance",
    "control_1_7": "control",
    "trust_1_7": "trust",
    "smoothness_comfort_1_7": "smoothness",
    "safety_1_7": "safety",
}


def test_post_trial_response_accepts_trust_na_without_assistance():
    response = _response({
        "mental": "5",
        "physical": "3",
        "performance": "2",
        "control": "6",
        "trust": "N/A",
        "smoothness": "6",
        "safety": "7",
    })
    parsed = parse_post_trial_response(
        response,
        question_ids=POST_TRIAL_IDS,
        assistance_active=False,
    )
    assert parsed["trust_1_7"] is None
    assert parsed["performance_1_7"] == 2


def test_post_trial_response_requires_trust_with_assistance():
    response = _response({
        "mental": "5",
        "physical": "3",
        "performance": "2",
        "control": "6",
        "trust": None,
        "smoothness": "6",
        "safety": "7",
    })
    with pytest.raises(ValueError, match="trust_1_7"):
        parse_post_trial_response(
            response,
            question_ids=POST_TRIAL_IDS,
            assistance_active=True,
        )


def test_final_ranking_must_be_complete_unique_permutation():
    labels = [
        "C",
        "CF-impedance",
        "CF-vector_field",
        "CB",
        "CFB-impedance",
        "CFB-vector_field",
    ]
    response = _response({
        f"rank-{index}": label
        for index, label in enumerate(labels, start=1)
    })
    assert parse_final_ranking_response(
        response,
        rank_question_ids=[f"rank-{index}" for index in range(1, 7)],
        modality_labels=labels,
    ) == labels

    duplicate = _response({
        f"rank-{index}": labels[0]
        for index in range(1, 7)
    })
    with pytest.raises(ValueError, match="exactly once"):
        parse_final_ranking_response(
            duplicate,
            rank_question_ids=[f"rank-{index}" for index in range(1, 7)],
            modality_labels=labels,
        )


def test_csv_row_contains_google_audit_fields():
    trial = {
        "participant_id": "P0001",
        "session_id": "session_001",
        "trial_id": "trial_001_attempt_01",
        "questionnaire_source": "google_form",
        "subjective": {
            "mental_demand_1_7": 5,
            "physical_demand_1_7": 3,
            "performance_1_7": 2,
            "control_1_7": 6,
            "trust_1_7": 6,
            "smoothness_comfort_1_7": 7,
            "safety_1_7": 7,
        },
        "google_forms_post_trial": {
            "form_id": "form-1",
            "response_id": "response-1",
            "submitted_at": "2026-08-06T08:00:00Z",
            "imported_at": "2026-08-06T10:00:03+02:00",
            "token_sha256": "abc123",
        },
    }
    row = PersistentGoogleFormsExperimentApp._row_from_trial(trial)
    assert set(row) == set(GOOGLE_FORMS_TRIAL_CSV_FIELDS)
    assert row["questionnaire_source"] == "google_form"
    assert row["google_response_id"] == "response-1"
    assert row["mental_demand_1_7"] == 5
