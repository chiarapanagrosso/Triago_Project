"""Google Forms response polling and prefilled-link helpers.

All Google imports are lazy so the experiment manager still starts when the
optional Google integration is disabled. Credentials and OAuth tokens live
outside the experiment repository.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus


READONLY_SCOPE = "https://www.googleapis.com/auth/forms.responses.readonly"
BODY_READ_SCOPE = "https://www.googleapis.com/auth/forms.body.readonly"


class GoogleFormsError(RuntimeError):
    """Base error for Google Forms integration."""


class GoogleFormsConfigurationError(GoogleFormsError):
    """Raised when a configured form is incomplete or inconsistent."""


def utc_rfc3339(value: datetime | None = None) -> str:
    """Return a Google Forms filter-compatible UTC timestamp."""
    instant = value or datetime.now(timezone.utc)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    return (
        instant.astimezone(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def token_sha256(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class _StrictTemplateValues(dict[str, str]):
    def __missing__(self, key: str) -> str:
        raise GoogleFormsConfigurationError(
            f"Unknown placeholder {{{key}}} in prefilled_url_template."
        )


def render_prefilled_url(template: str, values: dict[str, Any]) -> str:
    """Substitute URL-encoded values into a Google-generated prefilled URL.

    Google may percent-encode braces in a prefilled marker. Both
    ``{response_token}`` and ``%7Bresponse_token%7D`` are therefore accepted.
    """
    if not template:
        raise GoogleFormsConfigurationError(
            "prefilled_url_template cannot be empty."
        )

    normalized = str(template)
    for key in values:
        literal = "{" + str(key) + "}"
        normalized = normalized.replace(quote_plus(literal), literal)
        normalized = normalized.replace(quote_plus(literal).lower(), literal)

    if "{" not in normalized:
        raise GoogleFormsConfigurationError(
            "prefilled_url_template must contain at least {response_token}."
        )

    encoded = _StrictTemplateValues({
        str(key): quote_plus("" if value is None else str(value))
        for key, value in values.items()
    })
    try:
        rendered = normalized.format_map(encoded)
    except ValueError as exc:
        raise GoogleFormsConfigurationError(
            f"Invalid prefilled_url_template: {exc}"
        ) from exc
    if "{response_token}" in normalized and not values.get("response_token"):
        raise GoogleFormsConfigurationError("response_token cannot be empty.")
    return rendered


def answer_text(response: dict[str, Any], question_id: str) -> str | None:
    """Extract the first text/choice value for a Forms API question ID."""
    answer = (response.get("answers") or {}).get(str(question_id)) or {}
    answers = (answer.get("textAnswers") or {}).get("answers") or []
    if not answers:
        return None
    value = answers[0].get("value")
    return None if value is None else str(value).strip()


def response_matches_token(
    response: dict[str, Any],
    *,
    token_question_id: str,
    expected_token: str,
) -> bool:
    candidate = answer_text(response, token_question_id)
    return candidate is not None and candidate == expected_token


def validate_form_spec(name: str, spec: dict[str, Any]) -> None:
    if not bool(spec.get("enabled", False)):
        return
    missing = [
        field
        for field in ("form_id", "prefilled_url_template", "token_question_id")
        if not str(spec.get(field) or "").strip()
    ]
    if missing:
        raise GoogleFormsConfigurationError(
            f"Google Form {name!r} is enabled but missing: {', '.join(missing)}."
        )


class GoogleFormsClient:
    """Small authenticated wrapper around the Google Forms v1 API."""

    def __init__(
        self,
        *,
        credentials_file: str | Path,
        token_file: str | Path,
        scopes: list[str] | None = None,
    ) -> None:
        self.credentials_file = Path(credentials_file).expanduser()
        self.token_file = Path(token_file).expanduser()
        self.scopes = scopes or [READONLY_SCOPE, BODY_READ_SCOPE]
        self._service = None

    def _credentials(self):
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
        except ImportError as exc:
            raise GoogleFormsError(
                "Google Forms support requires google-api-python-client, "
                "google-auth-httplib2 and google-auth-oauthlib."
            ) from exc

        credentials = None
        if self.token_file.exists():
            credentials = Credentials.from_authorized_user_file(
                str(self.token_file), self.scopes
            )
        if credentials and credentials.expired and credentials.refresh_token:
            credentials.refresh(Request())
        elif not credentials or not credentials.valid:
            if not self.credentials_file.exists():
                raise GoogleFormsConfigurationError(
                    f"OAuth client file not found: {self.credentials_file}"
                )
            flow = InstalledAppFlow.from_client_secrets_file(
                str(self.credentials_file), self.scopes
            )
            credentials = flow.run_local_server(port=0)
        self.token_file.parent.mkdir(parents=True, exist_ok=True)
        self.token_file.write_text(credentials.to_json(), encoding="utf-8")
        return credentials

    def service(self):
        if self._service is None:
            try:
                from googleapiclient.discovery import build
            except ImportError as exc:
                raise GoogleFormsError(
                    "Google Forms support requires google-api-python-client."
                ) from exc
            self._service = build(
                "forms",
                "v1",
                credentials=self._credentials(),
                cache_discovery=False,
            )
        return self._service

    def get_form(self, form_id: str) -> dict[str, Any]:
        return self.service().forms().get(formId=form_id).execute()

    def list_responses(
        self,
        form_id: str,
        *,
        submitted_since: str | None = None,
    ) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {"formId": form_id}
        if submitted_since:
            kwargs["filter"] = f"timestamp >= {submitted_since}"
        responses: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            page_kwargs = dict(kwargs)
            if page_token:
                page_kwargs["pageToken"] = page_token
            result = (
                self.service()
                .forms()
                .responses()
                .list(**page_kwargs)
                .execute()
            )
            responses.extend(result.get("responses") or [])
            page_token = result.get("nextPageToken")
            if not page_token:
                return responses

    def find_response_by_token(
        self,
        *,
        form_id: str,
        token_question_id: str,
        expected_token: str,
        submitted_since: str | None = None,
    ) -> dict[str, Any] | None:
        matches = [
            response
            for response in self.list_responses(
                form_id,
                submitted_since=submitted_since,
            )
            if response_matches_token(
                response,
                token_question_id=token_question_id,
                expected_token=expected_token,
            )
        ]
        if not matches:
            return None
        return max(
            matches,
            key=lambda response: str(
                response.get("lastSubmittedTime")
                or response.get("createTime")
                or ""
            ),
        )
