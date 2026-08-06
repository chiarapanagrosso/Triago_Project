"""Inspect Google Form item titles and API question IDs for YAML configuration."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from ament_index_python.packages import get_package_share_directory
import yaml

from triago_experiment_manager.google_forms_client import GoogleFormsClient


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return (yaml.safe_load(stream) or {}).get("google_forms") or {}


def _question_rows(form: dict[str, Any]) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for item in form.get("items") or []:
        title = str(item.get("title") or "").strip()
        question_item = item.get("questionItem") or {}
        question = question_item.get("question") or {}
        if question.get("questionId"):
            rows.append((title, str(question["questionId"]), "question"))

        group = item.get("questionGroupItem") or {}
        for index, grouped_question in enumerate(
            group.get("questions") or [],
            start=1,
        ):
            question_id = grouped_question.get("questionId")
            row_title = str(
                (grouped_question.get("rowQuestion") or {}).get("title")
                or f"row {index}"
            )
            if question_id:
                rows.append((
                    f"{title} / {row_title}".strip(" /"),
                    str(question_id),
                    "grid-row",
                ))
    return rows


def main(args=None) -> None:
    default_config = (
        Path(get_package_share_directory("triago_experiment_manager"))
        / "config"
        / "google_forms.yaml"
    )
    parser = argparse.ArgumentParser(
        description=(
            "Print Google Forms API question IDs. The prefilled entry IDs still "
            "come from Google Forms > More > Pre-fill form."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        help="Path to google_forms.yaml.",
    )
    parser.add_argument(
        "--form",
        choices=("intake", "post_trial", "final_ranking"),
        required=True,
    )
    parsed = parser.parse_args(args)

    config = _load_config(parsed.config.expanduser())
    spec = ((config.get("forms") or {}).get(parsed.form) or {})
    form_id = str(spec.get("form_id") or "").strip()
    if not form_id:
        raise SystemExit(
            f"{parsed.form}.form_id is empty in {parsed.config}."
        )

    client = GoogleFormsClient(
        credentials_file=os.path.expandvars(
            str(config.get("credentials_file") or "")
        ),
        token_file=os.path.expandvars(
            str(config.get("token_file") or "")
        ),
    )
    form = client.get_form(form_id)
    info = form.get("info") or {}
    print(f"Form: {info.get('title') or info.get('documentTitle') or form_id}")
    print(f"Form ID: {form_id}")
    print(f"Responder URI: {form.get('responderUri') or 'not returned'}")
    print("\nQuestion IDs:")
    for title, question_id, kind in _question_rows(form):
        print(f"- {question_id}\t[{kind}]\t{title}")
