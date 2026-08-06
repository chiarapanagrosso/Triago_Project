"""Generate a self-contained participant HTML report."""

from __future__ import annotations

import csv
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import yaml


RATING_FIELDS = [
    ("guidance_helpfulness_1_100", "Guidance helpfulness"),
    ("predictability_1_100", "Predictability"),
    ("comfort_1_100", "Comfort"),
    ("physical_effort_1_100", "Physical effort"),
]


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def _load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_number(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def _outcome_key(row: dict[str, Any]) -> str:
    outcome = str(row.get("outcome") or "").strip().lower()
    status = str(row.get("status") or "").strip().lower()
    if outcome == "success":
        return "success"
    if outcome == "failure":
        return "failure"
    if outcome in ("aborted", "abort") or status == "aborted":
        return "abort"
    return "other"


def _condition_label(row: dict[str, Any]) -> str:
    return str(row.get("label") or row.get("condition") or "Unknown")


def _bar(value: float | None) -> str:
    if value is None:
        return '<span class="muted">—</span>'
    bounded = max(0.0, min(100.0, value))
    return (
        '<div class="rating-cell">'
        f'<span class="rating-number">{bounded:.1f}</span>'
        '<div class="bar-track">'
        f'<div class="bar-fill" style="width:{bounded:.1f}%"></div>'
        "</div></div>"
    )


def _google_intake_payload(container: dict[str, Any]) -> dict[str, Any]:
    google = container.get("google_forms_intake") or {}
    if not isinstance(google, dict):
        return {}
    for key in ("payload", "participant", "responses"):
        value = google.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _resolve_participant(
    participant: dict[str, Any],
    sessions: list[dict[str, Any]],
    participant_dir: Path,
) -> dict[str, Any]:
    """Recover participant fields from direct or Google-intake metadata."""
    resolved = dict(participant)
    payloads = [_google_intake_payload(participant)]
    payloads.extend(
        _google_intake_payload(session)
        for session in reversed(sessions)
    )

    for payload in payloads:
        if not payload:
            continue
        for target, source in (
            ("age", "age"),
            ("teleoperation_arm", "teleoperation_arm"),
            ("handedness", "teleoperation_arm"),
            ("notes", "notes"),
        ):
            if resolved.get(target) in (None, "") and payload.get(source) not in (None, ""):
                resolved[target] = payload[source]

        experience = dict(resolved.get("experience") or {})
        if not experience.get("robotics") and payload.get("robotics_experience"):
            experience["robotics"] = payload["robotics_experience"]
        if not experience.get("haptics") and payload.get("haptics_experience"):
            experience["haptics"] = payload["haptics_experience"]
        if experience:
            resolved["experience"] = experience

    if not resolved.get("participant_id"):
        resolved["participant_id"] = next(
            (
                session.get("participant_id")
                for session in reversed(sessions)
                if session.get("participant_id")
            ),
            participant_dir.name,
        )
    resolved.setdefault("matriculus", resolved.get("participant_id"))
    return resolved


def _participant_rows(participant: dict[str, Any]) -> list[tuple[str, str]]:
    experience = participant.get("experience") or {}
    google = participant.get("google_forms_intake") or {}
    return [
        (
            "Matriculus",
            str(participant.get("participant_id") or participant.get("matriculus") or "—"),
        ),
        ("Age", str(participant.get("age") or "—")),
        (
            "Teleoperation arm",
            str(participant.get("teleoperation_arm") or participant.get("handedness") or "—"),
        ),
        ("Robotics experience", str(experience.get("robotics") or "—")),
        ("Haptics experience", str(experience.get("haptics") or "—")),
        ("Participant notes", str(participant.get("notes") or "—")),
        ("Intake source", str(google.get("source") or "local GUI")),
        (
            "Intake submitted",
            str(google.get("submitted_at") or google.get("imported_at") or "—"),
        ),
    ]


def _trial_yaml_for_row(session_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    trial_id = str(row.get("trial_id") or "").strip()
    if not trial_id:
        return {}
    candidates = sorted(
        path
        for path in session_dir.glob(f"{trial_id}_*")
        if path.is_dir()
    )
    if not candidates:
        direct = session_dir / trial_id
        candidates = [direct] if direct.is_dir() else []
    if not candidates:
        return {}
    return _load_yaml(candidates[0] / "trial.yaml")


def _read_sessions(
    participant_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sessions: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    for session_dir in sorted(participant_dir.glob("session_*")):
        if not session_dir.is_dir():
            continue
        session = _load_yaml(session_dir / "session.yaml")
        session["_directory"] = session_dir.name
        ranking_data = _load_yaml(session_dir / "session_ranking.yaml")
        ranking = ranking_data.get("ranking") or session.get("modality_ranking") or []
        session["_ranking"] = list(ranking) if isinstance(ranking, list) else []
        sessions.append(session)

        for row in _load_csv(session_dir / "trials.csv"):
            item = dict(row)
            item["_session_directory"] = session_dir.name
            trial_yaml = _trial_yaml_for_row(session_dir, item)
            if trial_yaml:
                item["_trial_yaml"] = trial_yaml
                item["_post_trial_notes"] = list(
                    trial_yaml.get("post_trial_notes") or []
                )
                if not item.get("notes") and trial_yaml.get("notes"):
                    item["notes"] = str(trial_yaml.get("notes"))
            attempts.append(item)
    return sessions, attempts


def _latest_ranking(sessions: Iterable[dict[str, Any]]) -> list[str]:
    for session in reversed(list(sessions)):
        ranking = session.get("_ranking") or []
        if ranking:
            return [str(item) for item in ranking]
    return []


def _rating_summary(attempts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels: list[str] = []
    for row in attempts:
        label = _condition_label(row)
        if label not in labels:
            labels.append(label)

    summary: list[dict[str, Any]] = []
    for label in labels:
        rows = [row for row in attempts if _condition_label(row) == label]
        rated_rows = [
            row
            for row in rows
            if any(_number(row.get(field)) is not None for field, _ in RATING_FIELDS)
        ]
        item: dict[str, Any] = {
            "label": label,
            "attempts": len(rows),
            "rated_attempts": len(rated_rows),
        }
        for field, _display in RATING_FIELDS:
            values = [
                value
                for value in (_number(row.get(field)) for row in rated_rows)
                if value is not None
            ]
            item[field] = mean(values) if values else None
        summary.append(item)
    return summary


def _notes_for_row(row: dict[str, Any]) -> list[dict[str, str]]:
    notes = row.get("_post_trial_notes") or []
    entries: list[dict[str, str]] = []
    for item in notes:
        if isinstance(item, dict) and str(item.get("text") or "").strip():
            entries.append({
                "wall_time": str(item.get("wall_time") or "—"),
                "text": str(item["text"]).strip(),
            })
    if not entries and str(row.get("notes") or "").strip():
        entries.append({"wall_time": "—", "text": str(row["notes"]).strip()})
    return entries


def _render_html(participant_dir: Path) -> str:
    sessions, attempts = _read_sessions(participant_dir)
    participant = _resolve_participant(
        _load_yaml(participant_dir / "participant.yaml"),
        sessions,
        participant_dir,
    )
    participant_id = str(
        participant.get("participant_id")
        or participant.get("matriculus")
        or participant_dir.name
    )

    counts = {"success": 0, "failure": 0, "abort": 0, "other": 0}
    for row in attempts:
        counts[_outcome_key(row)] += 1

    participant_table = "".join(
        f"<tr><th>{escape(label)}</th><td>{escape(value)}</td></tr>"
        for label, value in _participant_rows(participant)
    )

    attempt_rows: list[str] = []
    note_rows: list[str] = []
    for row in attempts:
        outcome = _outcome_key(row)
        display = {
            "success": "Finished (success)",
            "failure": "Finished (failure)",
            "abort": "Abort",
            "other": str(row.get("outcome") or row.get("status") or "Unknown"),
        }[outcome]
        notes = _notes_for_row(row)
        notes_text = " | ".join(item["text"] for item in notes) or "—"
        attempt_rows.append(
            "<tr>"
            f'<td>{escape(str(row.get("trial_id") or "—"))}</td>'
            f'<td>{escape(str(row.get("schedule_trial_id") or row.get("trial_number") or "—"))}</td>'
            f"<td>{escape(_condition_label(row))}</td>"
            f'<td><span class="badge {outcome}">{escape(display)}</span></td>'
            f'<td>{escape(str(row.get("attempt_number") or "1"))}</td>'
            f'<td>{escape(str(row.get("duration_s") or "—"))}</td>'
            f'<td class="notes-cell">{escape(notes_text)}</td>'
            "</tr>"
        )
        for note in notes:
            note_rows.append(
                "<tr>"
                f'<td>{escape(str(row.get("trial_id") or "—"))}</td>'
                f"<td>{escape(_condition_label(row))}</td>"
                f'<td>{escape(note["wall_time"])}</td>'
                f'<td class="notes-cell">{escape(note["text"])}</td>'
                "</tr>"
            )

    if not attempt_rows:
        attempt_rows.append(
            '<tr><td colspan="7" class="muted">No recorded attempts yet.</td></tr>'
        )
    if not note_rows:
        note_rows.append(
            '<tr><td colspan="4" class="muted">No post-trial notes have been saved yet.</td></tr>'
        )

    summaries = _rating_summary(attempts)
    rating_summary_rows: list[str] = []
    for item in summaries:
        rating_summary_rows.append(
            "<tr>"
            f'<td><strong>{escape(item["label"])}</strong></td>'
            f'<td>{item["attempts"]}</td>'
            f'<td>{item["rated_attempts"]}</td>'
            + "".join(_bar(item[field]) for field, _display in RATING_FIELDS)
            + "</tr>"
        )
    if not rating_summary_rows:
        rating_summary_rows.append(
            f'<tr><td colspan="{3 + len(RATING_FIELDS)}" class="muted">No ratings available yet.</td></tr>'
        )

    detail_rows: list[str] = []
    for row in attempts:
        values = [_number(row.get(field)) for field, _display in RATING_FIELDS]
        if not any(value is not None for value in values):
            continue
        detail_rows.append(
            "<tr>"
            f'<td>{escape(str(row.get("trial_id") or "—"))}</td>'
            f"<td>{escape(_condition_label(row))}</td>"
            f'<td>{escape(str(row.get("outcome") or row.get("status") or "—"))}</td>'
            + "".join(f"<td>{_fmt_number(value)}</td>" for value in values)
            + "</tr>"
        )
    if not detail_rows:
        detail_rows.append(
            f'<tr><td colspan="{3 + len(RATING_FIELDS)}" class="muted">No completed post-trial ratings yet.</td></tr>'
        )

    ranking = _latest_ranking(sessions)
    if ranking:
        ranking_html = '<ol class="ranking">' + "".join(
            f'<li><span class="rank-number">{index}</span>{escape(label)}</li>'
            for index, label in enumerate(ranking, start=1)
        ) + "</ol>"
    else:
        ranking_html = '<p class="muted">Final ranking has not been saved yet.</p>'

    session_rows = "".join(
        "<tr>"
        f'<td>{escape(str(session.get("session_id") or session.get("_directory") or "—"))}</td>'
        f'<td>{escape(str(session.get("created_at") or "—"))}</td>'
        f'<td>{escape(str(session.get("environment") or "—"))}</td>'
        f'<td>{escape(str(session.get("world") or "—"))}</td>'
        f'<td>{escape(str(session.get("task") or "—"))}</td>'
        "</tr>"
        for session in sessions
    ) or '<tr><td colspan="5" class="muted">No session metadata yet.</td></tr>'

    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    rating_headers = "".join(
        f"<th>{escape(display)}</th>" for _field, display in RATING_FIELDS
    )

    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TRIAGo participant report — {escape(participant_id)}</title>
<style>
:root {{ color-scheme:light dark; --bg:#f5f7fb; --card:#fff; --text:#172033; --muted:#687085; --line:#dde3ee; --accent:#315efb; --success:#147d4f; --failure:#b4491f; --abort:#806000; }}
@media (prefers-color-scheme:dark) {{ :root {{ --bg:#11151d; --card:#1a202b; --text:#eef2f8; --muted:#aab4c5; --line:#303a49; --accent:#7c9cff; --success:#50c98b; --failure:#ff9870; --abort:#e4bf52; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--text); }}
main {{ max-width:1280px; margin:0 auto; padding:32px 20px 64px; }}
header {{ margin-bottom:24px; }} h1 {{ margin:0 0 6px; font-size:32px; }} h2 {{ margin:0 0 18px; font-size:21px; }} p {{ line-height:1.55; }}
.muted {{ color:var(--muted); }} .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin:20px 0 26px; }}
.stat,.card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; box-shadow:0 4px 18px rgba(0,0,0,.04); }}
.stat {{ padding:18px; }} .stat .value {{ font-size:30px; font-weight:750; margin-top:5px; }} .card {{ padding:22px; margin:16px 0; overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; min-width:680px; }} th,td {{ padding:11px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
th {{ font-size:12px; letter-spacing:.03em; text-transform:uppercase; color:var(--muted); }} .notes-cell {{ min-width:220px; white-space:normal; }}
.badge {{ display:inline-block; border-radius:999px; padding:5px 10px; font-size:12px; font-weight:700; border:1px solid currentColor; }}
.badge.success {{ color:var(--success); }} .badge.failure {{ color:var(--failure); }} .badge.abort {{ color:var(--abort); }} .badge.other {{ color:var(--muted); }}
.rating-cell {{ min-width:132px; }} .rating-number {{ font-variant-numeric:tabular-nums; font-weight:700; }} .bar-track {{ height:7px; background:var(--line); border-radius:999px; overflow:hidden; margin-top:5px; }} .bar-fill {{ height:100%; background:var(--accent); border-radius:999px; }}
.ranking {{ list-style:none; padding:0; margin:0; display:grid; gap:9px; max-width:680px; }} .ranking li {{ display:flex; align-items:center; gap:12px; padding:12px 14px; border:1px solid var(--line); border-radius:10px; }} .rank-number {{ display:inline-grid; place-items:center; width:28px; height:28px; border-radius:50%; background:var(--accent); color:#fff; font-weight:800; }}
footer {{ margin-top:30px; color:var(--muted); font-size:13px; }}
</style>
</head>
<body><main>
<header><h1>TRIAGo participant report — {escape(participant_id)}</h1><p class="muted">Generated from participant/session metadata, trial YAML files, and the recorded-attempt CSV index.</p></header>
<div class="grid">
<div class="stat"><div class="muted">Recorded attempts</div><div class="value">{len(attempts)}</div></div>
<div class="stat"><div class="muted">Finished (success)</div><div class="value">{counts['success']}</div></div>
<div class="stat"><div class="muted">Finished (failure)</div><div class="value">{counts['failure']}</div></div>
<div class="stat"><div class="muted">Abort</div><div class="value">{counts['abort']}</div></div>
</div>
<section class="card"><h2>User data</h2><table>{participant_table}</table></section>
<section class="card"><h2>Sessions</h2><table><thead><tr><th>Session</th><th>Created</th><th>Environment</th><th>World</th><th>Task</th></tr></thead><tbody>{session_rows}</tbody></table></section>
<section class="card"><h2>Trial / attempt status</h2><table><thead><tr><th>Attempt ID</th><th>Scheduled trial</th><th>Condition</th><th>Result</th><th>Attempt #</th><th>Duration (s)</th><th>Notes</th></tr></thead><tbody>{''.join(attempt_rows)}</tbody></table></section>
<section class="card"><h2>Post-trial notes</h2><p class="muted">Notes are read from each trial.yaml post_trial_notes list, with the trials.csv notes field used as a compatibility fallback.</p><table><thead><tr><th>Attempt ID</th><th>Condition</th><th>Saved at</th><th>Note</th></tr></thead><tbody>{''.join(note_rows)}</tbody></table></section>
<section class="card"><h2>Ratings by condition</h2><p class="muted">Values are means across attempts containing completed ratings. Aborted attempts without ratings do not affect these means.</p><table><thead><tr><th>Condition</th><th>Attempts</th><th>Rated</th>{rating_headers}</tr></thead><tbody>{''.join(rating_summary_rows)}</tbody></table></section>
<section class="card"><h2>Individual rated attempts</h2><table><thead><tr><th>Attempt ID</th><th>Condition</th><th>Outcome</th>{rating_headers}</tr></thead><tbody>{''.join(detail_rows)}</tbody></table></section>
<section class="card"><h2>Final ranking</h2>{ranking_html}</section>
<footer>Generated {escape(generated)} · Source directory: {escape(str(participant_dir))}</footer>
</main></body></html>'''


def generate_participant_report(participant_dir: Path) -> Path:
    """Regenerate ``participant_report.html`` atomically and return its path."""
    participant_dir = Path(participant_dir).expanduser().resolve()
    participant_dir.mkdir(parents=True, exist_ok=True)
    output = participant_dir / "participant_report.html"
    temporary = output.with_suffix(".html.tmp")
    temporary.write_text(_render_html(participant_dir), encoding="utf-8")
    temporary.replace(output)
    return output
