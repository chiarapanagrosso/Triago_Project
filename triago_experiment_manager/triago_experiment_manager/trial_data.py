"""Loading and sanity checks of one recorded trial (used by ``analyze_trial``).

A trial folder written by the experiment manager looks like::

    trial_003_attempt_01_CFI/
        bag/                  rosbag2 recording (metadata.yaml + *.db3, or *.db3.zstd)
        trial.yaml            condition, world, outcome, duration, rosbag return code
        events.jsonl          TRIAL_START / TRIAL_END / notes
        recorded_topics.txt   topics the recorder was asked to record

This module plays the role ``study_metrics`` plays in the original plotter:
it turns the bag into ``Series`` objects (``.t`` in seconds since the first
message, ``.col(name)``) and runs the *data sanity* checks. It deliberately
contains no study metrics.

Time base: every ``t`` is the recorder's RECEIVE time (wall clock) relative to
the first message of the bag, so every topic and the manager events share one
axis. Header stamps (simulation time) are not used.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

MAX_ARRAY_COLUMNS = 64          # arrays longer than this are not expanded


# ---------------------------------------------------------------- series
class Series:
    """Time-stamped columns of one topic."""

    def __init__(self, t: Iterable[float], cols: dict[str, np.ndarray]) -> None:
        self.t = np.asarray(list(t) if not isinstance(t, np.ndarray) else t, dtype=float)
        self._cols = cols

    def __len__(self) -> int:
        return len(self.t)

    def names(self) -> list[str]:
        return list(self._cols)

    def col(self, name: str) -> np.ndarray | None:
        return self._cols.get(name)


def stack(series: Series | None, names: Iterable[str]) -> np.ndarray | None:
    """(N, k) array of the named columns, or None if the series/any column is missing."""
    if series is None:
        return None
    cols = [series.col(n) for n in names]
    if any(c is None for c in cols):
        return None
    return np.column_stack([np.asarray(c, dtype=float) for c in cols])


def _flatten(msg: Any, prefix: str, out: dict[str, Any]) -> None:
    for name in msg.get_fields_and_field_types():
        if name == 'header' or (prefix == '' and name == 'structure_needs_at_least_one_member'):
            continue
        value = getattr(msg, name)
        key = prefix + name
        if hasattr(value, 'get_fields_and_field_types'):
            _flatten(value, key + '.', out)
        elif isinstance(value, str):
            out[key] = value
        elif isinstance(value, (bool, int, float, np.number)):
            out[key] = float(value)
        elif isinstance(value, (bytes, bytearray)):
            continue
        else:                                   # sequence / array
            try:
                items = list(value)
            except TypeError:
                continue
            if len(items) > MAX_ARRAY_COLUMNS or not items:
                continue
            if all(isinstance(x, (bool, int, float, np.number)) for x in items):
                for i, x in enumerate(items):
                    out[f'{key}[{i}]'] = float(x)


def _build_series(rows: list[tuple[float, dict[str, Any]]]) -> Series:
    names: list[str] = []
    for _, row in rows:
        for key in row:
            if key not in names:
                names.append(key)
    cols: dict[str, np.ndarray] = {}
    for key in names:
        values = [row.get(key) for _, row in rows]
        if any(isinstance(v, str) for v in values):
            cols[key] = np.array(['' if v is None else v for v in values], dtype=object)
        else:
            cols[key] = np.array([math.nan if v is None else v for v in values], dtype=float)
    return Series([t for t, _ in rows], cols)


# ---------------------------------------------------------------- bag
def bag_info(bag_dir: Path) -> dict[str, Any]:
    """Counts, types and span from the bag's metadata.yaml (no message reading)."""
    with (Path(bag_dir) / 'metadata.yaml').open('r', encoding='utf-8') as stream:
        meta = yaml.safe_load(stream)['rosbag2_bagfile_information']
    topics = {
        item['topic_metadata']['name']: {
            'type': item['topic_metadata']['type'],
            'count': int(item['message_count']),
        }
        for item in meta.get('topics_with_message_count') or []
    }
    return {
        'storage_id': meta.get('storage_identifier', 'sqlite3'),
        'start_ns': int(meta['starting_time']['nanoseconds_since_epoch']),
        'duration_s': int(meta['duration']['nanoseconds']) / 1e9,
        'message_count': int(meta.get('message_count', 0)),
        'compression_mode': str(meta.get('compression_mode') or '').upper(),
        'compression_format': str(meta.get('compression_format') or ''),
        'topics': topics,
    }


@contextmanager
def _open_reader(bag_dir: Path, info: dict[str, Any]):
    """Sequential reader for plain and compressed (e.g. zstd FILE mode) bags.

    Plain ``SequentialReader`` cannot read compressed bags, and
    ``SequentialCompressionReader`` refuses uncompressed ones, so pick by
    metadata. A compressed bag is decompressed by rosbag2 next to its files,
    so it is opened through a temporary directory (metadata.yaml copied,
    data files symlinked) that is deleted afterwards: the dataset is never
    written to and no uncompressed copy is left behind.
    """
    import rosbag2_py

    storage = lambda uri: rosbag2_py.StorageOptions(  # noqa: E731
        uri=str(uri), storage_id=info['storage_id'])
    converter = rosbag2_py.ConverterOptions('cdr', 'cdr')
    if not info.get('compression_mode'):
        reader = rosbag2_py.SequentialReader()
        reader.open(storage(bag_dir), converter)
        yield reader
        return
    with tempfile.TemporaryDirectory(prefix='trial_bag_') as tmp:
        for item in Path(bag_dir).iterdir():
            if item.name == 'metadata.yaml':
                shutil.copy2(item, Path(tmp) / item.name)
            elif item.is_file() and item.suffix != '.db3':   # skip stale decompressed copies
                os.symlink(item.resolve(), Path(tmp) / item.name)
        reader = rosbag2_py.SequentialCompressionReader()
        reader.open(storage(tmp), converter)
        try:
            yield reader
        finally:
            del reader


def read_bag(
    bag_dir: Path,
    decode: set[str],
    first_last: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Series], dict[str, Any]]:
    """Read a bag once.

    Returns ``(stamps, series, info)``: ``stamps[topic]`` are the receive times
    of EVERY message (no deserialisation, used for rates/gaps/raster);
    ``series[topic]`` holds the decoded columns of the topics in ``decode``,
    and only the first and last message of the topics in ``first_last``.
    """
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    info = bag_info(bag_dir)
    first_last = first_last or set()
    with _open_reader(Path(bag_dir), info) as reader:
        types = {item.name: item.type for item in reader.get_all_topics_and_types()}
        classes: dict[str, Any] = {}
        errors: dict[str, str] = {}
        for topic in (decode | first_last) & set(types):
            try:
                classes[topic] = get_message(types[topic])
            except Exception as exc:                 # noqa: BLE001 - unknown message package
                errors[topic] = f'{type(exc).__name__}: {exc}'

        stamps: dict[str, list[float]] = {}
        rows: dict[str, list[tuple[float, dict[str, Any]]]] = {}
        edges: dict[str, list[tuple[float, bytes]]] = {}
        start = info['start_ns']
        while reader.has_next():
            topic, data, t_ns = reader.read_next()
            t = (t_ns - start) / 1e9
            stamps.setdefault(topic, []).append(t)
            if topic in classes and topic in decode:
                row: dict[str, Any] = {}
                _flatten(deserialize_message(data, classes[topic]), '', row)
                rows.setdefault(topic, []).append((t, row))
            elif topic in classes and topic in first_last:
                pair = edges.setdefault(topic, [(t, data), (t, data)])
                pair[1] = (t, data)
    series = {topic: _build_series(r) for topic, r in rows.items()}
    for topic, pair in edges.items():
        decoded = []
        for t, data in pair:
            row = {}
            _flatten(deserialize_message(data, classes[topic]), '', row)
            decoded.append((t, row))
        series[topic] = _build_series(decoded)
    info['decode_errors'] = errors
    return {k: np.asarray(v) for k, v in stamps.items()}, series, info


# ---------------------------------------------------------------- trial folder
def load_trial(trial_dir: Path) -> dict[str, Any]:
    """trial.yaml (+ derived condition flags) of a trial folder; {} if absent."""
    path = Path(trial_dir) / 'trial.yaml'
    meta: dict[str, Any] = {}
    if path.exists():
        with path.open('r', encoding='utf-8') as stream:
            meta = yaml.safe_load(stream) or {}
    meta['feedback_on'] = bool(meta.get('guidance_enabled'))
    meta['blending_on'] = str(meta.get('guidance_mode') or '') in (
        'blending_only', 'haptic_and_blending')
    return meta


def load_events(trial_dir: Path, start_ns: int) -> list[tuple[str, float]]:
    """Manager events as (name, seconds since bag start)."""
    path = Path(trial_dir) / 'events.jsonl'
    events: list[tuple[str, float]] = []
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                event = json.loads(line)
                events.append((str(event['event']), (int(event['ros_time_ns']) - start_ns) / 1e9))
            except (ValueError, KeyError, TypeError):
                continue
    return events


def requested_topics(trial_dir: Path) -> list[str]:
    path = Path(trial_dir) / 'recorded_topics.txt'
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def resolve_active_arm(series: dict[str, Series]) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """(t, right_active mask, source) from the first usable arm-selection topic."""
    for topic in ('/handover/assistance_arm', '/teleop/active_arm', '/virtuose/active_arm'):
        s = series.get(topic)
        data = None if s is None else s.col('data')
        if data is not None and len(s):
            right = np.array([str(v).strip().lower() == 'right' for v in data])
            return s.t, right, topic
    return None, None, 'none'


# ---------------------------------------------------------------- sanity checks
def expand_spec(
    spec: list[tuple], arms: Iterable[str], feedback_on: bool, blending_on: bool,
    primary_arms: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Resolve ``{arm}`` templates and drop entries the condition does not need.

    ``requires`` is None, 'F' (only with haptic feedback), 'B' (only with
    blending) or 'P': a per-arm topic that only flows for the PRIMARY arm of
    the task (the one assisted from the start). For the other arm (e.g. the
    left arm of a right-pick/left-handover task, active only once the handover
    skill starts) the same topic is downgraded to a not-judged 'event'.
    """
    primary = set(primary_arms if primary_arms is not None else arms)
    out = []
    for template, kind, min_hz, requires in spec:
        if requires == 'F' and not feedback_on:
            continue
        if requires == 'B' and not blending_on:
            continue
        for arm in (arms if '{arm}' in template else [None]):
            name = template.format(arm=arm) if arm else template
            if requires == 'P' and arm not in primary:
                out.append({'topic': name, 'kind': 'event', 'min_hz': None})
            else:
                out.append({'topic': name, 'kind': kind, 'min_hz': min_hz})
    return out


def check_trial(
    *,
    trial: dict[str, Any],
    info: dict[str, Any],
    stamps: dict[str, np.ndarray],
    events: list[tuple[str, float]],
    requested: list[str],
    spec: list[tuple],
    arms: Iterable[str],
    primary_arms: Iterable[str] | None = None,
    rtf: float | None = None,
    max_gap_s: float,
    duration_tolerance_s: tuple[float, float],
) -> dict[str, Any]:
    """Judge the recording. Levels: FAIL (data unusable), WARN (look at it), INFO."""
    issues: list[tuple[str, str]] = []
    bag_duration = info['duration_s']
    wanted = expand_spec(spec, arms, trial['feedback_on'], trial['blending_on'], primary_arms)
    spec_by_topic = {item['topic']: item for item in wanted}
    requested_set = set(requested)

    # --- trial-level
    code = trial.get('rosbag_returncode')
    if code not in (None, 0):
        issues.append(('WARN', f'recorder exit code {code} (expected 0)'))
    if trial.get('status') not in (None, 'complete', 'aborted'):
        issues.append(('WARN', f"trial status is '{trial.get('status')}'"))
    duration = trial.get('duration_s')
    if duration:
        low, high = duration_tolerance_s
        if bag_duration < low * float(duration):
            issues.append(('FAIL', f'bag lasts {bag_duration:.1f}s but the trial lasted {duration:.1f}s'))
        elif bag_duration > float(duration) + high:
            issues.append(('WARN', f'bag lasts {bag_duration:.1f}s, {bag_duration - duration:.1f}s longer than the trial'))
    names = [n for n, _ in events]
    for needed in ('TRIAL_START', 'TRIAL_END'):
        if needed not in names:
            issues.append(('WARN', f'event {needed} missing in events.jsonl'))
    if info['message_count'] == 0:
        issues.append(('FAIL', 'the bag contains no messages'))
    for topic in (trial.get('preflight_missing_topics') or {}).get('core') or []:
        issues.append(('WARN', f'core topic was not visible at trial start: {topic}'))
    if rtf is not None and rtf < 0.5:
        issues.append(('WARN', f'simulation ran slowly: sim/wall time ratio {rtf:.2f}'))

    # --- per topic
    rows: list[dict[str, Any]] = []
    universe = list(dict.fromkeys(requested + [t for t in info['topics']]))
    for topic in universe:
        t = stamps.get(topic, np.array([]))
        count = len(t)
        rate = count / bag_duration if bag_duration > 0 else 0.0
        gap = float(np.max(np.diff(t))) if count > 1 else (bag_duration if count == 0 else 0.0)
        item = spec_by_topic.get(topic)
        kind = item['kind'] if item else 'other'
        min_hz = item['min_hz'] if item else None
        status = 'OK'
        if topic not in requested_set and requested:
            status = 'NOT_REQUESTED'
        elif count == 0:
            status = {'stream': 'MISSING', 'soft': 'MISSING', 'latched': 'MISSING',
                      'event': 'EMPTY', 'other': 'EMPTY', 'expected_event': 'EXPECTED'}[kind]
        elif kind in ('stream', 'soft') and min_hz and rate < min_hz:
            status = 'LOW'
        elif kind in ('stream', 'soft') and count > 1 and gap > max_gap_s:
            status = 'GAPS'
        rows.append({'topic': topic, 'kind': kind, 'count': count, 'rate_hz': rate,
                     'max_gap_s': gap, 'min_hz': min_hz, 'status': status})
        if status == 'EXPECTED' and trial.get('outcome') == 'success':
            issues.append(('WARN', f'{topic}: no messages although the trial was marked success'))
        if status in ('MISSING', 'LOW', 'GAPS') and item:
            level = 'FAIL' if (kind in ('stream', 'latched') and status == 'MISSING') else 'WARN'
            detail = {'MISSING': 'no messages', 'LOW': f'{rate:.1f} Hz < {min_hz} Hz',
                      'GAPS': f'gap of {gap:.1f}s'}[status]
            issues.append((level, f'{topic}: {detail}'))
    for item in wanted:   # expected by the study but never requested from the recorder
        if requested and item['topic'] not in requested_set and item['topic'] not in info['topics']:
            issues.append(('WARN', f"{item['topic']}: expected for this condition but NOT in the recorded profile"))
    empty_other = [r['topic'] for r in rows if r['status'] == 'EMPTY' and r['kind'] == 'other']
    if empty_other:
        issues.append(('INFO', f'{len(empty_other)} unjudged requested topics are empty'))

    verdict = 'FAIL' if any(l == 'FAIL' for l, _ in issues) else (
        'WARN' if any(l == 'WARN' for l, _ in issues) else 'OK')
    return {'verdict': verdict, 'issues': issues, 'topics': rows,
            'bag_duration_s': bag_duration, 'trial_duration_s': duration, 'rtf': rtf}


def format_report(report: dict[str, Any], trial: dict[str, Any]) -> str:
    lines = [
        f"Data check: {report['verdict']}",
        f"trial: {trial.get('trial_id', '?')}  condition: {trial.get('label', '?')}  "
        f"world: {trial.get('world', '?')}  outcome: {trial.get('outcome', '?')}",
        f"bag duration: {report['bag_duration_s']:.1f}s  trial duration: {report['trial_duration_s']}  "
        f"sim/wall ratio: {report['rtf'] if report['rtf'] is None else round(report['rtf'], 2)}",
        '',
    ]
    for level in ('FAIL', 'WARN', 'INFO'):
        for lv, message in report['issues']:
            if lv == level:
                lines.append(f'[{lv}] {message}')
    lines += ['', f"{'topic':58s} {'kind':8s} {'count':>8s} {'Hz':>8s} {'max gap':>8s}  status"]
    for row in report['topics']:
        lines.append(f"{row['topic']:58s} {row['kind']:8s} {row['count']:8d} "
                     f"{row['rate_hz']:8.1f} {row['max_gap_s']:8.2f}  {row['status']}")
    return '\n'.join(lines)
