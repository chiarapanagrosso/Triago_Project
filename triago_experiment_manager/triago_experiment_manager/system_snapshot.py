"""Best-effort reproducibility snapshots captured before each trial."""
from __future__ import annotations
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import platform
import subprocess
import threading
from typing import Any
import yaml


def _run(command: list[str], cwd: Path | None = None, timeout: float = 5.0) -> dict[str, Any]:
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
        return {'command': command, 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}
    except Exception as exc:
        return {'command': command, 'error': str(exc)}


def capture_snapshot(
    trial_dir: Path,
    repository_path: Path | None,
    parameter_nodes: list[str],
    package_names: list[str],
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        'host': platform.node(),
        'platform': platform.platform(),
        'ros_distro': os.environ.get('ROS_DISTRO'),
        'ros_domain_id': os.environ.get('ROS_DOMAIN_ID'),
        'rmw_implementation': os.environ.get('RMW_IMPLEMENTATION'),
        'git': {},
        'packages': {},
        'parameters': {},
    }

    graph_dir = trial_dir / 'ros_graph'
    graph_dir.mkdir(parents=True, exist_ok=True)
    for filename, command in {
        'nodes.txt': ['ros2', 'node', 'list'],
        'topics.txt': ['ros2', 'topic', 'list', '-t'],
        'services.txt': ['ros2', 'service', 'list', '-t'],
    }.items():
        result = _run(command)
        (graph_dir / filename).write_text(result.get('stdout', '') + result.get('stderr', ''), encoding='utf-8')

    if repository_path is not None and repository_path.exists():
        git = {
            'branch': _run(['git', 'branch', '--show-current'], repository_path),
            'commit': _run(['git', 'rev-parse', 'HEAD'], repository_path),
            'status': _run(['git', 'status', '--porcelain'], repository_path),
        }
        snapshot['git'] = git
        diff = _run(['git', 'diff'], repository_path, timeout=10.0)
        if diff.get('stdout'):
            (trial_dir / 'uncommitted_changes.diff').write_text(diff['stdout'], encoding='utf-8')

    for package in package_names:
        snapshot['packages'][package] = _run(['ros2', 'pkg', 'prefix', package])

    parameters_dir = trial_dir / 'parameters'
    parameters_dir.mkdir(parents=True, exist_ok=True)
    node_list = _run(['ros2', 'node', 'list']).get('stdout', '').splitlines()
    known_nodes = {line.strip() for line in node_list}
    live_nodes = [node for node in parameter_nodes if node in known_nodes]
    for node in parameter_nodes:
        if node not in known_nodes:
            snapshot['parameters'][node] = {'available': False}
    # One ros2 call per node, each seconds long on a big node: run them side by side.
    with ThreadPoolExecutor(max_workers=4) as pool:
        dumps = list(pool.map(lambda node: _run(['ros2', 'param', 'dump', node], timeout=8.0), live_nodes))
    for node, result in zip(live_nodes, dumps):
        snapshot['parameters'][node] = {'available': True, 'returncode': result.get('returncode')}
        safe_name = node.strip('/').replace('/', '_') or 'root'
        (parameters_dir / f'{safe_name}.yaml').write_text(result.get('stdout', '') + result.get('stderr', ''), encoding='utf-8')

    with (trial_dir / 'system_snapshot.yaml').open('w', encoding='utf-8') as stream:
        yaml.safe_dump(snapshot, stream, sort_keys=False, allow_unicode=True)
    return snapshot


class SnapshotJob:
    """A snapshot running in a background thread.

    The snapshot shells out to ``ros2`` and ``git`` many times (node, topic and
    service lists, one ``ros2 param dump`` per node, ...) and can take many
    seconds, so it must never sit between "Start Trial" and the recorder.
    Nothing here touches the GUI: the owner polls :attr:`done` / :attr:`error`.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.error: str | None = None
        self._kwargs = kwargs
        self._thread = threading.Thread(target=self._run, name='trial-snapshot', daemon=True)

    def start(self) -> 'SnapshotJob':
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            capture_snapshot(**self._kwargs)
        except Exception as exc:  # best effort: a failed snapshot must not break the trial
            self.error = str(exc)

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    def join(self, timeout_s: float | None = None) -> bool:
        """Wait for the snapshot; True when it has finished."""
        self._thread.join(timeout_s)
        return self.done


def start_snapshot_async(**kwargs: Any) -> SnapshotJob:
    """Run :func:`capture_snapshot` in the background (same arguments)."""
    return SnapshotJob(**kwargs).start()
