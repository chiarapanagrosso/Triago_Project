"""Best-effort capture of software, ROS graph, and parameter state."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from typing import Any

import yaml


def _run(command: list[str], cwd: Path | None = None, timeout: float = 10.0) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            'command': command,
            'returncode': result.returncode,
            'stdout': result.stdout.strip(),
            'stderr': result.stderr.strip(),
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {'command': command, 'returncode': None, 'stdout': '', 'stderr': str(exc)}


def capture_snapshot(
    trial_dir: Path,
    repository_path: Path | None,
    parameter_nodes: list[str],
    package_names: list[str],
) -> dict[str, Any]:
    """Capture diagnostics without making trial start depend on optional tools."""
    snapshot: dict[str, Any] = {
        'host': {
            'hostname': socket.gethostname(),
            'platform': platform.platform(),
            'python': sys.version,
        },
        'environment': {
            key: os.environ.get(key, '')
            for key in ('ROS_DISTRO', 'ROS_DOMAIN_ID', 'RMW_IMPLEMENTATION')
        },
    }

    repo = repository_path.expanduser().resolve() if repository_path else None
    if repo and (repo / '.git').exists():
        branch = _run(['git', 'branch', '--show-current'], repo)
        commit = _run(['git', 'rev-parse', 'HEAD'], repo)
        status = _run(['git', 'status', '--porcelain'], repo)
        diff = _run(['git', 'diff'], repo, timeout=20.0)
        snapshot['git'] = {
            'repository_path': str(repo),
            'branch': branch['stdout'],
            'commit': commit['stdout'],
            'dirty': bool(status['stdout']),
            'status': status['stdout'],
        }
        if diff['stdout']:
            (trial_dir / 'uncommitted_changes.diff').write_text(
                diff['stdout'] + '\n', encoding='utf-8')
    else:
        snapshot['git'] = {
            'repository_path': str(repo) if repo else '',
            'error': 'Repository path missing or does not contain .git',
        }

    graph_dir = trial_dir / 'ros_graph'
    node_list_result = _run(['ros2', 'node', 'list'])
    graph_results = {
        'nodes.txt': node_list_result,
        'topics.txt': _run(['ros2', 'topic', 'list', '-t']),
        'services.txt': _run(['ros2', 'service', 'list', '-t']),
    }
    for filename, result in graph_results.items():
        (graph_dir / filename).write_text(
            result['stdout'] + ('\n' if result['stdout'] else ''), encoding='utf-8')

    available_nodes = {
        line.strip() for line in node_list_result['stdout'].splitlines() if line.strip()
    }

    package_prefixes = {}
    for package in package_names:
        result = _run(['ros2', 'pkg', 'prefix', package])
        package_prefixes[package] = result['stdout'] if result['returncode'] == 0 else None
    snapshot['package_prefixes'] = package_prefixes

    parameter_dir = trial_dir / 'parameters'
    parameter_results = {}
    for node in parameter_nodes:
        filename = node.strip('/').replace('/', '__') or 'root'
        if node not in available_nodes:
            parameter_results[node] = {'returncode': None, 'stderr': 'node not present'}
            (parameter_dir / f'{filename}.yaml').write_text(
                '# parameter dump skipped: node not present at trial start\n', encoding='utf-8')
            continue
        result = _run(['ros2', 'param', 'dump', node], timeout=6.0)
        parameter_results[node] = {
            'returncode': result['returncode'],
            'stderr': result['stderr'],
        }
        output = result['stdout'] or f"# dump failed\n# {result['stderr']}\n"
        (parameter_dir / f'{filename}.yaml').write_text(output + '\n', encoding='utf-8')
    snapshot['parameter_dumps'] = parameter_results

    with (trial_dir / 'system_snapshot.yaml').open('w', encoding='utf-8') as stream:
        yaml.safe_dump(snapshot, stream, sort_keys=False)
    return snapshot
