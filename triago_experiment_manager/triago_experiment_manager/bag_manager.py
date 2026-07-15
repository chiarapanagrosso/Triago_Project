"""Lifecycle wrapper around `ros2 bag record`."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import time
from typing import TextIO


class BagManager:
    """Start and stop one rosbag recorder process cleanly."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[str] | None = None
        self._log_file: TextIO | None = None
        self.command: list[str] = []

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def start(
        self,
        output_path: Path,
        topics: list[str],
        log_path: Path,
        storage_id: str = '',
        compression_mode: str = '',
        compression_format: str = '',
    ) -> list[str]:
        if self.running:
            raise RuntimeError('A rosbag recorder is already running.')
        if not topics:
            raise ValueError('No topics configured for recording.')
        if output_path.exists():
            raise FileExistsError(f'Bag output already exists: {output_path}')

        output_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.command = ['ros2', 'bag', 'record', '-o', str(output_path)]
        if storage_id:
            self.command.extend(['--storage', storage_id])
        if compression_mode:
            self.command.extend(['--compression-mode', compression_mode])
        if compression_format:
            self.command.extend(['--compression-format', compression_format])
        self.command.extend(topics)

        self._log_file = log_path.open('w', encoding='utf-8')
        self._log_file.write('$ ' + ' '.join(self.command) + '\n\n')
        self._log_file.flush()
        self._process = subprocess.Popen(
            self.command,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        time.sleep(0.75)
        if self._process.poll() is not None:
            code = self._process.returncode
            self._close_log()
            self._process = None
            raise RuntimeError(
                f'ros2 bag record exited immediately with code {code}. '
                f'Check {log_path}.')
        return list(self.command)

    def stop(self, timeout_s: float = 20.0) -> int | None:
        if self._process is None:
            return None
        process = self._process
        if process.poll() is None:
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5.0)
        code = process.returncode
        self._process = None
        self._close_log()
        return code

    def _close_log(self) -> None:
        if self._log_file is not None:
            self._log_file.flush()
            self._log_file.close()
            self._log_file = None
