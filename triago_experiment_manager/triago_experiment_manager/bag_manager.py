"""rosbag2 subprocess lifecycle management."""
from __future__ import annotations
import os
from pathlib import Path
import signal
import subprocess
import time


class BagManager:
    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.log_stream = None
        self.command: list[str] = []
        self.log_path: Path | None = None

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    @property
    def pid(self) -> int | None:
        return None if self.process is None else self.process.pid

    def subscribed(self, topic: str) -> bool:
        """True once the recorder has logged a subscription to ``topic``.

        ``ros2 bag record`` only captures a topic after discovering it, so what
        was published before this returns True is not in the bag.
        """
        if self.log_path is None:
            return False
        try:
            return f"Subscribed to topic '{topic}'" in self.log_path.read_text(
                encoding='utf-8', errors='replace')
        except OSError:
            return False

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
            raise RuntimeError('A rosbag recording is already running.')
        if not topics:
            raise ValueError('No topics configured for recording.')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = ['ros2', 'bag', 'record', '-o', str(output_path)]
        if storage_id:
            command += ['--storage', storage_id]
        if compression_mode:
            command += ['--compression-mode', compression_mode]
        if compression_format:
            command += ['--compression-format', compression_format]
        command += topics
        self.log_path = log_path
        self.log_stream = log_path.open('w', encoding='utf-8')
        self.process = subprocess.Popen(
            command,
            stdout=self.log_stream,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.command = command
        time.sleep(0.35)
        if self.process.poll() is not None:
            code = self.process.returncode
            self._close_log()
            self.process = None
            raise RuntimeError(f'ros2 bag record exited immediately with code {code}. See {log_path}')
        return list(command)

    def stop(self, timeout_s: float = 12.0) -> int | None:
        if self.process is None:
            return None
        process = self.process
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGINT)
                process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=2.0)
        code = process.returncode
        self.process = None
        self._close_log()
        return code

    def _close_log(self) -> None:
        if self.log_stream is not None:
            self.log_stream.flush()
            self.log_stream.close()
            self.log_stream = None
