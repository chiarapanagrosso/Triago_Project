"""Open participant reports without assuming xdg-open is available.

The experiment often runs inside a ROS/Docker environment with Tk access but no
registered desktop browser. This module first tries an explicitly installed
browser executable and otherwise presents a readable text rendering in Tk.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import os
import shlex
import shutil
import subprocess
import tkinter as tk
from tkinter import messagebox, ttk


_BROWSER_CANDIDATES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "firefox",
    "brave-browser",
)


class _ReadableHTMLParser(HTMLParser):
    _BLOCK_START = {
        "h1", "h2", "h3", "p", "section", "header", "footer", "tr", "li",
    }
    _BLOCK_END = _BLOCK_START | {"table", "ol", "ul"}
    _CELL_TAGS = {"th", "td"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def _newline(self) -> None:
        if not self.parts or not self.parts[-1].endswith("\n"):
            self.parts.append("\n")

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._BLOCK_START:
            self._newline()
        if tag == "li":
            self.parts.append("• ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._CELL_TAGS:
            self.parts.append("\t")
        if tag in self._BLOCK_END:
            self._newline()

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if text:
            self.parts.append(text + " ")

    def text(self) -> str:
        lines = []
        for raw in "".join(self.parts).splitlines():
            line = " ".join(raw.replace("\t", "    ").split())
            if line:
                lines.append(line)
        return "\n".join(lines)


def html_to_readable_text(html: str) -> str:
    parser = _ReadableHTMLParser()
    parser.feed(html)
    return parser.text()


def _browser_commands(uri: str) -> list[list[str]]:
    commands: list[list[str]] = []
    configured = os.environ.get("BROWSER", "").strip()
    if configured:
        for option in configured.split(os.pathsep):
            args = shlex.split(option)
            if not args:
                continue
            commands.append([
                uri if token in ("%s", "{url}") else token
                for token in args
            ] + ([] if any(token in ("%s", "{url}") for token in args) else [uri]))

    for executable in _BROWSER_CANDIDATES:
        resolved = shutil.which(executable)
        if resolved:
            commands.append([resolved, uri])
    return commands


def _try_external_browser(path: Path) -> bool:
    uri = path.resolve().as_uri()
    for command in _browser_commands(uri):
        try:
            subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except OSError:
            continue
    return False


def _copy_path(root: tk.Misc, path: Path, status: tk.StringVar) -> None:
    root.clipboard_clear()
    root.clipboard_append(str(path))
    root.update()
    status.set("Report path copied to clipboard.")


def show_builtin_report(root: tk.Misc, path: Path) -> None:
    """Display a readable report in Tk when no external browser is available."""
    try:
        html = path.read_text(encoding="utf-8")
    except OSError as exc:
        messagebox.showerror("Report unavailable", str(exc), parent=root)
        return

    window = tk.Toplevel(root)
    window.title(f"TRIAGo Participant Report — {path.parent.name}")
    window.geometry("1050x820")
    window.minsize(760, 520)
    window.columnconfigure(0, weight=1)
    window.rowconfigure(1, weight=1)

    status = tk.StringVar(
        master=window,
        value=(
            "Built-in viewer opened because no browser executable was found. "
            "The full HTML report remains saved on disk."
        ),
    )
    toolbar = ttk.Frame(window, padding=8)
    toolbar.grid(row=0, column=0, sticky="ew")
    toolbar.columnconfigure(2, weight=1)
    ttk.Button(
        toolbar,
        text="Copy Report Path",
        command=lambda: _copy_path(window, path, status),
    ).grid(row=0, column=0, padx=(0, 6))
    ttk.Button(
        toolbar,
        text="Retry External Browser",
        command=lambda: status.set(
            "Opened in external browser."
            if _try_external_browser(path)
            else "No supported browser executable was found."
        ),
    ).grid(row=0, column=1, padx=(0, 8))
    ttk.Label(toolbar, textvariable=status, wraplength=650).grid(
        row=0, column=2, sticky="w"
    )

    frame = ttk.Frame(window, padding=(8, 0, 8, 8))
    frame.grid(row=1, column=0, sticky="nsew")
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    text = tk.Text(frame, wrap="word", padx=14, pady=12)
    scrollbar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    text.configure(yscrollcommand=scrollbar.set)
    text.grid(row=0, column=0, sticky="nsew")
    scrollbar.grid(row=0, column=1, sticky="ns")
    text.insert("1.0", html_to_readable_text(html))
    text.configure(state="disabled")


def open_participant_report(root: tk.Misc, path: Path) -> str:
    """Open the report and return ``browser`` or ``builtin``."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if _try_external_browser(path):
        return "browser"
    show_builtin_report(root, path)
    return "builtin"
