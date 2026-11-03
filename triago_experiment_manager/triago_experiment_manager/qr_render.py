"""Render a QR code inside Tk without requiring Pillow's ``ImageTk``.

The GUI previously imported ``qrcode`` and ``PIL.ImageTk`` and, when either was
missing, showed only a generic message. The module matrix is now obtained from
the first available backend (``qrcode``, ``segno``, the ``qrencode`` command
or the dependency-free built-in encoder) and painted into a plain
``tk.PhotoImage``. When no backend works the raised :class:`QrUnavailableError`
carries the reason of every backend.
"""

from __future__ import annotations

import shutil
import subprocess
import tkinter as tk

QUIET_ZONE_MODULES = 4

INSTALL_HINT = (
    'Install one backend and restart the manager: '
    '"sudo apt install python3-qrcode" (or "sudo apt install qrencode"), '
    'or "pip install qrcode".'
)

# Browsers (not xdg-open itself, which exists even when no browser does).
BROWSER_EXECUTABLES = (
    'firefox', 'chromium', 'chromium-browser', 'google-chrome',
    'google-chrome-stable', 'epiphany', 'konqueror', 'brave-browser',
)


class QrUnavailableError(RuntimeError):
    """No QR backend could encode the text."""


def _matrix_qrcode(text: str) -> list[list[bool]]:
    import qrcode

    code = qrcode.QRCode(
        border=0, error_correction=qrcode.constants.ERROR_CORRECT_M)
    code.add_data(text)
    code.make(fit=True)
    return [[bool(cell) for cell in row] for row in code.get_matrix()]


def _matrix_segno(text: str) -> list[list[bool]]:
    import segno

    return [[bool(cell) for cell in row] for row in segno.make(text, error='m').matrix]


def parse_qrencode_ascii(output: str) -> list[list[bool]]:
    """Parse ``qrencode -t ASCII -m 0``: two characters per module, one line each."""
    rows = [line for line in output.splitlines() if line.strip()]
    if not rows:
        raise ValueError('qrencode produced no output')
    return [[line[column] == '#' for column in range(0, len(line), 2)] for line in rows]


def _matrix_qrencode(text: str) -> list[list[bool]]:
    executable = shutil.which('qrencode')
    if executable is None:
        raise FileNotFoundError('qrencode command not found')
    result = subprocess.run(
        [executable, '-t', 'ASCII', '-m', '0', '-l', 'M', '-o', '-', text],
        capture_output=True, text=True, timeout=10, check=True)
    return parse_qrencode_ascii(result.stdout)


def _matrix_builtin(text: str) -> list[list[bool]]:
    from triago_experiment_manager.qr_encoder import encode

    return encode(text)


# The built-in encoder has no dependencies, so a QR code is always available
# even in a fresh container; external backends are tried first.
BACKENDS = (
    ('qrcode', _matrix_qrcode),
    ('segno', _matrix_segno),
    ('qrencode', _matrix_qrencode),
    ('builtin', _matrix_builtin),
)


def qr_matrix(text: str) -> list[list[bool]]:
    """Return the dark/light module matrix (no quiet zone) of ``text``."""
    failures: list[str] = []
    for name, backend in BACKENDS:
        try:
            matrix = backend(text)
        except Exception as exc:  # backend missing or failing: try the next one
            failures.append(f'{name}: {exc}')
            continue
        if matrix and all(len(row) == len(matrix) for row in matrix):
            return matrix
        failures.append(f'{name}: returned a non-square matrix')
    raise QrUnavailableError('; '.join(failures))


def qr_backend_status() -> str:
    """One line for the console at start-up: which backend will draw the QR."""
    try:
        qr_matrix('https://example.org')
    except QrUnavailableError as exc:
        return f'QR code UNAVAILABLE ({exc}). {INSTALL_HINT}'
    return 'QR code rendering available'


def render_qr_photo(master: tk.Misc, text: str, max_px: int = 330) -> tk.PhotoImage:
    """Paint ``text`` as a QR code (with quiet zone) into a ``tk.PhotoImage``."""
    matrix = qr_matrix(text)
    size = len(matrix) + 2 * QUIET_ZONE_MODULES
    scale = max(1, max_px // size)
    white, black = '#ffffff', '#000000'
    quiet = [white] * QUIET_ZONE_MODULES
    rows: list[str] = []
    blank = ' '.join([white] * (size * scale))
    rows.extend(['{' + blank + '}'] * (QUIET_ZONE_MODULES * scale))
    for row in matrix:
        colors = quiet + [black if cell else white for cell in row] + quiet
        line = '{' + ' '.join(color for color in colors for _ in range(scale)) + '}'
        rows.extend([line] * scale)
    rows.extend(['{' + blank + '}'] * (QUIET_ZONE_MODULES * scale))
    photo = tk.PhotoImage(master=master, width=size * scale, height=size * scale)
    photo.put(' '.join(rows))
    return photo


def browser_available() -> bool:
    return any(shutil.which(name) for name in BROWSER_EXECUTABLES)
