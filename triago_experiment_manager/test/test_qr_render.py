import tkinter as tk

import pytest

from triago_experiment_manager import qr_render


def test_qrencode_ascii_uses_two_characters_per_module():
    ascii_art = "##  ##\n  ##  \n##  ##\n"
    assert qr_render.parse_qrencode_ascii(ascii_art) == [
        [True, False, True],
        [False, True, False],
        [True, False, True],
    ]
    with pytest.raises(ValueError):
        qr_render.parse_qrencode_ascii("")


def test_missing_backends_report_every_reason(monkeypatch):
    def broken(_text):
        raise ImportError("no module named foo")

    monkeypatch.setattr(
        qr_render, "BACKENDS", (("foo", broken), ("bar", broken)))
    with pytest.raises(qr_render.QrUnavailableError) as error:
        qr_render.qr_matrix("https://example.org")
    assert "foo: no module named foo" in str(error.value)
    assert "bar:" in str(error.value)
    assert "UNAVAILABLE" in qr_render.qr_backend_status()


def test_first_working_backend_wins(monkeypatch):
    def broken(_text):
        raise ImportError("missing")

    good = [[True, False], [False, True]]
    monkeypatch.setattr(
        qr_render, "BACKENDS", (("a", broken), ("b", lambda _t: good)))
    assert qr_render.qr_matrix("x") == good


def test_real_backend_returns_a_square_matrix():
    try:
        matrix = qr_render.qr_matrix("https://example.org/form?entry=abc")
    except qr_render.QrUnavailableError:
        pytest.skip("no QR backend installed")
    assert len(matrix) >= 21 and all(len(row) == len(matrix) for row in matrix)


def test_photo_has_quiet_zone_and_integer_scale(monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    try:
        matrix = [[True, False, True], [False, True, False], [True, False, True]]
        monkeypatch.setattr(qr_render, "qr_matrix", lambda _t: matrix)
        photo = qr_render.render_qr_photo(root, "x", max_px=110)
        modules = len(matrix) + 2 * qr_render.QUIET_ZONE_MODULES
        scale = 110 // modules
        assert photo.width() == photo.height() == modules * scale
        quiet = qr_render.QUIET_ZONE_MODULES * scale
        assert photo.get(0, 0) == (255, 255, 255)
        assert photo.get(quiet, quiet) == (0, 0, 0)
        assert photo.get(quiet + scale, quiet) == (255, 255, 255)
    finally:
        root.destroy()


def test_builtin_encoder_works_without_any_external_backend(monkeypatch):
    monkeypatch.setattr(
        qr_render, "BACKENDS", (("builtin", qr_render._matrix_builtin),))
    url = "https://docs.google.com/forms/d/e/abc/viewform?usp=pp_url&entry.1=P0001"
    matrix = qr_render.qr_matrix(url)
    assert len(matrix) == 4 * ((len(matrix) - 17) // 4) + 17
    assert "available" in qr_render.qr_backend_status()


def test_builtin_encoder_matches_the_reference_library():
    qrcode = pytest.importorskip("qrcode")
    from triago_experiment_manager import qr_encoder

    text = "https://example.org/viewform?entry.1=" + "k" * 90
    reference = qrcode.QRCode(
        border=0, error_correction=qrcode.constants.ERROR_CORRECT_M)
    reference.add_data(text)
    reference.make(fit=True)
    mine = qr_encoder.encode(text)
    assert len(mine) == len(reference.get_matrix())
    for mask in range(8):
        ref = qrcode.QRCode(
            border=0, error_correction=qrcode.constants.ERROR_CORRECT_M,
            mask_pattern=mask, version=(len(mine) - 17) // 4)
        ref.add_data(text)
        ref.make(fit=False)
        built = qr_encoder._build(
            (len(mine) - 17) // 4,
            qr_encoder._codewords(text.encode(), (len(mine) - 17) // 4), mask)
        assert built == [[bool(c) for c in row] for row in ref.get_matrix()]


def test_text_too_long_for_the_builtin_encoder_is_reported():
    from triago_experiment_manager import qr_encoder

    with pytest.raises(ValueError):
        qr_encoder.encode("x" * 500)
