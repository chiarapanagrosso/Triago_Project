"""The QR manager keeps a participant report in sync without ever raising."""

from types import SimpleNamespace

from triago_experiment_manager.experiment_manager_qr import ExperimentApp


class _Button:
    def __init__(self):
        self.state = 'disabled'

    def configure(self, **kwargs):
        self.state = kwargs.get('state', self.state)


def _app(participant_dir):
    app = object.__new__(ExperimentApp)
    app.metadata = SimpleNamespace(participant_dir=participant_dir)
    app._report_button = _Button()
    return app


def test_report_is_written_and_button_enabled(tmp_path):
    app = _app(tmp_path)
    app._regenerate_report()
    assert (tmp_path / 'participant_report.html').exists()
    assert app._report_button.state == 'normal'
    assert app._participant_report_path() == tmp_path / 'participant_report.html'


def test_report_failure_never_reaches_the_experiment(tmp_path, monkeypatch, capsys):
    import triago_experiment_manager.experiment_manager_qr as module

    def boom(_directory):
        raise RuntimeError('disk full')

    monkeypatch.setattr(module, 'generate_participant_report', boom)
    app = _app(tmp_path)
    app._regenerate_report()  # must not raise
    assert app._report_button.state == 'disabled'
    assert 'participant report failed' in capsys.readouterr().out


def test_no_report_before_a_session_exists():
    app = object.__new__(ExperimentApp)
    app.metadata = None
    app._report_button = _Button()
    app._regenerate_report()
    assert app._participant_report_path() is None
