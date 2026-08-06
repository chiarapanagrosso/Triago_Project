import inspect
from pathlib import Path

from triago_experiment_manager.experiment_manager_google_entry import (
    ExperimentApp as GoogleExperimentApp,
)
from triago_experiment_manager.experiment_manager_google_forms import (
    ExperimentApp as GoogleFormsBaseApp,
)
from triago_experiment_manager.experiment_manager_local_entry import (
    ExperimentApp as LocalExperimentApp,
)
from triago_experiment_manager.experiment_manager_questionnaire import (
    ExperimentApp as QuestionnaireExperimentApp,
)


def test_local_gui_does_not_inherit_google_forms_state_machine():
    assert issubclass(LocalExperimentApp, QuestionnaireExperimentApp)
    assert not issubclass(LocalExperimentApp, GoogleFormsBaseApp)


def test_google_gui_inherits_google_forms_state_machine():
    assert issubclass(GoogleExperimentApp, GoogleFormsBaseApp)


def test_google_gui_renders_qr_inline_without_toplevel():
    source = inspect.getsource(GoogleExperimentApp._show_google_window)
    assert "_inline_qr_frame" in source
    assert "tk.Toplevel" not in source


def test_google_gui_replaces_participant_panel_with_qr_section():
    source = inspect.getsource(
        GoogleExperimentApp._configure_operator_only_layout
    )
    assert 'text="Current Google Form"' in source
    assert "participant_frame.grid_remove()" in source


def test_console_entry_points_keep_variants_separate():
    setup_text = (
        Path(__file__).resolve().parents[1] / "setup.py"
    ).read_text(encoding="utf-8")

    assert (
        "experiment_manager = "
        "triago_experiment_manager.experiment_manager_local_entry:main"
    ) in setup_text
    assert (
        "experiment_manager_local = "
        "triago_experiment_manager.experiment_manager_local_entry:main"
    ) in setup_text
    assert (
        "experiment_manager_google = "
        "triago_experiment_manager.experiment_manager_google_entry:main"
    ) in setup_text
