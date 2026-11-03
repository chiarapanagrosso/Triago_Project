"""Start Trial must start the recorder at once; the snapshot never delays it."""
from pathlib import Path
import threading
import time
from unittest.mock import MagicMock

import yaml

from triago_experiment_manager import system_snapshot
from triago_experiment_manager.bag_manager import BagManager

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'experiment_topics.yaml'


def test_snapshot_job_does_not_block_and_can_be_awaited(monkeypatch):
    release = threading.Event()
    calls = []

    def slow_snapshot(**kwargs):
        calls.append(kwargs)
        release.wait(5.0)

    monkeypatch.setattr(system_snapshot, 'capture_snapshot', slow_snapshot)
    started = time.monotonic()
    job = system_snapshot.start_snapshot_async(trial_dir='trial', repository_path=None)
    assert time.monotonic() - started < 0.5
    assert not job.done
    assert not job.join(0.05)
    release.set()
    assert job.join(2.0) and job.error is None
    assert calls == [{'trial_dir': 'trial', 'repository_path': None}]


def test_snapshot_failure_is_reported_not_raised(monkeypatch):
    def failing_snapshot(**_kwargs):
        raise RuntimeError('ros2 not found')

    monkeypatch.setattr(system_snapshot, 'capture_snapshot', failing_snapshot)
    job = system_snapshot.start_snapshot_async()
    job.join(2.0)
    assert job.error == 'ros2 not found'


def test_bag_manager_reports_a_topic_only_once_it_is_subscribed(tmp_path):
    manager = BagManager()
    assert not manager.subscribed('/experiment/events')
    manager.log_path = tmp_path / 'recorder.log'
    assert not manager.subscribed('/experiment/events')
    manager.log_path.write_text("[INFO] Subscribed to topic '/clock'\n", encoding='utf-8')
    assert not manager.subscribed('/experiment/events')
    manager.log_path.write_text(
        "[INFO] Subscribed to topic '/clock'\n[INFO] Subscribed to topic '/experiment/events'\n",
        encoding='utf-8')
    assert manager.subscribed('/experiment/events')


def _app(tmp_path, order):
    from triago_experiment_manager.experiment_manager_ranking_refined import ExperimentApp

    app = object.__new__(ExperimentApp)
    trial = {'trial_id': 'trial_001', 'condition': 'C', 'label': 'C', 'status': 'pending'}
    app.metadata = MagicMock()
    app.metadata.create_trial_dir.return_value = tmp_path
    app.session = {'participant_id': 'P0001', 'session_id': 'S1'}
    app.bag_manager = MagicMock(running=False, pid=123)
    app.bag_manager.start.side_effect = lambda **kwargs: order.append('bag') or ['ros2', 'bag']
    app.practice_mode = False
    app.schedule = [trial]
    app.current_index = 0
    app._current_pending_trial = lambda: trial
    app._missing_topics_for = lambda _trial: {'core': [], 'F': [], 'B': []}
    app._profile_topics = lambda: ['/clock']
    app._trial_world = lambda _trial: 'shield_world'
    app._trial_task = lambda _trial: 'right_arm_handover'
    for name in ('environment', 'recording_profile', 'launch_command', 'sim_launch_command'):
        setattr(app, name, MagicMock(get=lambda: 'x'))
    app.study_config = {'rosbag': {}}
    app._start_snapshot = lambda trial_dir: order.append('snapshot')
    app._emit_event = lambda name, payload=None: order.append(name)
    for name in ('_refresh_schedule_row', '_set_post_trial_controls', '_set_ranking_controls',
                 '_update_trial_preview'):
        setattr(app, name, MagicMock())
    for name in ('status_text', 'root', 'start_button', 'success_button', 'failure_button',
                 'abort_button', 'note_button'):
        setattr(app, name, MagicMock())
    return app


def test_start_trial_records_before_anything_slow(tmp_path):
    order = []
    app = _app(tmp_path, order)
    app._start_trial()
    assert order == ['bag', 'snapshot', 'TRIAL_START']
    assert app.current_trial['status'] == 'recording'


def test_every_recording_profile_is_consistent():
    config = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    groups = config['topic_groups']
    for name, profile in config['profiles'].items():
        assert set(profile['groups']) <= set(groups), name
    full = {t for g in config['profiles']['full']['groups'] for t in groups[g]}
    preflight = config['preflight']
    for key in ('core_topics', 'f_condition_topics', 'b_condition_topics'):
        assert set(preflight[key]) <= full, key


def test_the_bag_holds_what_post_analysis_needs():
    config = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    full = {t for g in config['profiles']['full']['groups'] for t in config['topic_groups'][g]}
    needed = {
        # grasp pose shown to the operator and when it switches
        '/grasp_module/solution/left', '/grasp_module/solution/right',
        '/grasp_module/solution_key/left', '/grasp_module/solution_key/right',
        # vibration channel and what triggers it
        '/virtuose/cue_force_cmd', '/virtuose/haptic_cue', '/virtuose/autonomous_motion',
        # blending: reference vs operator vs executed
        '/arbitrator/left/reference_debug', '/arbitrator/right/reference_debug',
        '/prodmp/reanchor/left', '/prodmp/reanchor/right',
        # grippers, object ground truth, kinematics
        '/gripper_left_controller/joint_trajectory', '/gripper_right_controller/joint_trajectory',
        '/model_states', '/robot_description', '/tf', '/tf_static',
        '/experiment/events',
    }
    assert needed <= full, sorted(needed - full)
    # Published by nothing in the experiment stack any more.
    assert not ({'/qp_debug/slack', '/triago/wls_metrics'} & full)
