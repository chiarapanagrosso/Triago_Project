import json
from pathlib import Path

import pytest
import yaml


@pytest.fixture(scope="module")
def analyze_trial():
    """Skips (instead of breaking collection) when matplotlib/ROS are unusable."""
    try:
        import matplotlib  # noqa: F401  (a numpy ABI mismatch raises ImportError here)
        import rosbag2_py  # noqa: F401
        from triago_experiment_manager import analyze_trial as module
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"matplotlib/rosbag2_py unusable: {exc}")
    return module


T0_NS = 1_800_000_000_000_000_000


def _write_bag(path: Path, streams):
    """streams: {topic: (type, msg_factory, [times in s])}"""
    import rosbag2_py
    from rclpy.serialization import serialize_message
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    for topic, (type_name, _, _) in streams.items():
        writer.create_topic(rosbag2_py.TopicMetadata(
            name=topic, type=type_name, serialization_format="cdr"))
    events = sorted((t, topic) for topic, (_, _, times) in streams.items() for t in times)
    for t, topic in events:
        writer.write(topic, serialize_message(streams[topic][1](t)), T0_NS + int(t * 1e9))


def _pose(t):
    from geometry_msgs.msg import Pose
    msg = Pose()
    msg.position.x = t
    return msg


def _wrench(t):
    from geometry_msgs.msg import Wrench
    msg = Wrench()
    msg.force.x = 1.0
    return msg


def _float(t):
    from std_msgs.msg import Float64
    return Float64(data=t)


def _trial(tmp_path, streams, requested, **trial_fields):
    trial_dir = tmp_path / "trial_001_attempt_01_C"
    trial_dir.mkdir()
    _write_bag(trial_dir / "bag", streams)
    (trial_dir / "recorded_topics.txt").write_text("\n".join(requested) + "\n")
    trial = {"trial_id": "trial_001_attempt_01", "label": "C", "world": "rack_world",
             "task": "left_arm_pick", "condition": "C", "guidance_enabled": False,
             "guidance_mode": "haptic_only", "duration_s": 10.0, "status": "complete",
             "outcome": "success", "rosbag_returncode": 0}
    trial.update(trial_fields)
    (trial_dir / "trial.yaml").write_text(yaml.safe_dump(trial))
    (trial_dir / "events.jsonl").write_text("\n".join(json.dumps(
        {"event": name, "ros_time_ns": T0_NS + int(t * 1e9)})
        for name, t in (("TRIAL_START", 0.0), ("TRIAL_END", 10.0))) + "\n")
    return trial_dir


def _status(trial_dir):
    report = json.loads((trial_dir / "data_check.json").read_text())
    return report, {row["topic"]: row["status"] for row in report["topics"]}


def _times(rate, start=0.0, stop=10.0):
    return [start + i / rate for i in range(int((stop - start) * rate) + 1)]


def test_healthy_and_broken_topics_are_told_apart(tmp_path, analyze_trial):
    streams = {
        "/virtuose/pose": ("geometry_msgs/msg/Pose", _pose, _times(100)),
        "/virtuose/force_cmd": ("geometry_msgs/msg/Wrench", _wrench, _times(100)),
        # 100 Hz but silent between 3 s and 6 s
        "/virtuose/velocity": ("std_msgs/msg/Float64", _float,
                               _times(100, 0, 3) + _times(100, 6, 10)),
        # far below its expected minimum
        "/qp/target_state/left": ("std_msgs/msg/Float64", _float, _times(2)),
    }
    requested = [*streams, "/qp_debug/ee_real", "/virtuose/deadman"]
    trial_dir = _trial(tmp_path, streams, requested)
    assert analyze_trial.analyze_one(str(trial_dir)) is False   # a stream is missing

    report, status = _status(trial_dir)
    assert status["/virtuose/pose"] == "OK"
    assert status["/virtuose/velocity"] == "GAPS"
    assert status["/qp/target_state/left"] == "LOW"
    assert status["/qp_debug/ee_real"] == "MISSING"
    assert status["/virtuose/deadman"] == "EMPTY"       # event topic: not judged
    assert report["verdict"] == "FAIL"
    messages = " ".join(m for _, m in report["issues"])
    assert "/qp_debug/ee_real" in messages and "/virtuose/deadman" not in messages
    for name in ("plot_health.png", "plot_triago_left.png", "plot_haption.png", "data_check.txt"):
        assert (trial_dir / ("plots" if name.endswith(".png") else "") / name).exists()
    assert (trial_dir / "plots" / "plot_triago_right.png").exists()      # both arms are ALWAYS drawn


def test_feedback_condition_requires_the_guidance_wrench(tmp_path, analyze_trial):
    streams = {"/virtuose/pose": ("geometry_msgs/msg/Pose", _pose, _times(100))}
    base = ["/virtuose/pose", "/haption_force_manager/debug/guidance_wrench"]
    (tmp_path / "a").mkdir()
    without = _trial(tmp_path / "a", streams, base)
    analyze_trial.analyze_one(str(without))
    _, status = _status(without)
    assert status["/haption_force_manager/debug/guidance_wrench"] == "EMPTY"   # C: not required

    (tmp_path / "b").mkdir()
    with_f = _trial(tmp_path / "b", streams, base, guidance_enabled=True,
                    guidance_mode="haptic_only")
    analyze_trial.analyze_one(str(with_f))
    _, status = _status(with_f)
    assert status["/haption_force_manager/debug/guidance_wrench"] == "MISSING"


def test_short_bag_and_bad_exit_code_are_reported(tmp_path, analyze_trial):
    streams = {"/virtuose/pose": ("geometry_msgs/msg/Pose", _pose, _times(100, 0, 3))}
    trial_dir = _trial(tmp_path, streams, ["/virtuose/pose"], rosbag_returncode=-9)
    analyze_trial.analyze_one(str(trial_dir))
    report, _ = _status(trial_dir)
    text = " ".join(m for _, m in report["issues"])
    assert "exit code -9" in text and "bag lasts" in text


def test_find_trials_accepts_trial_dataset_and_bag_paths(tmp_path, analyze_trial):
    trial_dir = _trial(tmp_path, {"/a": ("std_msgs/msg/Float64", _float, [0.0, 1.0])}, ["/a"])
    assert analyze_trial.find_trials(str(trial_dir)) == [str(trial_dir)]
    assert analyze_trial.find_trials(str(tmp_path)) == [str(trial_dir)]
    assert analyze_trial.find_trials(str(trial_dir / "bag")) == [str(trial_dir / "bag")]


def _zstd_file_mode(bag_dir: Path):
    """Turn a plain bag into what `ros2 bag record --compression-mode file
    --compression-format zstd` leaves on disk (*.db3.zstd + FILE metadata)."""
    import shutil
    import subprocess
    if shutil.which("zstd") is None:
        pytest.skip("zstd command-line tool not installed")
    meta_path = bag_dir / "metadata.yaml"
    meta = yaml.safe_load(meta_path.read_text())
    info = meta["rosbag2_bagfile_information"]
    for rel in info["relative_file_paths"]:
        subprocess.run(["zstd", "-q", "--rm", str(bag_dir / rel),
                        "-o", str(bag_dir / (rel + ".zstd"))], check=True)
    info["relative_file_paths"] = [rel + ".zstd" for rel in info["relative_file_paths"]]
    info["compression_format"] = "zstd"
    info["compression_mode"] = "FILE"
    meta_path.write_text(yaml.safe_dump(meta))


def test_zstd_compressed_bag_reads_like_the_plain_one(tmp_path, analyze_trial):
    from triago_experiment_manager import trial_data as td
    streams = {
        "/virtuose/pose": ("geometry_msgs/msg/Pose", _pose, _times(100)),
        "/a": ("std_msgs/msg/Float64", _float, _times(10)),
    }
    (tmp_path / "plain").mkdir()
    (tmp_path / "packed").mkdir()
    plain = _trial(tmp_path / "plain", streams, list(streams))
    packed = _trial(tmp_path / "packed", streams, list(streams))
    _zstd_file_mode(packed / "bag")
    before = sorted(p.name for p in (packed / "bag").iterdir())

    s_plain, d_plain, i_plain = td.read_bag(plain / "bag", {"/virtuose/pose"}, {"/a"})
    s_packed, d_packed, i_packed = td.read_bag(packed / "bag", {"/virtuose/pose"}, {"/a"})

    assert i_plain["compression_mode"] == "" and i_packed["compression_mode"] == "FILE"
    assert s_plain.keys() == s_packed.keys()
    assert all((s_plain[k] == s_packed[k]).all() for k in s_plain)
    assert (d_plain["/virtuose/pose"].col("position.x")
            == d_packed["/virtuose/pose"].col("position.x")).all()
    assert len(d_packed["/a"]) == 2                                   # first + last only
    # no decompressed copy is left in (or written to) the dataset
    assert sorted(p.name for p in (packed / "bag").iterdir()) == before
    assert analyze_trial.analyze_one(str(packed))


def test_second_arm_topics_and_empty_grasp_events(tmp_path, analyze_trial):
    """Right-pick/left-handover: the left arbitrator topics are not required until the
    handover starts, but a successful trial without any grasp_state is suspicious."""
    streams = {
        "/virtuose/pose": ("geometry_msgs/msg/Pose", _pose, _times(100)),
        "/arbitrator/right/alpha_lin": ("std_msgs/msg/Float64", _float, _times(50)),
    }
    requested = [*streams, "/arbitrator/left/alpha_lin", "/grasp_module/grasp_state"]
    trial_dir = _trial(tmp_path, streams, requested, task="right_arm_handover")
    analyze_trial.analyze_one(str(trial_dir))
    report, status = _status(trial_dir)
    assert status["/arbitrator/left/alpha_lin"] == "EMPTY"          # not judged
    assert status["/grasp_module/grasp_state"] == "EXPECTED"
    text = " ".join(m for _, m in report["issues"])
    assert "left/alpha_lin" not in text
    assert "grasp_state: no messages although the trial was marked success" in text


def test_every_robot_panel_renders_when_its_data_is_present(tmp_path, analyze_trial, capsys):
    """Regression: a legend keyword clash broke the QP-safety panel only when data existed."""
    streams = {
        "/triago/cbf_val": ("std_msgs/msg/Float64", _float, _times(50)),
        "/triago/freq_cbf": ("std_msgs/msg/Float64", _float, _times(20)),
        "/qp_debug/freq_qp": ("std_msgs/msg/Float64", _float, _times(20)),
        "/arbitrator/left/alpha_lin": ("std_msgs/msg/Float64", _float, _times(50)),
        "/arbitrator/left/j_star": ("std_msgs/msg/Float64", _float, _times(50)),
    }
    trial_dir = _trial(tmp_path, streams, list(streams))
    analyze_trial.analyze_one(str(trial_dir))
    assert "plot failed" not in capsys.readouterr().out
    assert (trial_dir / "plots" / "plot_triago_left.png").stat().st_size > 10_000


def test_select_trials_by_participant_condition_and_world(tmp_path, analyze_trial):
    participant = tmp_path / "P0001" / "session_x"
    participant.mkdir(parents=True)
    trial_dir = _trial(participant, {"/a": ("std_msgs/msg/Float64", _float, [0.0, 1.0])}, ["/a"])
    sel = analyze_trial.select_trials
    assert sel(str(tmp_path), "P0001", "C", "rack_world") == [str(trial_dir)]
    assert sel(str(tmp_path), "P0001", "c", "rack_world", "session_x") == [str(trial_dir)]
    assert sel(str(tmp_path), "P0001", "CB", "rack_world") == []       # other condition
    assert sel(str(tmp_path), "P0001", "C", "shield_world") == []      # other world
    assert sel(str(tmp_path), "P0002", "C", "rack_world") == []        # other participant
