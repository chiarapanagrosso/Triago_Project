"""Stage 3 checks: loading demonstrations from disk (Step 1)."""
import numpy as np
import pytest

from prodmp_processing.learning.demos import load_demonstrations

COLUMNS = "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,vel_x,vel_y,vel_z\n"


def _write_demo(path, n=20, t0=0.0):
    rows = [COLUMNS]
    for i in range(n):
        t = t0 + i * 0.01
        rows.append(f"{t:.6f},{0.1*i},{0.2*i},{0.05*i},0,0,0,1,0,0,0\n")
    path.write_text("".join(rows))


def test_load_demonstrations_reads_all_files(tmp_path):
    _write_demo(tmp_path / "a.csv", n=10, t0=5.0)
    _write_demo(tmp_path / "b.csv", n=15, t0=2.0)

    demos = load_demonstrations(tmp_path)

    assert len(demos) == 2
    for demo, n in zip(demos, (10, 15)):
        assert demo.t[0] == 0.0, "time must start at 0 for every demonstration"
        assert demo.t.shape == (n,)
        assert demo.position.shape == (n, 3)
        assert len(demo.orientation) == n


def test_load_demonstrations_position_values_are_correct(tmp_path):
    _write_demo(tmp_path / "a.csv", n=5)
    demo = load_demonstrations(tmp_path)[0]
    assert np.allclose(demo.position[2], [0.2, 0.4, 0.1])


def test_load_demonstrations_raises_clear_error_on_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="no files matching"):
        load_demonstrations(tmp_path)


def test_load_demonstrations_reads_velocity_when_present(tmp_path):
    """The fixture above already writes vel_x/y/z (matching both the old
    recorder and Stage 7's), with no ang_vel_* columns -- exactly the "old
    format" case Stage 7 must stay compatible with."""
    _write_demo(tmp_path / "a.csv", n=5)
    demo = load_demonstrations(tmp_path)[0]
    assert demo.velocity.shape == (5, 3)
    assert np.allclose(demo.velocity[2], [0.0, 0.0, 0.0])
    assert demo.angular_velocity is None


def test_load_demonstrations_reads_angular_velocity_when_present(tmp_path):
    """Stage 7's own 14-column format: vel_x/y/z and ang_vel_x/y/z both
    present and read correctly."""
    columns = ("time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,"
               "vel_x,vel_y,vel_z,ang_vel_x,ang_vel_y,ang_vel_z\n")
    rows = [columns]
    for i in range(5):
        rows.append(f"{i*0.01:.6f},{0.1*i},{0.2*i},{0.05*i},0,0,0,1,"
                    f"{1.0*i},{2.0*i},{3.0*i},{0.1*i},{0.2*i},{0.3*i}\n")
    path = tmp_path / "a.csv"
    path.write_text("".join(rows))

    demo = load_demonstrations(tmp_path)[0]
    assert demo.velocity.shape == (5, 3)
    assert demo.angular_velocity.shape == (5, 3)
    assert np.allclose(demo.velocity[3], [3.0, 6.0, 9.0])
    assert np.allclose(demo.angular_velocity[3], [0.3, 0.6, 0.9])


def test_load_demonstrations_tolerates_the_original_8_column_format(tmp_path):
    """Files with no velocity columns at all (the original format, before
    either recorder existed) must still load, with velocity/angular_velocity
    left as None rather than raising a missing-field error."""
    columns = "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w\n"
    rows = [columns] + [f"{i*0.01:.6f},{0.1*i},{0.2*i},{0.05*i},0,0,0,1\n" for i in range(5)]
    (tmp_path / "a.csv").write_text("".join(rows))

    demo = load_demonstrations(tmp_path)[0]
    assert demo.velocity is None
    assert demo.angular_velocity is None
