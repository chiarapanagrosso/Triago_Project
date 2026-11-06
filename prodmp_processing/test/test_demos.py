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


def test_load_demonstrations_ignores_extra_columns(tmp_path):
    """The recorder also writes velocity columns (the fixture above writes
    vel_x/y/z); they are ignored, and the original 8-column format loads
    the same way."""
    _write_demo(tmp_path / "a.csv", n=5)
    columns = "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w\n"
    rows = [columns] + [f"{i*0.01:.6f},{0.1*i},{0.2*i},{0.05*i},0,0,0,1\n" for i in range(5)]
    (tmp_path / "b.csv").write_text("".join(rows))

    with_velocity, without_velocity = load_demonstrations(tmp_path)
    assert np.array_equal(with_velocity.position, without_velocity.position)
    assert np.array_equal(with_velocity.t, without_velocity.t)
