import ast
from pathlib import Path


DIAG_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
SOURCE_PATH = DIAG_ROOT / "scripts" / "qp_command_replay.py"
SOURCE = SOURCE_PATH.read_text(encoding="utf-8")
CMAKE = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")


def _literal_assignment(name):
    tree = ast.parse(SOURCE)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            matching_target = any(
                isinstance(target, ast.Name) and target.id == name
                for target in node.targets
            )
            if matching_target:
                return ast.literal_eval(node.value)
    raise AssertionError(f"missing assignment: {name}")


def test_replay_script_is_valid_python_and_installed():
    compile(SOURCE, str(SOURCE_PATH), "exec")
    assert "test/diagnostic/scripts/qp_command_replay.py" in CMAKE


def test_case6_replay_vectors_cover_both_seven_dof_arms():
    vectors = [
        _literal_assignment("CASE6_BINDING_LEFT"),
        _literal_assignment("CASE6_FREE_LEFT"),
        _literal_assignment("CASE6_BINDING_RIGHT"),
        _literal_assignment("CASE6_FREE_RIGHT"),
    ]
    assert all(len(vector) == 7 for vector in vectors)
    assert vectors[0] != vectors[1]
    assert vectors[2] != vectors[3]


def test_replay_has_ownership_and_controller_readiness_guards():
    assert "get_publishers_info_by_topic" in SOURCE
    assert "get_subscription_count" in SOURCE
    assert "allow_other_publishers" in SOURCE
    assert "self.start_time_ns = None" in SOURCE
    assert "Replay clock armed" in SOURCE
    assert "if node.started:" in SOURCE
    assert 'self.mode == "constant"' in SOURCE
    assert "self.sequence % 2 == 0" in SOURCE
