"""Regression tests for the build-time QP head-command ownership gate."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location(
    "qp_head_ownership_patch",
    ROOT / "scripts" / "qp_head_ownership_patch.py",
)
MODULE = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_patch_suppresses_only_head_publish_sites():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    corrected = MODULE.patch_qp_source(source)

    assert "/perception/head_control_owner" in corrected
    assert "explorerOwnsHead()" in corrected
    assert "kLeaseNs = 1000000000LL" in corrected

    original_head_publishes = source.count("cmd_pub_head->publish(")
    guarded_head_publishes = corrected.count(
        "if (!explorerOwnsHead()) cmd_pub_head->publish("
    )
    assert original_head_publishes >= 3
    assert guarded_head_publishes == original_head_publishes

    # Arm outputs remain unconditional and byte-for-byte recognizable.
    assert corrected.count("cmd_pub_left->publish(") == source.count(
        "cmd_pub_left->publish("
    )
    assert corrected.count("cmd_pub_right->publish(") == source.count(
        "cmd_pub_right->publish("
    )


def test_patch_fails_fast_when_owner_insertion_contract_changes():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    broken = source.replace('namespace triago_qp_controller {', 'namespace changed {', 1)
    try:
        MODULE.patch_qp_source(broken)
    except RuntimeError as error:
        assert "ownership state" in str(error)
    else:
        raise AssertionError("patch must fail when the expected source contract changes")
