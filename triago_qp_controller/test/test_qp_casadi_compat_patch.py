"""Regression tests for the generated-QP CasADi compatibility pass."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

HEAD_SPEC = spec_from_file_location(
    "qp_head_ownership_patch",
    ROOT / "scripts" / "qp_head_ownership_patch.py",
)
HEAD_MODULE = module_from_spec(HEAD_SPEC)
assert HEAD_SPEC.loader is not None
HEAD_SPEC.loader.exec_module(HEAD_MODULE)

COMPAT_SPEC = spec_from_file_location(
    "qp_casadi_compat_patch",
    ROOT / "scripts" / "qp_casadi_compat_patch.py",
)
COMPAT_MODULE = module_from_spec(COMPAT_SPEC)
assert COMPAT_SPEC.loader is not None
COMPAT_SPEC.loader.exec_module(COMPAT_MODULE)


def test_head_clf_decision_vector_uses_vector_vertcat_overload():
    source = (ROOT / "src" / "qp_controller.cpp").read_text(encoding="utf-8")
    generated = HEAD_MODULE.patch_qp_source(source)
    corrected = COMPAT_MODULE.patch_casadi_source(generated)

    assert "MX x_opt = vertcat(std::vector<MX>{" in corrected
    assert "delta_head_pos, delta_head_rot});" in corrected
    assert "MX x_opt = vertcat(\n        u," not in corrected


def test_compatibility_patch_fails_when_generation_contract_changes():
    try:
        COMPAT_MODULE.patch_casadi_source("int main() { return 0; }\n")
    except RuntimeError as error:
        assert "expected one positional head-CLF x_opt construction" in str(error)
    else:
        raise AssertionError("compatibility patch must fail when its source contract changes")
