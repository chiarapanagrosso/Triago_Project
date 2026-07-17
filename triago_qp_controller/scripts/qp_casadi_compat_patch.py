#!/usr/bin/env python3
"""Apply CasADi C++ API compatibility fixes to the generated QP source.

CasADi versions used by the ROS 2 Humble workspace provide positional
``vertcat`` overloads for at most six arguments. The head-CLF extension adds
eight decision-variable blocks, so the generated source must use the vector
overload instead.
"""

from __future__ import annotations

import argparse
from pathlib import Path


_POSITIONAL_VERTCAT = """    MX x_opt = vertcat(
        u,
        delta_pos_left, delta_rot_left, delta_pos_right, delta_rot_right,
        delta_vis,
        delta_head_pos, delta_head_rot);
"""

_VECTOR_VERTCAT = """    MX x_opt = vertcat(std::vector<MX>{
        u,
        delta_pos_left, delta_rot_left, delta_pos_right, delta_rot_right,
        delta_vis,
        delta_head_pos, delta_head_rot});
"""


def patch_casadi_source(source: str) -> str:
    """Replace the unsupported eight-argument ``vertcat`` call exactly once."""
    count = source.count(_POSITIONAL_VERTCAT)
    if count != 1:
        raise RuntimeError(
            "Could not apply CasADi vertcat compatibility patch: "
            f"expected one positional head-CLF x_opt construction, found {count}"
        )
    return source.replace(_POSITIONAL_VERTCAT, _VECTOR_VERTCAT, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, type=Path)
    args = parser.parse_args()

    corrected = patch_casadi_source(args.path.read_text(encoding="utf-8"))
    args.path.write_text(corrected, encoding="utf-8")


if __name__ == "__main__":
    main()
