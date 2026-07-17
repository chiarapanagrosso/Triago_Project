"""Target-manager entry point using canonical perceived-scene grasp geometry."""
from __future__ import annotations

from . import target_manager as target_manager_module
from .scene_grasp_module_manager import SceneGraspModuleManager


def main(args=None) -> None:
    # TargetManager resolves this module global when constructing its owned grasp
    # manager. Replacing it here preserves the established TargetManager API and
    # all teleoperation strategies while changing only the geometry provider.
    target_manager_module.GraspModuleManager = SceneGraspModuleManager
    target_manager_module.main(args=args)


if __name__ == '__main__':
    main()
