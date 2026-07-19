"""Real-robot TargetManager using RGB-D scene grasping."""
from __future__ import annotations

from . import target_manager as target_manager_module
from .real_scene_grasp_module_manager import RealSceneGraspModuleManager


def main(args=None) -> None:
    target_manager_module.GraspModuleManager = RealSceneGraspModuleManager
    target_manager_module.main(args=args)


if __name__ == '__main__':
    main()
