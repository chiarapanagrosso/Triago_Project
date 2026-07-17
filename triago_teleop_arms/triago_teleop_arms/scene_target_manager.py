"""Target-manager entry point using canonical perceived-scene grasp geometry."""
from __future__ import annotations

from . import target_manager as target_manager_module
from .scene_grasp_module_manager import SceneGraspModuleManager


class RuntimeSceneGraspModuleManager(SceneGraspModuleManager):
    """Apply runtime freshness gating around the scene-backed geometry."""

    def _update_continuous_tracking(self) -> None:
        # Never arm a new grasp from stale perception. Existing attached-object
        # transactions still update through the base tick's held-object path.
        if self._scene_stale:
            for arm in ('left', 'right'):
                if self.state[arm] == self.IDLE:
                    self.continuous_tracking[arm] = None
                    self.continuous_feasible[arm] = False
                    self._locked_tracking[arm] = None
                    self._locked_object_orientation[arm] = None
            return
        super()._update_continuous_tracking()


def main(args=None) -> None:
    # TargetManager resolves this module global when constructing its owned grasp
    # manager. Replacing it here preserves the established TargetManager API and
    # all teleoperation strategies while changing only the geometry provider.
    target_manager_module.GraspModuleManager = RuntimeSceneGraspModuleManager
    target_manager_module.main(args=args)


if __name__ == '__main__':
    main()
