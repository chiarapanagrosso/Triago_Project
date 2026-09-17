"""Stage 8: turning a live end-effector position and a goal into a
generalization *specification* -- not a reconstructed trajectory.

[Addition]: not part of any of the three trusted sources. No ROS imports
here on purpose (see the package layout in the README): this is the "what
to generalize to" decision alone, fully testable by replaying a real
recording as pretend-live input, with no ROS environment needed at all.
`nodes/reference_node.py` is the thin wrapper that actually subscribes to
the live state and publishes this on a topic.

This deliberately does *not* reconstruct the mean path or its band itself.
`triago_shared_autonomy_msgs/ProDMPGeneralization` -- the message the
existing shared-autonomy arbitrator already subscribes to -- carries only a
specification (start position, goal, duration, ...); the arbitrator
reconstructs the trajectory distribution itself, from that specification
plus its own loaded model. Publishing the same kind of specification here
means this node is a safe, like-for-like replacement candidate for the
generator `prodmp_processing` already has, with no changes to the
arbitrator needed to try it. `core/generalization.py`'s fuller (joint-
covariance) reconstruction is built and validated on its own -- ready for
the arbitrator to call once Stage 9 migrates it onto this package's model
and math instead of its own -- but is not reachable from this node yet.

One real simplification, worth stating plainly rather than hiding: the
message has no field for the live *start orientation* at all, only a goal
orientation -- so orientation replanning in this system always starts from
the model's own nominal orientation (zero rotation relative to the
reference the model was learned against), never a live one. This is not
something invented here; it falls directly out of matching the existing
message contract.
"""
from dataclasses import dataclass

import numpy as np

from ..learning.orientation import to_rotation_vectors


@dataclass
class GeneralizationSpec:
    """The numeric content of one ProDMPGeneralization message -- everything
    that depends on the live state and the goal. Everything else the real
    message needs (arm name, header timestamp, which frame, ...) is ROS-
    level bookkeeping the node fills in, not part of this calculation.
    """
    start_position: np.ndarray             # (3,) metres
    goal_position: np.ndarray               # (3,) metres
    goal_orientation_rotvec: np.ndarray     # (3,) radians, relative to model.reference
    tau: float                              # seconds
    has_orientation: bool
    generation_id: int


class ReferenceGenerator:
    """Builds one GeneralizationSpec per call, from a loaded model
    (`learning.model_io.Model`) and the live/goal state at that instant.
    """

    def __init__(self, model):
        self.model = model
        self._generation_id = 0

    def spec_for(self, live_position, goal_position, goal_orientation=None):
        """A fresh generalization spec, anchored at `live_position` (array
        (3,), metres) and aimed at `goal_position` (array (3,), metres).

        `goal_orientation` : scipy Rotation or None. When given, its
        rotation vector relative to `model.reference` becomes the new
        orientation goal (Chiara, 15 Sep: substitution only, matching
        `prodmp_processing`'s own choice -- see core/generalization.py).
        When None, `has_orientation` is False and the field is left at
        zero, matching the message's own convention for a model with no
        orientation DMP.

        `tau` is always the model's own `mean_duration`
        [Addition, simplification]: no live-pace adaptation yet -- that
        needs a moving robot to design against sensibly and is deliberately
        deferred (see the Stage 8 proposal).
        """
        self._generation_id += 1
        has_orientation = goal_orientation is not None
        goal_orientation_rotvec = (
            to_rotation_vectors(goal_orientation, self.model.reference)
            if has_orientation else np.zeros(3))
        return GeneralizationSpec(
            start_position=np.asarray(live_position, dtype=float),
            goal_position=np.asarray(goal_position, dtype=float),
            goal_orientation_rotvec=np.asarray(goal_orientation_rotvec, dtype=float),
            tau=self.model.mean_duration,
            has_orientation=has_orientation,
            generation_id=self._generation_id,
        )
