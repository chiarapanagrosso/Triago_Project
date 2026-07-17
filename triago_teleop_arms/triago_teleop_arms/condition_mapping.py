"""Shared C/CF/CB/CFB experimental-condition mapping.

Single source of truth for the clutch shared-autonomy factorial experiment
selector, used by both teleop_arms_robot.launch.py and
teleop_arms_sim.launch.py so the condition -> (guidance_mode,
guidance_enabled) mapping is defined exactly once (per the completion
handoff, Section 4.2.3: "Do not duplicate the condition mapping across
multiple launch files.").

See haption_force_manager/README.md and triago_teleop_arms/README.md for
the human-readable version of this table.
"""

from __future__ import annotations

# Canonical condition -> (arbitrator guidance_mode, F on/off) mapping.
# The feedback strategy is ALWAYS 'clutch_shared_autonomy' for every
# condition -- only guidance_mode (B) and guidance_enabled (F) vary. This is
# the "recommended simplification" from the handoff (Section 4.2.2 footnote):
# using mode:=shared for all four conditions keeps the same arbitrator/
# reference pipeline present in every cell, reducing structural differences
# between experimental conditions.
CONDITION_MAPPING = {
    'C':   {'guidance_mode': 'haptic_only', 'guidance_enabled': False},
    'CF':  {'guidance_mode': 'haptic_only', 'guidance_enabled': True},
    'CB':  {'guidance_mode': 'blending_only', 'guidance_enabled': False},
    'CFB': {'guidance_mode': 'haptic_and_blending', 'guidance_enabled': True},
}

# The single feedback strategy used for every condition. Only guidance_mode
# and guidance_enabled change the B and F axes respectively -- the strategy
# name itself never does (see CONTEXT.md invariant: "no blending_enabled
# branch in the force equation").
CONDITION_FEEDBACK_STRATEGY = 'clutch_shared_autonomy'


class InvalidConditionError(RuntimeError):
    """Raised when an unrecognized `condition` launch argument is given."""


def resolve_condition(condition: str) -> dict:
    """Validate and resolve a condition string (case-insensitive).

    Returns a dict with keys 'guidance_mode' and 'guidance_enabled'. Raises
    InvalidConditionError if `condition` is not one of C, CF, CB, CFB.
    """
    normalized = condition.strip().upper()
    if normalized not in CONDITION_MAPPING:
        valid = ', '.join(sorted(CONDITION_MAPPING.keys()))
        raise InvalidConditionError(
            f"condition must be one of [{valid}], got '{condition}'")
    return dict(CONDITION_MAPPING[normalized])
