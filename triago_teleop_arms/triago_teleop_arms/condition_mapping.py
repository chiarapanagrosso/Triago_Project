"""Shared C/CFI/CFV/CB/CFBI/CFBV experimental-condition mapping.

Single source of truth for the clutch shared-autonomy experiment selector,
used by teleop_arms_robot.launch.py, teleop_arms_sim.launch.py and the
experiment manager so the condition -> (guidance_mode, guidance_enabled,
renderer) mapping is defined exactly once (per the completion handoff,
Section 4.2.3: "Do not duplicate the condition mapping across multiple
launch files.").

The six conditions are the cells of the B (blending) x F (explicit haptic
guidance) design, with F split by the guidance renderer:

    C      no blending, no guidance          (W_sync only)
    CFI    guidance, impedance renderer
    CFV    guidance, tube / vector-field renderer
    CB     blending, no guidance
    CFBI   blending + guidance, impedance renderer
    CFBV   blending + guidance, tube / vector-field renderer

The renderer is part of the condition name, so `condition:=` alone fixes it.

See haption_force_manager/README.md and triago_teleop_arms/README.md for
the human-readable version of this table.
"""

from __future__ import annotations

GUIDANCE_RENDERERS = ('impedance', 'vector_field')

# Canonical condition -> (arbitrator guidance_mode, F on/off, renderer) mapping.
# The feedback strategy is ALWAYS 'clutch_shared_autonomy' for every
# condition -- only guidance_mode (B), guidance_enabled (F) and the renderer
# vary. This is the "recommended simplification" from the handoff
# (Section 4.2.2 footnote): using mode:=shared for all conditions keeps the
# same arbitrator/reference pipeline present in every cell, reducing
# structural differences between experimental conditions.
#
# `renderer` is None where F is off: no W_guide is rendered, so there is no
# renderer to choose.
CONDITION_MAPPING = {
    'C':    {'guidance_mode': 'haptic_only', 'guidance_enabled': False,
             'renderer': None},
    'CFI':  {'guidance_mode': 'haptic_only', 'guidance_enabled': True,
             'renderer': 'impedance'},
    'CFV':  {'guidance_mode': 'haptic_only', 'guidance_enabled': True,
             'renderer': 'vector_field'},
    'CB':   {'guidance_mode': 'blending_only', 'guidance_enabled': False,
             'renderer': None},
    'CFBI': {'guidance_mode': 'haptic_and_blending', 'guidance_enabled': True,
             'renderer': 'impedance'},
    'CFBV': {'guidance_mode': 'haptic_and_blending', 'guidance_enabled': True,
             'renderer': 'vector_field'},
}

# Names used before the renderer became part of the condition. They are
# ambiguous now (CF = CFI or CFV), so they are rejected with a hint instead
# of being silently mapped to one renderer.
_LEGACY_CONDITIONS = {
    'CF': 'CFI (impedance) or CFV (tube / vector field)',
    'CFB': 'CFBI (impedance) or CFBV (tube / vector field)',
}

# The single feedback strategy used for every condition. Only guidance_mode,
# guidance_enabled and the renderer change -- the strategy name itself never
# does (see CONTEXT.md invariant: "no blending_enabled branch in the force
# equation").
CONDITION_FEEDBACK_STRATEGY = 'clutch_shared_autonomy'

CONDITION_NAMES = tuple(CONDITION_MAPPING)
CONDITION_CHOICES = '|'.join(CONDITION_NAMES)


class InvalidConditionError(RuntimeError):
    """Raised when an unrecognized `condition` launch argument is given."""


def resolve_condition(condition: str) -> dict:
    """Validate and resolve a condition string (case-insensitive).

    Returns a dict with keys 'guidance_mode', 'guidance_enabled' and
    'renderer' (None when F is off). Raises InvalidConditionError if
    `condition` is not one of C, CFI, CFV, CB, CFBI, CFBV.
    """
    normalized = condition.strip().upper()
    if normalized not in CONDITION_MAPPING:
        valid = ', '.join(CONDITION_NAMES)
        hint = ''
        if normalized in _LEGACY_CONDITIONS:
            hint = (f" ('{normalized}' no longer names a single condition; "
                    f'use {_LEGACY_CONDITIONS[normalized]})')
        raise InvalidConditionError(
            f"condition must be one of [{valid}], got '{condition}'{hint}")
    return dict(CONDITION_MAPPING[normalized])


def uses_blending(condition: str) -> bool:
    """True when the QP follows the blended reference (B axis on)."""
    return resolve_condition(condition)['guidance_mode'] in (
        'blending_only', 'haptic_and_blending')


def uses_guidance(condition: str) -> bool:
    """True when explicit haptic guidance W_guide is rendered (F axis on)."""
    return resolve_condition(condition)['guidance_enabled']


def shows_learned_trajectory(condition: str) -> bool:
    """True when the learned ProDMP trajectory is drawn for the operator.

    Pure teleoperation (C: no blending, no guidance) has nothing to do with
    the learned path, so it is not drawn there: only the reference marker and
    the grasp pose solution stay visible. Every other condition keeps it.
    """
    resolved = resolve_condition(condition)
    return bool(resolved['guidance_enabled']
                or resolved['guidance_mode'] in (
                    'blending_only', 'haptic_and_blending'))


def resolve_guidance_renderer(
    condition: str,
    requested: str,
    default: str,
) -> str:
    """Pick the arbitrator `guidance_renderer` for a launch.

    With a `condition`, the renderer is fixed by the condition name (CFI,
    CFBI: impedance; CFV, CFBV: vector_field) and an explicit, contradicting
    `requested` renderer is an error rather than a silent override. With F
    off (C, CB) no W_guide is rendered, so the renderer is inert and
    `requested` (or `default`) is passed through unchanged. Without a
    condition the manual workflow is unchanged: `requested`, else `default`.
    """
    requested = requested.strip().lower()
    if requested and requested not in GUIDANCE_RENDERERS:
        raise InvalidConditionError(
            f"guidance_renderer must be one of {list(GUIDANCE_RENDERERS)}, "
            f"got '{requested}'")
    if condition.strip():
        renderer = resolve_condition(condition)['renderer']
        if renderer is not None:
            if requested and requested != renderer:
                raise InvalidConditionError(
                    f"condition:={condition.strip().upper()} renders with "
                    f"'{renderer}'; remove guidance_renderer:={requested} "
                    f"(the renderer is part of the condition name)")
            return renderer
    return requested or default
