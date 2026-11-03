"""Layout of the per-arm reference diagnostic bundle.

``arbitrator_node.py`` publishes one ``Float64MultiArray`` per arm on
``/arbitrator/<arm>/reference_debug`` every arbitration tick, and the live
plotter reads it.  Both sides import the layout from here so it cannot drift.

All vectors are in ``base_footprint``.

    x_ref        blended reference actually sent to the QP (integral of v_blend)
    x_user       the same reference had the operator's twist been integrated
                 alone, i.e. plain teleoperation from the same seed. It ignores
                 the assistance completely; |x_ref - x_user| is therefore the
                 total correction the blending has applied so far.
    x_near       point of the learned mean at the current phase j*
    sigma_near   per-axis standard deviation of the learned tube at j*
                 (square root of the covariance diagonal)
    v_user       operator's linear twist
    v_blend      blended linear twist, (1 - alpha) * v_user + alpha * v_assist
    v_assist     the automation's linear twist (path follower for both arms;
                 the object-frame arm adds the bounded object feedforward)
    human_active 1.0 while the operator is commanding motion, else 0.0
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

FIELDS = (
    ('x_ref', 3),
    ('x_user', 3),
    ('x_near', 3),
    ('sigma_near', 3),
    ('v_user', 3),
    ('v_blend', 3),
    ('v_assist', 3),
    ('human_active', 1),
)
SIZE = sum(width for _, width in FIELDS)


def topic(arm: str) -> str:
    return f'/arbitrator/{arm}/reference_debug'


def pack(**values) -> list:
    """Flatten keyword vectors into the published float list."""
    out = []
    for name, width in FIELDS:
        v = np.atleast_1d(np.asarray(values[name], dtype=float))
        if v.shape != (width,):
            raise ValueError(f"{name}: expected {width} values, got {v.shape}")
        out.extend(float(x) for x in v)
    return out


def unpack(data: Sequence[float]) -> Dict[str, np.ndarray]:
    """Inverse of :func:`pack`; scalars come back as 1-element arrays."""
    if len(data) < SIZE:
        raise ValueError(f"reference_debug needs {SIZE} floats, got {len(data)}")
    out, i = {}, 0
    for name, width in FIELDS:
        out[name] = np.asarray(data[i:i + width], dtype=float)
        i += width
    return out
