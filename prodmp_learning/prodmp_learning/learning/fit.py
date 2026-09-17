"""The config-switch entry point for weight fitting (Step 6), mirroring
alignment.py's `align` dispatcher: `fit_position` and `fit_forcing` produce
the same kind of thing -- one weight+goal vector per degree of freedom,
stacked DoF-major -- used identically everywhere downstream, differing only
in how they are found from a demonstration.
"""
from . import fit_forcing, fit_position


def fit_demo(demo, basis, reference, method="position", **kwargs):
    if method == "position":
        return fit_position.fit_demo(demo, basis, reference, **kwargs)
    if method == "forcing":
        return fit_forcing.fit_demo(demo, basis, reference, **kwargs)
    raise ValueError(f"unknown fit method {method!r}; use 'position' or 'forcing'")
