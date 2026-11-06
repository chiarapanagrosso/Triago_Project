"""Stage 6: the offline extraction command. Demonstrations in, one saved
model file out -- Steps 1-8 of the pipeline, end to end.

All four (alignment x fitting) combinations remain selectable, not yet
narrowed to one (Chiara, 15 Sep): pass --align and --fit to choose.

Usage:
    ros2 run prodmp_processing extract_model --align normalization --fit position \\
        --demos <directory> --out model.npz
or, without a ROS environment sourced:
    python3 -m prodmp_processing.tools.extract_model --align dba --fit forcing \\
        --demos <directory> --out model.npz
"""
import argparse

import numpy as np

from prodmp_processing.core.position_basis import PositionBasis
from prodmp_processing.learning.demos import load_demonstrations
from prodmp_processing.learning.preprocess import resample_uniform, trim_to_motion
from prodmp_processing.learning.orientation import reference_orientation
from prodmp_processing.learning.distribution import learn
from prodmp_processing.learning.orientation import to_rotation_vectors
from prodmp_processing.learning import model_io, fit_position

ALPHA, ALPHA_X, N_BASIS = 25.0, 3.0, 25


def extract(demos_dir, align_method, fit_method, out_path, ridge=fit_position.DEFAULT_RIDGE,
            shrinkage=1e-6, n_points=400):
    """Runs the full offline pipeline (Steps 1-7) and saves the result
    (Step 8). Returns (mu, sigma, mean_demo) for callers that also want to
    validate or plot the result without re-reading the file.
    """
    raw = load_demonstrations(demos_dir)
    cleaned = [trim_to_motion(resample_uniform(d, dt=0.01)) for d in raw]
    reference = reference_orientation(cleaned)
    basis = PositionBasis(1.0, ALPHA, ALPHA_X, N_BASIS, t_end=1.0, points_per_tau=2000)

    fit_kwargs = dict(ridge=ridge) if fit_method == "position" else {}
    mu, sigma, mean_demo, per_demo, trajectories = learn(
        cleaned, basis, align_method=align_method, fit_method=fit_method,
        shrinkage=shrinkage, n_points=n_points, fit_kwargs=fit_kwargs)
    mean_duration = float(mean_demo.t[-1] - mean_demo.t[0])
    y0_d = np.concatenate([mean_demo.position[0], to_rotation_vectors(mean_demo.orientation, reference)[0]])

    model_io.save_model(
        out_path, mu, sigma, reference, mean_duration, ALPHA, ALPHA_X, N_BASIS,
        align_method, fit_method, [d.source for d in raw], y0_d,
        ridge=ridge if fit_method == "position" else None,
        shrinkage=shrinkage)
    return mu, sigma, mean_demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--align", choices=["normalization", "dba"], required=True)
    parser.add_argument("--fit", choices=["position", "forcing"], required=True)
    parser.add_argument("--demos", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--ridge", type=float, default=fit_position.DEFAULT_RIDGE, help="position route only")
    parser.add_argument("--shrinkage", type=float, default=1e-6)
    args = parser.parse_args()
    extract(args.demos, args.align, args.fit, args.out, ridge=args.ridge, shrinkage=args.shrinkage)
    print(f"Saved model ({args.align} / {args.fit}) to {args.out}")


if __name__ == "__main__":
    main()
