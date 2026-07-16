"""Generate corrected tabletop-perception C++ source during CMake configure.

The legacy C++ tracker breaks the OBB contract by rotating PCA axes without
swapping the corresponding dimensions, trimming legitimate boundary points,
and smoothing dimensions below the current observation. This transformation
fixes those operations before the node is compiled, leaving one authoritative
OBB for perception, RViz and collision avoidance.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def _replace_once(text: str, pattern: str, replacement: str, label: str) -> str:
    updated, count = re.subn(pattern, replacement, text, count=1, flags=re.DOTALL)
    if count != 1:
        raise RuntimeError(
            f"Could not apply {label}: expected exactly one source match, found {count}"
        )
    return updated


def patch_tabletop_source(source: str) -> str:
    """Return C++ source with coherent object OBB estimation and tracking."""

    extent_pattern = (
        r"            // Percentile-trimmed extents \(Section 8\.1\)\n"
        r"            std::vector<float> xs, ys, zs;.*?"
        r"            float min_z = percentile\(zs, kObbTrimPercentile\), "
        r"max_z = percentile\(zs, 100\.0f - kObbTrimPercentile\);"
    )
    source = _replace_once(
        source,
        extent_pattern,
        """            // Full observed extents. The cloud has already passed voxel and
            // statistical-outlier filtering; trimming valid boundary samples made
            // the published OBB smaller than its own cluster.
            std::vector<float> xs, ys, zs;
            xs.reserve(cloudPointsProjected->points.size());
            ys.reserve(cloudPointsProjected->points.size());
            zs.reserve(cloudPointsProjected->points.size());
            for (const auto& pp : cloudPointsProjected->points) {
                xs.push_back(pp.x); ys.push_back(pp.y); zs.push_back(pp.z);
            }
            const auto [min_x_it, max_x_it] = std::minmax_element(xs.begin(), xs.end());
            const auto [min_y_it, max_y_it] = std::minmax_element(ys.begin(), ys.end());
            const auto [min_z_it, max_z_it] = std::minmax_element(zs.begin(), zs.end());
            const float min_x = *min_x_it, max_x = *max_x_it;
            const float min_y = *min_y_it, max_y = *max_y_it;
            const float min_z = *min_z_it, max_z = *max_z_it;""",
        "full object extents",
    )

    source = _replace_once(
        source,
        r"            Eigen::Quaternionf obb_orientation\(eigenVectorsPCA\);",
        """            Eigen::Quaternionf obb_orientation(eigenVectorsPCA);

            // Orientation and dimensions are one tuple. Eigen returns the 2-D
            // eigenvectors in ascending-eigenvalue order, so local X normally
            // starts as the short axis. If axes are reordered, dimensions must
            // be reordered in the same operation.
            if (dimensions.x() < dimensions.y()) {
                const float old_x_dimension = dimensions.x();
                dimensions.x() = dimensions.y();
                dimensions.y() = old_x_dimension;

                Eigen::Matrix3f ordered_axes = obb_orientation.toRotationMatrix();
                const Eigen::Vector3f old_x_axis = ordered_axes.col(0);
                ordered_axes.col(0) = ordered_axes.col(1);
                ordered_axes.col(1) = -old_x_axis;
                obb_orientation = Eigen::Quaternionf(ordered_axes);
            }
            obb_orientation.normalize();""",
        "observation axis/dimension normalization",
    )

    tracking_pattern = (
        r"            // --- EMA-filtered dimensions \(Section 11, replaces grow-only\)\. ---.*?"
        r"            // --- Lifecycle update ---"
    )
    source = _replace_once(
        source,
        tracking_pattern,
        """            // --- Coherent orientation/dimension update. ---
            // The observation was normalized as a single pose/dimension tuple.
            // Never rotate axes independently from the associated dimensions.
            Eigen::Quaternionf q_new = obs.orientation.normalized();
            if (q_new.coeffs().dot(trk.orientation.coeffs()) < 0.0f) {
                q_new.coeffs() = -q_new.coeffs();
            }

            const float observed_length = std::max(obs.dimensions.x(), obs.dimensions.y());
            const float observed_width = std::min(obs.dimensions.x(), obs.dimensions.y());
            trk.yaw_observable =
                (observed_length > 1e-6f)
                && (std::abs(observed_length - observed_width) / observed_length
                    > orientation_degeneracy_threshold_);
            if (trk.yaw_observable) {
                trk.orientation = q_new;
            }

            const Eigen::Vector3f previous_dimensions = trk.dimensions;
            const Eigen::Vector3f ema_dimensions =
                dimension_alpha_ * obs.dimensions
                + (1.0f - dimension_alpha_) * previous_dimensions;
            // Immediate growth guarantees that the only published box contains
            // the current cluster. Shrinkage remains filtered to suppress jitter.
            trk.dimensions = ema_dimensions.cwiseMax(obs.dimensions);

            const Eigen::Vector3f dim_err = obs.dimensions - previous_dimensions;
            trk.dimensions_variance =
                dimension_alpha_ * dim_err.cwiseAbs2()
                + (1.0f - dimension_alpha_) * trk.dimensions_variance;

            // --- Lifecycle update ---""",
        "coherent tracked geometry update",
    )

    return source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    corrected = patch_tabletop_source(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(corrected, encoding="utf-8")


if __name__ == "__main__":
    main()
