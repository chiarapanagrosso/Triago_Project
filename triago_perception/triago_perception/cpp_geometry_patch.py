"""Generate corrected tabletop-perception C++ source during CMake configure.

The legacy node used PCA as an object-yaw estimator. PCA measures the sampling
spread of the visible points, not the directions of physical object edges. For a
square box seen from one camera this produces a repeatable diagonal yaw bias.

This transformation keeps one authoritative OBB and applies four source-level
corrections before the C++ node is compiled:

* use a top-band convex hull and minimum-area rectangle for strongly rectangular
  object footprints;
* retain PCA as a fallback for circular, irregular, sparse, or degenerate clouds;
* keep orientation and dimensions as one coherent tuple, including equivalent
  90-degree rectangle representations;
* use full denoised-cluster extents and never smooth the box below the current
  observation.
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
    """Return C++ source with hybrid edge-aligned object OBB estimation."""

    # The generated implementation uses numeric_limits for robust min/max setup.
    source = _replace_once(
        source,
        r"#include <iterator>\n",
        "#include <iterator>\n#include <limits>\n",
        "numeric limits include",
    )

    # Expose the hybrid-estimator gates as normal ROS parameters. The rectangle
    # branch is intentionally selective: cylinders and irregular clouds remain on
    # the old PCA fallback rather than being forced into an arbitrary rectangle yaw.
    source = _replace_once(
        source,
        r"(        cluster_max_points_ = this->declare_parameter<int>\(\"clustering\.max_points\", 100000\);\n)",
        r'''\1
        // Hybrid object-footprint orientation. A minimum-area rectangle is used
        // only when the upper footprint is sufficiently rectangular; otherwise
        // the original PCA estimator remains the fallback.
        object_obb_top_band_fraction_ = this->declare_parameter<double>(
            "objects.obb.top_band_fraction", 0.20);
        object_obb_min_rectangle_points_ = this->declare_parameter<int>(
            "objects.obb.min_rectangle_points", 20);
        object_obb_min_rectangularity_ = this->declare_parameter<double>(
            "objects.obb.min_rectangularity", 0.86);
''',
        "hybrid OBB parameters",
    )

    source = _replace_once(
        source,
        r"(    int cluster_max_points_ = 100000;\n)",
        r'''\1
    // Hybrid object-footprint orientation. Strongly rectangular upper hulls use
    // their minimum-area rectangle; all other clusters retain the PCA fallback.
    double object_obb_top_band_fraction_ = 0.20;
    int object_obb_min_rectangle_points_ = 20;
    double object_obb_min_rectangularity_ = 0.86;
''',
        "hybrid OBB member variables",
    )

    # Replace the PCA-only observation geometry with a hybrid estimator. The upper
    # band suppresses the point-density bias from camera-facing vertical surfaces.
    # Hull rectangularity cleanly separates the observed boxes (~0.88-0.95) from
    # the observed cylinders (~0.78-0.81) in this scene.
    observation_pattern = (
        r"            // Compute Z-Aligned PCA \(2D\)\n.*?"
        r"            Eigen::Quaternionf obb_orientation\(eigenVectorsPCA\);"
    )
    observation_replacement = r'''            // Hybrid Z-aligned object OBB.
            //
            // PCA is retained as a fallback, but it is not a reliable edge-yaw
            // estimator for a square object under partial single-camera visibility:
            // it follows point-density covariance and can therefore point diagonally.
            // A strongly rectangular top-band hull instead exposes the physical box
            // edges directly.
            Eigen::Vector4f centroid_3d;
            pcl::compute3DCentroid(*cluster, centroid_3d);

            float cluster_min_z = std::numeric_limits<float>::infinity();
            float cluster_max_z = -std::numeric_limits<float>::infinity();
            for (const auto& point : cluster->points) {
                cluster_min_z = std::min(cluster_min_z, point.z);
                cluster_max_z = std::max(cluster_max_z, point.z);
            }
            const float cluster_height = std::max(1e-6f, cluster_max_z - cluster_min_z);
            const float top_cut = cluster_max_z
                - static_cast<float>(object_obb_top_band_fraction_) * cluster_height;

            std::vector<Eigen::Vector2f> full_xy;
            std::vector<Eigen::Vector2f> top_xy;
            full_xy.reserve(cluster->points.size());
            top_xy.reserve(cluster->points.size());
            for (const auto& point : cluster->points) {
                const Eigen::Vector2f xy(point.x, point.y);
                full_xy.push_back(xy);
                if (point.z >= top_cut) {
                    top_xy.push_back(xy);
                }
            }

            // Prefer the upper band when it contains enough samples. If the top is
            // occluded or sparse, use all XY points and retain the same safe fallback.
            std::vector<Eigen::Vector2f> orientation_xy =
                (static_cast<int>(top_xy.size()) >= object_obb_min_rectangle_points_)
                    ? top_xy : full_xy;

            std::sort(
                orientation_xy.begin(), orientation_xy.end(),
                [](const Eigen::Vector2f& first, const Eigen::Vector2f& second) {
                    if (first.x() != second.x()) return first.x() < second.x();
                    return first.y() < second.y();
                });
            orientation_xy.erase(
                std::unique(
                    orientation_xy.begin(), orientation_xy.end(),
                    [](const Eigen::Vector2f& first, const Eigen::Vector2f& second) {
                        return (first - second).squaredNorm() < 1e-12f;
                    }),
                orientation_xy.end());

            auto cross_2d = [](const Eigen::Vector2f& origin,
                               const Eigen::Vector2f& first,
                               const Eigen::Vector2f& second) {
                const Eigen::Vector2f a = first - origin;
                const Eigen::Vector2f b = second - origin;
                return a.x() * b.y() - a.y() * b.x();
            };

            std::vector<Eigen::Vector2f> hull;
            if (orientation_xy.size() >= 3) {
                std::vector<Eigen::Vector2f> lower;
                std::vector<Eigen::Vector2f> upper;
                lower.reserve(orientation_xy.size());
                upper.reserve(orientation_xy.size());

                for (const auto& point : orientation_xy) {
                    while (lower.size() >= 2
                           && cross_2d(lower[lower.size() - 2], lower.back(), point) <= 1e-9f) {
                        lower.pop_back();
                    }
                    lower.push_back(point);
                }
                for (auto it = orientation_xy.rbegin(); it != orientation_xy.rend(); ++it) {
                    while (upper.size() >= 2
                           && cross_2d(upper[upper.size() - 2], upper.back(), *it) <= 1e-9f) {
                        upper.pop_back();
                    }
                    upper.push_back(*it);
                }

                hull = lower;
                if (!hull.empty()) hull.pop_back();
                if (!upper.empty()) upper.pop_back();
                hull.insert(hull.end(), upper.begin(), upper.end());
            }

            float hull_area_twice = 0.0f;
            for (size_t index = 0; index < hull.size(); ++index) {
                const auto& first = hull[index];
                const auto& second = hull[(index + 1) % hull.size()];
                hull_area_twice += first.x() * second.y() - first.y() * second.x();
            }
            const float hull_area = 0.5f * std::abs(hull_area_twice);

            float best_rectangle_area = std::numeric_limits<float>::infinity();
            Eigen::Vector2f best_u = Eigen::Vector2f::UnitX();
            Eigen::Vector2f best_v = Eigen::Vector2f::UnitY();
            float best_extent_u = 0.0f;
            float best_extent_v = 0.0f;

            for (size_t index = 0; index < hull.size(); ++index) {
                const Eigen::Vector2f edge =
                    hull[(index + 1) % hull.size()] - hull[index];
                const float edge_norm = edge.norm();
                if (edge_norm <= 1e-9f) continue;

                const Eigen::Vector2f axis_u = edge / edge_norm;
                const Eigen::Vector2f axis_v(-axis_u.y(), axis_u.x());
                float min_u = std::numeric_limits<float>::infinity();
                float max_u = -std::numeric_limits<float>::infinity();
                float min_v = std::numeric_limits<float>::infinity();
                float max_v = -std::numeric_limits<float>::infinity();
                for (const auto& point : orientation_xy) {
                    const float projected_u = point.dot(axis_u);
                    const float projected_v = point.dot(axis_v);
                    min_u = std::min(min_u, projected_u);
                    max_u = std::max(max_u, projected_u);
                    min_v = std::min(min_v, projected_v);
                    max_v = std::max(max_v, projected_v);
                }
                const float extent_u = max_u - min_u;
                const float extent_v = max_v - min_v;
                const float area = extent_u * extent_v;
                if (area < best_rectangle_area) {
                    best_rectangle_area = area;
                    best_u = axis_u;
                    best_v = axis_v;
                    best_extent_u = extent_u;
                    best_extent_v = extent_v;
                }
            }

            const float rectangle_rectangularity =
                (std::isfinite(best_rectangle_area) && best_rectangle_area > 1e-9f)
                    ? std::clamp(hull_area / best_rectangle_area, 0.0f, 1.0f)
                    : 0.0f;
            const bool use_minimum_area_rectangle =
                static_cast<int>(orientation_xy.size()) >= object_obb_min_rectangle_points_
                && hull.size() >= 3
                && rectangle_rectangularity
                    >= static_cast<float>(object_obb_min_rectangularity_);

            Eigen::Matrix3f obb_axes = Eigen::Matrix3f::Identity();
            Eigen::Vector3f dimensions = Eigen::Vector3f::Zero();
            Eigen::Vector3f obb_position = centroid_3d.head<3>();

            if (use_minimum_area_rectangle) {
                // Make the longer rectangle edge local X. Swapping rectangle axes is
                // accompanied by the corresponding right-handed orientation change.
                Eigen::Vector2f axis_x = best_u;
                Eigen::Vector2f axis_y = best_v;
                if (best_extent_u < best_extent_v) {
                    axis_x = best_v;
                    axis_y = -best_u;
                }

                float min_x = std::numeric_limits<float>::infinity();
                float max_x = -std::numeric_limits<float>::infinity();
                float min_y = std::numeric_limits<float>::infinity();
                float max_y = -std::numeric_limits<float>::infinity();
                for (const auto& point : full_xy) {
                    const float projected_x = point.dot(axis_x);
                    const float projected_y = point.dot(axis_y);
                    min_x = std::min(min_x, projected_x);
                    max_x = std::max(max_x, projected_x);
                    min_y = std::min(min_y, projected_y);
                    max_y = std::max(max_y, projected_y);
                }

                const float center_x = 0.5f * (min_x + max_x);
                const float center_y = 0.5f * (min_y + max_y);
                const Eigen::Vector2f center_xy = axis_x * center_x + axis_y * center_y;
                obb_position = Eigen::Vector3f(
                    center_xy.x(), center_xy.y(), 0.5f * (cluster_min_z + cluster_max_z));
                dimensions = Eigen::Vector3f(
                    max_x - min_x,
                    max_y - min_y,
                    cluster_max_z - cluster_min_z);
                obb_axes.col(0) = Eigen::Vector3f(axis_x.x(), axis_x.y(), 0.0f);
                obb_axes.col(1) = Eigen::Vector3f(axis_y.x(), axis_y.y(), 0.0f);
                obb_axes.col(2) = Eigen::Vector3f::UnitZ();
            } else {
                // PCA fallback for cylinders, irregular footprints and degenerate
                // hulls. Full denoised-cluster extents are used, never percentiles.
                pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_2d(
                    new pcl::PointCloud<pcl::PointXYZ>);
                *cloud_2d = *cluster;
                for (auto& point : cloud_2d->points) point.z = 0.0f;

                Eigen::Vector4f centroid_2d;
                pcl::compute3DCentroid(*cloud_2d, centroid_2d);
                Eigen::Matrix3f covariance_3d;
                pcl::computeCovarianceMatrixNormalized(
                    *cloud_2d, centroid_2d, covariance_3d);
                const Eigen::Matrix2f covariance_2d = covariance_3d.block<2, 2>(0, 0);
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> eigen_solver(
                    covariance_2d, Eigen::ComputeEigenvectors);
                const Eigen::Matrix2f eigenvectors_2d = eigen_solver.eigenvectors();

                obb_axes.block<2, 2>(0, 0) = eigenvectors_2d;
                obb_axes.col(1) = obb_axes.col(2).cross(obb_axes.col(0)).normalized();

                Eigen::Matrix4f projection = Eigen::Matrix4f::Identity();
                projection.block<3, 3>(0, 0) = obb_axes.transpose();
                projection.block<3, 1>(0, 3) =
                    -projection.block<3, 3>(0, 0) * centroid_3d.head<3>();
                pcl::PointCloud<pcl::PointXYZ> projected;
                pcl::transformPointCloud(*cluster, projected, projection);

                pcl::PointXYZ min_point;
                pcl::PointXYZ max_point;
                pcl::getMinMax3D(projected, min_point, max_point);
                dimensions = Eigen::Vector3f(
                    max_point.x - min_point.x,
                    max_point.y - min_point.y,
                    max_point.z - min_point.z);
                const Eigen::Vector3f local_center(
                    0.5f * (min_point.x + max_point.x),
                    0.5f * (min_point.y + max_point.y),
                    0.5f * (min_point.z + max_point.z));
                obb_position = obb_axes * local_center + centroid_3d.head<3>();

                // Eigen returns ascending eigenvalues, so local X normally starts
                // as the short axis. Reorder axes and dimensions as one tuple.
                if (dimensions.x() < dimensions.y()) {
                    std::swap(dimensions.x(), dimensions.y());
                    const Eigen::Vector3f old_x_axis = obb_axes.col(0);
                    obb_axes.col(0) = obb_axes.col(1);
                    obb_axes.col(1) = -old_x_axis;
                }
            }

            Eigen::Quaternionf obb_orientation(obb_axes);
            obb_orientation.normalize();
            RCLCPP_DEBUG(
                this->get_logger(),
                "Object OBB estimator=%s top_points=%zu hull_points=%zu rectangularity=%.3f dims=[%.3f %.3f %.3f]",
                use_minimum_area_rectangle ? "minimum_area_rectangle" : "pca_fallback",
                top_xy.size(), hull.size(), rectangle_rectangularity,
                dimensions.x(), dimensions.y(), dimensions.z());'''
    source = _replace_once(
        source,
        observation_pattern,
        observation_replacement,
        "hybrid rectangle/PCA observation geometry",
    )

    # Select among the four physically equivalent rectangle-axis representations
    # using the previous track orientation. Dimensions are swapped together with
    # 90-degree axis variants, so the single OBB tuple remains coherent.
    tracking_pattern = (
        r"            // --- EMA-filtered dimensions \(Section 11, replaces grow-only\)\. ---.*?"
        r"            // --- Lifecycle update ---"
    )
    tracking_replacement = r'''            // --- Coherent temporal orientation/dimension update. ---
            Eigen::Matrix3f observed_axes = obs.orientation.normalized().toRotationMatrix();
            struct EquivalentObb {
                Eigen::Quaternionf orientation;
                Eigen::Vector3f dimensions;
            };
            std::array<EquivalentObb, 4> equivalent_obbs;

            equivalent_obbs[0] = {Eigen::Quaternionf(observed_axes), obs.dimensions};

            Eigen::Matrix3f axes_180 = observed_axes;
            axes_180.col(0) = -observed_axes.col(0);
            axes_180.col(1) = -observed_axes.col(1);
            equivalent_obbs[1] = {Eigen::Quaternionf(axes_180), obs.dimensions};

            Eigen::Matrix3f axes_90 = observed_axes;
            axes_90.col(0) = observed_axes.col(1);
            axes_90.col(1) = -observed_axes.col(0);
            equivalent_obbs[2] = {
                Eigen::Quaternionf(axes_90),
                Eigen::Vector3f(obs.dimensions.y(), obs.dimensions.x(), obs.dimensions.z())};

            Eigen::Matrix3f axes_270 = observed_axes;
            axes_270.col(0) = -observed_axes.col(1);
            axes_270.col(1) = observed_axes.col(0);
            equivalent_obbs[3] = {
                Eigen::Quaternionf(axes_270),
                Eigen::Vector3f(obs.dimensions.y(), obs.dimensions.x(), obs.dimensions.z())};

            size_t selected_variant = 0;
            float best_alignment = -1.0f;
            for (size_t index = 0; index < equivalent_obbs.size(); ++index) {
                equivalent_obbs[index].orientation.normalize();
                const float alignment = std::abs(
                    equivalent_obbs[index].orientation.coeffs().dot(
                        trk.orientation.coeffs()));
                if (alignment > best_alignment) {
                    best_alignment = alignment;
                    selected_variant = index;
                }
            }

            Eigen::Quaternionf q_new = equivalent_obbs[selected_variant].orientation;
            Eigen::Vector3f observed_dimensions =
                equivalent_obbs[selected_variant].dimensions;
            if (q_new.coeffs().dot(trk.orientation.coeffs()) < 0.0f) {
                q_new.coeffs() = -q_new.coeffs();
            }

            const float observed_length =
                std::max(observed_dimensions.x(), observed_dimensions.y());
            const float observed_width =
                std::min(observed_dimensions.x(), observed_dimensions.y());
            trk.yaw_observable =
                (observed_length > 1e-6f)
                && (std::abs(observed_length - observed_width) / observed_length
                    > orientation_degeneracy_threshold_);
            if (trk.yaw_observable) {
                trk.orientation = q_new;
            }

            const Eigen::Vector3f previous_dimensions = trk.dimensions;
            const Eigen::Vector3f ema_dimensions =
                dimension_alpha_ * observed_dimensions
                + (1.0f - dimension_alpha_) * previous_dimensions;
            // Growth is immediate, so the only published OBB always contains the
            // current observation. Shrinkage remains filtered to suppress jitter.
            trk.dimensions = ema_dimensions.cwiseMax(observed_dimensions);

            const Eigen::Vector3f dim_err = observed_dimensions - previous_dimensions;
            trk.dimensions_variance =
                dimension_alpha_ * dim_err.cwiseAbs2()
                + (1.0f - dimension_alpha_) * trk.dimensions_variance;

            // --- Lifecycle update ---'''
    source = _replace_once(
        source,
        tracking_pattern,
        tracking_replacement,
        "coherent equivalent-orientation tracking",
    )

    # EquivalentObb uses std::array.
    source = _replace_once(
        source,
        r"#include <algorithm>\n",
        "#include <algorithm>\n#include <array>\n",
        "array include",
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
