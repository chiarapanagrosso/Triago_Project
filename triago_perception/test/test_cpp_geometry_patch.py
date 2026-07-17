"""Regression tests for the source-level tabletop object OBB correction."""

from pathlib import Path

from triago_perception.cpp_geometry_patch import patch_tabletop_source


def _source_text() -> str:
    return (
        Path(__file__).resolve().parents[1]
        / "src"
        / "tabletop_perception_node.cpp"
    ).read_text(encoding="utf-8")


def test_patch_replaces_pca_only_geometry_with_hybrid_estimator():
    corrected = patch_tabletop_source(_source_text())

    # The generated source has a selective edge-aligned estimator, not a global
    # replacement that would force circular objects into arbitrary rectangle yaw.
    assert "Hybrid Z-aligned object OBB" in corrected
    assert "use_minimum_area_rectangle" in corrected
    assert "minimum_area_rectangle" in corrected
    assert "pca_fallback" in corrected
    assert "rectangle_rectangularity" in corrected

    # Parameters make the box/cylinder discrimination explicit and tunable.
    assert '"objects.obb.top_band_fraction", 0.20' in corrected
    assert '"objects.obb.min_rectangle_points", 20' in corrected
    assert '"objects.obb.min_rectangularity", 0.86' in corrected

    # The old PCA-only observation block is removed exactly once.
    assert "// Compute Z-Aligned PCA (2D)" not in corrected
    assert corrected.count("Hybrid Z-aligned object OBB") == 1


def test_patch_preserves_one_coherent_authoritative_obb():
    corrected = patch_tabletop_source(_source_text())

    # Four physically equivalent rectangle-axis representations are considered.
    # The 90-degree variants swap dimensions at the same time as the axes.
    assert "std::array<EquivalentObb, 4>" in corrected
    assert "axes_90.col(0) = observed_axes.col(1)" in corrected
    assert "Eigen::Vector3f(obs.dimensions.y(), obs.dimensions.x()" in corrected
    assert "selected_variant" in corrected

    # The old tracking-stage independent axis swap is gone.
    assert "Sort horizontal axes by corresponding dimensions" not in corrected

    # Full denoised-cluster extents replace percentile underfitting, and growth
    # cannot be smoothed below the current observation.
    assert "kObbTrimPercentile" not in corrected
    assert "pcl::getMinMax3D(projected" in corrected
    assert "ema_dimensions.cwiseMax(observed_dimensions)" in corrected


def test_patch_keeps_circular_and_degenerate_fallback():
    corrected = patch_tabletop_source(_source_text())

    assert "PCA fallback for cylinders, irregular footprints and degenerate" in corrected
    assert "hull.size() >= 3" in corrected
    assert ">= static_cast<float>(object_obb_min_rectangularity_)" in corrected
    assert "top_xy.size()) >= object_obb_min_rectangle_points_" in corrected


def test_patch_preserves_active_observation_integration_gate():
    corrected = patch_tabletop_source(_source_text())

    assert '"active_observation.integration_enabled_topic"' in corrected
    assert '"active_observation.integration_gate_lease_s"' in corrected
    assert "if (!integration_enabled_)" in corrected
    assert "integration gate lease expired" in corrected


def test_tracker_filters_real_depth_position_jitter():
    corrected = patch_tabletop_source(_source_text())

    assert '"tracking.position_ema_alpha", 0.3' in corrected
    assert "trk.position = position_alpha_ * obs.position" in corrected


def test_patch_is_fail_fast_instead_of_silently_drifting():
    source = _source_text().replace(
        "// Compute Z-Aligned PCA (2D)",
        "// deliberately changed source marker",
        1,
    )

    try:
        patch_tabletop_source(source)
    except RuntimeError as error:
        assert "hybrid rectangle/PCA observation geometry" in str(error)
    else:
        raise AssertionError("patch must fail when the expected source contract changes")
