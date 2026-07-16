"""Regression tests for the source-level tabletop object OBB correction."""

from pathlib import Path

from triago_perception.cpp_geometry_patch import patch_tabletop_source


def _source_text() -> str:
    return (
        Path(__file__).resolve().parents[1]
        / "src"
        / "tabletop_perception_node.cpp"
    ).read_text(encoding="utf-8")


def test_patch_applies_all_three_geometry_corrections_once():
    corrected = patch_tabletop_source(_source_text())

    # Legitimate cluster boundary points are no longer discarded.
    assert "kObbTrimPercentile" not in corrected
    assert corrected.count("std::minmax_element(xs.begin(), xs.end())") == 1

    # Long-axis normalization swaps dimensions and axes as one tuple.
    assert corrected.count("old_x_dimension") == 1
    assert corrected.count("ordered_axes.col(0) = ordered_axes.col(1)") == 1

    # The old tracking-stage independent axis swap is gone.
    assert "Sort horizontal axes by corresponding dimensions" not in corrected
    assert corrected.count("never rotate axes independently") == 0
    assert corrected.count("Never rotate axes independently") == 1

    # The single tracked box cannot be smoothed below the current observation.
    assert corrected.count("ema_dimensions.cwiseMax(obs.dimensions)") == 1


def test_patch_is_fail_fast_instead_of_silently_drifting():
    source = _source_text().replace(
        "// Percentile-trimmed extents (Section 8.1)",
        "// deliberately changed source marker",
        1,
    )

    try:
        patch_tabletop_source(source)
    except RuntimeError as error:
        assert "full object extents" in str(error)
    else:
        raise AssertionError("patch must fail when the expected source contract changes")
