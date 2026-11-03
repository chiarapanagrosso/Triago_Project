// test_guidance_renderer_invariants.cpp
//
// gtest test protecting the core cross-cutting invariant of the whole
// refactor, exercised directly against the REAL production headers: W_guide
// must be completely independent of the executed QP reference used by
// W_sync. This is what makes W_guide^CFx == W_guide^CFBx possible (CFx and CFBx
// differ only in the executed reference fed to W_sync; the guidance
// component never sees it at all).
//
// Per the "Completion, Upstream Contract, and Vector-Field Guidance
// Handoff" document, Section 4.1.2 ("Renderer invariant: changing the
// executed QP reference must not alter W_guide") and Section 8.2
// ("Renderer-independent invariants").
//
// Covers BOTH renderers: the IMPEDANCE renderer (GuidanceImpedanceFeedback)
// and the vector_field renderer (GuidanceVecFieldFeedback, the tube strategy,
// fed with the raw operator state and the path geometry). The invariant holds
// structurally the same way: GuidanceVecFieldInput (the sole input to
// GuidanceVecFieldFeedback::compute()) has no field representing the
// executed QP reference at all.
//
// SANDBOX NOTE: see test_first_order_filter.cpp's header comment -- this
// file was sanity-compiled/run in this session against a local,
// non-committed Eigen3 + gtest shim (see CONTEXT.md).

#include "haption_force_manager/components/guidance_impedance_feedback.hpp"
#include "haption_force_manager/components/guidance_vec_field_feedback.hpp"
#include "haption_force_manager/components/sync_feedback_component.hpp"
#include "haption_force_manager/model/haptic_types.hpp"

#include <gtest/gtest.h>

#include <Eigen/Geometry>

namespace haption_force_manager {
namespace {

TEST(GuidanceRendererInvariants, ImpedanceGuidanceIgnoresExecutedReference) {
    // Structural fact, verified by construction: GuidanceInput (the sole
    // input type to GuidanceImpedanceFeedback::compute()) has no field
    // representing the executed QP reference at all -- there is nothing to
    // change. We prove this at runtime by computing W_sync for two DIFFERENT
    // executed references (simulating "human-only" vs. "blended" B) while
    // holding all W_guide-relevant inputs fixed, and checking W_guide is
    // bit-for-bit identical -- this is exactly the CFx-vs-CFBx scenario.
    GuidanceFeedbackConfig guidance_config;
    guidance_config.linear_stiffness = 25.0;
    guidance_config.lpf_alpha = 1.0;  // isolate the law from filter history
    GuidanceImpedanceFeedback guidance_component(guidance_config);

    SyncFeedbackConfig sync_config;
    SyncFeedbackComponent sync_component(sync_config);

    CartesianState actual;
    actual.position = Eigen::Vector3d(0.1, 0.2, 0.3);

    GuidanceInput guidance_input;
    guidance_input.target.position = Eigen::Vector3d(1.0, 0.0, 0.0);
    guidance_input.operator_state.position = Eigen::Vector3d(0.2, 0.1, 0.0);

    // "CFx": executed reference == human-only reference.
    CartesianState executed_reference_cf;
    executed_reference_cf.position = guidance_input.operator_state.position;

    // "CFBx": executed reference == some arbitrary blended reference, clearly
    // different from the CFx case.
    CartesianState executed_reference_cfb;
    executed_reference_cfb.position = Eigen::Vector3d(9.0, -9.0, 4.0);

    const Wrench6d sync_cf = sync_component.compute(executed_reference_cf, actual);
    const Wrench6d guidance_cf = guidance_component.compute(guidance_input);

    const Wrench6d sync_cfb = sync_component.compute(executed_reference_cfb, actual);
    const Wrench6d guidance_cfb = guidance_component.compute(guidance_input);

    // W_sync is (in general) different between the two, because the executed
    // reference differs -- this is expected and correct (B affects W_sync).
    EXPECT_NE(sync_cf.force.x(), sync_cfb.force.x());

    // W_guide (the CORE INVARIANT) must be IDENTICAL: same operator/guidance
    // inputs, regardless of what the executed reference was.
    EXPECT_DOUBLE_EQ(guidance_cf.force.x(), guidance_cfb.force.x());
    EXPECT_DOUBLE_EQ(guidance_cf.force.y(), guidance_cfb.force.y());
    EXPECT_DOUBLE_EQ(guidance_cf.force.z(), guidance_cfb.force.z());
}

TEST(GuidanceRendererInvariants, ComposedTotalChangesOnlyThroughSyncWhenReferenceChanges) {
    // End-to-end version of the same invariant at the composition level:
    // W_external = W_sync + W_guide. If only the executed reference changes,
    // the DIFFERENCE between two composed totals must equal EXACTLY the
    // difference between the two W_sync outputs (W_guide cancels out).
    SyncFeedbackConfig sync_config;
    SyncFeedbackComponent sync_component(sync_config);

    GuidanceFeedbackConfig guidance_config;
    guidance_config.lpf_alpha = 1.0;
    GuidanceImpedanceFeedback guidance_component(guidance_config);

    CartesianState actual;
    actual.position = Eigen::Vector3d(0.05, -0.02, 0.01);

    GuidanceInput guidance_input;
    guidance_input.target.position = Eigen::Vector3d(0.3, 0.3, 0.3);
    guidance_input.operator_state.position = Eigen::Vector3d(0.1, 0.1, 0.1);

    CartesianState reference_a;
    reference_a.position = Eigen::Vector3d(0.0, 0.0, 0.0);
    CartesianState reference_b;
    reference_b.position = Eigen::Vector3d(2.0, -1.0, 0.5);

    Wrench6d total_a = sync_component.compute(reference_a, actual);
    total_a += guidance_component.compute(guidance_input);

    Wrench6d total_b = sync_component.compute(reference_b, actual);
    total_b += guidance_component.compute(guidance_input);

    const Wrench6d sync_a = sync_component.compute(reference_a, actual);
    const Wrench6d sync_b = sync_component.compute(reference_b, actual);

    EXPECT_NEAR(
        (total_a.force - total_b.force).norm(),
        (sync_a.force - sync_b.force).norm(),
        1e-9);
}

// --- vector_field renderer: the SAME invariants, for GuidanceVecFieldFeedback ---

// A raw operator pose well outside a tube around the +x path: nonzero guidance.
GuidanceVecFieldInput TubeInput() {
    GuidanceVecFieldInput input;
    input.operator_state.position = Eigen::Vector3d(0.0, 0.3, 0.1);
    input.geometry.tangent = Eigen::Vector3d(1.0, 0.0, 0.0);
    input.geometry.covariance_linear = 1e-4 * Eigen::Matrix3d::Identity();
    return input;
}

TEST(GuidanceRendererInvariants, VectorFieldGuidanceIgnoresExecutedReference) {
    // Structural fact: GuidanceVecFieldInput (like GuidanceInput) has no
    // field representing the executed QP reference. Proven at runtime the
    // same way as the impedance case above: compute W_sync for two
    // DIFFERENT executed references while holding the field input fixed,
    // and check the vector_field W_guide is bit-for-bit identical.
    GuidanceVecFieldConfig field_config;
    field_config.linear.max_magnitude = 20.0;
    field_config.lpf_alpha = 1.0;
    GuidanceVecFieldFeedback field_component(field_config);

    SyncFeedbackConfig sync_config;
    SyncFeedbackComponent sync_component(sync_config);

    CartesianState actual;
    actual.position = Eigen::Vector3d(0.1, 0.2, 0.3);

    GuidanceVecFieldInput field_input = TubeInput();

    CartesianState executed_reference_cf;
    executed_reference_cf.position = Eigen::Vector3d(0.2, 0.1, 0.0);
    CartesianState executed_reference_cfb;
    executed_reference_cfb.position = Eigen::Vector3d(9.0, -9.0, 4.0);

    const Wrench6d sync_cf = sync_component.compute(executed_reference_cf, actual);
    const Wrench6d guidance_cf = field_component.compute(field_input);

    const Wrench6d sync_cfb = sync_component.compute(executed_reference_cfb, actual);
    const Wrench6d guidance_cfb = field_component.compute(field_input);

    EXPECT_NE(sync_cf.force.x(), sync_cfb.force.x());
    EXPECT_DOUBLE_EQ(guidance_cf.force.x(), guidance_cfb.force.x());
    EXPECT_DOUBLE_EQ(guidance_cf.force.y(), guidance_cfb.force.y());
    EXPECT_DOUBLE_EQ(guidance_cf.force.z(), guidance_cfb.force.z());
}

TEST(GuidanceRendererInvariants, BothRenderersAgreeOnCfEqualsCfbGivenIdenticalFieldInput) {
    // Renderer invariant (handoff Section 7.5): "For a given renderer
    // selection, CFx and CFBx must use exactly the same W_guide computation
    // and the same guidance inputs." Checked here for vector_field with an
    // INDEPENDENT pair of components (as the real composite strategy would
    // have -- it does not reuse component instances across conditions,
    // but each instance's output for identical input is what must match).
    GuidanceVecFieldConfig field_config;
    field_config.linear.max_magnitude = 15.0;
    field_config.lpf_alpha = 1.0;

    GuidanceVecFieldInput field_input = TubeInput();

    GuidanceVecFieldFeedback component_cf(field_config);
    GuidanceVecFieldFeedback component_cfb(field_config);

    const Wrench6d guidance_cf = component_cf.compute(field_input);
    const Wrench6d guidance_cfb = component_cfb.compute(field_input);

    EXPECT_DOUBLE_EQ(guidance_cf.force.x(), guidance_cfb.force.x());
    EXPECT_DOUBLE_EQ(guidance_cf.force.y(), guidance_cfb.force.y());
    EXPECT_DOUBLE_EQ(guidance_cf.force.z(), guidance_cfb.force.z());
}

}  // namespace
}  // namespace haption_force_manager
