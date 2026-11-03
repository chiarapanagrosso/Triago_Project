#ifndef HAPTION_FORCE_MANAGER_STRATEGIES_SYNC_FORCE_FEEDBACK_HPP_
#define HAPTION_FORCE_MANAGER_STRATEGIES_SYNC_FORCE_FEEDBACK_HPP_

// sync_force_feedback.hpp
//
// SyncForceFeedback is the NEW canonical composite strategy for
// all four clutch shared-autonomy experimental conditions (C, CFI, CFV, CB, CFBI, CFBV).
// See CONTEXT.md for the full architecture rationale; this header is the
// direct implementation of handoff Sections 4, 6 (Points 9-19), and the
// reference pseudocode in Section 13.
//
// W_external = W_sync + (guidance_enabled && guidance fresh ? W_guide : 0)
//
// There is exactly ONE modality branch in compute_feedback_parts(): whether
// explicit guidance is enabled AND fresh. There is NO blending_enabled
// branch anywhere in this file -- B is reflected automatically because
// W_sync's executed-reference input (/qp/target_state/<arm>) is whatever the
// arbitrator currently publishes there (human-only or blended); this
// strategy never reads the arbitrator's blend decision directly.
//
//   W_sync reference input  : /qp/target_state/<arm>   (executed QP reference)
//   W_sync actual input     : /qp_debug/ee_real         (actual robot EE)
//   W_guide operator anchor : /teleop/target_state/<arm> (RAW operator target,
//                              NEVER the executed/blended reference -- see
//                              CONTEXT.md invariant 4)
//   W_guide path geometry   : /arbitrator/guidance_geometry/<arm>
//                              (GuidanceGeometry: one path sample + tangent +
//                              covariance, see the msg for which sample)
//
// Fail-safe behavior (handoff Point 15):
//   * stale/missing actual state OR executed reference -> zero external
//     wrench (matches every other strategy's "invalid state -> zero"
//     convention).
//   * stale/missing guidance input (operator anchor or path geometry) ->
//     degrade to sync-only (W_guide is simply not added); NEVER zero all
//     feedback just because guidance is unavailable.
//
// This strategy publishes to virtuose/external_force_cmd (via
// HapticStrategyBase) ONLY. It never publishes directly to
// virtuose/force_cmd -- that remains the sole responsibility of
// force_router_node.cpp.
//
// GUIDANCE RENDERER: W_guide is rendered by one of two components, chosen by
// the `renderer` field of the GuidanceGeometry message -- i.e. by the
// arbitrator's `guidance_renderer` parameter, the single place where the
// choice is made (the arbitrator sends the path sample that renderer needs):
//   RENDERER_IMPEDANCE     -- GuidanceImpedanceFeedback: a spring from the raw
//                             operator pose toward the look-ahead pose.
//   RENDERER_VECTOR_FIELD  -- GuidanceVecFieldFeedback: the "tube" profile (a
//                             bounded force back toward the path, growing with
//                             the distance in tube widths, nothing along the
//                             path), evaluated here against the raw operator
//                             pose.
// The renderer selects the RENDERING LAW only, when guidance_enabled (F) is
// on; it is orthogonal to B. Both renderers need the same two fresh inputs
// (operator anchor + geometry), so there is exactly one per-tick modality
// branch (guidance_ready) and no blending_enabled concept anywhere (see
// CONTEXT.md, "Renderer invariant").

#include "haption_force_manager/components/guidance_impedance_feedback.hpp"
#include "haption_force_manager/components/guidance_vec_field_feedback.hpp"
#include "haption_force_manager/components/sync_feedback_component.hpp"
#include "haption_force_manager/haption_strategy_base.hpp"
#include "haption_force_manager/ros_conversions.hpp"
#include "haption_force_manager/utils/covariance_scale.hpp"
#include "triago_qp_msgs/msg/guidance_geometry.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"
#include <algorithm>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <std_msgs/msg/float64.hpp>
#include <string>
#include <unordered_map>
#include <utility>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

namespace haption_force_manager {

class SyncForceFeedback final : public HapticStrategyBase {
public:
    explicit SyncForceFeedback(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {
        // --- W_sync configuration (handoff Point 20 defaults) ---
        SyncFeedbackConfig sync_config;
        sync_config.linear_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.sync.linear_stiffness_n_per_m", 30.0);
        sync_config.linear_damping = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.sync.linear_damping_ns_per_m", 0.0);
        sync_config.angular_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.sync.angular_stiffness_nm_per_rad", 1.0);
        sync_config.angular_damping = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.sync.angular_damping_nms_per_rad", 0.0);
        sync_config.velocity_lpf_alpha = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.sync.velocity_lpf_alpha", 1.0);
        sync_component_ = SyncFeedbackComponent(sync_config);

        // --- W_guide "impedance" renderer configuration ---
        GuidanceFeedbackConfig impedance_config;
        impedance_config.linear_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.linear_stiffness_n_per_m", 30.0);
        impedance_config.angular_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.angular_stiffness_nm_per_rad", 0.3);
        impedance_config.max_force = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.max_force_n", 4.0);
        impedance_config.max_torque = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.max_torque_nm", 0.15);
        impedance_config.lpf_alpha = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.lpf_alpha", 0.15);
        impedance_config.use_covariance_scaling = declare_parameter<bool>(
            "feedback.clutch_shared_autonomy.guidance.impedance.use_covariance_scaling", true);
        impedance_config.covariance_scale_floor = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.covariance_scale_floor", 0.0);
        // Std at which the covariance scale crosses 0.5 (see
        // covariance_to_stiffness_scale): smaller = guidance firm only where
        // the demonstrations agreed very tightly.
        impedance_sigma_ref_m_ = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.sigma_ref_m", 0.02);
        impedance_sigma_ref_rad_ = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.sigma_ref_rad", 0.2618);
        guidance_component_ = GuidanceImpedanceFeedback(impedance_config);

        // --- W_guide "vector_field" renderer configuration: the tube profile
        // itself (see guidance_vec_field_feedback.hpp). max_force_n/
        // max_torque_nm are the force/torque the profile saturates at (0
        // switches that channel off). ---
        const std::string vf = "feedback.clutch_shared_autonomy.guidance.vector_field.";
        GuidanceVecFieldConfig field_config;
        field_config.linear.max_magnitude = declare_parameter<double>(
            vf + "max_force_n", field_config.linear.max_magnitude);
        field_config.linear.min_width = declare_parameter<double>(
            vf + "min_width_m", field_config.linear.min_width);
        field_config.angular.max_magnitude = declare_parameter<double>(
            vf + "max_torque_nm", field_config.angular.max_magnitude);
        field_config.angular.min_width = declare_parameter<double>(
            vf + "min_width_rad", field_config.angular.min_width);
        field_config.tube_m0 = declare_parameter<double>(vf + "tube_m0", field_config.tube_m0);
        field_config.profile_exponent = declare_parameter<double>(
            vf + "profile_exponent", field_config.profile_exponent);
        field_config.lpf_alpha = declare_parameter<double>(vf + "lpf_alpha", field_config.lpf_alpha);
        vec_field_guidance_component_ = GuidanceVecFieldFeedback(field_config);

        guidance_enabled_ = declare_parameter<bool>(
            "feedback.clutch_shared_autonomy.guidance_enabled", false);
        input_timeout_s_ = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.input_timeout_s", 0.25);
        guidance_timeout_s_ = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance_timeout_s", 0.25);

        // --- W_sync subscriptions: executed QP reference + actual robot EE ---
        left_executed_ref_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>("feedback.topics.target_left", "qp/target_state/left"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.executed_reference = from_qp_target(*m);
                left_.executed_reference_stamp = now();
            });
        right_executed_ref_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>("feedback.topics.target_right", "qp/target_state/right"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.executed_reference = from_qp_target(*m);
                right_.executed_reference_stamp = now();
            });
        state_sub_ = create_subscription<triago_qp_msgs::msg::QpState>(
            declare_parameter<std::string>("feedback.topics.qp_state", "qp_debug/ee_real"),
            10, [this](const triago_qp_msgs::msg::QpState::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.actual = from_qp_pose_twist(m->ee_pose_left, m->ee_twist_left);
                right_.actual = from_qp_pose_twist(m->ee_pose_right, m->ee_twist_right);
                const auto stamp = now();
                left_.actual_stamp = stamp;
                right_.actual_stamp = stamp;
            });

        // --- W_guide subscriptions: RAW operator target (NEVER the executed
        // reference -- see the header comment / CONTEXT.md invariant 4) ---
        left_operator_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.teleop_target_left", "/teleop/target_state/left"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.operator_state = from_qp_target(*m);
                left_.operator_stamp = now();
            });
        right_operator_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.teleop_target_right", "/teleop/target_state/right"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.operator_state = from_qp_target(*m);
                right_.operator_stamp = now();
            });
        // --- W_guide path geometry (one sample + tangent + covariance), per
        // arm. `renderer` tells which law the arbitrator prepared it for. ---
        left_geometry_sub_ = create_subscription<triago_qp_msgs::msg::GuidanceGeometry>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_geometry_left", "/arbitrator/guidance_geometry/left"),
            10, [this](const triago_qp_msgs::msg::GuidanceGeometry::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.geometry = from_guidance_geometry(*m);
                left_.geometry_renderer = m->renderer;
                left_.geometry_stamp = now();
            });
        right_geometry_sub_ = create_subscription<triago_qp_msgs::msg::GuidanceGeometry>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_geometry_right", "/arbitrator/guidance_geometry/right"),
            10, [this](const triago_qp_msgs::msg::GuidanceGeometry::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.geometry = from_guidance_geometry(*m);
                right_.geometry_renderer = m->renderer;
                right_.geometry_stamp = now();
            });

        // --- Debug publishers (handoff Point 23): robot-frame,
        // pre-Haption-transform wrenches, published with frame_id =
        // base_footprint, matching the rest of the Cartesian reference
        // architecture. ---
        debug_sync_pub_ = create_publisher<geometry_msgs::msg::WrenchStamped>(
            "/haption_force_manager/debug/sync_wrench", 10);
        debug_guidance_pub_ = create_publisher<geometry_msgs::msg::WrenchStamped>(
            "/haption_force_manager/debug/guidance_wrench", 10);
        debug_composed_pub_ = create_publisher<geometry_msgs::msg::WrenchStamped>(
            "/haption_force_manager/debug/composed_wrench", 10);
    }

protected:
    // Reference pseudocode: handoff Section 13. Exactly ONE modality branch
    // (guidance_ready): NO blending_enabled branch anywhere here.
    FeedbackParts compute_feedback_parts() override {
        std::lock_guard<std::mutex> lock(data_mutex_);
        // An arm switch must reset sync_component_'s velocity filters even
        // though the freshness check below does NOT catch it: target_manager
        // and qp_controller publish QpTarget/QpState for BOTH arms every
        // tick regardless of which one is active, so the newly active arm's
        // actual/reference stamps are already fresh at the moment of switch.
        // Without this, the filter would resume from the previous arm's
        // velocity for one filter time-constant after the switch.
        if (current_active_arm_ != sync_filter_arm_) {
            sync_component_.reset();
            sync_filter_arm_ = current_active_arm_;
        }
        if (current_active_arm_ == ActiveArm::NONE) {
            guidance_component_.reset();
            vec_field_guidance_component_.reset();
            return FeedbackParts{};
        }
        ArmData & arm = current_active_arm_ == ActiveArm::LEFT ? left_ : right_;

        if (!fresh(arm.actual_stamp, input_timeout_s_) ||
            !fresh(arm.executed_reference_stamp, input_timeout_s_)) {
            // A stale gap on the currently active arm (e.g. a publisher
            // hiccup): reset so the filter does not resume from a velocity
            // sample that is now out of date.
            sync_component_.reset();
            guidance_component_.reset();
            vec_field_guidance_component_.reset();
            return FeedbackParts{};
        }

        Wrench6d sync = sync_component_.compute(arm.executed_reference, arm.actual);

        // THE ONLY PER-TICK MODALITY BRANCH: whether explicit guidance is
        // enabled AND fresh (raw operator anchor + path geometry). Which
        // RENDERER computes it is named by the geometry message itself, not a
        // per-tick branch on B. Still no blending_enabled branch anywhere.
        Wrench6d guidance;
        const bool guidance_ready = guidance_enabled_
            && fresh(arm.operator_stamp, guidance_timeout_s_)
            && fresh(arm.geometry_stamp, guidance_timeout_s_);
        if (guidance_ready &&
            arm.geometry_renderer == triago_qp_msgs::msg::GuidanceGeometry::RENDERER_VECTOR_FIELD) {
            GuidanceVecFieldInput field_input;
            field_input.operator_state = arm.operator_state;
            field_input.geometry = arm.geometry;
            guidance = vec_field_guidance_component_.compute(field_input);
            guidance_component_.reset();
        } else if (guidance_ready) {  // RENDERER_IMPEDANCE
            GuidanceInput input;
            input.target.position = arm.geometry.position;
            input.target.orientation = arm.geometry.orientation;
            input.operator_state = arm.operator_state;
            input.stiffness_scale_linear = covariance_to_stiffness_scale(
                arm.geometry.covariance_linear, impedance_sigma_ref_m_);
            input.stiffness_scale_angular = arm.geometry.has_orientation
                ? covariance_to_stiffness_scale(
                    arm.geometry.covariance_angular, impedance_sigma_ref_rad_)
                : Eigen::Vector3d::Zero();
            guidance = guidance_component_.compute(input);
            vec_field_guidance_component_.reset();
        } else {
            guidance_component_.reset();
            vec_field_guidance_component_.reset();
        }

        Wrench6d total = sync;
        total += guidance;

        publish_debug(sync, guidance, total);

        return FeedbackParts{sync, guidance};
    }

private:
    struct ArmData {
        CartesianState executed_reference;
        rclcpp::Time executed_reference_stamp;
        CartesianState actual;
        rclcpp::Time actual_stamp;
        CartesianState operator_state;
        rclcpp::Time operator_stamp;
        // Path geometry for W_guide, with the renderer it was prepared for.
        GuidanceGeometry geometry;
        uint8_t geometry_renderer{0};
        rclcpp::Time geometry_stamp;
    };

    // fresh(): true iff `stamp` was ever set AND the elapsed time since is
    // within `timeout_s`. Uses node-local receipt time (set via now() in the
    // subscription callbacks above), NOT the message's own header stamp, to
    // avoid incompatible remote clock assumptions across nodes/machines (see
    // handoff Point 15: "Use node-local receipt time as the primary
    // watchdog").
    bool fresh(const rclcpp::Time & stamp, double timeout_s) const {
        if (stamp.nanoseconds() == 0) return false;  // never received
        return (now() - stamp).seconds() <= timeout_s;
    }

    void publish_debug(const Wrench6d & sync, const Wrench6d & guidance, const Wrench6d & total) {
        const auto stamp = now();
        auto make_msg = [&stamp](const Wrench6d & w) {
            geometry_msgs::msg::WrenchStamped msg;
            msg.header.stamp = stamp;
            msg.header.frame_id = "base_footprint";
            msg.wrench = to_ros_wrench(w);
            return msg;
        };
        debug_sync_pub_->publish(make_msg(sync));
        debug_guidance_pub_->publish(make_msg(guidance));
        debug_composed_pub_->publish(make_msg(total));
    }

    SyncFeedbackComponent sync_component_;
    // Tracks which arm sync_component_'s velocity filters were last computed
    // for, so an arm switch resets them (see compute_feedback_parts()) even
    // though both arms' actual/reference topics stay continuously fresh
    // (target_manager and qp_controller publish for both arms every tick
    // regardless of which one is active -- the stale-data branch below does
    // NOT fire on a plain switch).
    ActiveArm sync_filter_arm_{ActiveArm::NONE};
    GuidanceImpedanceFeedback guidance_component_;
    GuidanceVecFieldFeedback vec_field_guidance_component_;
    double impedance_sigma_ref_m_{0.02};
    double impedance_sigma_ref_rad_{0.2618};
    bool guidance_enabled_{false};
    double input_timeout_s_{0.25};
    double guidance_timeout_s_{0.25};

    ArmData left_, right_;

    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr
        left_executed_ref_sub_, right_executed_ref_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr state_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr
        left_operator_sub_, right_operator_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::GuidanceGeometry>::SharedPtr
        left_geometry_sub_, right_geometry_sub_;

    rclcpp::Publisher<geometry_msgs::msg::WrenchStamped>::SharedPtr
        debug_sync_pub_, debug_guidance_pub_, debug_composed_pub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_STRATEGIES_SYNC_FORCE_FEEDBACK_HPP_
