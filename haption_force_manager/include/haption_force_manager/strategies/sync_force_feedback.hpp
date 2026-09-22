#ifndef HAPTION_FORCE_MANAGER_STRATEGIES_SYNC_FORCE_FEEDBACK_HPP_
#define HAPTION_FORCE_MANAGER_STRATEGIES_SYNC_FORCE_FEEDBACK_HPP_

// sync_force_feedback.hpp
//
// SyncForceFeedback is the NEW canonical composite strategy for
// all four clutch shared-autonomy experimental conditions (C, CF, CB, CFB).
// See CONTEXT.md for the full architecture rationale; this header is the
// direct implementation of handoff Sections 4, 6 (Points 9-19), and the
// reference pseudocode in Section 13.
//
// W_external = W_sync + (guidance_enabled && guidance fresh ? W_guide : 0)
//
// There is exactly ONE modality branch in compute_feedback_force(): whether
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
//   W_guide target input    : /arbitrator/guidance_target/<arm>
//   W_guide covariance scale: /arbitrator/<arm>/guidance_stiffness_scale_lin, _ang
//                              (per-arm topics -- see the constructor comment
//                              above the stiffness-scale subscriptions for
//                              why these are namespaced per arm rather than
//                              shared)
//   W_guide authority scale : /arbitrator/<arm>/alpha_lin, _ang (optional,
//                              off by default -- see
//                              feedback.clutch_shared_autonomy
//                              .guidance.use_authority_scaling)
//
// Fail-safe behavior (handoff Point 15):
//   * stale/missing actual state OR executed reference -> zero external
//     wrench (matches every other strategy's "invalid state -> zero"
//     convention).
//   * stale/missing guidance input (operator anchor or guidance target) ->
//     degrade to sync-only (W_guide is simply not added); NEVER zero all
//     feedback just because guidance is unavailable.
//
// This strategy publishes to virtuose/external_force_cmd (via
// HapticStrategyBase) ONLY. It never publishes directly to
// virtuose/force_cmd -- that remains the sole responsibility of
// force_router_node.cpp.
//
// GUIDANCE RENDERER SELECTOR: W_guide can be physically rendered by either
// of two interchangeable components, selected by
// feedback.clutch_shared_autonomy.guidance.renderer:
//   "impedance"    (default) -- GuidanceImpedanceFeedback: an attractive
//                   spring-damper from the raw operator anchor toward the
//                   ProDMP guidance target's POSE
//                   (/arbitrator/guidance_target/<arm>).
//   "vector_field"           -- GuidanceVecFieldFeedback: a
//                   direction-preserving, norm-bounded rendering of a
//                   DEDICATED trajectory-flow haptic policy field
//                   (tangential progression + normal recovery, computed
//                   entirely upstream in shared_autonomy_arbitrator and
//                   published on the SEPARATE topic
//                   /arbitrator/policy_field/<arm>). See the "TRIAGo
//                   Trajectory-Flow Policy-Field Guidance" handoff.
// `renderer` selects the RENDERING LAW only, when guidance_enabled (F) is
// on -- it is completely orthogonal to guidance_enabled and to B. UNLIKE
// impedance, vector_field does NOT consume guidance_target's twist -- it
// has its own dedicated subscriptions/freshness check (see
// left/right_policy_field_sub_ and ArmData::policy_field_stamp below).
// There is still exactly one compute_feedback_force() modality branch
// (guidance_ready is now RENDERER-SPECIFIC -- see Section 8.2), plus a
// second (config-time-only, not per-tick-modality) branch on which renderer
// component to call -- neither branch depends on B, and no
// blending_enabled concept exists in either renderer (see CONTEXT.md and
// the original handoff's Section 7.5, "Renderer invariant").

#include "haption_force_manager/components/guidance_impedance_feedback.hpp"
#include "haption_force_manager/components/guidance_vec_field_feedback.hpp"
#include "haption_force_manager/components/sync_feedback_component.hpp"
#include "haption_force_manager/haption_strategy_base.hpp"
#include "haption_force_manager/ros_conversions.hpp"
#include "triago_qp_msgs/msg/qp_state.hpp"
#include "triago_qp_msgs/msg/qp_target.hpp"
#include <algorithm>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <limits>
#include <std_msgs/msg/float64.hpp>
#include <stdexcept>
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

        // --- W_guide renderer selector (handoff Section 7.3) ---
        guidance_renderer_ = declare_parameter<std::string>(
            "feedback.clutch_shared_autonomy.guidance.renderer", "impedance");
        if (guidance_renderer_ != "impedance" && guidance_renderer_ != "vector_field") {
            throw std::invalid_argument(
                "feedback.clutch_shared_autonomy.guidance.renderer must be "
                "'impedance' or 'vector_field', got '" + guidance_renderer_ + "'");
        }

        // --- W_guide "impedance" renderer configuration (nested namespace;
        // handoff Section 11 final configuration block) ---
        GuidanceFeedbackConfig impedance_config;
        impedance_config.linear_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.linear_stiffness_n_per_m", 30.0);
        impedance_config.linear_damping = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.linear_damping_ns_per_m", 3.0);
        impedance_config.angular_stiffness = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.angular_stiffness_nm_per_rad", 0.3);
        impedance_config.angular_damping = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.angular_damping_nms_per_rad", 0.1);
        impedance_config.max_position_error = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.max_position_error_m", 0.05);
        impedance_config.max_orientation_error = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.max_orientation_error_rad", 0.20);
        impedance_config.max_force = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.max_force_n", 4.0);
        impedance_config.max_torque = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.max_torque_nm", 0.15);
        impedance_config.lpf_alpha = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.impedance.lpf_alpha", 0.15);
        impedance_config.use_covariance_scaling = declare_parameter<bool>(
            "feedback.clutch_shared_autonomy.guidance.impedance.use_covariance_scaling", true);
        impedance_config.use_authority_scaling = declare_parameter<bool>(
            "feedback.clutch_shared_autonomy.guidance.impedance.use_authority_scaling", false);
        guidance_component_ = GuidanceImpedanceFeedback(impedance_config);

        // --- W_guide "vector_field" renderer configuration (nested
        // namespace). use_covariance_scaling/use_authority_scaling are
        // REMOVED from this renderer (TRIAGo Trajectory-Flow Policy-Field
        // Guidance handoff, Section 7.1): confidence is already encoded
        // semantically in the policy field's normal-recovery component
        // upstream (shared_autonomy_arbitrator's
        // policy_field.use_robot_confidence_for_normal); applying Cartesian
        // elementwise scaling again here could distort the field's
        // direction and would double-gate the same confidence signal. ---
        PolicyFieldGuidanceConfig field_config;
        field_config.linear_field_gain = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.vector_field.linear_field_gain", 15.0);
        field_config.angular_field_gain = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.vector_field.angular_field_gain", 0.5);
        field_config.max_force = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.vector_field.max_force_n", 2.0);
        field_config.max_torque = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.vector_field.max_torque_nm", 0.10);
        field_config.lpf_alpha = declare_parameter<double>(
            "feedback.clutch_shared_autonomy.guidance.vector_field.lpf_alpha", 0.09);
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
        left_guidance_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_target_left", "/arbitrator/guidance_target/left"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.guidance_target = from_qp_target(*m);
                left_.guidance_target_stamp = now();
            });
        right_guidance_target_sub_ = create_subscription<triago_qp_msgs::msg::QpTarget>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_target_right", "/arbitrator/guidance_target/right"),
            10, [this](const triago_qp_msgs::msg::QpTarget::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.guidance_target = from_qp_target(*m);
                right_.guidance_target_stamp = now();
            });

        // --- W_guide "vector_field" renderer's DEDICATED input: the
        // trajectory-flow policy field, a SEPARATE topic/contract from
        // guidance_target above (TRIAGo Trajectory-Flow Policy-Field
        // Guidance handoff, Section 8.1). Do NOT store this in
        // ArmData::guidance_target -- the two renderers now consume
        // genuinely different upstream signals. ---
        left_policy_field_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
            declare_parameter<std::string>(
                "feedback.topics.policy_field_left", "/arbitrator/policy_field/left"),
            10, [this](const geometry_msgs::msg::TwistStamped::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.policy_field_linear = {
                    m->twist.linear.x, m->twist.linear.y, m->twist.linear.z};
                left_.policy_field_angular = {
                    m->twist.angular.x, m->twist.angular.y, m->twist.angular.z};
                left_.policy_field_stamp = now();
            });
        right_policy_field_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
            declare_parameter<std::string>(
                "feedback.topics.policy_field_right", "/arbitrator/policy_field/right"),
            10, [this](const geometry_msgs::msg::TwistStamped::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.policy_field_linear = {
                    m->twist.linear.x, m->twist.linear.y, m->twist.linear.z};
                right_.policy_field_angular = {
                    m->twist.angular.x, m->twist.angular.y, m->twist.angular.z};
                right_.policy_field_stamp = now();
            });

        // --- Per-axis covariance stiffness scale AND authority scaling,
        // PER ARM (handoff Section 11 "Haptic metadata isolation"). ---
        //
        // These were previously two SHARED (non-arm-namespaced) topics and
        // member variables. With two shared_autonomy_arbitrator instances
        // running simultaneously (left + right, one per arm), both would
        // publish onto the same unqualified topic and clobber each other's
        // value -- so whichever arm's arbitrator last published would silently
        // supply BOTH arms' stiffness scale / authority, and switching the
        // active arm could render force using the WRONG arm's stale
        // covariance-derived metadata. Each arbitrator instance now publishes
        // on an arm-namespaced topic (/arbitrator/<arm>/guidance_stiffness_
        // scale_lin/_ang, /arbitrator/<arm>/alpha_lin/_ang); this strategy
        // subscribes to BOTH arms' topics into their own ArmData slot, and
        // compute_feedback_force() below reads ONLY the currently active
        // arm's slot, exactly mirroring how guidance_target/operator_state
        // are already isolated per arm.
        left_stiffness_scale_lin_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_stiffness_scale_lin_left",
                "/arbitrator/left/guidance_stiffness_scale_lin"),
            10, [this](const geometry_msgs::msg::Vector3::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.stiffness_scale_linear = {clamp01(m->x), clamp01(m->y), clamp01(m->z)};
            });
        right_stiffness_scale_lin_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_stiffness_scale_lin_right",
                "/arbitrator/right/guidance_stiffness_scale_lin"),
            10, [this](const geometry_msgs::msg::Vector3::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.stiffness_scale_linear = {clamp01(m->x), clamp01(m->y), clamp01(m->z)};
            });
        left_stiffness_scale_ang_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_stiffness_scale_ang_left",
                "/arbitrator/left/guidance_stiffness_scale_ang"),
            10, [this](const geometry_msgs::msg::Vector3::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.stiffness_scale_angular = {clamp01(m->x), clamp01(m->y), clamp01(m->z)};
            });
        right_stiffness_scale_ang_sub_ = create_subscription<geometry_msgs::msg::Vector3>(
            declare_parameter<std::string>(
                "feedback.topics.guidance_stiffness_scale_ang_right",
                "/arbitrator/right/guidance_stiffness_scale_ang"),
            10, [this](const geometry_msgs::msg::Vector3::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.stiffness_scale_angular = {clamp01(m->x), clamp01(m->y), clamp01(m->z)};
            });

        // --- Optional authority scaling (off by default -- handoff Point 14) ---
        left_alpha_lin_sub_ = create_subscription<std_msgs::msg::Float64>(
            declare_parameter<std::string>(
                "feedback.topics.alpha_lin_left", "/arbitrator/left/alpha_lin"),
            10, [this](const std_msgs::msg::Float64::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.authority_linear = clamp01(m->data);
            });
        right_alpha_lin_sub_ = create_subscription<std_msgs::msg::Float64>(
            declare_parameter<std::string>(
                "feedback.topics.alpha_lin_right", "/arbitrator/right/alpha_lin"),
            10, [this](const std_msgs::msg::Float64::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.authority_linear = clamp01(m->data);
            });
        left_alpha_ang_sub_ = create_subscription<std_msgs::msg::Float64>(
            declare_parameter<std::string>(
                "feedback.topics.alpha_ang_left", "/arbitrator/left/alpha_ang"),
            10, [this](const std_msgs::msg::Float64::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                left_.authority_angular = clamp01(m->data);
            });
        right_alpha_ang_sub_ = create_subscription<std_msgs::msg::Float64>(
            declare_parameter<std::string>(
                "feedback.topics.alpha_ang_right", "/arbitrator/right/alpha_ang"),
            10, [this](const std_msgs::msg::Float64::SharedPtr m) {
                std::lock_guard<std::mutex> lock(data_mutex_);
                right_.authority_angular = clamp01(m->data);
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
    geometry_msgs::msg::Wrench compute_feedback_force() override {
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
            return geometry_msgs::msg::Wrench{};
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
            return geometry_msgs::msg::Wrench{};
        }

        Wrench6d sync = sync_component_.compute(arm.executed_reference, arm.actual);

        // THE ONLY PER-TICK MODALITY BRANCH: whether explicit guidance is
        // enabled AND fresh. Which RENDERER computes it (impedance vs.
        // vector_field) is a config-time selection, not a per-tick branch on
        // B -- see the header comment "GUIDANCE RENDERER SELECTOR" above.
        // Still no blending_enabled branch anywhere.
        //
        // guidance_ready is now RENDERER-SPECIFIC (TRIAGo Trajectory-Flow
        // Policy-Field Guidance handoff, Section 8.2): "impedance" requires
        // BOTH the raw operator anchor and guidance_target to be fresh
        // (unchanged); "vector_field" requires ONLY its own dedicated
        // policy_field topic to be fresh -- it no longer reads
        // guidance_target at all. Missing/stale input for either renderer
        // degrades to sync-only (W_external = W_sync), never to total
        // silence -- see the fail-safe behavior documented at the top of
        // this file.
        Wrench6d guidance;
        bool guidance_ready = false;
        if (guidance_enabled_) {
            if (guidance_renderer_ == "impedance") {
                guidance_ready = fresh(arm.operator_stamp, guidance_timeout_s_)
                    && fresh(arm.guidance_target_stamp, guidance_timeout_s_);
            } else {  // "vector_field"
                guidance_ready = fresh(arm.policy_field_stamp, guidance_timeout_s_);
            }
        }
        if (guidance_ready) {
            if (guidance_renderer_ == "impedance") {
                GuidanceInput input;
                input.target = arm.guidance_target;
                input.operator_state = arm.operator_state;
                input.stiffness_scale_linear = arm.stiffness_scale_linear;
                input.stiffness_scale_angular = arm.stiffness_scale_angular;
                input.authority_linear = arm.authority_linear;
                input.authority_angular = arm.authority_angular;
                guidance = guidance_component_.compute(input);
                vec_field_guidance_component_.reset();
            } else {  // "vector_field"
                PolicyFieldGuidanceInput input;
                input.linear_field = arm.policy_field_linear;
                input.angular_field = arm.policy_field_angular;
                guidance = vec_field_guidance_component_.compute(input);
                guidance_component_.reset();
            }
        } else {
            guidance_component_.reset();
            vec_field_guidance_component_.reset();
        }

        Wrench6d total = sync;
        total += guidance;

        publish_debug(sync, guidance, total);

        return to_ros_wrench(total);
    }

private:
    struct ArmData {
        CartesianState executed_reference;
        rclcpp::Time executed_reference_stamp;
        CartesianState actual;
        rclcpp::Time actual_stamp;
        CartesianState operator_state;
        rclcpp::Time operator_stamp;
        CartesianState guidance_target;
        rclcpp::Time guidance_target_stamp;
        // Dedicated trajectory-flow policy field (TRIAGo Trajectory-Flow
        // Policy-Field Guidance handoff, Section 8.1) -- the vector_field
        // renderer's ONLY input; a SEPARATE signal from guidance_target
        // above, with its own freshness timestamp.
        Eigen::Vector3d policy_field_linear{Eigen::Vector3d::Zero()};
        Eigen::Vector3d policy_field_angular{Eigen::Vector3d::Zero()};
        rclcpp::Time policy_field_stamp;
        // Per-arm guidance metadata (handoff Section 11): previously shared,
        // non-arm-namespaced member variables on the strategy itself -- see
        // the constructor comment above the stiffness-scale/alpha
        // subscriptions for why that was a cross-arm contamination bug with
        // two simultaneous arbitrator instances.
        Eigen::Vector3d stiffness_scale_linear{Eigen::Vector3d::Ones()};
        Eigen::Vector3d stiffness_scale_angular{Eigen::Vector3d::Ones()};
        double authority_linear{1.0};
        double authority_angular{1.0};
    };

    static double clamp01(double v) { return std::max(0.0, std::min(1.0, v)); }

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
    // for, so an arm switch resets them (see compute_feedback_force()) even
    // though both arms' actual/reference topics stay continuously fresh
    // (target_manager and qp_controller publish for both arms every tick
    // regardless of which one is active -- the stale-data branch below does
    // NOT fire on a plain switch).
    ActiveArm sync_filter_arm_{ActiveArm::NONE};
    GuidanceImpedanceFeedback guidance_component_;
    GuidanceVecFieldFeedback vec_field_guidance_component_;
    std::string guidance_renderer_{"impedance"};
    bool guidance_enabled_{false};
    double input_timeout_s_{0.25};
    double guidance_timeout_s_{0.25};

    ArmData left_, right_;

    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr
        left_executed_ref_sub_, right_executed_ref_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpState>::SharedPtr state_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr
        left_operator_sub_, right_operator_sub_;
    rclcpp::Subscription<triago_qp_msgs::msg::QpTarget>::SharedPtr
        left_guidance_target_sub_, right_guidance_target_sub_;
    // Dedicated policy-field subscriptions (TRIAGo Trajectory-Flow
    // Policy-Field Guidance handoff, Section 8.1) -- see the constructor
    // comment above where these are created.
    rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr
        left_policy_field_sub_, right_policy_field_sub_;
    // Per-arm guidance metadata subscriptions (handoff Section 11) -- see the
    // constructor comment above where these are created.
    rclcpp::Subscription<geometry_msgs::msg::Vector3>::SharedPtr
        left_stiffness_scale_lin_sub_, right_stiffness_scale_lin_sub_,
        left_stiffness_scale_ang_sub_, right_stiffness_scale_ang_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr
        left_alpha_lin_sub_, right_alpha_lin_sub_,
        left_alpha_ang_sub_, right_alpha_ang_sub_;

    rclcpp::Publisher<geometry_msgs::msg::WrenchStamped>::SharedPtr
        debug_sync_pub_, debug_guidance_pub_, debug_composed_pub_;
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_STRATEGIES_SYNC_FORCE_FEEDBACK_HPP_
