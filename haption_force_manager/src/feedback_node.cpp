#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <string>

#include "haption_force_manager/strategies/blended_guidance_strategy.hpp"
#include "haption_force_manager/strategies/clutch_shared_autonomy_strategy.hpp"
#include "haption_force_manager/strategies/pose_error_strategy.hpp"
#include "haption_force_manager/strategies/pulse_only_strategy.hpp"
#include "haption_force_manager/strategies/qp_residual_strategy.hpp"
#include "haption_force_manager/strategies/trajectory_guidance_strategy.hpp"
#include "haption_force_manager/strategies/workspace_boundaries_strategy.hpp"

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    rclcpp::NodeOptions options;
    auto selector = std::make_shared<rclcpp::Node>("haption_force_manager", options);
    const auto strategy = selector->declare_parameter<std::string>("feedback.strategy", "none");
    // The strategy node uses the same public name; destroy this temporary node
    // before creating it so ROS does not register duplicate rosout publishers.
    selector.reset();
    std::shared_ptr<haption_force_manager::HapticStrategyBase> node;

    if (strategy == "qp_residual") {
        node = std::make_shared<haption_force_manager::QpResidualStrategy>(options);
    } else if (strategy == "pose_error") {
        node = std::make_shared<haption_force_manager::PoseErrorStrategy>(options);
    } else if (strategy == "workspace_boundaries") {
        node = std::make_shared<haption_force_manager::WorkspaceBoundariesStrategy>(options);
    } else if (strategy == "pulse_only") {
        node = std::make_shared<haption_force_manager::PulseOnlyStrategy>(options);
    } else if (strategy == "trajectory_guidance") {
        node = std::make_shared<haption_force_manager::TrajectoryGuidanceStrategy>(options);
    } else if (strategy == "blended_guidance") {
        node = std::make_shared<haption_force_manager::BlendedGuidanceStrategy>(options);
    } else if (strategy == "clutch_shared_autonomy") {
        node = std::make_shared<haption_force_manager::ClutchSharedAutonomyStrategy>(options);
    } else {
        RCLCPP_ERROR(rclcpp::get_logger("haption_force_manager"),
            "feedback.strategy must be qp_residual, pose_error, workspace_boundaries, "
            "pulse_only, trajectory_guidance, blended_guidance, or clutch_shared_autonomy; "
            "got '%s'.", strategy.c_str());
        rclcpp::shutdown();
        return 1;
    }

    RCLCPP_INFO(node->get_logger(), "Using Haption feedback strategy: %s.", strategy.c_str());
    rclcpp::spin(node);
    node.reset();
    rclcpp::shutdown();
    return 0;
}
