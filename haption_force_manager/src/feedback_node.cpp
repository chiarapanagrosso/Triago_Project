#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <string>

#include "haption_force_manager/strategies/sync_force_feedback.hpp"

int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    rclcpp::NodeOptions options;
    auto selector = std::make_shared<rclcpp::Node>("haption_force_manager", options);
    const auto strategy = selector->declare_parameter<std::string>("feedback.strategy", "none");
    // The strategy node uses the same public name; destroy this temporary node
    // before creating it so ROS does not register duplicate rosout publishers.
    selector.reset();
    std::shared_ptr<haption_force_manager::HapticStrategyBase> node;

    if (strategy == "clutch_shared_autonomy") {
        node = std::make_shared<haption_force_manager::SyncForceFeedback>(options);
    } else {
        RCLCPP_ERROR(rclcpp::get_logger("haption_force_manager"),
            "feedback.strategy must be clutch_shared_autonomy; got '%s'.",
            strategy.c_str());
        rclcpp::shutdown();
        return 1;
    }

    RCLCPP_INFO(node->get_logger(), "Using Haption feedback strategy: %s.", strategy.c_str());
    rclcpp::spin(node);
    node.reset();
    rclcpp::shutdown();
    return 0;
}
