#include <memory>
#include <rclcpp/rclcpp.hpp>

#include "haption_force_manager/strategies/sync_force_feedback.hpp"

// SyncForceFeedback is the only feedback strategy this package ships
// (W_external = W_sync + optional W_guide, see CONTEXT.md); there is no
// longer a `feedback.strategy` selector to branch on here.
int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);
    rclcpp::NodeOptions options;
    auto node = std::make_shared<haption_force_manager::SyncForceFeedback>(options);
    rclcpp::spin(node);
    node.reset();
    rclcpp::shutdown();
    return 0;
}
