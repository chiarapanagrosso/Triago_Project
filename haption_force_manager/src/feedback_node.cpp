#include <rclcpp/rclcpp.hpp>
#include <memory>
#include <string>

// Include the base class and all available strategies
#include "haption_force_manager/haption_strategy_base.hpp"
#include "haption_force_manager/strategies/qp_residual_strategy.hpp"
#include "haption_force_manager/strategies/pose_error_strategy.hpp"
#include "haption_force_manager/strategies/workspace_boundaries_strategy.hpp"



int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    
    // 1. Create a temporary setup node to parse arguments and parameters
    // We allow undeclared parameters to easily capture CLI overrides
    rclcpp::NodeOptions options;
    options.allow_undeclared_parameters(true);
    options.automatically_declare_parameters_from_overrides(true);
    auto setup_node = std::make_shared<rclcpp::Node>("haption_manager_node", options);

    // 2. Read the desired strategy parameter (defaulting to 'qp_residual' if not provided)
    std::string strategy_name = "qp_residual"; // Default strategy
    if (setup_node->has_parameter("strategy_name")) {
            setup_node->get_parameter("strategy_name", strategy_name);
    } else {
        RCLCPP_WARN(setup_node->get_logger(), 
            "Parameter 'strategy_name' not provided. Defaulting to: %s", strategy_name.c_str());
    }

    // 3. Factory Pattern: Instantiate the requested derived class
    std::shared_ptr<haption_force_manager::HapticStrategyBase> haptic_node = nullptr;

    if (strategy_name == "qp_residual") {
        haptic_node = std::make_shared<haption_force_manager::QpResidualStrategy>();
        RCLCPP_INFO(setup_node->get_logger(), "Successfully loaded QpResidualStrategy.");
    } 
    else if (strategy_name == "pose_error") {
        haptic_node = std::make_shared<haption_force_manager::PoseErrorStrategy>();
        RCLCPP_INFO(setup_node->get_logger(), "Successfully loaded PoseErrorStrategy.");
    } 
    else if (strategy_name == "workspace_boundaries") {
        haptic_node = std::make_shared<haption_force_manager::WorkspaceBoundariesStrategy>();
        RCLCPP_INFO(setup_node->get_logger(), "Successfully loaded WorkspaceBoundariesStrategy.");
    }
    else {
        RCLCPP_FATAL(setup_node->get_logger(), 
            "FATAL ERROR: Unknown strategy '%s'. Aborting execution.", strategy_name.c_str());
        rclcpp::shutdown();
        return 1;
    }

    // 4. Destroy the setup node as it's no longer needed, freeing memory
    setup_node.reset();

    // 5. Spin the selected strategy node
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(haptic_node);
    executor.spin();
    
    rclcpp::shutdown();
    return 0;
}