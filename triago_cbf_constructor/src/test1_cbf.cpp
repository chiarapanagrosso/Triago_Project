#include "triago_cbf_constructor/cbf_optimizer.hpp"
#include <rclcpp/rclcpp.hpp>
#include <iostream>
#include <vector>
#include <cstdlib>


int main(int argc, char** argv) {
    // Initialize ROS 2 context
    rclcpp::init(argc, argv);
    
    // auto cbf_solver = std::make_shared<triago_cbf::CBFConstructor>(0.015, 800);

    auto cbf_solver = std::make_shared<triago_cbf::CBFConstructor>(0.005, 800);

    RCLCPP_INFO(cbf_solver->get_logger(), "Starting Running Solve Step...");

    rclcpp::spin(cbf_solver);

    // Shutdown ROS 2 context
    rclcpp::shutdown();

    return 0;
}