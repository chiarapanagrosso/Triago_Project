#include "triago_cbf_constructor/cbf_optimizer.hpp"

#include <cstdlib>
#include <rclcpp/rclcpp.hpp>

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);

    rclcpp::NodeOptions options;
    options.append_parameter_override("enable_full_diagnostics", true);
    const char* method_environment =
        std::getenv("TRIAGO_CBF_DIAGNOSTIC_METHOD");
    const std::string diagnostic_method = method_environment != nullptr
        ? method_environment : "hyperplane_dynamic";
    options.append_parameter_override(
        "diagnostic_cbf_method", diagnostic_method);
    auto cbf_solver =
        std::make_shared<triago_cbf::CBFConstructor>(0.005, 800, options);

    RCLCPP_INFO(
        cbf_solver->get_logger(),
        "Starting diagnostic CBF method '%s' with full telemetry.",
        diagnostic_method.c_str());
    rclcpp::spin(cbf_solver);
    rclcpp::shutdown();
    return 0;
}
