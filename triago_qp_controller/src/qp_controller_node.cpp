#include "triago_qp_controller/qp_controller.hpp"


int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);

    auto node = std::make_shared<triago_qp_controller::QPControllerNode>();

    RCLCPP_INFO(node->get_logger(), "QP Controller started");

    // MultiThreadedExecutor so the steady-rate ee_real publisher (in its own
    // callback group) can fire on a second thread even while the control loop is
    // mid-solve. All other callbacks stay in the default mutually-exclusive group,
    // so they remain serialized exactly as before (no new data races introduced;
    // the only cross-thread state is the ee_real cache, guarded by ee_state_mutex_).
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    executor.spin();

    rclcpp::shutdown();
    return 0;
}
