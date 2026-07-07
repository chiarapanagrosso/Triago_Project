#include "triago_qp_controller/qp_controller.hpp"


int main(int argc, char ** argv) {
    rclcpp::init(argc, argv);

    auto node = std::make_shared<triago_qp_controller::QPControllerNode>();

    RCLCPP_INFO(node->get_logger(), "QP Controller started");

    rclcpp::spin(node);

    rclcpp::shutdown();
    return 0;
}