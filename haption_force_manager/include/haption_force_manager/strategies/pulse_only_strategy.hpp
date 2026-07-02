#ifndef HAPTION_FORCE_MANAGER_PULSE_ONLY_STRATEGY_HPP_
#define HAPTION_FORCE_MANAGER_PULSE_ONLY_STRATEGY_HPP_

#include "haption_force_manager/haption_strategy_base.hpp"
#include <geometry_msgs/msg/wrench.hpp>

namespace haption_force_manager {

// PulseOnlyStrategy emits no continuous feedback: compute_feedback_force() always
// returns a zero wrench. The boundary pulse overlay implemented in HapticStrategyBase
// is summed onto the same virtuose/external_force_cmd topic, so selecting this
// strategy (feedback:=pulse_only) delivers ONLY the workspace-boundary vibration
// with no steady-state force (Requirement 6.4).
class PulseOnlyStrategy final : public HapticStrategyBase {
public:
    explicit PulseOnlyStrategy(const rclcpp::NodeOptions & options)
    : HapticStrategyBase(options) {}

protected:
    geometry_msgs::msg::Wrench compute_feedback_force() override {
        return geometry_msgs::msg::Wrench{};
    }
};

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_PULSE_ONLY_STRATEGY_HPP_
