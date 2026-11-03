#ifndef HAPTION_FORCE_MANAGER_UTILS_VECTOR_LIMIT_HPP_
#define HAPTION_FORCE_MANAGER_UTILS_VECTOR_LIMIT_HPP_

#include <Eigen/Dense>

namespace haption_force_manager {

// Scales `vector` down so its norm does not exceed `limit`, preserving
// direction; returns it unchanged if already within bounds. `limit <= 0`
// disables the cap (matches every call site's existing convention).
// Single implementation shared by every node in this package that clamps a
// force/torque triple -- HapticStrategyBase, HaptionForceRouter (continuous
// sources, hold terms, and the cue force).
inline Eigen::Vector3d limit_vector(const Eigen::Vector3d & vector, double limit) {
    const double magnitude = vector.norm();
    return (limit > 0.0 && magnitude > limit) ? vector * (limit / magnitude) : vector;
}

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_UTILS_VECTOR_LIMIT_HPP_
