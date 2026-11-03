#ifndef HAPTION_FORCE_MANAGER_UTILS_COVARIANCE_SCALE_HPP_
#define HAPTION_FORCE_MANAGER_UTILS_COVARIANCE_SCALE_HPP_

#include <Eigen/Dense>
#include <algorithm>

namespace haption_force_manager {

// Per-axis stiffness scale in [0,1] from the diagonal of a covariance:
//   s_i = sigma_ref^2 / (sigma_ref^2 + max(Sigma_ii, 0))
// sigma_ref is the std at which the scale crosses 0.5. Small variance -> 1,
// large variance -> 0.
inline Eigen::Vector3d covariance_to_stiffness_scale(
    const Eigen::Matrix3d & covariance, double sigma_ref) {
    const double ref_sq = std::max(sigma_ref, 1e-9) * std::max(sigma_ref, 1e-9);
    Eigen::Vector3d scale;
    for (int i = 0; i < 3; ++i) {
        const double variance = std::max(covariance(i, i), 0.0);
        scale[i] = std::clamp(ref_sq / (ref_sq + variance), 0.0, 1.0);
    }
    return scale;
}

}  // namespace haption_force_manager

#endif  // HAPTION_FORCE_MANAGER_UTILS_COVARIANCE_SCALE_HPP_
