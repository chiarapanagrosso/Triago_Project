/**
 * @file shared_autonomy_arbitrator.cpp
 * @brief Implementation of the confidence-based shared-control arbitration module.
 */

#include "shared_autonomy_arbitrator/shared_autonomy_arbitrator.hpp"

#include <algorithm>
#include <stdexcept>

namespace shared_autonomy {

SharedAutonomyArbitrator::SharedAutonomyArbitrator()
: SharedAutonomyArbitrator(ArbitratorParams{}) {}

SharedAutonomyArbitrator::SharedAutonomyArbitrator(const ArbitratorParams & params)
: params_(params),
  scaling_factor_(params.scaling_factor),
  alpha_state_(params.alpha_max),
  alpha_covariance_(1.0),
  filter_initialized_(false) {}

void SharedAutonomyArbitrator::setParams(const ArbitratorParams & params) {
    params_ = params;
    scaling_factor_ = params.scaling_factor;
}

void SharedAutonomyArbitrator::reset() {
    alpha_state_ = params_.alpha_max;
    alpha_covariance_ = 1.0;
    filter_initialized_ = false;
}

Eigen::VectorXd SharedAutonomyArbitrator::computeBlendedCommand(
    const Eigen::VectorXd & v_human,
    const Eigen::VectorXd & v_prodmp,
    const Eigen::MatrixXd & covariance_prodmp) {
    if (v_human.size() != v_prodmp.size()) {
        throw std::invalid_argument(
            "SharedAutonomyArbitrator: v_human and v_prodmp must have the same dimension.");
    }

    // 1. Evaluate instantaneous agreement, then smooth it over time.
    const double measured_alpha = computeAgreementAlpha(v_human, v_prodmp, covariance_prodmp);
    const double alpha = params_.enable_smoothing ? smoothAlpha(measured_alpha)
                                                  : (alpha_state_ = measured_alpha);

    // 2. Confidence-based linear blend (arbitration law):
    //    v_cmd = alpha * v_prodmp + (1 - alpha) * v_human
    return alpha * v_prodmp + (1.0 - alpha) * v_human;
}

double SharedAutonomyArbitrator::computeAgreementAlpha(
    const Eigen::VectorXd & v_human,
    const Eigen::VectorXd & v_prodmp,
    const Eigen::MatrixXd & covariance_prodmp) {
    // Residual between the human intent and the ProDMP mean velocity.
    const Eigen::VectorXd residual = v_human - v_prodmp;

    // Squared Mahalanobis distance of the residual under the ProDMP velocity
    // distribution. This is proportional to the negative log-likelihood (up to
    // the normalisation constant) of the human input under N(v_prodmp, Sigma).
    const double mahalanobis_sq = mahalanobisSquared(residual, covariance_prodmp);

    // Map distance -> agreement score in (0, 1] with an exponential kernel.
    // d^2 = 0 (perfect agreement) -> 1; large d^2 (divergence) -> 0.
    const double raw_alpha = std::exp(-0.5 * scaling_factor_ * mahalanobis_sq);

    // Saturate to the configured authority bounds.
    return std::clamp(raw_alpha, params_.alpha_min, params_.alpha_max);
}

double SharedAutonomyArbitrator::mahalanobisSquared(
    const Eigen::VectorXd & residual,
    const Eigen::MatrixXd & covariance) const {
    const Eigen::Index n = residual.size();

    // Fall back to the squared Euclidean norm if the covariance is not a valid
    // square matrix matching the residual dimension. This keeps the arbitration
    // well defined even if a covariance message is missing or malformed.
    if (covariance.rows() != n || covariance.cols() != n) {
        return residual.squaredNorm();
    }

    // Regularise: Sigma_reg = Sigma + reg * I (symmetrised for safety).
    Eigen::MatrixXd sigma = 0.5 * (covariance + covariance.transpose());
    sigma.diagonal().array() += params_.covariance_regularization;

    // Solve Sigma * z = residual via robust LDLT (Sigma is symmetric PSD).
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(sigma);
    if (ldlt.info() != Eigen::Success) {
        return residual.squaredNorm();
    }

    const Eigen::VectorXd whitened = ldlt.solve(residual);
    const double distance_sq = residual.dot(whitened);

    // Guard against numerical negativity from ill-conditioned inputs.
    return distance_sq > 0.0 ? distance_sq : 0.0;
}

double SharedAutonomyArbitrator::smoothAlpha(double measured_alpha) {
    // Scalar Kalman filter with a constant-state (random-walk) model:
    //   predict:  P <- P + Q
    //   gain:     K = P / (P + R)
    //   update:   x <- x + K (z - x);   P <- (1 - K) P
    if (!filter_initialized_) {
        alpha_state_ = measured_alpha;
        alpha_covariance_ = params_.kalman_measurement_variance;
        filter_initialized_ = true;
        return std::clamp(alpha_state_, params_.alpha_min, params_.alpha_max);
    }

    // Prediction step.
    alpha_covariance_ += params_.kalman_process_variance;

    // Update step.
    const double denom = alpha_covariance_ + params_.kalman_measurement_variance;
    const double gain = denom > 0.0 ? alpha_covariance_ / denom : 0.0;
    alpha_state_ += gain * (measured_alpha - alpha_state_);
    alpha_covariance_ = (1.0 - gain) * alpha_covariance_;

    alpha_state_ = std::clamp(alpha_state_, params_.alpha_min, params_.alpha_max);
    return alpha_state_;
}

}  // namespace shared_autonomy
