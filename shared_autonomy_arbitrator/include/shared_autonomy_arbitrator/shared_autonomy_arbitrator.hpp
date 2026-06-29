/**
 * @file shared_autonomy_arbitrator.hpp
 * @brief Arbitration module for blending ProDMP predictions with human teleoperation.
 *
 * This class implements the Arbitration Module of the Adaptive Confidence-Based
 * Shared Control architecture. It evaluates the agreement between the human's
 * intended Cartesian velocity and the ProDMP's predicted velocity distribution
 * N(v_prodmp, covariance_prodmp), and blends the two control streams according to
 * that agreement:
 *
 *     v_cmd = alpha * v_prodmp + (1 - alpha) * v_human
 *
 * The agreement factor alpha is derived from the squared Mahalanobis distance of
 * the human input with respect to the ProDMP velocity distribution and mapped to
 * [0, 1] through an exponential kernel (a likelihood-style score). A lightweight
 * scalar Kalman filter (the "Evaluation Module") smooths alpha over time to avoid
 * authority chattering between successive mid-frequency updates.
 *
 * Semantics:
 *   - Human input well inside the variance tube  -> alpha -> 1 (robot autonomy).
 *   - Human input diverging from the distribution -> alpha -> 0 (human authority).
 *
 * The class is pure computation (Eigen only, no ROS dependency) and is dimension
 * agnostic: it works for 3D linear, 6D full Cartesian twists, or any N-D vector.
 *
 * Thread-safety: a single instance is NOT internally synchronised. It is intended
 * to be owned and called from a single (mid-frequency) evaluation loop. The owning
 * ROS node is responsible for protecting shared inputs/outputs with a mutex.
 */

#pragma once

#include <Eigen/Dense>
#include <cmath>

namespace shared_autonomy {

/**
 * @brief Tuning parameters for the arbitration and the agreement evaluation.
 */
struct ArbitratorParams {
    /// Confidence scaling applied to the squared Mahalanobis distance
    /// (kappa). Larger values make the system less tolerant to human deviation,
    /// i.e. alpha decays faster as the human diverges from the ProDMP.
    double scaling_factor{1.0};

    /// Ridge term added to the covariance diagonal before inversion to keep the
    /// Mahalanobis computation numerically stable when the covariance is near
    /// singular (e.g. high-confidence phases with a very tight variance tube).
    double covariance_regularization{1.0e-6};

    /// Lower/upper saturation of the blending factor. alpha_max < 1 guarantees
    /// the human always keeps a minimum residual authority; alpha_min > 0 keeps
    /// a minimum amount of guidance if desired.
    double alpha_min{0.0};
    double alpha_max{1.0};

    /// Scalar Kalman filter tuning for temporal smoothing of alpha.
    /// process_variance (Q): how quickly the confidence is allowed to change.
    /// measurement_variance (R): how much the instantaneous measurement is trusted.
    double kalman_process_variance{0.05};
    double kalman_measurement_variance{0.25};

    /// Enables/disables the temporal Kalman smoothing of alpha.
    bool enable_smoothing{true};
};

class SharedAutonomyArbitrator {
public:
    SharedAutonomyArbitrator();
    explicit SharedAutonomyArbitrator(const ArbitratorParams & params);
    ~SharedAutonomyArbitrator() = default;

    /**
     * @brief Computes the blended velocity command for the QP controller.
     *
     * @param v_human Cartesian velocity twist commanded by the human via Haption.
     * @param v_prodmp Mean Cartesian velocity predicted by the ProDMP.
     * @param covariance_prodmp Time-varying covariance from the ProDMP distribution.
     * @return Eigen::VectorXd The blended N-D velocity command.
     *
     * @throws std::invalid_argument if v_human and v_prodmp have different sizes.
     */
    Eigen::VectorXd computeBlendedCommand(const Eigen::VectorXd& v_human,
                                          const Eigen::VectorXd& v_prodmp,
                                          const Eigen::MatrixXd& covariance_prodmp);

    /// Updates the tuning parameters (and keeps scaling_factor_ in sync).
    void setParams(const ArbitratorParams & params);

    /// Returns the current tuning parameters.
    const ArbitratorParams & getParams() const { return params_; }

    /// Returns the last (smoothed) blending factor alpha that was applied.
    double getLastAlpha() const { return alpha_state_; }

    /// Resets the internal temporal filter state.
    void reset();

private:
    /**
     * @brief Evaluates the agreement between human intent and robot prediction.
     *
     * Computes the squared Mahalanobis distance of the residual
     * (v_human - v_prodmp) under covariance_prodmp and maps it to an agreement
     * score in [0, 1] via exp(-0.5 * scaling_factor_ * d^2).
     *
     * @return double Instantaneous alpha blending factor [0, 1]. 1 means full
     *         robot autonomy (perfect agreement).
     */
    double computeAgreementAlpha(const Eigen::VectorXd& v_human,
                                 const Eigen::VectorXd& v_prodmp,
                                 const Eigen::MatrixXd& covariance_prodmp);

    /// Squared Mahalanobis distance r^T (Sigma + reg I)^-1 r, with graceful
    /// fallback to the squared Euclidean norm if the covariance is unusable.
    double mahalanobisSquared(const Eigen::VectorXd & residual,
                              const Eigen::MatrixXd & covariance) const;

    /// Scalar Kalman update used to temporally smooth the agreement factor.
    double smoothAlpha(double measured_alpha);

    ArbitratorParams params_;

    double scaling_factor_;     ///< Tuning parameter for confidence scaling.

    // Scalar Kalman filter state for temporal smoothing of alpha.
    double alpha_state_;        ///< Filtered alpha estimate (x_hat).
    double alpha_covariance_;   ///< Estimate variance (P).
    bool filter_initialized_;   ///< Whether the filter has been seeded.
};

}  // namespace shared_autonomy
