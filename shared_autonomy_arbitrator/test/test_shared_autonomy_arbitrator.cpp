/**
 * @file test_shared_autonomy_arbitrator.cpp
 * @brief Unit tests for the confidence-based shared-control arbitration law.
 */

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "shared_autonomy_arbitrator/shared_autonomy_arbitrator.hpp"

using shared_autonomy::ArbitratorParams;
using shared_autonomy::SharedAutonomyArbitrator;

namespace {

ArbitratorParams instant_params() {
    ArbitratorParams params;
    params.scaling_factor = 1.0;
    params.enable_smoothing = false;  // test the instantaneous law
    return params;
}

Eigen::VectorXd make_twist(double vx, double vy, double vz) {
    Eigen::VectorXd v(6);
    v << vx, vy, vz, 0.0, 0.0, 0.0;
    return v;
}

}  // namespace

TEST(SharedAutonomyArbitrator, PerfectAgreementYieldsFullAutonomy) {
    SharedAutonomyArbitrator arb(instant_params());
    const Eigen::VectorXd v_prodmp = make_twist(0.1, 0.0, 0.0);
    const Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(6, 6) * 0.01;

    const Eigen::VectorXd cmd = arb.computeBlendedCommand(v_prodmp, v_prodmp, cov);

    EXPECT_GT(arb.getLastAlpha(), 0.99);
    EXPECT_NEAR(cmd(0), v_prodmp(0), 1e-6);
}

TEST(SharedAutonomyArbitrator, StrongDivergenceYieldsHumanAuthority) {
    SharedAutonomyArbitrator arb(instant_params());
    const Eigen::VectorXd v_prodmp = make_twist(0.1, 0.0, 0.0);
    const Eigen::VectorXd v_human = make_twist(-0.5, 0.4, 0.0);
    const Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(6, 6) * 0.01;

    const Eigen::VectorXd cmd = arb.computeBlendedCommand(v_human, v_prodmp, cov);

    EXPECT_LT(arb.getLastAlpha(), 0.05);
    EXPECT_LT((cmd - v_human).norm(), 1e-2);
}

TEST(SharedAutonomyArbitrator, WiderTubeIsMoreTolerant) {
    SharedAutonomyArbitrator arb(instant_params());
    const Eigen::VectorXd v_prodmp = make_twist(0.1, 0.0, 0.0);
    const Eigen::VectorXd v_human = make_twist(-0.5, 0.4, 0.0);

    arb.computeBlendedCommand(v_human, v_prodmp, Eigen::MatrixXd::Identity(6, 6) * 0.01);
    const double tight_alpha = arb.getLastAlpha();
    arb.computeBlendedCommand(v_human, v_prodmp, Eigen::MatrixXd::Identity(6, 6) * 1.0);
    const double wide_alpha = arb.getLastAlpha();

    EXPECT_GT(wide_alpha, tight_alpha);
}

TEST(SharedAutonomyArbitrator, MalformedCovarianceFallsBackGracefully) {
    SharedAutonomyArbitrator arb(instant_params());
    const Eigen::VectorXd v_prodmp = make_twist(0.1, 0.0, 0.0);
    const Eigen::VectorXd v_human = make_twist(-0.5, 0.4, 0.0);
    const Eigen::MatrixXd bad_cov = Eigen::MatrixXd::Identity(3, 3);  // wrong size

    EXPECT_NO_THROW(arb.computeBlendedCommand(v_human, v_prodmp, bad_cov));
}

TEST(SharedAutonomyArbitrator, DimensionMismatchThrows) {
    SharedAutonomyArbitrator arb(instant_params());
    const Eigen::VectorXd a = Eigen::VectorXd::Zero(3);
    const Eigen::VectorXd b = Eigen::VectorXd::Zero(6);
    const Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(6, 6);

    EXPECT_THROW(arb.computeBlendedCommand(a, b, cov), std::invalid_argument);
}

TEST(SharedAutonomyArbitrator, KalmanSmoothingRampsMonotonically) {
    ArbitratorParams params;
    params.scaling_factor = 1.0;
    params.enable_smoothing = true;
    SharedAutonomyArbitrator arb(params);

    const Eigen::VectorXd v_prodmp = make_twist(0.1, 0.0, 0.0);
    const Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(6, 6) * 0.01;

    double previous = -1.0;
    for (int i = 0; i < 20; ++i) {
        arb.computeBlendedCommand(v_prodmp, v_prodmp, cov);  // perfect agreement
        const double alpha = arb.getLastAlpha();
        EXPECT_GE(alpha + 1e-9, previous);
        previous = alpha;
    }
    EXPECT_GT(previous, 0.9);
}

TEST(SharedAutonomyArbitrator, ResetClearsFilterState) {
    ArbitratorParams params;
    params.enable_smoothing = true;
    SharedAutonomyArbitrator arb(params);

    const Eigen::VectorXd v_prodmp = make_twist(0.1, 0.0, 0.0);
    const Eigen::VectorXd v_human = make_twist(-0.5, 0.4, 0.0);
    const Eigen::MatrixXd cov = Eigen::MatrixXd::Identity(6, 6) * 0.01;

    for (int i = 0; i < 10; ++i) {
        arb.computeBlendedCommand(v_human, v_prodmp, cov);
    }
    arb.reset();
    EXPECT_DOUBLE_EQ(arb.getLastAlpha(), params.alpha_max);
}
