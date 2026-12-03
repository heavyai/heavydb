/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryEngine/CardinalityEstimator.h"
#include "QueryEngine/ErrorHandling.h"
#include "QueryEngine/Execute.h"

#include <gtest/gtest.h>

TEST(NdvEstimatorError, DefaultGpuOomRequestsCpuRetry) {
  const QueryExecutionError error(ErrorCode::OUT_OF_GPU_MEM, "estimator allocation");
  try {
    handle_ndv_estimation_error(error, false);
    FAIL() << "Expected a CPU retry";
  } catch (const QueryMustRunOnCpu& retry) {
    EXPECT_STREQ(error.what(), retry.what());
  }
}

TEST(NdvEstimatorError, EnhancedGpuOomUsesApproximateSizing) {
  EXPECT_EQ(
      size_t{0},
      handle_ndv_estimation_error(QueryExecutionError(ErrorCode::OUT_OF_GPU_MEM), true));
}

TEST(NdvEstimatorError, UnrelatedErrorKeepsDiagnostic) {
  const QueryExecutionError error(ErrorCode::DIV_BY_ZERO);
  for (const bool enhanced_retry : {false, true}) {
    SCOPED_TRACE(enhanced_retry);
    try {
      handle_ndv_estimation_error(error, enhanced_retry);
      FAIL() << "Expected an estimator error";
    } catch (const QueryMustRunOnCpu&) {
      FAIL() << "Division by zero must not trigger a CPU retry";
    } catch (const std::runtime_error& e) {
      EXPECT_STREQ(
          "Failed to run the cardinality estimation query: DIV_BY_ZERO: "
          "Division by zero",
          e.what());
    }
  }
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
