/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    CardinalityEstimator.h
 * @brief   Estimators to be used when precise cardinality isn't useful.
 *
 */

#ifndef QUERYENGINE_CARDINALITYESTIMATOR_H
#define QUERYENGINE_CARDINALITYESTIMATOR_H

#include "RelAlgExecutionUnit.h"

#include "../Analyzer/Analyzer.h"
#include "Logger/Logger.h"

class QueryExecutionError;

// Return zero to use approximate group-buffer sizing, or throw the estimator error.
size_t handle_ndv_estimation_error(const QueryExecutionError& error, bool enhanced_retry);

class CardinalityEstimationRequired : public std::runtime_error {
 public:
  CardinalityEstimationRequired(const int64_t range)
      : std::runtime_error("CardinalityEstimationRequired"), range_(range) {}

  int64_t range() const { return range_; }

 private:
  const int64_t range_;
};

namespace Analyzer {

/*
 * @type  Estimator
 * @brief Infrastructure to define estimators which take an expression tuple, are called
 * for every row and need a buffer to track state.
 */
class Estimator : public Analyzer::Expr {
 public:
  Estimator() : Expr(SQLTypeInfo(kINT, true)){};

  // The tuple argument received by the estimator for every row.
  virtual const std::list<std::shared_ptr<Analyzer::Expr>>& getArgument() const = 0;

  // The size of the working buffer used by the estimator.
  virtual size_t getBufferSize() const = 0;

  // The name for the estimator runtime function which is called for every row.
  // The runtime function will receive four arguments:
  //   uint8_t* the pointer to the beginning of the estimator buffer
  //   uint32_t an estimator-specific runtime parameter
  //   uint8_t* the concatenated bytes for the argument tuple
  //   uint32_t the size of the argument tuple, in bytes
  virtual std::string getRuntimeFunctionName() const = 0;

  // Linear estimators use the buffer size. Other estimators may override this with
  // the parameter expected by their runtime function.
  virtual uint32_t getRuntimeFunctionParameter() const {
    return static_cast<uint32_t>(getBufferSize());
  }

  std::shared_ptr<Analyzer::Expr> deep_copy() const override {
    CHECK(false);
    return nullptr;
  }

  bool operator==(const Expr& rhs) const override {
    CHECK(false);
    return false;
  }

  std::string toString() const override {
    CHECK(false);
    return "";
  }
};

/*
 * @type  NDVEstimator
 * @brief Provides an estimate for the number of distinct tuples. Not a real
 *        Analyzer expression, it's only used in RelAlgExecutionUnit synthesized
 *        for the cardinality estimation before running an user-provided query.
 */
class NDVEstimator : public Analyzer::Estimator {
 public:
  NDVEstimator(const std::list<std::shared_ptr<Analyzer::Expr>>& expr_tuple)
      : expr_tuple_(expr_tuple) {}

  const std::list<std::shared_ptr<Analyzer::Expr>>& getArgument() const override {
    return expr_tuple_;
  }

  size_t getBufferSize() const override { return 1024 * 1024; }

  std::string getRuntimeFunctionName() const override {
    return "linear_probabilistic_count";
  }

 private:
  const std::list<std::shared_ptr<Analyzer::Expr>> expr_tuple_;
};

class LargeNDVEstimator : public NDVEstimator {
 public:
  LargeNDVEstimator(const std::list<std::shared_ptr<Analyzer::Expr>>& expr_tuple)
      : NDVEstimator(expr_tuple) {}

  size_t getBufferSize() const final;
};

class HllNDVEstimator : public NDVEstimator {
 public:
  static constexpr uint32_t kPrecisionBits{14};

  HllNDVEstimator(const std::list<std::shared_ptr<Analyzer::Expr>>& expr_tuple)
      : NDVEstimator(expr_tuple) {}

  size_t getBufferSize() const final {
    // GPU HLL registers use int32_t so they can be updated with atomicMax.
    return (size_t{1} << kPrecisionBits) * sizeof(int32_t);
  }

  std::string getRuntimeFunctionName() const final { return "hll_probabilistic_count"; }

  uint32_t getRuntimeFunctionParameter() const final { return kPrecisionBits; }
};

}  // namespace Analyzer

ResultSetPtr reduce_estimator_results(
    const RelAlgExecutionUnit& ra_exe_unit,
    std::vector<std::pair<ResultSetPtr, std::vector<size_t>>>& results_per_device,
    const size_t executor_id);

#endif  // QUERYENGINE_CARDINALITYESTIMATOR_H
