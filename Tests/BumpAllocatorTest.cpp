/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "TestHelpers.h"

#include <Catalog/Catalog.h>
#include <CudaMgr/CudaMgr.h>
#include <QueryEngine/GpuOomRetryPolicy.h>
#include <QueryEngine/ResultSet.h>
#include <QueryRunner/QueryRunner.h>

#include <gtest/gtest.h>

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

using QR = QueryRunner::QueryRunner;

extern bool g_allow_cpu_retry;
extern bool g_allow_query_step_cpu_retry;
extern bool g_enable_result_reduction_pipeline;
extern bool g_use_query_resultset_cache;
extern size_t g_max_memory_allocation_size;
extern size_t g_min_memory_allocation_size;
extern bool g_enable_bump_allocator;

namespace {

size_t g_num_gpus{0};
bool g_keep_data{false};
constexpr size_t row_count_per_gpu = 64;
constexpr size_t fixture_pool_bytes = 64UL << 20;
// BufferMgr rejects this at its configured slab limit, before device allocation.
constexpr size_t multifrag_request = fixture_pool_bytes + (1UL << 20);

bool skip_tests(const ExecutorDeviceType device_type) {
#ifdef HAVE_CUDA
  return device_type == ExecutorDeviceType::GPU && !QR::get()->gpusPresent();
#else
  return device_type == ExecutorDeviceType::GPU;
#endif
}

#define SKIP_NO_GPU()                                        \
  if (skip_tests(ExecutorDeviceType::GPU)) {                 \
    LOG(WARNING) << "GPU not available, skipping GPU tests"; \
  }

std::shared_ptr<ResultSet> run_multiple_agg(const std::string& query_str,
                                            const ExecutorDeviceType device_type) {
  return QR::get()->runSQL(query_str, device_type, true, true);
}

size_t test_row_count() {
  return row_count_per_gpu * g_num_gpus;
}

std::string select_test_rows_query() {
  return "SELECT t1.x + 0 FROM test t1 JOIN test t2 ON t1.x = t2.x WHERE t1.x < " +
         std::to_string(test_row_count()) + ";";
}

std::shared_ptr<ResultSet> run_with_fragment_budget() {
  // Even one 32-row output fragment exceeds this configured projection limit.
  g_max_memory_allocation_size = g_min_memory_allocation_size = 64;
  auto eo = QR::defaultExecutionOptionsForRunSQL();
  eo.allow_multifrag = false;
  return QR::get()->runSQL(select_test_rows_query(),
                           CompilationOptions::defaults(ExecutorDeviceType::GPU),
                           eo);
}

void expect_test_values(const std::shared_ptr<ResultSet>& rows) {
  std::vector<int64_t> actual;
  for (auto row = rows->getNextRow(false, false); !row.empty();
       row = rows->getNextRow(false, false)) {
    ASSERT_EQ(size_t(1), row.size());
    actual.push_back(TestHelpers::v<int64_t>(row.front()));
  }
  std::sort(actual.begin(), actual.end());
  ASSERT_EQ(test_row_count(), actual.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    EXPECT_EQ(static_cast<int64_t>(i), actual[i]);
  }
}

// Note: This assumes a homogenous GPU setup
struct GpuInfo {
  size_t global_memory_size;
  size_t num_gpus;
};

GpuInfo get_gpu_info() {
  auto cat = QR::get()->getCatalog();
  CHECK(cat);

  auto& data_mgr = cat->getDataMgr();
  auto cuda_mgr = data_mgr.getCudaMgr();
  CHECK(cuda_mgr);
  const auto device_props_vec = cuda_mgr->getAllDeviceProperties();
  CHECK_GE(device_props_vec.size(), size_t(1));
  return GpuInfo{device_props_vec.front().globalMem, device_props_vec.size()};
}

bool setup() {
  // Only initialize the QueryRunner once. We will reset the system catalog using the
  // resetWithParameters method as needed for each test.
  QR::init(BASE_PATH, /*udf_filename=*/"", /*max_gpu_mem=*/fixture_pool_bytes);

  if (!QR::get()->gpusPresent()) {
    LOG(WARNING) << "No GPUs detected. Skipping all Bump Allocator tests.";
    return false;
  }

  const auto gpu_info = get_gpu_info();
  g_num_gpus = gpu_info.num_gpus;  // Using the global to pass into tests
  return true;
}

}  // namespace

TEST(GpuOomRetryPolicy, FragmentFailure) {
  using heavyai::ErrorCode;
  const auto oom = static_cast<int32_t>(ErrorCode::OUT_OF_GPU_MEM);
  const auto host = static_cast<int32_t>(ErrorCode::OUT_OF_CPU_MEM);
  const auto interrupt = static_cast<int32_t>(ErrorCode::INTERRUPTED);
  const auto slots = static_cast<int32_t>(ErrorCode::OUT_OF_SLOTS);
  for (bool cpu : {false, true}) {
    for (bool step : {false, true}) {
      for (auto code : {-17, slots, oom, host, interrupt}) {
        const auto failure =
            gpu_oom_retry::fragment_failure(oom, code, true, true, cpu, step);
        const auto expected = code == -17 || code == slots ? oom : code;
        EXPECT_EQ(expected, failure.error);
        EXPECT_EQ(cpu && step && (expected == oom || expected == host),
                  failure.restart_step_on_cpu);
        const auto legacy =
            gpu_oom_retry::fragment_failure(oom, code, false, false, cpu, step);
        EXPECT_EQ(code, legacy.error);
        EXPECT_FALSE(legacy.restart_step_on_cpu);
        const auto unshrunk =
            gpu_oom_retry::fragment_failure(oom, code, false, true, cpu, step);
        EXPECT_EQ(code, unshrunk.error);
      }
    }
  }
}

class LowGpuBufferMemory : public ::testing::Test {
 public:
  void SetUp() override {
    const std::string drop_table_stmt{"DROP TABLE IF EXISTS test;"};
    QR::get()->runDDLStatement(drop_table_stmt);
    const std::string create_table_stmt{
        "CREATE TABLE test (x INT, y BIGINT) WITH (FRAGMENT_SIZE=32);"};
    QR::get()->runDDLStatement(create_table_stmt);

    // Insert enough data to just barely overflow
    for (size_t i = 0; i < test_row_count(); i++) {
      const std::string insert_stmt{"INSERT INTO test VALUES (" + std::to_string(i) +
                                    ", " + std::to_string(i) + ");"};
      run_multiple_agg(insert_stmt, ExecutorDeviceType::CPU);
    }

    g_max_memory_allocation_size = g_min_memory_allocation_size = multifrag_request;
    g_enable_result_reduction_pipeline = g_use_query_resultset_cache = false;
    g_allow_query_step_cpu_retry = g_allow_cpu_retry = false;
    g_enable_gpu_oom_retry_policy = true;
  }

  void TearDown() override {
    if (!g_keep_data) {
      const std::string drop_table_stmt{"DROP TABLE IF EXISTS test;"};
      QR::get()->runDDLStatement(drop_table_stmt);
    }

    g_max_memory_allocation_size = saved_max_;
    g_min_memory_allocation_size = saved_min_;
    g_allow_cpu_retry = saved_cpu_;
    g_allow_query_step_cpu_retry = saved_step_;
    g_enable_gpu_oom_retry_policy = saved_policy_;
    g_enable_result_reduction_pipeline = saved_pipeline_;
    g_use_query_resultset_cache = saved_recycle_;
  }

 private:
  const size_t saved_max_{g_max_memory_allocation_size},
      saved_min_{g_min_memory_allocation_size};
  const bool saved_cpu_{g_allow_cpu_retry}, saved_step_{g_allow_query_step_cpu_retry};
  const bool saved_policy_{g_enable_gpu_oom_retry_policy},
      saved_pipeline_{g_enable_result_reduction_pipeline};
  const bool saved_recycle_{g_use_query_resultset_cache};
};

TEST_F(LowGpuBufferMemory, CPUMode) {
  // Baseline correctness
  auto result_rows = run_multiple_agg(select_test_rows_query(), ExecutorDeviceType::CPU);
  ASSERT_EQ(result_rows->getDeviceType(), ExecutorDeviceType::CPU);
  ASSERT_EQ(result_rows->rowCount(), test_row_count());
}

TEST_F(LowGpuBufferMemory, OutOfMemory) {
  g_enable_gpu_oom_retry_policy = false;
  g_allow_query_step_cpu_retry = true;
  try {
    run_multiple_agg("SELECT x FROM test WHERE x < 500;", ExecutorDeviceType::GPU);
    FAIL() << "Expected a terminal GPU allocation error";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ("Query ran out of GPU memory, unable to automatically retry on CPU",
                 e.what());
  }
}

TEST_F(LowGpuBufferMemory, FragmentDoesNotFit) {
  g_allow_query_step_cpu_retry = true;
  try {
    run_with_fragment_budget();
    FAIL() << "Expected a terminal GPU allocation error";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ("Query ran out of GPU memory, unable to automatically retry on CPU",
                 e.what());
  }
}

TEST_F(LowGpuBufferMemory, OOMRetryOnGpuKernelPerFragment) {
  SKIP_NO_GPU();

  // CPU retry is disabled in this fixture. The GPU path should recover by
  // shrinking execution to kernel-per-fragment instead of punting to CPU.
  try {
    auto result_rows =
        run_multiple_agg(select_test_rows_query(), ExecutorDeviceType::GPU);
    ASSERT_EQ(result_rows->getDeviceType(), ExecutorDeviceType::GPU);
    ASSERT_EQ(result_rows->rowCount(), test_row_count());
    expect_test_values(result_rows);
  } catch (const std::exception& e) {
    ASSERT_TRUE(false) << "Expected GPU kernel-per-fragment retry to recover. "
                       << "Query threw: " << e.what();
  }
}

class LowGpuBufferMemoryCpuRetry : public LowGpuBufferMemory {
 public:
  void SetUp() override {
    LowGpuBufferMemory::SetUp();
    g_allow_cpu_retry = true;
  }
};

TEST_F(LowGpuBufferMemoryCpuRetry, OOMRecoveryPrefersGpuBeforeCpuFallback) {
  SKIP_NO_GPU();

  try {
    auto result_rows =
        run_multiple_agg(select_test_rows_query(), ExecutorDeviceType::GPU);
    // CPU fallback is available, but the lower-cost kernel-per-fragment GPU retry
    // should recover first.
    ASSERT_EQ(result_rows->getDeviceType(), ExecutorDeviceType::GPU);
    ASSERT_EQ(result_rows->rowCount(), test_row_count());
    expect_test_values(result_rows);
  } catch (const std::exception& e) {
    ASSERT_TRUE(false) << "Expected query to not throw exception. Query threw: "
                       << e.what();
  }
}

TEST_F(LowGpuBufferMemoryCpuRetry, ExhaustedFragmentsFinishOnCpu) {
  const auto rows = run_with_fragment_budget();
  ASSERT_EQ(ExecutorDeviceType::CPU, rows->getDeviceType());
  EXPECT_EQ(test_row_count(), rows->rowCount());
  expect_test_values(rows);
}

class MediumGpuBufferMemory : public ::testing::Test {
 public:
  void SetUp() override {
    const std::string drop_table_stmt{"DROP TABLE IF EXISTS test;"};
    QR::get()->runDDLStatement(drop_table_stmt);
    const std::string create_table_stmt{
        "CREATE TABLE test (x INT, y BIGINT) WITH (FRAGMENT_SIZE=32);"};
    QR::get()->runDDLStatement(create_table_stmt);

    // Insert enough data to just barely overflow
    for (size_t i = 0; i < test_row_count(); i++) {
      const std::string insert_stmt{"INSERT INTO test VALUES (" + std::to_string(i) +
                                    ", " + std::to_string(i) + ");"};
      run_multiple_agg(insert_stmt, ExecutorDeviceType::CPU);
    }

    max_mem_allocation_state_ = g_max_memory_allocation_size;
    g_max_memory_allocation_size = 512;

    // CPU retry off to disable automatic punt to CPU
    allow_cpu_retry_state_ = g_allow_cpu_retry;
    g_allow_cpu_retry = false;
  }

  void TearDown() override {
    if (!g_keep_data) {
      const std::string drop_table_stmt{"DROP TABLE IF EXISTS test;"};
      QR::get()->runDDLStatement(drop_table_stmt);
    }

    g_max_memory_allocation_size = max_mem_allocation_state_;

    g_allow_cpu_retry = allow_cpu_retry_state_;
  }

 private:
  size_t max_mem_allocation_state_;
  bool allow_cpu_retry_state_;
};

TEST_F(MediumGpuBufferMemory, OutOfSlots) {
  SKIP_NO_GPU();

  try {
    run_multiple_agg("SELECT x FROM test WHERE x < 5000;", ExecutorDeviceType::GPU);
    ASSERT_TRUE(false) << "Expected query to throw exception";
  } catch (const std::exception& e) {
    ASSERT_EQ(std::string(e.what()),
              std::string{"Ran out of slots in the query output buffer"});
  }
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);

  namespace po = boost::program_options;

  po::options_description desc("Options");

  // these two are here to allow passing correctly google testing parameters
  desc.add_options()("gtest_list_tests", "list all tests");
  desc.add_options()("gtest_filter", "filters tests, use --help for details");
  desc.add_options()("keep-data",
                     "Don't drop tables at the end of the tests. Note that individual "
                     "tests may still create and drop tables. Use in combination with "
                     "--gtest_filter to preserve tables for a specific test group.");
  desc.add_options()(
      "test-help",
      "Print all BumpAllocatorTest specific options (for gtest options use `--help`).");

  logger::LogOptions log_options(argv[0]);
  log_options.max_files_ = 0;  // stderr only by default
  log_options.set_base_path(BASE_PATH);
  desc.add(log_options.get_options());

  po::variables_map vm;
  po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
  po::notify(vm);

  if (vm.count("test-help")) {
    std::cout << "Usage: BumpAllocatorTest" << std::endl << std::endl;
    std::cout << desc << std::endl;
    return 0;
  }

  if (vm.count("keep-data")) {
    g_keep_data = true;
  }

  logger::init(log_options);

  g_enable_bump_allocator = true;

  if (!setup()) {
    // No GPUs detected, bypass the test
    QR::reset();
    return 0;
  }

  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  QR::reset();
  return err;
}
