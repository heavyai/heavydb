/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file CommandLineTest.cpp
 * @brief Test suite for executables, scripts, their respecitve flags,
 * and other functionality invoked from the command line.
 *
 */

#include <gtest/gtest.h>
#include <boost/algorithm/string.hpp>
#include <boost/filesystem.hpp>
#include <boost/process.hpp>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "Logger/Logger.h"
#include "Shared/SysDefinitions.h"
#include "Shared/scope.h"
#include "TestHelpers.h"
#include "ThriftHandler/CommandLineOptions.h"

namespace bp = boost::process;
namespace bf = boost::filesystem;
using path = bf::path;

namespace {
bool find_file(const path& root, const path& fileName, path& result) {
  bool found = false;
  const bf::recursive_directory_iterator begin(root), end;
  const auto it = std::find_if(begin, end, [&fileName](const bf::directory_entry& e) {
    return e.path().filename() == fileName;
  });

  if (it != end) {
    result = it->path();
    found = true;
  }

  return found;
}

int parse_server_option(const char* option = nullptr) {
  const auto data = (bf::temp_directory_path() / bf::unique_path()).string();
  if (!bf::create_directory(data)) {
    throw std::runtime_error("Could not create a private parser data directory");
  }
  ScopeGuard cleanup = [&] { bf::remove_all(data); };
  const char* argv[] = {"heavydb", "--data", data.c_str(), option, nullptr};
  CommandLineOptions options(argv[0]);
  if (const auto rc = options.parse_command_line(option ? 4 : 3, argv, false)) {
    return *rc;  // Usage errors and early exits (including --help).
  }
  std::cerr << "effective pipeline=" << (g_enable_result_reduction_pipeline ? 1 : 0)
            << " watchdog_rows=" << g_watchdog_max_projected_rows_per_device << ";\n";
  return EXIT_SUCCESS;
}
}  // namespace

class ServerOptionDeathTest : public testing::Test {
 protected:
  // Re-exec: the parser writes globals and some Boost defaults are read from them.
  void SetUp() override { testing::FLAGS_gtest_death_test_style = "threadsafe"; }
};

TEST_F(ServerOptionDeathTest, Defaults) {
  ASSERT_EXIT(std::_Exit(parse_server_option()),
              testing::ExitedWithCode(EXIT_SUCCESS),
              "effective pipeline=0 watchdog_rows=128000000;");
}

TEST_F(ServerOptionDeathTest, BareResultReductionPipeline) {
  ASSERT_EXIT(std::_Exit(parse_server_option("--enable-result-reduction-pipeline")),
              testing::ExitedWithCode(EXIT_SUCCESS),
              "effective pipeline=1 watchdog_rows=");
}

TEST_F(ServerOptionDeathTest, ExplicitlyDisableResultReductionPipeline) {
  ASSERT_EXIT(std::_Exit(parse_server_option("--enable-result-reduction-pipeline=false")),
              testing::ExitedWithCode(EXIT_SUCCESS),
              "effective pipeline=0 watchdog_rows=");
}

TEST_F(ServerOptionDeathTest, RejectRemovedGpuAlias) {
  ASSERT_EXIT(std::_Exit(parse_server_option("--enable-gpu-result-reduction-pipeline")),
              testing::ExitedWithCode(1),
              "Usage Error: .*option.*enable-gpu-result-reduction-pipeline");
}

TEST_F(ServerOptionDeathTest, WatchdogRowLimitReachesExecutor) {
  ASSERT_EXIT(
      std::_Exit(parse_server_option("--watchdog-max-projected-rows-per-device=17003")),
      testing::ExitedWithCode(EXIT_SUCCESS),
      "effective pipeline=0 watchdog_rows=17003;");
}

// Class to test the initheavy executable.
class InitDBTest : public testing::Test {
 private:
  path initdb_;
  const std::string temp_dir_ = "temp_data";
  const std::string nonexistant_dir_ = "temp_data2";

 protected:
  void SetUp() override {
    bf::remove_all(temp_dir_);
    bf::remove_all(nonexistant_dir_);
    ASSERT_FALSE(bf::exists(temp_dir_));
    ASSERT_FALSE(bf::exists(nonexistant_dir_));
    bf::create_directory(temp_dir_);
    ASSERT_TRUE(find_file(bf::relative(path("../")), "initheavy", initdb_));
  }
  void TearDown() override {
    bf::remove_all(temp_dir_);
    bf::remove_all(nonexistant_dir_);
  }

 public:
  path get_executable() const { return initdb_; }
  const std::string get_temp_dir() const { return temp_dir_; }
  const std::string get_nonexistant_dir() const { return nonexistant_dir_; }
};

// Contains the a testcase that involves running an executable.
class CommandLineTestcase {
 private:
  path executable_;
  int expected_return_code_;
  std::string flags, expected_std_out_, expected_std_err_;
  std::string std_out_line_, std_err_line_, std_out_string_ = "", std_err_string_ = "";
  bp::ipstream std_out_pipe_, std_err_pipe_;

#ifdef HAVE_ASAN
  // clang-format off
  // If any ASAN suppressions were used, it will be added to stderr. Example:
  // -----------------------------------------------------
  // Suppressions used:
  //   count      bytes template
  //       6        144 _GLOBAL__sub_I_common.cpp
  //       3         72 _GLOBAL__sub_I_register_serializable.cpp
  //       2         48 oneapi::dal::detail::serializable_registry::register_default_factory
  // -----------------------------------------------------
  // Erase these from std_err_string.
  // clang-format on
  void erase_asan_report(std::string& std_err_string) {
    std::string const delimiter = "-----------------------------------------------------";
    size_t start_pos = std_err_string.find(delimiter);
    if (start_pos != std::string::npos) {
      size_t end_pos = std_err_string.find(delimiter, start_pos + delimiter.length());
      if (end_pos != std::string::npos) {
        std_err_string.erase(start_pos, end_pos - start_pos + delimiter.length());
      }
    }
  }
#endif

  // Runs the testcase and evalutates return code, stdErr, and stdOut.
  void evaluate() {
    int returnCode = bp::system(executable_.string() + " " + flags,
                                bp::std_out > std_out_pipe_,
                                bp::std_err > std_err_pipe_);
    while (std::getline(std_out_pipe_, std_out_line_)) {
      std_out_string_ += std_out_line_;
    }
    while (std::getline(std_err_pipe_, std_err_line_)) {
      if (boost::starts_with(std_err_line_, "Picked up JAVA_TOOL_OPTIONS:")) {
        continue;
      }
      std_err_string_ += std_err_line_;
    }
#ifdef HAVE_ASAN
    erase_asan_report(std_err_string_);
#endif
    // Since we are using raw strings, prune out any newlines.
    boost::erase_all(expected_std_out_, "\n");
    boost::erase_all(expected_std_err_, "\n");

    ASSERT_EQ(returnCode, expected_return_code_)
        << "std_out_string_(" << std_out_string_ << ") expected_std_out_("
        << expected_std_out_ << ") std_err_string_(" << std_err_string_
        << ") expected_std_err_(" << expected_std_err_ << ')';
    ASSERT_EQ(std_out_string_, expected_std_out_);
    ASSERT_EQ(std_err_string_, expected_std_err_);
  }

 public:
  CommandLineTestcase(path e, std::string f, bool rc, std::string so, std::string se)
      : executable_(e)
      , expected_return_code_(rc)
      , flags(f)
      , expected_std_out_(so)
      , expected_std_err_(se) {
    evaluate();
  }
};

// No data directory specified.
TEST_F(InitDBTest, NoDataFlag) {
  CommandLineTestcase(get_executable(),
                      "",
                      1,
                      "",
                      "Usage Error: the option '--data' is required but missing");
}
// Help flag.
TEST_F(InitDBTest, Help) {
  CommandLineTestcase(get_executable(),
                      "-h",
                      0,
                      R"(Options:
  -h [ --help ]                         Print help messages 
  --data arg                            Directory path to HeavyDB catalogs
  -f [ --force ]                        Force overwriting of existing HeavyDB 
                                        instance
  --skip-geo                            Skip inserting sample geo data
  --enable-thrift-logs [=arg(=1)] (=0)  Enable writing messages directly from 
                                        thrift to stdout/stderr.

Logging:
  --log-directory arg (="log")          Logging directory. May be relative to 
                                        data directory, or absolute.
  --log-file-name arg (=initheavy.{SEVERITY}.%Y%m%d-%H%M%S.log)
                                        Log file name relative to 
                                        log-directory.
  --log-symlink arg (=initheavy.{SEVERITY})
                                        Symlink to active log.
  --log-severity arg (=INFO)            Log to file severity level: INFO 
                                        WARNING ERROR FATAL
  --log-severity-clog arg (=ERROR)      Log to console severity level: INFO 
                                        WARNING ERROR FATAL
  --log-channels arg                    Log channel debug info: IR PTX ASM 
                                        EXECUTOR
  --log-auto-flush arg (=1)             Flush logging buffer to file after each
                                        message.
  --log-max-files arg (=100)            Maximum number of log files to keep.
  --log-min-free-space arg (=20971520)  Minimum number of bytes left on device 
                                        before oldest log files are deleted.
  --log-rotate-daily arg (=1)           Start new log files at midnight.
  --log-rotation-size arg (=10485760)   Maximum file size in bytes before new 
                                        log files are started.)",
                      "");
}
// Base case - empty directory to init.
TEST_F(InitDBTest, EmptyDir) {
  CommandLineTestcase(get_executable(), get_temp_dir(), 0, "", "");
}
// Blocked by existing database.
TEST_F(InitDBTest, AlreadyInit) {
  CommandLineTestcase(get_executable(), get_temp_dir(), 0, "", "");
  CommandLineTestcase(get_executable(),
                      get_temp_dir(),
                      1,
                      "",
                      "HeavyDB catalogs directory already exists at " + get_temp_dir() +
                          "/" + shared::kCatalogDirectoryName +
                          ". Use -f to force reinitialization.");
}
// Blocked by existing cache.
TEST_F(InitDBTest, ExistingCache) {
  boost::filesystem::create_directory(get_temp_dir() + "/" +
                                      shared::kDefaultDiskCacheDirName);
  CommandLineTestcase(get_executable(),
                      get_temp_dir(),
                      1,
                      "",
                      "HeavyDB disk cache already exists at " + get_temp_dir() + "/" +
                          shared::kDefaultDiskCacheDirName +
                          ". Use -f to force reinitialization.");
}
// Override existing database.
TEST_F(InitDBTest, Force) {
  CommandLineTestcase(get_executable(), get_temp_dir(), 0, "", "");
  CommandLineTestcase(get_executable(), get_temp_dir() + " -f", 0, "", "");
}
// Override existing cache
TEST_F(InitDBTest, ForceCache) {
  boost::filesystem::create_directory(get_temp_dir() + "/" +
                                      shared::kDefaultDiskCacheDirName);
  boost::filesystem::create_directory(get_temp_dir() + "/" +
                                      shared::kDefaultDiskCacheDirName + "/temp");
  CommandLineTestcase(get_executable(), get_temp_dir() + " -f", 0, "", "");
  ASSERT_FALSE(boost::filesystem::exists(get_temp_dir() + "/" +
                                         shared::kDefaultDiskCacheDirName + "/temp"));
}
// Data directory does not exist.
TEST_F(InitDBTest, MissingDir) {
  CommandLineTestcase(get_executable(),
                      get_nonexistant_dir(),
                      1,
                      "",
                      "Catalog basepath " + get_nonexistant_dir() + " does not exist.");
}

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  return err;
}
