/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <Tests/TestHelpers.h>

#include <algorithm>
#include <fstream>
#include <limits>
#include <string>

#include <gtest/gtest.h>
#include <ogrsf_frmts.h>

#include <boost/algorithm/string.hpp>
#include <boost/filesystem.hpp>
#include <boost/iostreams/copy.hpp>
#include <boost/iostreams/filter/gzip.hpp>
#include <boost/iostreams/filtering_streambuf.hpp>
#include <boost/process.hpp>
#include <boost/program_options.hpp>
#include <boost/range/combine.hpp>

#include "Archive/PosixFileArchive.h"
#include "Catalog/Catalog.h"
#ifdef HAVE_AWS_S3
#include "AwsHelpers.h"
#include "DataMgr/HeavyDbAwsSdk.h"
#endif  // HAVE_AWS_S3
#include "DataMgr/ForeignStorage/RegexFileBufferParser.h"
#include "Fragmenter/RasterFragmenter.h"
#include "Geospatial/ColumnNames.h"
#include "Geospatial/GDAL.h"
#include "Geospatial/Types.h"
#include "ImportExport/DelimitedParserUtils.h"
#include "ImportExport/Importer.h"
#include "ImportExport/ParquetImportThreadPlanner.h"
#include "QueryEngine/ResultSet.h"
#include "Shared/Encryption.h"
#include "Shared/SysDefinitions.h"
#include "Shared/file_path_util.h"
#include "Shared/import_helpers.h"
#include "Shared/misc.h"
#include "Shared/scope.h"
#include "Shared/timedate.h"

#include "DBHandlerTestHelpers.h"
#include "ThriftHandler/DBHandler.h"

#include "ImportExport/ForeignDataImporter.h"
#include "ImportExport/RasterImporter.h"

#ifdef EE_FSI_ODBC
#include "DataMgr/ForeignStorage/ODBC/odbc_utils.h"
#include "OdbcFsiTestHelper.h"
#endif  // def(EE_FSI_ODBC)

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

using namespace std;
using namespace TestHelpers;

extern bool g_enable_debug_timer;
extern bool g_use_date_in_days_default_encoding;
extern bool g_enable_fsi;
extern bool g_enable_s3_fsi;

extern bool g_enable_legacy_delimited_import;
#ifdef ENABLE_IMPORT_PARQUET
extern bool g_enable_legacy_parquet_import;
#endif
extern bool g_enable_legacy_raster_import;
#ifdef EE_FSI_ODBC
extern bool g_enable_fsi_odbc_import;
#endif
extern bool g_enable_fsi_regex_import;

extern bool g_export_timestamps_in_iso_format;
extern size_t g_max_import_num_fragment_buffered;

namespace {
#ifdef HAVE_AWS_S3
std::string get_source_type(const std::string& file_type) {
  auto upper_type = to_upper(file_type);
  if (upper_type == "CSV" || upper_type == "LEGACY_CSV") {
    return "DELIMITED_FILE";
  } else if (upper_type == "REGEX_PARSER") {
    return "REGEX_PARSED_FILE";
  } else if (upper_type == "PARQUET" || upper_type == "LEGACY_PARQUET") {
    return "PARQUET_FILE";
  } else {
    UNREACHABLE();
  }
  return {};
}

std::string get_extension(const std::string& file_type) {
  if (auto upper_type = to_upper(file_type);
      upper_type == "CSV" || upper_type == "REGEX_PARSER" || upper_type == "LEGACY_CSV") {
    return "csv";
  } else if (upper_type == "PARQUET" || upper_type == "LEGACY_PARQUET") {
    return "parquet";
  } else {
    UNREACHABLE();
  }
  return {};
}
#endif  // HAVE_AWS_S3

// GDAL versions differ in how they space GeoJSON. Keep whitespace inside
// strings significant.
std::string remove_json_whitespace(std::string_view line) {
  std::string result;
  result.reserve(line.size());
  bool in_string = false;
  bool escaped = false;
  for (const char ch : line) {
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (ch == '\\') {
        escaped = true;
      } else if (ch == '"') {
        in_string = false;
      }
    } else if (ch == '"') {
      in_string = true;
    } else if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      continue;
    }
    result.push_back(ch);
  }
  return result;
}

TEST(GeoJsonExportComparison, PreservesWhitespaceInsideStrings) {
  EXPECT_EQ(remove_json_whitespace(R"({ "text": "a \"b c" , "value": 4 })"),
            R"({"text":"a \"b c","value":4})");
}

std::string repeat_regex(size_t repeat_count, const std::string& regex) {
  std::string repeated_regex;
  for (size_t i = 0; i < repeat_count; i++) {
    if (!repeated_regex.empty()) {
      repeated_regex += "\\s*,\\s*";
    }
    repeated_regex += regex;
  }
  return repeated_regex;
}

std::string get_line_regex(size_t column_count) {
  return repeat_regex(column_count, "\"?([^,\"]*)\"?");
}

std::string get_line_array_regex(size_t column_count) {
  return repeat_regex(column_count, "(\\{[^\\}]+\\}|NULL|)");
}

std::string get_line_geo_regex(size_t column_count) {
  return repeat_regex(column_count,
                      "\"?((?:POINT|MULTIPOINT|LINESTRING|MULTILINESTRING|POLYGON|"
                      "MULTIPOLYGON)[^\"]+|\\\\N)\"?");
}

std::string get_raster_dir() {
  return boost::filesystem::canonical("../../Tests/Import/datafiles/raster/").string();
}
}  // namespace

namespace {

bool g_regenerate_export_test_reference_files = false;
bool g_run_odbc{false};
bool g_run_minio{false};
std::string g_minio_hostname{"localhost"};

std::string options_to_string(const std::map<std::string, std::string>& options,
                              bool seperate = true) {
  std::string options_str;
  for (auto const& [key, val] : options) {
    options_str += (seperate ? "," : "") + key + "='" + val + "'";
    seperate = true;
  }
  return options_str;
}

std::string TypeToString(SQLTypes type) {
  return SQLTypeInfo(type, false).get_type_name();
}

void d(const SQLTypes expected_type, const std::string& str) {
  auto detected_type = import_export::Detector::detect_sqltype(str);
  EXPECT_EQ(TypeToString(expected_type), TypeToString(detected_type))
      << "String: " << str;
}

std::string get_import_id(const std::string& copy_from_source) {
  return boost::filesystem::path(copy_from_source).filename().string();
}

TEST(ParquetImportThreadPlannerTest, BalancesBudgetAcrossFragments) {
  const auto plan = import_export::plan_parquet_import_threads(72, 16, 9);

  EXPECT_EQ(plan.threads_per_fragment, 8U);
  EXPECT_EQ(plan.concurrent_fragments, 9U);
}

TEST(ParquetImportThreadPlannerTest, ReturnsUnusedFragmentBudgetToColumns) {
  const auto plan = import_export::plan_parquet_import_threads(72, 16, 2);

  EXPECT_EQ(plan.threads_per_fragment, 16U);
  EXPECT_EQ(plan.concurrent_fragments, 2U);
}

TEST(ParquetImportThreadPlannerTest, RespectsNarrowSchemas) {
  const auto plan = import_export::plan_parquet_import_threads(72, 2, 9);

  EXPECT_EQ(plan.threads_per_fragment, 2U);
  EXPECT_EQ(plan.concurrent_fragments, 9U);
}

TEST(ParquetImportThreadPlannerTest, RejectsInvalidLimits) {
  EXPECT_THROW(import_export::plan_parquet_import_threads(0, 16, 1),
               std::invalid_argument);
  EXPECT_THROW(import_export::plan_parquet_import_threads(72, 0, 1),
               std::invalid_argument);
  EXPECT_THROW(import_export::plan_parquet_import_threads(72, 16, 0),
               std::invalid_argument);
}

TEST(ParquetImportThreadPlannerTest, RespectsThreadAndWorkLimits) {
  for (const size_t max_threads : {1, 2, 7, 32, 72}) {
    for (const size_t max_threads_per_fragment : {1, 2, 16, 31}) {
      for (const size_t max_concurrent_fragments : {1, 2, 9, 37}) {
        SCOPED_TRACE(testing::Message()
                     << "max_threads=" << max_threads
                     << " max_threads_per_fragment=" << max_threads_per_fragment
                     << " max_concurrent_fragments=" << max_concurrent_fragments);
        const auto plan = import_export::plan_parquet_import_threads(
            max_threads, max_threads_per_fragment, max_concurrent_fragments);

        EXPECT_GE(plan.threads_per_fragment, 1U);
        EXPECT_LE(plan.threads_per_fragment, max_threads_per_fragment);
        EXPECT_GE(plan.concurrent_fragments, 1U);
        EXPECT_LE(plan.concurrent_fragments, max_concurrent_fragments);
        EXPECT_LE(plan.threads_per_fragment * plan.concurrent_fragments, max_threads);
      }
    }
  }
}

TEST(Detect, DateTime) {
  d(kDATE, "2016-01-02");
  d(kDATE, "02/01/2016");
  d(kDATE, "01-Feb-16");
  d(kDATE, "01/Feb/2016");
  d(kDATE, "01/Feb/16");
  d(kTIMESTAMP, "2016-01-02T03:04");
  d(kTIMESTAMP, "2016-01-02T030405");
  d(kTIMESTAMP, "2016-01-02T03:04:05");
  d(kTIMESTAMP, "1776-01-02T03:04:05");
  d(kTIMESTAMP, "9999-01-02T03:04:05");
  d(kTIME, "03:04");
  d(kTIME, "03:04:05");
  d(kTEXT, "33:04");
}

TEST(Detect, Numeric) {
  d(kSMALLINT, "1");
  d(kSMALLINT, "12345");
  d(kINT, "123456");
  d(kINT, "1234567890");
  d(kBIGINT, "12345678901");
  d(kFLOAT, "1.");
  d(kFLOAT, "1.2345678");
  // d(kDOUBLE, "1.2345678901");
  // d(kDOUBLE, "1.23456789012345678901234567890");
  d(kTIME, "1.22.22");
}

class ImportExportTestBase : public DBHandlerTestFixture {
 protected:
  void SetUp() override { DBHandlerTestFixture::SetUp(); }

  void TearDown() override { DBHandlerTestFixture::TearDown(); }

  bool compareAgg(const int64_t cnt, const double avg) {
    std::string query_str = "SELECT COUNT(*), AVG(trip_distance) FROM trips;";
    sqlAndCompareResult(query_str, {{cnt, avg}});
    return true;
  }

  bool importTestCommon(const string& query_str, const int64_t cnt, const double avg) {
    sql(query_str);
    return compareAgg(cnt, avg);
  }

  bool importTestLocal(const string& filename,
                       const int64_t cnt,
                       const double avg,
                       const std::map<std::string, std::string>& options = {}) {
    return importTestCommon(string("COPY trips FROM '") +
                                "../../Tests/Import/datafiles/" + filename +
                                "' WITH (header='true'" +
                                (filename.find(".parquet") != std::string::npos
                                     ? ",source_type='parquet_file'"
                                     : "") +
                                options_to_string(options) + ");",
                            cnt,
                            avg);
  }

  int32_t getTableId(const std::string& table_name) {
    auto opt_tid = getCatalog().getTableId(table_name);
    CHECK(opt_tid.has_value());
    return opt_tid.value();
  }

#ifdef HAVE_AWS_S3
  bool importTestS3(const string& prefix,
                    const string& filename,
                    const int64_t cnt,
                    const double avg,
                    std::map<std::string, std::string> options = {}) {
    // unlikely we will expose any credentials in clear text here.
    // likely credentials will be passed as the "tester"'s env.
    // though s3 sdk should by default access the env, if any,
    // we still read them out to test coverage of the code
    // that passes credentials on per user basis.
    char* env;
    std::string s3_region, s3_access_key, s3_secret_key;
    if (0 != (env = getenv("AWS_REGION"))) {
      s3_region = env;
    }
    if (0 != (env = getenv("AWS_ACCESS_KEY_ID"))) {
      s3_access_key = env;
    }
    if (0 != (env = getenv("AWS_SECRET_ACCESS_KEY"))) {
      s3_secret_key = env;
    }

    if (s3_region.empty()) {
      s3_region = "us-west-1";
    }

    return importTestCommon(
        string("COPY trips FROM '") + "s3://heavyai-import-test/Trips/" + prefix + "/" +
            filename + "' WITH (header='true'" +
            (s3_access_key.size() ? ",s3_access_key='" + s3_access_key + "'" : "") +
            (s3_secret_key.size() ? ",s3_secret_key='" + s3_secret_key + "'" : "") +
            (s3_region.size() ? ",s3_region='" + s3_region + "'" : "") +
            (prefix.find("Parquet") != std::string::npos ||
                     filename.find(".parquet") != std::string::npos
                 ? ",source_type='parquet_file'"
                 : "") +
            options_to_string(options) + ");",
        cnt,
        avg);
  }

  bool importTestS3Compressed(const string& filename,
                              const int64_t cnt,
                              const double avg,
                              const std::map<std::string, std::string>& options = {}) {
    return importTestS3("Compressed", filename, cnt, avg, options);
  }

#endif
};

const char* create_table_trips_to_skip_header = R"(
    CREATE TABLE trips (
      trip_distance DECIMAL(14,2),
      random_string TEXT
    );
  )";

class ImportTestSkipHeader : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists trips;");
    sql(create_table_trips_to_skip_header);
  }

  void TearDown() override {
    sql("drop table trips;");
    ImportExportTestBase::TearDown();
  }
};

TEST_F(ImportTestSkipHeader, Skip_Header) {
  // save existing size and restore it after test so that changing it to a tiny size
  // of 10 below for this test won't affect performance of other tests.
  const auto archive_read_buf_size_state = g_archive_read_buf_size;
  // 10 makes sure that the first block returned by PosixFileArchive::read_data_block
  // does not contain the first line delimiter
  g_archive_read_buf_size = 10;
  ScopeGuard reset_archive_read_buf_size = [&archive_read_buf_size_state] {
    g_archive_read_buf_size = archive_read_buf_size_state;
  };
  EXPECT_TRUE(importTestLocal("skip_header.txt", 1, 1.0));
}

const char* create_table_mixed_varlen = R"(
    CREATE TABLE import_test_mixed_varlen(
      pt GEOMETRY(POINT),
      ls GEOMETRY(LINESTRING),
      faii INTEGER[2],
      fadc DECIMAL(5,2)[2],
      fatx TEXT[] ENCODING DICT(32),
      fatx2 TEXT[2] ENCODING DICT(32)
    );
  )";

class ImportTestMixedVarlen : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists import_test_mixed_varlen;");
    sql(create_table_mixed_varlen);
  }

  void TearDown() override {
    sql("drop table if exists import_test_mixed_varlen;");
    ImportExportTestBase::TearDown();
  }
};

TEST_F(ImportTestMixedVarlen, Fix_failed_import_arrays_after_geos) {
  sql("copy import_test_mixed_varlen from "
      "'../../Tests/Import/datafiles/mixed_varlen.txt' with "
      "(header='false');");
  std::string query_str = "SELECT COUNT(*) FROM import_test_mixed_varlen;";
  sqlAndCompareResult(query_str, {{i(2)}});
}

const char* create_table_date = R"(
    CREATE TABLE import_test_date(
      id INT,
      date_text TEXT ENCODING DICT(32),
      date_date DATE,
      date_date_not_null DATE NOT NULL,
      date_i32 DATE ENCODING FIXED(32),
      date_i16 DATE ENCODING FIXED(16)
    );
)";

std::string convert_date_to_string(int64_t d) {
  if (d == std::numeric_limits<int64_t>::min()) {
    return std::string("NULL");
  }
  char buf[16];
  size_t const len = shared::formatDate(buf, 16, d);
  CHECK_LE(10u, len) << d;
  return std::string(buf);
}

class ImportTestDate : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists import_test_date;");
    sql(create_table_date);
  }

  void TearDown() override {
    sql("drop table if exists import_test_date;");
    ImportExportTestBase::TearDown();
  }

  void runMixedDatesTest() {
    ASSERT_NO_THROW(
        sql("COPY import_test_date FROM "
            "'../../Tests/Import/datafiles/mixed_dates.txt';"));

    TQueryResult result;
    sql(result, "SELECT * FROM import_test_date ORDER BY id;");
    // clang-format off
    assertResultSetEqual(
      {
        {i(1), "2018-12-21", "12/21/2018", "12/21/2018", "12/21/2018", "12/21/2018"},
        {i(2), "2018-12-21", "12/21/2018", "12/21/2018", "12/21/2018", "12/21/2018"},
        {i(3), "2018-08-15", "08/15/2018", "08/15/2018", "08/15/2018", "08/15/2018"},
        {i(4), "2018-08-15", "08/15/2018", "08/15/2018", "08/15/2018", "08/15/2018"},
        {i(5), "1950-02-14", "02/14/1950", "02/14/1950", "02/14/1950", "02/14/1950"},
        {i(6), "1960-12-31", "12/31/1960", "12/31/1960", "12/31/1960", "12/31/1960"},
        {i(7), "1940-05-05", "05/05/1940", "05/05/1940", "05/05/1940", "05/05/1940"},
        {i(8), "2040-05-05", "05/05/2040", "05/05/2040", "05/05/2040", "05/05/2040"},
        {i(9), "2000-01-01", "01/01/2000", "01/01/2000", "01/01/2000", "01/01/2000"},
        {i(10), "2000-12-31", "12/31/2000", "12/31/2000", "12/31/2000", "12/31/2000"},
        {i(11), Null, Null, "01/01/2000", Null, Null}
      }, result);
    // clang-format on
  }
};

TEST_F(ImportTestDate, ImportMixedDates) {
  runMixedDatesTest();
}

class ImportTestInt : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    const char* create_table_date = R"(
    CREATE TABLE inttable(
      b bigint,
      b32 bigint encoding fixed(32),
      b16 bigint encoding fixed(16),
      b8 bigint encoding fixed(8),
      bnn bigint not null,
      bnn32 bigint not null encoding fixed(32),
      bnn16 bigint not null encoding fixed(16),
      bnn8 bigint not null encoding fixed(8),
      i int,
      i16 int encoding fixed(16),
      i8 int encoding fixed(8),
      inn int not null,
      inn16 int not null encoding fixed(16),
      inn8 int not null encoding fixed(8),
      s smallint,
      s8 smallint encoding fixed(8),
      snn smallint not null,
      snn8 smallint not null encoding fixed(8),
      t tinyint,
      tnn tinyint not null
    );
)";
    sql("drop table if exists inttable;");
    sql(create_table_date);
  }

  void TearDown() override {
    sql("drop table if exists inttable;");
    ImportExportTestBase::TearDown();
  }
};

TEST_F(ImportTestInt, ImportBadInt) {
  // this dataset tests that rows outside the allowed values are rejected
  // no rows should be added
  ASSERT_NO_THROW(
      sql("COPY inttable FROM "
          "'../../Tests/Import/datafiles/int_bad_test.txt';"));

  sqlAndCompareResult("SELECT * FROM inttable;", {});
}

TEST(ImportIntegerParsing, RoundsDecimalAndScientificNotation) {
  SQLTypeInfo bigint(kBIGINT, true);
  EXPECT_EQ(StringToDatum("5e-1", bigint).bigintval, 1);
  EXPECT_EQ(StringToDatum("-.5", bigint).bigintval, -1);
  EXPECT_EQ(StringToDatum("+000.04999e+1", bigint).bigintval, 0);
  EXPECT_EQ(StringToDatum("-922337203685477580849e-2", bigint).bigintval,
            std::numeric_limits<int64_t>::min());
  EXPECT_THROW(StringToDatum("-922337203685477580850e-2", bigint), std::runtime_error);
  EXPECT_THROW(StringToDatum("922337203685477580750e-2", bigint), std::runtime_error);
}

TEST_F(ImportTestInt, ImportGoodInt) {
  // this dataset tests that rows inside the allowed values are accepted
  // all rows should be added
  ASSERT_NO_THROW(
      sql("COPY inttable FROM "
          "'../../Tests/Import/datafiles/int_good_test.txt';"));

  constexpr int64_t bigint_min = std::numeric_limits<int64_t>::min();

  constexpr int64_t one = 1;

  // clang-format off
  sqlAndCompareResult("SELECT * FROM inttable ORDER BY rowid;",
    {
      {i(9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {i(-9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, i(2147483647), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, i(-2147483647), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, i(32767), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, i(-32767), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, i(127), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, i(-127), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, i(9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, bigint_min, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, i(2147483647), one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, bigint_min, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, i(32767), one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, bigint_min, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, i(127), one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, bigint_min, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, i(2147483647), one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, i(-2147483647), one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, i(32767), one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, i(-32767), one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, i(127), one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, i(-127), one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, i(2147483647), one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, i(-2147483648), one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, i(32767), one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, i(-2147483648), one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, i(127), one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, i(-2147483648), one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(32767), one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-32767), one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(127), one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-127), one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(32767), one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-32768), one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(127), one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-32768), one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(127), one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-127), one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(127)},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-128)},
      {Null, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-128)},
      {one, Null, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-128)},
      {i(9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {i(9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {i(9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {i(-9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, i(2147483647), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, i(-2147483647), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, i(32767), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, i(-32767), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, i(127), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, i(-127), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, i(9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, bigint_min, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, i(2147483647), one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, bigint_min, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, i(32767), one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, bigint_min, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, i(127), one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, bigint_min, one, one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, i(2147483647), one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, i(-2147483647), one, one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, i(32767), one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, i(-32767), one, one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, i(127), one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, i(-127), one, one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, i(2147483647), one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, i(-2147483648), one, one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, i(32767), one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, i(-2147483648), one, one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, i(127), one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, i(-2147483648), one, one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(32767), one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-32767), one, one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(127), one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-127), one, one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(32767), one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-32768), one, one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(127), one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-32768), one, one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(127), one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-127), one},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(127)},
      {one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, i(-128)},
      {i(9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one},
      {i(9223372036854775807), one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one, one}
    });
  // clang-format on
}

class ImportTestLegacyDate : public ImportTestDate {
 protected:
  void SetUp() override {
    ImportTestDate::SetUp();
    sql("drop table if exists import_test_date;");
    g_use_date_in_days_default_encoding = false;
    sql(create_table_date);
  }

  void TearDown() override {
    sql("drop table if exists import_test_date;");
    g_use_date_in_days_default_encoding = true;
    ImportTestDate::TearDown();
  }
};

TEST_F(ImportTestLegacyDate, ImportMixedDates) {
  runMixedDatesTest();
}

const char* create_table_date_arr = R"(
    CREATE TABLE import_test_date_arr(
      id INT,
      date_date DATE[],
      date_date_fixed DATE[2],
      date_date_not_null DATE[] NOT NULL
    );
)";

class ImportTestDateArray : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists import_test_date_arr;");
    sql(create_table_date_arr);
  }

  void TearDown() override {
    sql("drop table if exists import_test_date_arr;");
    ImportExportTestBase::TearDown();
  }

  void compareDateAndTruthArray(
      const std::vector<std::optional<int64_t>>& date_array,
      const std::vector<std::optional<std::string>>& truth_array) const {
    const auto array_size =
        std::min(date_array.size(),
                 truth_array.size());  // compare only elements that should match
    for (size_t i = 0; i < array_size; ++i) {
      ASSERT_TRUE((date_array[i].has_value() && truth_array[i].has_value()) ||
                  (!date_array[i].has_value() && !truth_array[i].has_value()))
          << " mismatch between expected and observed arrays: one is null and the other "
             "is not";
      if (date_array[i] && truth_array[i]) {
        const auto date_str = convert_date_to_string(*date_array[i]);
        ASSERT_EQ(date_str, truth_array[i]);
      }
    }
  }
};

TEST_F(ImportTestDateArray, ImportMixedDateArrays) {
  ASSERT_NO_THROW(
      sql("COPY import_test_date_arr FROM "
          "'../../Tests/Import/datafiles/mixed_date_arrays.txt';"));

  // clang-format off
  sqlAndCompareResult("SELECT * FROM import_test_date_arr ORDER BY id;",
    {
      {i(1), array({"2018-12-21","2018-12-21"}), array({"12/21/2018","12/21/2018"}), array({"12/21/2018","12/21/2018"})},
      {i(2), array({"2018-12-21","2018-08-15"}), array({"12/21/2018","08/15/2018"}), array({"12/21/2018","08/15/2018"})},
      {i(3), array({"2018-12-21","1960-12-31","2018-12-21"}), array({"12/21/2018","12/31/1960"}), array({"12/21/2018","12/31/1960","12/21/2018"})},
      {i(4), array({"2018-12-21",NULL_BIGINT}), array({"12/21/2018",NULL_BIGINT}), array({"12/21/2018","12/21/2018"})},
      {i(5), array({NULL_BIGINT,"2018-12-21"}), array({NULL_BIGINT,"12/21/2018"}), array({"12/21/2018","12/21/2018"})},
      {i(6), array({"2018-12-21",NULL_BIGINT}), array({"12/21/2018",NULL_BIGINT}), array({"12/21/2018","12/21/2018"})},
      {i(8), Null, Null, array({"12/21/2018","12/21/2018"})},
      {i(9), Null, Null, array({"12/21/2018","12/21/2018"})},
      {i(10), Null, Null, array({"12/21/2018","12/21/2018"})},
      {i(11), {}, array({NULL_BIGINT,NULL_BIGINT}), array({"12/21/2018","12/21/2018"})}
    });
  // clang-format on
}

class ImportBasicTest : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists import_test_table;");
    sql("create table import_test_table (id int, arr int[] not null);");
  }

  void TearDown() override {
    sql("drop table if exists import_test_table;");
    ImportExportTestBase::TearDown();
  }
};

TEST_F(ImportBasicTest, ImportNullInNotNullArray) {
  ASSERT_NO_THROW(
      sql("COPY import_test_table FROM "
          "'../../Tests/Import/datafiles/array_with_nulls.csv';"));

  sqlAndCompareResult(
      "select * from import_test_table order by id;",
      {{i(1), array({i(1), i(2), i(3)})}, {i(2), array({i(1), i(2), Null})}});
}

class FsiImportTest {
 public:
  static void setupS3() {
#ifdef HAVE_AWS_S3
    g_allow_s3_server_privileges = true;
#endif
  }

  static void teardownS3() {
#ifdef HAVE_AWS_S3
    g_allow_s3_server_privileges = false;
#endif
  }

 protected:
  void enableAllFsiImportCodePaths() {
    std::swap(g_enable_fsi, stored_g_enable_fsi_);
    std::swap(g_enable_s3_fsi, stored_g_enable_s3_fsi_);
    std::swap(g_enable_legacy_delimited_import, stored_g_enable_legacy_delimited_import_);
#ifdef ENABLE_IMPORT_PARQUET
    std::swap(g_enable_legacy_parquet_import, stored_g_enable_legacy_parquet_import_);
#endif
    std::swap(g_enable_legacy_raster_import, stored_g_enable_legacy_raster_import_);
#ifdef EE_FSI_ODBC
    std::swap(g_enable_fsi_odbc_import, stored_g_enable_fsi_odbc_import_);
#endif
    std::swap(g_enable_fsi_regex_import, stored_g_enable_fsi_regex_import_);
  }

  void restoreAllImportCodePaths() {
    std::swap(g_enable_legacy_delimited_import, stored_g_enable_legacy_delimited_import_);
#ifdef ENABLE_IMPORT_PARQUET
    std::swap(g_enable_legacy_parquet_import, stored_g_enable_legacy_parquet_import_);
#endif
    std::swap(g_enable_legacy_raster_import, stored_g_enable_legacy_raster_import_);
#ifdef EE_FSI_ODBC
    std::swap(g_enable_fsi_odbc_import, stored_g_enable_fsi_odbc_import_);
#endif
    std::swap(g_enable_fsi_regex_import, stored_g_enable_fsi_regex_import_);
    std::swap(g_enable_s3_fsi, stored_g_enable_s3_fsi_);
    std::swap(g_enable_fsi, stored_g_enable_fsi_);
  }

  bool stored_g_enable_fsi_ = true;
  bool stored_g_enable_s3_fsi_ = true;
  bool stored_g_enable_legacy_delimited_import_ = false;
#ifdef ENABLE_IMPORT_PARQUET
  bool stored_g_enable_legacy_parquet_import_ = false;
#endif
  bool stored_g_enable_legacy_raster_import_ = false;
#ifdef EE_FSI_ODBC
  bool stored_g_enable_fsi_odbc_import_ = true;
#endif
  bool stored_g_enable_fsi_regex_import_ = true;
};

class ImportErrorHandling : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    ASSERT_NO_THROW(sql("DROP TABLE IF EXISTS oor_insert_test;"));
    sql("CREATE TABLE oor_insert_test (v int, poly polygon, v2 int);");
  }

  void TearDown() override {
    ASSERT_NO_THROW(sql("DROP TABLE IF EXISTS oor_insert_test;"));
    ImportExportTestBase::TearDown();
  }
};

TEST_F(ImportErrorHandling, OutOfRangeValueInsertion_BeforeGeoCol) {
  queryAndAssertException(
      "INSERT INTO oor_insert_test values (1241237127481248127481274, 'POLYGON((0 0, 1 "
      "0, 0 1, 0 0))', 1);",
      "Detected an out-of-range exception when inserting a value into column "
      "\"oor_insert_test.v\"");
}

TEST_F(ImportErrorHandling, OutOfRangeValueInsertion_AfterGeoCol) {
  queryAndAssertException(
      "INSERT INTO oor_insert_test values (1, 'POLYGON((0 0, 1 0, 0 1, 0 0))', "
      "1124213124124214124124124);",
      "Detected an out-of-range exception when inserting a value into column "
      "\"oor_insert_test.v2\"");
}

class ImportConfigurationErrorHandling : public ImportExportTestBase,
                                         public FsiImportTest {
 protected:
  void SetUp() override {
    enableAllFsiImportCodePaths();
    ImportExportTestBase::SetUp();
    ASSERT_NO_THROW(sql("DROP TABLE IF EXISTS test_table;"));
    sql("CREATE TABLE test_table (t int);");
  }

  void TearDown() override {
    ASSERT_NO_THROW(sql("DROP TABLE IF EXISTS test_table;"));
    ImportExportTestBase::TearDown();
    restoreAllImportCodePaths();
  }

  const std::string fsi_file_base_dir_ = "../../Tests/FsiDataFiles/";
};

class RegexParserImportConfigurationErrorHandling
    : public ImportConfigurationErrorHandling {};

TEST_F(RegexParserImportConfigurationErrorHandling, NoLineRegex) {
  queryAndAssertException("COPY test_table from '" + fsi_file_base_dir_ +
                              "/example_2.csv' WITH "
                              "(source_type='regex_parsed_file');",
                          "Regex parser options must contain a line regex.");
}

#ifdef EE_FSI_ODBC

class OdbcImportConfigurationErrorHandling : public ImportConfigurationErrorHandling {
  void SetUp() override {
    ImportConfigurationErrorHandling::SetUp();
    if (!g_run_odbc) {
      GTEST_SKIP();
    }
  }
};

TEST_F(OdbcImportConfigurationErrorHandling, NoDsnOrConfigurationString) {
  queryAndAssertException(
      "COPY test_table from 'SELECT * FROM import_test;' WITH "
      "(source_type='odbc', sql_order_by='t');",
      "ODBC options must contain either a data source name or a connection string.");
}

TEST_F(OdbcImportConfigurationErrorHandling, OnlyDsnOrConfigurationString) {
  queryAndAssertException(
      "COPY test_table from 'SELECT * FROM import_test;' WITH (source_type='odbc',"
      "connection_string='database;',data_source_name='database', "
      "sql_order_by='t');",
      "ODBC options must contain only one of data source name or connection string.");
}

TEST_F(OdbcImportConfigurationErrorHandling, PasswordRequiresUsername) {
  queryAndAssertException(
      "COPY test_table from 'SELECT * FROM import_test;' WITH "
      "(source_type='odbc',data_source_name='database',password='passwd', "
      "sql_order_by='t');",
      "ODBC option password requires a matching username option.");
}

TEST_F(OdbcImportConfigurationErrorHandling, OnlyUsernameOrCredentialString) {
  queryAndAssertException(
      "COPY test_table from 'SELECT * FROM import_test;' WITH "
      "(source_type='odbc',data_source_name='database',username='user',"
      "credential_string='passwd', sql_order_by='t');",
      "ODBC options must contain only one of username/password or credential string.");
}

TEST_F(OdbcImportConfigurationErrorHandling, UsernameRequiresDsn) {
  queryAndAssertException(
      "COPY test_table from 'SELECT * FROM import_test;' WITH "
      "(source_type='odbc',username='user',connection_string='"
      "database', sql_order_by='t');",
      "The ODBC credential option \"username\" is incompatible with the ODBC connection "
      "option \"connection_string\".");
}

TEST_F(OdbcImportConfigurationErrorHandling, CredentialStringRequiresConnectionString) {
  queryAndAssertException(
      "COPY test_table from 'SELECT * FROM import_test;' WITH "
      "(source_type='odbc',credential_string='passwd',data_source_name='database'"
      ", sql_order_by='t');",
      "The ODBC credential option \"credential_string\" is incompatible with the ODBC "
      "connection option \"data_source_name\".");
}

TEST_F(OdbcImportConfigurationErrorHandling, OrderBy) {
  queryAndAssertException(
      "COPY test_table from 'SELECT * FROM import_test;' WITH "
      "(source_type='odbc', data_source_name='database');",
      "Option \"SQL ORDER BY\" must be specified when copying from an ODBC source.");
}

#endif

using CodePath = std::string;
using ErrorColumnType = std::string;
using ImportType = std::string;
using DataSourceType = std::string;
using FragmentSize = int32_t;
using MaxChunkSize = int32_t;

namespace {

void validate_table_epoch(const int32_t expected_epoch,
                          const int32_t table_id,
                          const Catalog_Namespace::Catalog* catalog) {
  ASSERT_EQ(expected_epoch, catalog->getTableEpoch(catalog->getDatabaseId(), table_id));
}

void validate_import_status(
    const std::string& import_id,
    const TImportStatus& thrift_import_status,
    const std::string& copy_from_result,
    const size_t rows_completed,
    const size_t rows_rejected,
    const bool failed_status,
    const int32_t expected_epoch,
    const int32_t table_id,
    const Catalog_Namespace::Catalog* catalog,
    const std::optional<std::string>& error_message = std::nullopt) {
  // Verify the string result set returend by COPY FROM
  std::string expected_copy_from_result =
      "Loaded: " + std::to_string(rows_completed) +
      " recs, Rejected: " + std::to_string(rows_rejected) + " recs";
  if (failed_status) {
    if (!error_message.has_value()) {
      expected_copy_from_result =
          "Loader Failed due to : Load was cancelled due to max reject rows being "
          "reached";
    } else {
      // if error occured we don't expect any return value
      expected_copy_from_result = "";
    }
  }
  ASSERT_EQ(expected_copy_from_result,
            copy_from_result.substr(0, expected_copy_from_result.size()));

  auto import_status = import_export::Importer::get_import_status(import_id);

  // ensure thrift import status matches expected values
  ASSERT_EQ(import_status.rows_completed,
            static_cast<size_t>(thrift_import_status.rows_completed));
  ASSERT_EQ(import_status.rows_rejected,
            static_cast<size_t>(thrift_import_status.rows_rejected));

  if (failed_status) {  // if expecting a failed status, only check this condition as
                        // number of rows completed could be indeterministic
    ASSERT_EQ(failed_status, import_status.load_failed)
        << " incorrect load_failed flag in import status";
    if (!error_message.has_value()) {  // assume a default error message
      ASSERT_EQ(import_status.load_msg,
                "Load was cancelled due to max reject rows being reached");
    } else {
      ASSERT_EQ(import_status.load_msg, error_message.value());
    }
    return;
  }
  ASSERT_EQ(rows_completed, import_status.rows_completed)
      << " incorrect rows completed in import status";
  ASSERT_EQ(rows_rejected, import_status.rows_rejected)
      << " incorrect rows rejected in import status";
  ASSERT_EQ(failed_status, import_status.load_failed)
      << " incorrect load_failed flag in import status";

  validate_table_epoch(expected_epoch, table_id, catalog);
}

std::string get_copy_from_result_str(const TQueryResult& copy_from_query_result) {
  std::string copy_from_result_str;
  auto row_set = copy_from_query_result.row_set;
  CHECK(row_set.is_columnar);
  CHECK_EQ(row_set.columns.size(), 1UL);
  auto& str_col = row_set.columns[0].data.str_col;
  CHECK_EQ(str_col.size(), 1UL);
  copy_from_result_str = str_col[0];
  return copy_from_result_str;
}
}  // namespace

#ifdef ENABLE_IMPORT_PARQUET
class ParquetImportErrorHandling : public ImportExportTestBase, public FsiImportTest {
 protected:
  void SetUp() override {
    enableAllFsiImportCodePaths();
    ImportExportTestBase::SetUp();
    ASSERT_NO_THROW(sql("DROP TABLE IF EXISTS test_table;"));
  }

  void TearDown() override {
    ASSERT_NO_THROW(sql("DROP TABLE IF EXISTS test_table;"));
    ImportExportTestBase::TearDown();
    restoreAllImportCodePaths();
  }

  TImportStatus getImportStatus(const std::string& import_id) {
    return DBHandlerTestFixture::getImportStatus(import_id);
  }

  void validateImportStatus(const std::string& import_id,
                            const std::string& copy_from_result,
                            const size_t rows_completed,
                            const size_t rows_rejected,
                            const bool failed_status,
                            const std::string& table_name,
                            const int32_t expected_epoch) {
    validate_import_status(import_id,
                           getImportStatus(import_id),
                           copy_from_result,
                           rows_completed,
                           rows_rejected,
                           failed_status,
                           expected_epoch,
                           getTableId(table_name),
                           &getCatalog());
  }

  const std::string fsi_file_base_dir = "../../Tests/FsiDataFiles/";
};

class ParquetImportErrorHandlingOfTypes
    : public ParquetImportErrorHandling,
      public ::testing::WithParamInterface<ErrorColumnType> {};

TEST_F(ParquetImportErrorHandling, GreaterThanMaxReject) {
  // TODO: this test is redundant with max_reject test below can probably remove in the
  // future
  sql("CREATE TABLE test_table (id INT, i INT, p POINT, a INT[], t TEXT, ts TIMESTAMP "
      "(0) ENCODING FIXED(32), days DATE ENCODING DAYS(16), ts2days DATE ENCODING DAYS "
      "(16) );");
  TQueryResult copy_from_result;
  const std::string file_path = fsi_file_base_dir + "/invalid_parquet/";
  sql(copy_from_result,
      "COPY test_table FROM '" + file_path +
          "' WITH (source_type='parquet_file', max_reject=6);");
  TQueryResult query;
  sql(query, "SELECT count(*) FROM test_table;");
  assertResultSetEqual({{i(0)}}, query);  // confirm no data was loaded into table
  validateImportStatus(get_import_id(file_path),
                       get_copy_from_result_str(copy_from_result),
                       0,
                       0,
                       true,
                       "test_table",
                       0);
}

TEST_F(ParquetImportErrorHandling, IncreasingMaxRowGroupSizeAcrossFiles) {
  auto saved_proxy_foreign_table_fragment_size =
      import_export::ForeignDataImporter::proxy_foreign_table_fragment_size_;
  import_export::ForeignDataImporter::proxy_foreign_table_fragment_size_ = 1;
  sql("DROP TABLE IF EXISTS test_table;");
  sql("CREATE TABLE test_table (i BIGINT);");
  sql("COPY test_table FROM '" + fsi_file_base_dir +
      "/increasing_row_group_sizes/' WITH (source_type='parquet_file');");
  sqlAndCompareResult("SELECT * FROM test_table ORDER BY i;",
                      {{i(100)},
                       {i(100)},
                       {i(100)},
                       {i(200)},
                       {i(200)},
                       {i(200)},
                       {i(300)},
                       {i(300)},
                       {i(300)},
                       {i(400)},
                       {i(400)},
                       {i(400)}});
  sql("DROP TABLE IF EXISTS test_table;");
  import_export::ForeignDataImporter::proxy_foreign_table_fragment_size_ =
      saved_proxy_foreign_table_fragment_size;
}

TEST_F(ParquetImportErrorHandling, MismatchNumberOfColumns) {
  sql("CREATE TABLE test_table (i INT);");
  queryAndAssertException(
      "COPY test_table FROM '" + fsi_file_base_dir +
          "/two_col_1_2.parquet' WITH (source_type='parquet_file');",
      "Mismatched number of logical columns: (expected 1 columns, has 2): in file "
      "'../../Tests/FsiDataFiles/two_col_1_2.parquet'");
}

TEST_F(ParquetImportErrorHandling, MismatchColumnType) {
  sql("CREATE TABLE test_table (i INT, t TEXT);");
  queryAndAssertException(
      "COPY test_table FROM '" + fsi_file_base_dir +
          "/two_col_1_2.parquet' WITH (source_type='parquet_file');",
      "Conversion from Parquet type \"INT64\" to HeavyDB type \"TEXT\" is not allowed. "
      "Please use an appropriate column type. Parquet column: col2, HeavyDB column: t, "
      "Parquet file: ../../Tests/FsiDataFiles/two_col_1_2.parquet.");
}

class ParamImportErrorHandling : public ParquetImportErrorHandling,
                                 public testing::WithParamInterface<std::string> {};

TEST_P(ParamImportErrorHandling, PointCompressRejectNotNull) {
  sql("CREATE TABLE test_table (idx INT, p POINT NOT NULL);");
  TQueryResult copy_from_result;
  const std::string file_path =
      fsi_file_base_dir + "/GeoTypes/lon_lat_nulls." + GetParam();
  std::string file_type = (GetParam() == "parquet") ? "source_type='parquet_file', " : "";
  sql(copy_from_result,
      "COPY test_table FROM '" + file_path + "' WITH (" + file_type + "max_reject=6);");
  TQueryResult query;
  sql(query, "SELECT count(*) FROM test_table;");
  assertResultSetEqual({{i(1)}}, query);
  validateImportStatus(get_import_id(file_path),
                       get_copy_from_result_str(copy_from_result),
                       1,
                       2,
                       false,
                       "test_table",
                       1);
}

TEST_P(ParamImportErrorHandling, PointCompressRejectNotNullMaxReject) {
  sql("CREATE TABLE test_table (idx INT, p POINT NOT NULL);");
  TQueryResult copy_from_result;
  const std::string file_path =
      fsi_file_base_dir + "/GeoTypes/lon_lat_nulls." + GetParam();
  std::string file_type = (GetParam() == "parquet") ? "source_type='parquet_file', " : "";
  sql(copy_from_result,
      "COPY test_table FROM '" + file_path + "' WITH (" + file_type + "max_reject=0);");
  TQueryResult query;
  sql(query, "SELECT count(*) FROM test_table;");
  assertResultSetEqual({{i(0)}}, query);  // confirm no data was loaded into table
  validateImportStatus(get_import_id(file_path),
                       get_copy_from_result_str(copy_from_result),
                       0,
                       0,
                       true,
                       "test_table",
                       0);
}

INSTANTIATE_TEST_SUITE_P(ParamImportErrorHandling,
                         ParamImportErrorHandling,
                         ::testing::Values("csv", "parquet"),
                         [](const auto& param_info) { return param_info.param; });

INSTANTIATE_TEST_SUITE_P(ColumnType,
                         ParquetImportErrorHandlingOfTypes,
                         ::testing::Values("int",
                                           "geo",
                                           "array",
                                           "text",
                                           "timestamp",
                                           "date",
                                           "timestamp2date"),
                         [](const auto& param_info) { return param_info.param; });

TEST_P(ParquetImportErrorHandlingOfTypes, OneInvalidType) {
  sql("CREATE TABLE test_table (id INT, i INT, p POINT, a INT[], t TEXT, ts TIMESTAMP "
      "(0) ENCODING FIXED(32), days DATE ENCODING DAYS(16), ts2days DATE ENCODING DAYS "
      "(16) );");

  TQueryResult copy_from_result;

  const std::string filename =
      fsi_file_base_dir + "/invalid_parquet/one_invalid_row_" + GetParam() + ".parquet";
  sql(copy_from_result,
      "COPY test_table FROM '" + filename + "' WITH (source_type='parquet_file');");
  validateImportStatus(get_import_id(filename),
                       get_copy_from_result_str(copy_from_result),
                       3,
                       1,
                       false,
                       "test_table",
                       1);
  TQueryResult query;
  sql(query, "SELECT * FROM test_table ORDER BY id;");
  // clang-format off
  assertResultSetEqual({
      {i(1), i(100), "POINT (0 0)", array({i(1), i(2)}), "a",
       "1901-12-13 20:45:53", "1880-04-15", "1901-12-13"},
      {i(2), i(200), "POINT (1 0)", array({i(3), i(4)}), "b",
       "2038-01-19 03:14:07", "2059-09-18", "2038-01-19"},
      {i(4), i(400), "POINT (2 2)", array({i(8), i(9)}), "d",
       "1911-12-13 20:45:53", "2020-04-15", "1911-12-13"}},
       query);
  // clang-format on
}
#endif

using ImportAndSelectTestParameters =
    std::tuple<ImportType, DataSourceType, FragmentSize, MaxChunkSize>;

class ImportAndSelectTestBase : public ImportExportTestBase, public FsiImportTest {
 protected:
  struct Param {
    std::string import_type, data_source_type;
    int32_t fragment_size;
    int32_t num_elements_per_chunk;
  };
  Param param_;
  std::string import_id_;
  std::string copy_from_result_;

  static void SetUpTestSuite() {
    FsiImportTest::setupS3();
    ImportExportTestBase::SetUpTestSuite();
  }

  static void TearDownTestSuite() {
    ImportExportTestBase::TearDownTestSuite();
    FsiImportTest::teardownS3();
  }

  ~ImportAndSelectTestBase() override = default;

  virtual ImportAndSelectTestParameters TestParam() = 0;

  void SetUp() override {
    std::tie(param_.import_type,
             param_.data_source_type,
             param_.fragment_size,
             param_.num_elements_per_chunk) = TestParam();
    if (testShouldBeSkipped()) {
      GTEST_SKIP();
    }
    enableAllFsiImportCodePaths();
    ImportExportTestBase::SetUp();
    ASSERT_NO_THROW(sql("DROP TABLE IF EXISTS import_test_new;"));
    if (g_run_odbc && is_odbc(param_.import_type)) {
#ifdef EE_FSI_ODBC
      ASSERT_NO_THROW(createODBCSchema(param_.import_type));
#endif  // EE_FSI_ODBC
    }
  }

  void TearDown() override {
    if (g_run_odbc && is_odbc(param_.import_type)) {
#ifdef EE_FSI_ODBC
      ASSERT_NO_THROW(dropODBCSchema(param_.import_type));
#endif  // EE_FSI_ODBC
    }
    ASSERT_NO_THROW(sql("DROP TABLE IF EXISTS import_test_new;"));
    ImportExportTestBase::TearDown();
    restoreAllImportCodePaths();
  }

#ifdef HAVE_AWS_S3
  // Have necessary credentials to access private buckets
  bool insufficientPrivateCredentials() const {
    return !is_valid_aws_key(get_aws_keys_from_env());
  }
#endif

  bool testShouldBeSkipped() {
    if (!g_run_odbc && is_odbc(param_.import_type)) {
      return true;
    }
    if (param_.data_source_type != "local" &&
        is_odbc(param_.import_type)) {  // ODBC tests only support populating tables from
                                        // local files
      return true;
    }
    if (param_.data_source_type == "s3_private") {
#ifdef HAVE_AWS_S3
      return insufficientPrivateCredentials();
#else
      return true;
#endif
    }
    return false;
  }

  std::string applyOdbcRdbmsSchemaModifications(
      const std::string& in_schema,
      const std::list<std::pair<std::string, std::string>>& schema_modifications = {}) {
    std::string schema = in_schema;
    // apply any custom schema modifications
    for (const auto& [to_match, to_replace] : schema_modifications) {
      schema = boost::regex_replace(schema, boost::regex{to_match}, to_replace);
    }
    return schema;
  }

  std::string applyOdbcSchemaModifications(const std::string& in_schema) {
    std::string schema = in_schema;
    if (param_.import_type ==
        "postgres") {  // postgres has no TINYINT type, map all occurences to SMALLINT
      schema = boost::regex_replace(schema, boost::regex{"TINYINT"}, "SMALLINT");
    }
    if (param_.import_type ==
        "sqlite") {  // sqlite ODBC driver does not support FLOAT, map to DOUBLE
      schema = boost::regex_replace(schema, boost::regex{"FLOAT"}, "DOUBLE");
    }
    if (param_.import_type ==
        "sqlite") {  // sqlite ODBC driver does not support DECIMAL, map to DOUBLE
      schema =
          boost::regex_replace(schema, boost::regex{"DECIMAL\\(\\d+,\\d+\\)"}, "DOUBLE");
    }
    return schema;
  }

  TImportStatus getImportStatus() {
    return DBHandlerTestFixture::getImportStatus(import_id_);
  }

  void validateImportStatus(
      const size_t rows_completed,
      const size_t rows_rejected,
      const bool failed_status,
      const std::string& table_name,
      const int32_t expected_epoch,
      const std::optional<std::string>& error_message = std::nullopt) {
    validate_import_status(import_id_,
                           getImportStatus(),
                           copy_from_result_,
                           rows_completed,
                           rows_rejected,
                           failed_status,
                           expected_epoch,
                           getTableId(table_name),
                           &getCatalog(),
                           error_message);
  }

  TQueryResult copyFromAndSelect(
      const std::string& in_schema,
      const std::string& file_id,
      const std::string& select_query,
      const std::string& line_regex,
      const bool geo_validate_geometry = false,
      const std::string& odbc_select = {},
      const std::string& odbc_order_by = {},
      const bool is_dir = false,
      const std::optional<int64_t> max_reject = std::nullopt,
      const std::list<std::pair<std::string, std::string>>& odbc_schema_modifications =
          {},
      const std::optional<int> threads = std::nullopt,
      const std::optional<size_t> buffer_size = std::nullopt,
      const std::optional<std::string> line_start_regex = std::nullopt) {
    auto schema = applyOdbcSchemaModifications(in_schema);
    std::string odbc_schema = schema;
    if (!odbc_schema_modifications.empty()) {
      odbc_schema = applyOdbcRdbmsSchemaModifications(schema, odbc_schema_modifications);
    }

    auto& import_type = param_.import_type;
    auto& data_source_type = param_.data_source_type;
    std::string file_path;
    if (boost::filesystem::path(file_id).is_absolute()) {
      file_path = file_id;
    } else {
      std::string extension =
          is_odbc(import_type) || import_type == "regex_parser" ? "csv" : import_type;
      std::string base_name = file_id + "." + extension;
      if (is_dir) {
        base_name = file_id + "_" + extension + "_dir";
      }

      if (data_source_type == "local") {
        file_path = "../../Tests/FsiDataFiles/" + base_name;
      } else if (data_source_type == "s3_private") {
        file_path = "s3://omnisci-fsi-test/FsiDataFiles/" + base_name;
      } else if (data_source_type == "s3_public") {
        file_path = "s3://omnisci-fsi-test-public/FsiDataFiles/" + base_name;
      }
    }

    auto copy_from_source = "'" + file_path + "'";

    if (is_odbc(import_type)) {
      auto column_pairs =
          DBHandlerTestFixture::schema_string_to_column_pairs(odbc_schema);
      for (auto& [name, type] : column_pairs) {
        if (is_quoted_identifier(name)) {
          name = quoted_identifier(import_type, strip_quoted_identifier(name));
        }
      }
      createODBCSourceTable("import_test", column_pairs, file_path, import_type);
      copy_from_source = odbc_select;
    }

    // strip quotations from `copy_from_source` which will be the `import_id` used by
    // `Importer`
    import_id_ = copy_from_source.substr(1, copy_from_source.size() - 2);
    if (isFileBased(import_type) && data_source_type == "local") {
      import_id_ = get_import_id(import_id_);
    }

    TQueryResult copy_from_result;
    sql(copy_from_result,
        "COPY import_test_new FROM " + copy_from_source +
            getCopyFromOptions(import_type,
                               data_source_type,
                               line_regex,
                               max_reject,
                               odbc_order_by,
                               threads,
                               buffer_size,
                               geo_validate_geometry,
                               line_start_regex) +
            ";");
    copy_from_result_ = get_copy_from_result_str(copy_from_result);

    TQueryResult result;
    sql(result, select_query);
    validateTableChunkSizeAndMaxFragRows();
    return result;
  }

  TQueryResult createTableCopyFromAndSelect(
      const std::string& in_schema,
      const std::string& file_id,
      const std::string& select_query,
      const std::string& line_regex,
      const int64_t max_byte_size_per_element,
      const bool geo_validate_geometry = false,
      const std::string& odbc_select = {},
      const std::string& odbc_order_by = {},
      const std::string& table_options = {},
      const bool is_dir = false,
      const std::optional<int64_t> max_reject = std::nullopt,
      const std::list<std::pair<std::string, std::string>>& odbc_schema_modifications =
          {},
      const std::optional<int> threads = std::nullopt,
      const std::optional<size_t> buffer_size = std::nullopt,
      const std::optional<std::string> line_start_regex = std::nullopt) {
    auto& import_type = param_.import_type;
    auto& data_source_type = param_.data_source_type;
    auto& fragment_size = param_.fragment_size;
    auto& num_elements_per_chunk = param_.num_elements_per_chunk;

    int64_t max_chunk_size = num_elements_per_chunk * max_byte_size_per_element;

    auto schema = applyOdbcSchemaModifications(in_schema);

    std::string query = "CREATE TABLE import_test_new (" + schema + ")";
    std::string query_table_options = "fragment_size=" + std::to_string(fragment_size) +
                                      ",max_chunk_size=" + std::to_string(max_chunk_size);
    if (!table_options.empty()) {
      query_table_options += "," + table_options;
    }
    query += " WITH (" + query_table_options + ")";
    query += ";";
    sql(query);

    std::string file_path;
    if (boost::filesystem::path(file_id).is_absolute()) {
      file_path = file_id;
    } else {
      std::string extension =
          is_odbc(import_type) || import_type == "regex_parser" ? "csv" : import_type;
      std::string base_name = file_id + "." + extension;
      if (is_dir) {
        base_name = file_id + "_" + extension + "_dir";
      }

      if (data_source_type == "local") {
        file_path = "../../Tests/FsiDataFiles/" + base_name;
      } else if (data_source_type == "s3_private") {
        file_path = "s3://omnisci-fsi-test/FsiDataFiles/" + base_name;
      } else if (data_source_type == "s3_public") {
        file_path = "s3://omnisci-fsi-test-public/FsiDataFiles/" + base_name;
      }
    }

    return copyFromAndSelect(in_schema,
                             file_id,
                             select_query,
                             line_regex,
                             geo_validate_geometry,
                             odbc_select,
                             odbc_order_by,
                             is_dir,
                             max_reject,
                             odbc_schema_modifications,
                             threads,
                             buffer_size,
                             line_start_regex);
  }

  std::string getCopyFromOptions(
      const std::string& import_type,
      const std::string& data_source_type,
      const std::string& line_regex,
      const std::optional<int64_t> max_reject = {},
      const std::optional<std::string> odbc_order_by = {},
      const std::optional<int> threads = std::nullopt,
      const std::optional<size_t> buffer_size = std::nullopt,
      const std::optional<bool> geo_validate_geometry = std::nullopt,
      const std::optional<std::string> line_start_regex = std::nullopt) {
    std::vector<std::string> options;
    if (buffer_size.has_value()) {
      options.emplace_back("buffer_size=" + std::to_string(buffer_size.value()) + "");
    }
    if (threads.has_value()) {
      options.emplace_back("threads=" + std::to_string(threads.value()) + "");
    }
    if (max_reject.has_value()) {
      options.emplace_back("max_reject=" + std::to_string(max_reject.value()) + "");
    }
    if (import_type == "regex_parser") {
      options.emplace_back("source_type='regex_parsed_file'");
      options.emplace_back("line_regex='" + line_regex + "'");
      if (line_start_regex.has_value()) {
        options.emplace_back("line_start_regex='" + line_start_regex.value() + "'");
      }
      options.emplace_back("header='true'");
    }
    if (import_type == "parquet") {
      options.emplace_back("source_type='parquet_file'");
    }
    if (is_odbc(import_type)) {
#ifdef EE_FSI_ODBC
      options.emplace_back("source_type='odbc'");
      options.emplace_back("data_source_name='" + import_type + "'");
      auto [username, password] = getODBCCredentials(import_type);
      options.emplace_back("username='" + username + "'");
      options.emplace_back("password='" + password + "'");
#endif  // EE_FSI_ODBC
    }
    if (data_source_type == "s3_public" || data_source_type == "s3_private") {
      options.emplace_back("s3_region='us-west-1'");
    }
    if (odbc_order_by.has_value()) {
      options.emplace_back("sql_order_by='" + odbc_order_by.value() + "'");
    }
    if (geo_validate_geometry.has_value()) {
      options.emplace_back("geo_validate_geometry='" +
                           std::string(geo_validate_geometry.value() ? "true" : "false") +
                           "'");
    }
    if (options.empty()) {
      return {};
    }
    std::string options_string = join(options, ", ");
    return "WITH (" + options_string + ")";
  }

  void validateTableChunkSizeAndMaxFragRows(const TableDescriptor* table) {
    auto& cat = getCatalog();
    auto fragmenter = table->fragmenter;
    ASSERT_NE(fragmenter, nullptr)
        << "Fragmenter does not exist for table: " + table->tableName;
    auto logical_and_physical_columns =
        cat.getAllColumnMetadataForTable(table->tableId, false, false, true);

    const auto db_id = cat.getDatabaseId();

    auto query_info = fragmenter->getFragmentsForQuery();
    for (const auto& fragment : query_info.fragments) {
      if (fragment.getPhysicalNumTuples() == 0) {  // nothing to check
        continue;
      }
      for (const auto& column : logical_and_physical_columns) {
        const auto fragment_id = fragment.fragmentId;
        const auto column_id = column->columnId;
        ChunkKey data_key = {db_id, fragment.physicalTableId, column_id, fragment_id};
        std::shared_ptr<Chunk_NS::Chunk> chunk = Chunk_NS::Chunk::getChunk(
            column, &(cat.getDataMgr()), data_key, Data_Namespace::CPU_LEVEL, 0, 0, 0);
        EXPECT_LE(chunk->getBuffer()->size(), static_cast<size_t>(table->maxChunkSize));
        EXPECT_LE(chunk->getBuffer()->getEncoder()->getNumElems(),
                  static_cast<size_t>(table->maxFragRows));
      }
    }
  }

  void validateTableChunkSizeAndMaxFragRows() {
    auto& cat = getCatalog();

    auto table = cat.getMetadataForTable("import_test_new", false);
    ASSERT_NE(table, nullptr) << "Could not find table: " + table->tableName;

    if (table->nShards == 0) {
      validateTableChunkSizeAndMaxFragRows(table);
    } else {
      const auto& physical_tables = cat.getPhysicalTablesDescriptors(table);
      for (const auto shard_table : physical_tables) {
        validateTableChunkSizeAndMaxFragRows(shard_table);
      }
    }
  }
};

class ImportAndSelectTest
    : public ImportAndSelectTestBase,
      public ::testing::WithParamInterface<ImportAndSelectTestParameters> {
 protected:
  static void SetUpTestSuite() {
    ImportAndSelectTestBase::SetUpTestSuite();
    std::string dir_path{"./import_test_files"};
    if (!boost::filesystem::exists(dir_path)) {
      boost::filesystem::create_directory(dir_path);
    }
    generated_files_dir_ = boost::filesystem::canonical(dir_path);
  }

  static void TearDownTestSuite() {
    if (boost::filesystem::exists(generated_files_dir_)) {
      boost::filesystem::remove_all(generated_files_dir_);
    }
    ImportAndSelectTestBase::TearDownTestSuite();
  }

  ImportAndSelectTestParameters TestParam() override { return GetParam(); }

  static inline boost::filesystem::path generated_files_dir_;
};

// TODO(Misiu): Change this to only try and run on csv + parquet instead of trying all
// types and skipping.
TEST_P(ImportAndSelectTest, DoubleToPointConvert) {
  if (!does_wrapper_support_geo_type(param_.import_type)) {
    GTEST_SKIP() << param_.import_type << " does not support geometry types";
  }
  if (param_.import_type != "parquet" && param_.import_type != "csv") {
    GTEST_SKIP() << " only testing for parquet and csv at the moment: "
                 << param_.import_type;
  }

  sql("create table import_test_new (index INT, p POINT)");
  if (param_.import_type == "parquet") {
    sql("copy import_test_new from '../../Tests/FsiDataFiles/GeoTypes/lon_lat_separate." +
        param_.import_type + "' WITH (source_type='parquet_file')");
  } else {
    sql("copy import_test_new from '../../Tests/FsiDataFiles/GeoTypes/lon_lat_separate." +
        param_.import_type + "'");
  }
  sqlAndCompareResult("select * from import_test_new order by index",
                      {{i(0), "POINT (0 1)"}});
}

TEST_P(ImportAndSelectTest, GeoTypes) {
  if (!does_wrapper_support_geo_type(param_.import_type)) {
    GTEST_SKIP() << param_.import_type << " does not support geometry types";
  }
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT index, ST_AsText(p) as p, ST_AsText(mp) as mp, ST_AsText(l) as l, ST_AsText(mlinestring) as mlinestring, ST_AsText(poly) as poly, ST_AsText(multipoly) as multipoly FROM "s +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  auto query = createTableCopyFromAndSelect(
      "index int, p POINT, mp MULTIPOINT, l LINESTRING, mlinestring MULTILINESTRING, "
      "poly POLYGON, "
      "multipoly MULTIPOLYGON",
      param_.data_source_type == "local" ? "geo_types_valid" : "geo_types_3",
      "SELECT * FROM import_test_new ORDER BY index;",
      "(\\d+),\\s*" + get_line_geo_regex(6),
      256,
      false,
      sql_select_stmt,
      "index",
      {},
      false);
  // clang-format off
    assertResultSetEqual({
    {
      i(1), "POINT (0 0)", "MULTIPOINT (0 0,1 1)", "LINESTRING (0 0,1 1)", "MULTILINESTRING ((0 0,1 1),(5 5,2 2))", "POLYGON ((0 0,1 0,1 1,0 1,0 0))",
      "MULTIPOLYGON (((0 0,1 0,0 1,0 0)),((2 2,3 2,2 3,2 2)))"
    },
    {
      i(2), Null, Null, Null, Null, Null, Null
    },
    {
      i(3), "POINT (1 1)", "MULTIPOINT (0 0,1 2,3 2,0 4)", "LINESTRING (1 1,2 2,3 3)", "MULTILINESTRING ((1 1,2 2),(3 3,4 4))", "POLYGON ((5 4,7 4,6 5,5 4))",
      "MULTIPOLYGON (((0 0,1 0,0 1,0 0)),((2 2,3 2,2 3,2 2),(2.1 2.1,2.1 2.9,2.9 2.1,2.1 2.1)))"
    },
    {
      i(4), "POINT (2 2)",
      param_.import_type == "bigquery"
        ? "MULTIPOINT (1 0,2 2,5 5)"
        : "MULTIPOINT (5 5,2 2,1 0)",
      "LINESTRING (2 2,3 3)", "MULTILINESTRING ((2 2,3 3),(4 4,5 5))", "POLYGON ((1 1,3 1,2 3,1 1))",
      param_.import_type == "bigquery"
        ? "MULTIPOLYGON (((11 11,10 12,10 10,11 11)),((5 5,8 8,5 8,5 5)),((0 0,3 0,0 3,0 0)))"
        : "MULTIPOLYGON (((5 5,8 8,5 8,5 5)),((0 0,3 0,0 3,0 0)),((11 11,10 12,10 10,11 11)))"
    },
    {
      i(5), Null, Null, Null, Null, Null, Null
    }},
    query);
  // clang-format on
  validateImportStatus(5, 0, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, ArrayTypes) {
  if (is_odbc(param_.import_type)) {
    GTEST_SKIP() << " array types are not supported for ODBC";
  }
  auto query = createTableCopyFromAndSelect(
      "index INT, b BOOLEAN[], t TINYINT[], s SMALLINT[], i INTEGER[], bi BIGINT[], f "
      "FLOAT[], tm TIME[], tp TIMESTAMP[], d DATE[], txt TEXT[], fixedpoint "
      "DECIMAL(10,5)[]",
      "array_types",
      "SELECT * FROM import_test_new ORDER BY index;",
      "(\\d+),\\s*" + get_line_array_regex(11),
      24);
  // clang-format off
  assertResultSetEqual({
    {
      i(1), array({True}), array({i(50), i(100)}), array({i(30000), i(20000)}), array({i(2000000000)}),
      array({i(9000000000000000000)}), array({10.1f, 11.1f}), array({"00:00:10"}),
      array({"1/1/2000 00:00:59", "1/1/2010 00:00:59"}), array({"1/1/2000", "2/2/2000"}),
      array({"text_1"}),array({1.23,2.34})
    },
    {
      i(2), array({False, True}), array({i(110)}), array({i(30500)}), array({i(2000500000)}),
      array({i(9000000050000000000)}), array({100.12f}), array({"00:10:00", "00:20:00"}),
      array({"6/15/2020 00:59:59"}), array({"6/15/2020"}),
      array({"text_2", "text_3"}),array({3.456,4.5,5.6})
    },
    {
      i(3), array({True}), array({i(120)}), array({i(31000)}), array({i(2100000000), i(200000000)}),
      array({i(9100000000000000000), i(9200000000000000000)}), array({(param_.import_type == "redshift" ? 1000.12f : 1000.123f)}), array({"10:00:00"}),
      array({"12/31/2500 23:59:59"}), array({"12/31/2500"}),
      array({"text_4"}),array({6.78})
    }},
    query);
  // clang-format on
  validateImportStatus(3, 0, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, FixedLengthArrayTypes) {
  if (is_odbc(param_.import_type)) {
    GTEST_SKIP() << " array types are not supported for ODBC";
  }
  auto query = createTableCopyFromAndSelect(
      "index INT, b BOOLEAN[2], t TINYINT[2], s SMALLINT[2], i INTEGER[2], bi BIGINT[2], "
      "f FLOAT[2], tm TIME[2], tp TIMESTAMP[2], d DATE[2], txt TEXT[2], fixedpoint "
      "DECIMAL(10,5)[2]",
      "array_fixed_len_types",
      "SELECT * FROM import_test_new ORDER BY index;",
      "(\\d+),\\s*" + get_line_array_regex(11),
      24);
  // clang-format off
  assertResultSetEqual({
    {
      i(1), array({True,False}), array({i(50), i(100)}), array({i(30000), i(20000)}), array({i(2000000000),i(-100000)}),
      array({i(9000000000000000000),i(-9000000000000000000)}), array({10.1f, 11.1f}), array({"00:00:10","01:00:10"}),
      array({"1/1/2000 00:00:59", "1/1/2010 00:00:59"}), array({"1/1/2000", "2/2/2000"}),
      array({"text_1","text_2"}),array({1.23,2.34})
    },
    {
      i(2), array({False, True}), array({i(110),i(101)}), array({i(30500),i(10001)}), array({i(2000500000),i(-23233)}),
      array({i(9000000050000000000),i(-9200000000000000000)}), array({100.12f,2.22f}), array({"00:10:00", "00:20:00"}),
      array({"6/15/2020 00:59:59","8/22/2020 00:00:59"}), array({"6/15/2020","8/22/2020"}),
      array({"text_3", "text_4"}),array({3.456,4.5})
    },
    {
      i(3), array({True,True}), array({i(120),i(44)}), array({i(31000),i(8123)}), array({i(2100000000), i(200000000)}),
      array({i(9100000000000000000), i(9200000000000000000)}), array({(param_.import_type == "redshift" ? 1000.12f : 1000.123f),1392.22f}), array({"10:00:00","20:00:00"}),
      array({"12/31/2500 23:59:59","1/1/2500 23:59:59"}), array({"12/31/2500","1/1/2500"}),
      array({"text_5","text_6"}),array({6.78,5.6})
    }},
    query);
  // clang-format on
  validateImportStatus(3, 0, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, QuotedIdentifier) {
  if (!is_odbc(param_.import_type)) {
    GTEST_SKIP() << " quoted identifier test supported for ODBC data sources only.";
  }

  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT " + quoted_identifier(param_.import_type, "iD") + " FROM " +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  auto query =
      createTableCopyFromAndSelect("\"iD\" BIGINT",
                                   "1",
                                   "SELECT * FROM import_test_new ORDER BY \"iD\";",
                                   {},
                                   8,
                                   false,
                                   sql_select_stmt,
                                   quoted_identifier(param_.import_type, "iD"));

  auto expected_values = std::vector<std::vector<NullableTargetValue>>{{i(1)}};

  validateImportStatus(1, 0, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

TEST_P(ImportAndSelectTest, ScalarTypes) {
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT b, t, s, i, bi, f, dc, tm, tp, d, txt, txt_2 FROM " +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  std::string schema =
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, dc "
      "DECIMAL(10,5), tm " +
      std::string(param_.import_type == "hive" ? "TEXT" : "TIME") +
      ", tp TIMESTAMP, d DATE, txt TEXT, txt_2 TEXT ENCODING NONE";
  auto query = createTableCopyFromAndSelect(schema,
                                            "scalar_types",
                                            "SELECT * FROM import_test_new ORDER BY s;",
                                            get_line_regex(12),
                                            14,
                                            false,
                                            sql_select_stmt,
                                            "s");

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f, 2.1234,
        "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000), (param_.import_type == "redshift" ? 1000.12f : 1000.123f), 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
  };
  // clang-format on

  if (param_.data_source_type == "local") {
    expected_values.push_back(
        {Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null});
    validateImportStatus(4, 0, false, "import_test_new", 1);
  } else {
    validateImportStatus(3, 0, false, "import_test_new", 1);
  }
  assertResultSetEqual(expected_values, query);
}

TEST_P(ImportAndSelectTest, Sharded) {
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT b, t, s, i, bi, f, dc, tm, tp, d, txt, txt_2 FROM "s +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  std::string schema =
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, dc "
      "DECIMAL(10,5), tm " +
      std::string(param_.import_type == "hive" ? "TEXT" : "TIME") +
      ", tp TIMESTAMP, d DATE, txt TEXT, txt_2 TEXT ENCODING NONE, shard key(txt)";
  auto query = createTableCopyFromAndSelect(schema,
                                            "scalar_types",
                                            "SELECT * FROM import_test_new ORDER BY s;",
                                            get_line_regex(12),
                                            14,
                                            false,
                                            sql_select_stmt,
                                            "s",
                                            "SHARD_COUNT=2");

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f, 2.1234,
        "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000), (param_.import_type == "redshift" ? 1000.12f : 1000.123f), 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
  };
  // clang-format on

  if (param_.data_source_type == "local") {
    expected_values.push_back(
        {Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null});
    validateImportStatus(4, 0, false, "import_test_new", 1);
  } else {
    validateImportStatus(3, 0, false, "import_test_new", 1);
  }
  // clang-format off
    assertResultSetEqual(expected_values,
    query);
  // clang-format on
}

TEST_P(ImportAndSelectTest, Multifile) {
  if (is_odbc(param_.import_type)) {
    GTEST_SKIP() << " multifile support not tested for ODBC";
  }
  auto query = createTableCopyFromAndSelect("t TEXT, i INT, f FLOAT",
                                            "example_2",
                                            "SELECT * FROM import_test_new ORDER BY i,t;",
                                            get_line_regex(3),
                                            4,
                                            false,
                                            "",  // unused select
                                            "",  // unused order_by
                                            /*table_options=*/{},
                                            /*is_dir=*/true);

  assertResultSetEqual(
      {
          {"a", i(1), 1.1f},
          {"aa", i(1), 1.1f},
          {"aaa", i(1), 1.1f},
          {"aa", i(2), 2.2f},
          {"aaa", i(2), 2.2f},
          {"aaa", i(3), 3.3f},
      },
      query);
  validateImportStatus(6, 0, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, InvalidGeoTypesRecord) {
  if (!does_wrapper_support_geo_type(param_.import_type)) {
    GTEST_SKIP() << param_.import_type << " does not support geometry types";
  }
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT index, ST_AsText(p) as p, ST_AsText(mp) as mp, l, mlinestring, ST_AsText(poly) as poly, ST_AsText(multipoly) as multipoly FROM "s +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  auto query = createTableCopyFromAndSelect(
      "index int, p POINT, mp MULTIPOINT, l LINESTRING, mlinestring MULTILINESTRING, "
      "poly POLYGON, "
      "multipoly MULTIPOLYGON",
      param_.data_source_type == "local" ? "invalid_records/geo_types"
                                         : "invalid_records/geo_types_3",
      "SELECT * FROM import_test_new ORDER BY index;",
      "(\\d+),\\s*" + get_line_geo_regex(6),
      256,
      false,
      sql_select_stmt,
      "index",
      {},
      false,
      std::nullopt,
      {{"(MULTI)?LINESTRING", "TEXT"}});
  // clang-format off
    assertResultSetEqual({
    {
      i(1), "POINT (0 0)", "MULTIPOINT (0 0,1 1)","LINESTRING (0 0,1 1)", "MULTILINESTRING ((0 0,1 1),(5 5,2 2))", "POLYGON ((0 0,1 0,1 1,0 1,0 0))",
      "MULTIPOLYGON (((0 0,1 0,0 1,0 0)),((2 2,3 2,2 3,2 2)))"
    },
    {
      i(2), Null, Null, Null, Null, Null, Null
    },
    {
      i(4), "POINT (2 2)", 
      param_.import_type == "bigquery" 
        ? "MULTIPOINT (1 0,2 2,5 5)" 
        : "MULTIPOINT (5 5,2 2,1 0)",
      "LINESTRING (2 2,3 3)", "MULTILINESTRING ((2 2,3 3),(4 4,5 5))", "POLYGON ((1 1,3 1,2 3,1 1))",
      param_.import_type == "bigquery" 
        ? "MULTIPOLYGON (((11 11,10 12,10 10,11 11)),((5 5,8 8,5 8,5 5)),((0 0,3 0,0 3,0 0)))"
        : "MULTIPOLYGON (((5 5,8 8,5 8,5 5)),((0 0,3 0,0 3,0 0)),((11 11,10 12,10 10,11 11)))"
    },
    {
      i(5), Null, Null, Null, Null, Null, Null
    }},
    query);
  // clang-format on
  validateImportStatus(4, 1, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, GeoValidateGeometryPolygon) {
  if (param_.import_type == "sqlite") {
    GTEST_SKIP() << "sqlite does not support geometry types";
  }
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT index, p FROM "s +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  createTableCopyFromAndSelect("index INT, p POLYGON",
                               "invalid_polygon",
                               "SELECT * FROM import_test_new;",
                               "(\\d+),\\s*" + get_line_geo_regex(1),
                               256,
                               true,
                               sql_select_stmt,
                               "index",
                               {},
                               false,
                               std::nullopt,
                               {{"POLYGON", "TEXT"}});
  validateImportStatus(1, 1, false, "import_test_new", 1);  // expect 1 good, 1 rejected
}

TEST_P(ImportAndSelectTest, GeoValidateGeometryMultiPolygon) {
  if (param_.import_type == "sqlite") {
    GTEST_SKIP() << "sqlite does not support geometry types";
  }
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT index, mp FROM "s +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  createTableCopyFromAndSelect("index INT, mp MULTIPOLYGON",
                               "invalid_multipolygon",
                               "SELECT * FROM import_test_new;",
                               "(\\d+),\\s*" + get_line_geo_regex(1),
                               256,
                               true,
                               sql_select_stmt,
                               "index",
                               {},
                               false,
                               std::nullopt,
                               {{"MULTIPOLYGON", "TEXT"}});
  validateImportStatus(1, 1, false, "import_test_new", 1);  // expect 1 good, 1 rejected
}

TEST_P(ImportAndSelectTest, NotNullGeoTypeColumns) {
  // Skip non local test cases for NOT NULL columns since other cases add no additional
  // coverage
  if (param_.data_source_type != "local") {
    GTEST_SKIP();
  }
  if (!does_wrapper_support_geo_type(param_.import_type)) {
    GTEST_SKIP() << param_.import_type << " does not support geometry types";
  }
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT index, ST_AsText(p) as p, ST_AsText(mp) as mp, l, mlinestring, ST_AsText(poly) as poly, ST_AsText(multipoly) as multipoly FROM "s +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  auto query = createTableCopyFromAndSelect(
      "index int, p POINT NOT NULL, mp MULTIPOINT NOT NULL, l LINESTRING NOT NULL, "
      "mlinestring MULTILINESTRING "
      "NOT NULL, poly POLYGON NOT NULL, "
      "multipoly MULTIPOLYGON NOT NULL",
      "invalid_records/geo_types_not_null",
      "SELECT * FROM import_test_new ORDER BY index;",
      "(\\d+),\\s*" + get_line_geo_regex(6),
      256,
      false,
      sql_select_stmt,
      "index",
      {},
      false,
      std::nullopt,
      {{"(MULTI)?LINESTRING", "TEXT"}});
  // clang-format off
    assertResultSetEqual({
    {
      i(1), "POINT (0 0)", "MULTIPOINT (0 0,1 1)", "LINESTRING (0 0,1 1)", "MULTILINESTRING ((0 0,1 1))", "POLYGON ((0 0,1 0,1 1,0 1,0 0))",
      "MULTIPOLYGON (((0 0,1 0,0 1,0 0)),((2 2,3 2,2 3,2 2)))"
    }},
    query);
  // clang-format on
  validateImportStatus(1, 6, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, InvalidArrayTypesRecord) {
  if (is_odbc(param_.import_type)) {
    GTEST_SKIP() << " array types are not supported for ODBC";
  }
  if (!(param_.import_type == "csv" || param_.import_type == "regex_parser" ||
        param_.import_type == "parquet")) {
    GTEST_SKIP() << "only CSV, regex_parser, & parquet currently supported for error "
                    "handling tests";
  }
  auto query = createTableCopyFromAndSelect(
      "index INT, b BOOLEAN[], t TINYINT[], s SMALLINT[], i INTEGER[], bi BIGINT[] NOT "
      "NULL, f "
      "FLOAT[], tm TIME[], tp TIMESTAMP[], d DATE[], txt TEXT[], fixedpoint "
      "DECIMAL(10,5)[]",
      "invalid_records/array_types",
      "SELECT * FROM import_test_new ORDER BY index;",
      "(\\d+),\\s*" + get_line_array_regex(11),
      24);
  // clang-format off
  assertResultSetEqual({
    {
      i(1), array({True}), array({i(50), i(100)}), array({i(30000), i(20000)}), array({i(2000000000)}),
      array({i(9000000000000000000)}), array({10.1f, 11.1f}), array({"00:00:10"}),
      array({"1/1/2000 00:00:59", "1/1/2010 00:00:59"}), array({"1/1/2000", "2/2/2000"}),
      array({"text_1"}),array({1.23,2.34})
    },
    {
      i(3), array({True}), array({i(120)}), array({i(31000)}), array({i(2100000000), i(200000000)}),
      array({i(9100000000000000000), i(9200000000000000000)}), array({(param_.import_type == "redshift" ? 1000.12f : 1000.123f)}), array({"10:00:00"}),
      array({"12/31/2500 23:59:59"}), array({"12/31/2500"}),
      array({"text_4"}),array({6.78})
    }},
    query);
  // clang-format on
  validateImportStatus(2, 1, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, NotNullArrayTypeColumns) {
  // Skip non local test cases for NOT NULL columns since other cases add no additional
  // coverage
  if (param_.data_source_type != "local") {
    GTEST_SKIP();
  }
  if (!(param_.import_type == "csv" || param_.import_type == "regex_parser" ||
        param_.import_type == "parquet")) {
    GTEST_SKIP() << "only CSV, regex_parser, & parquet currently supported for error "
                    "handling tests";
  }
  auto query = createTableCopyFromAndSelect(
      "index INT, b BOOLEAN[] NOT NULL, t TINYINT[] NOT NULL, s SMALLINT[] NOT NULL, i "
      "INTEGER[] NOT NULL, bi BIGINT[] "
      "NOT NULL, "
      "f FLOAT[] NOT NULL, tm TIME[] NOT NULL, tp TIMESTAMP[] NOT NULL, d DATE[] NOT "
      "NULL, txt TEXT[] NOT NULL, fixedpoint "
      "DECIMAL(10,5)[] NOT NULL",
      "invalid_records/array_fixed_len_types_not_null",  // uses the same test file as
                                                         // fixed length arrays
      "SELECT * FROM import_test_new ORDER BY index;",
      "(\\d+),\\s*" + get_line_array_regex(11),
      24);

  // clang-format off
  assertResultSetEqual({
    {
      i(1), array({True,False}), array({i(50), i(100)}), array({i(30000), i(20000)}), array({i(2000000000),i(-100000)}),
      array({i(9000000000000000000),i(-9000000000000000000)}), array({10.1f, 11.1f}), array({"00:00:10","01:00:10"}),
      array({"1/1/2000 00:00:59", "1/1/2010 00:00:59"}), array({"1/1/2000", "2/2/2000"}),
      array({"text_1","text_2"}),array({1.23,2.34})
    }},
    query);
  // clang-format on
  validateImportStatus(1, 11, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, InvalidFixedLengthArrayTypesRecord) {
  if (is_odbc(param_.import_type)) {
    GTEST_SKIP() << " array types are not supported for ODBC";
  }
  if (!(param_.import_type == "csv" || param_.import_type == "regex_parser" ||
        param_.import_type == "parquet")) {
    GTEST_SKIP() << "only CSV, regex_parser, & parquet currently supported for error "
                    "handling tests";
  }
  auto query = createTableCopyFromAndSelect(
      "index INT, b BOOLEAN[2], t TINYINT[2], s SMALLINT[2], i INTEGER[2], bi BIGINT[2] "
      "NOT NULL, "
      "f FLOAT[2], tm TIME[2], tp TIMESTAMP[2], d DATE[2], txt TEXT[2], fixedpoint "
      "DECIMAL(10,5)[2]",
      "invalid_records/array_fixed_len_types",
      "SELECT * FROM import_test_new ORDER BY index;",
      "(\\d+),\\s*" + get_line_array_regex(11),
      24);
  // clang-format off
  assertResultSetEqual({
    {
      i(1), array({True,False}), array({i(50), i(100)}), array({i(30000), i(20000)}), array({i(2000000000),i(-100000)}),
      array({i(9000000000000000000),i(-9000000000000000000)}), array({10.1f, 11.1f}), array({"00:00:10","01:00:10"}),
      array({"1/1/2000 00:00:59", "1/1/2010 00:00:59"}), array({"1/1/2000", "2/2/2000"}),
      array({"text_1","text_2"}),array({1.23,2.34})
    },
    {
      i(3), array({True,True}), array({i(120),i(44)}), array({i(31000),i(8123)}), array({i(2100000000), i(200000000)}),
      array({i(9100000000000000000), i(9200000000000000000)}), array({(param_.import_type == "redshift" ? 1000.12f : 1000.123f),1392.22f}), array({"10:00:00","20:00:00"}),
      array({"12/31/2500 23:59:59","1/1/2500 23:59:59"}), array({"12/31/2500","1/1/2500"}),
      array({"text_5","text_6"}),array({6.78,5.6})
    }},
    query);
  // clang-format on
  validateImportStatus(2, 1, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, NotNullFixedLengthArrayTypeColumns) {
  // Skip non local test cases for NOT NULL columns since other cases add no additional
  // coverage
  if (param_.data_source_type != "local") {
    GTEST_SKIP();
  }
  if (!(param_.import_type == "csv" || param_.import_type == "regex_parser" ||
        param_.import_type == "parquet")) {
    GTEST_SKIP() << "only CSV, regex_parser, & parquet currently supported for error "
                    "handling tests";
  }
  auto query = createTableCopyFromAndSelect(
      "index INT, b BOOLEAN[2] NOT NULL, t TINYINT[2] NOT NULL, s SMALLINT[2] NOT NULL, "
      "i INTEGER[2] NOT NULL, bi BIGINT[2] "
      "NOT NULL, "
      "f FLOAT[2] NOT NULL, tm TIME[2] NOT NULL, tp TIMESTAMP[2] NOT NULL, d DATE[2] NOT "
      "NULL, txt TEXT[2] NOT NULL, fixedpoint "
      "DECIMAL(10,5)[2] NOT NULL",
      "invalid_records/array_fixed_len_types_not_null",
      "SELECT * FROM import_test_new ORDER BY index;",
      "(\\d+),\\s*" + get_line_array_regex(11),
      24);

  // clang-format off
  assertResultSetEqual({
    {
      i(1), array({True,False}), array({i(50), i(100)}), array({i(30000), i(20000)}), array({i(2000000000),i(-100000)}),
      array({i(9000000000000000000),i(-9000000000000000000)}), array({10.1f, 11.1f}), array({"00:00:10","01:00:10"}),
      array({"1/1/2000 00:00:59", "1/1/2010 00:00:59"}), array({"1/1/2000", "2/2/2000"}),
      array({"text_1","text_2"}),array({1.23,2.34})
    }},
    query);
  // clang-format on
  validateImportStatus(1, 11, false, "import_test_new", 1);
}

TEST_P(ImportAndSelectTest, InvalidScalarTypesRecord) {
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT b, t, s, i, bi, f, dc, tm, tp, d, txt, txt_2 FROM " +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  std::string schema =
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, dc "
      "DECIMAL(10,5), tm " +
      std::string(param_.import_type == "hive" ? "TEXT" : "TIME") +
      ", tp TIMESTAMP, d DATE, txt TEXT, txt_2 TEXT ENCODING NONE";
  auto query = createTableCopyFromAndSelect(schema,
                                            "invalid_records/scalar_types",
                                            "SELECT * FROM import_test_new ORDER BY s;",
                                            get_line_regex(12),
                                            14,
                                            false,
                                            sql_select_stmt,
                                            "s",
                                            {},
                                            false,
                                            std::nullopt,
                                            {{"INTEGER", "BIGINT"}});

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000), (param_.import_type == "redshift" ? 1000.12f : 1000.123f), 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
    {Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null}
  };
  // clang-format on

  validateImportStatus(3, 1, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

TEST_P(ImportAndSelectTest, NotNullScalarTypeColumns) {
  // Skip non local test cases for NOT NULL columns since other cases add no additional
  // coverage
  if (param_.data_source_type != "local") {
    GTEST_SKIP();
  }
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT b, t, s, i, bi, f, dc, tm, tp, d, txt, txt_2 FROM " +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  std::string schema =
      "b BOOLEAN NOT NULL, t TINYINT NOT NULL, s SMALLINT NOT NULL, i INTEGER NOT NULL, "
      "bi BIGINT NOT NULL, f FLOAT NOT NULL, dc "
      "DECIMAL(10,5) NOT NULL, tm " +
      std::string(param_.import_type == "hive" ? "TEXT" : "TIME") +
      " NOT NULL, tp TIMESTAMP NOT NULL, d DATE NOT NULL, txt TEXT NOT NULL, txt_2 TEXT "
      "NOT NULL ENCODING NONE";
  auto query = createTableCopyFromAndSelect(schema,
                                            "invalid_records/scalar_types_not_null",
                                            "SELECT * FROM import_test_new ORDER BY s;",
                                            get_line_regex(12),
                                            14,
                                            false,
                                            sql_select_stmt,
                                            "s",
                                            {},
                                            false,
                                            std::nullopt,
                                            {{"INTEGER", "BIGINT"}});

  auto expected_values =
      std::vector<std::vector<NullableTargetValue>>{{True,
                                                     i(100),
                                                     i(30000),
                                                     i(2000000000),
                                                     i(9000000000000000000),
                                                     10.1f,
                                                     100.1234,
                                                     "00:00:10",
                                                     "1/1/2000 00:00:59",
                                                     "1/1/2000",
                                                     "text_1",
                                                     "quoted text"}};

  validateImportStatus(1, 12, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

TEST_P(ImportAndSelectTest, ShardedWithInvalidRecord) {
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT b, t, s, i, bi, f, dc, tm, tp, d, txt, txt_2 FROM " +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  std::string schema =
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, dc "
      "DECIMAL(10,5), tm " +
      std::string(param_.import_type == "hive" ? "TEXT" : "TIME") +
      ", tp TIMESTAMP, d DATE, txt TEXT, txt_2 TEXT ENCODING NONE, shard key(txt)";
  auto query = createTableCopyFromAndSelect(schema,
                                            "invalid_records/scalar_types",
                                            "SELECT * FROM import_test_new ORDER BY s;",
                                            get_line_regex(12),
                                            14,
                                            false,
                                            sql_select_stmt,
                                            "s",
                                            "SHARD_COUNT=2",
                                            false,
                                            std::nullopt,
                                            {{"INTEGER", "BIGINT"}});

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000), (param_.import_type == "redshift" ? 1000.12f : 1000.123f), 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
    {Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null}
  };
  // clang-format on

  validateImportStatus(3, 1, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

TEST_P(ImportAndSelectTest, MaxRejectReached) {
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT b, t, s, i, bi, f, dc, tm, tp, d, txt, txt_2 FROM " +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  std::string schema =
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, dc "
      "DECIMAL(10,5), tm " +
      std::string(param_.import_type == "hive" ? "TEXT" : "TIME") +
      ", tp TIMESTAMP, d DATE, txt TEXT, txt_2 TEXT ENCODING NONE";
  auto query = createTableCopyFromAndSelect(schema,
                                            "invalid_records/scalar_types",
                                            "SELECT * FROM import_test_new ORDER BY s;",
                                            get_line_regex(12),
                                            14,
                                            false,
                                            sql_select_stmt,
                                            "s",
                                            {},
                                            false,
                                            /*max_reject=*/0,
                                            {{"INTEGER", "BIGINT"}});

  auto expected_values = std::vector<std::vector<NullableTargetValue>>{};

  validateImportStatus(0, 0, true, "import_test_new", 0);
  assertResultSetEqual(expected_values, query);
}

TEST_P(ImportAndSelectTest, MaxRejectReachedMultifile) {
  if (is_odbc(param_.import_type)) {
    GTEST_SKIP() << " this test provides no additonal coverage for ODBC";
  }
  std::string sql_select_stmt = "";
  std::string schema =
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, dc "
      "DECIMAL(10,5), tm " +
      std::string(param_.import_type == "hive" ? "TEXT" : "TIME") +
      ", tp TIMESTAMP, d DATE, txt TEXT, txt_2 TEXT ENCODING NONE";
  auto query = createTableCopyFromAndSelect(schema,
                                            "multifile_scalar_mixed_invalid",
                                            "SELECT * FROM import_test_new ORDER BY s;",
                                            get_line_regex(12),
                                            14,
                                            false,
                                            sql_select_stmt,
                                            "s",
                                            {},
                                            true,
                                            /*max_reject=*/0,
                                            {{"INTEGER", "BIGINT"}});

  auto expected_values = std::vector<std::vector<NullableTargetValue>>{};

  validateImportStatus(0, 0, true, "import_test_new", 0);
  assertResultSetEqual(expected_values, query);
}

namespace {
std::string duplicate(unsigned const dup, std::string const& str) {
  std::string retval;
  retval.reserve(dup * str.size());
  for (unsigned i = 0; i < dup; ++i) {
    retval += str;
  }
  return retval;
}
}  // namespace

// Test TEXT ENCODING NONE columns can import strings longer than 32k.
TEST_P(ImportAndSelectTest, LongerNoneEncodedString) {
  if (is_odbc(param_.import_type)) {
    GTEST_SKIP() << " this test is currently not checked to work with ODBC";
  }

  if (param_.data_source_type != "local") {
    GTEST_SKIP();
  }

  std::string str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz@#";
  std::string long_str = duplicate(1025u, str);  // number of times to duplicate str

  std::string file_id{"long_string"};
  if (param_.import_type != "parquet") {
    file_id = (generated_files_dir_ / "long_string.csv").string();
    if (!boost::filesystem::exists(file_id)) {
      ofstream csv_file(file_id);
      csv_file << "txt_2\n" << long_str;
    }
  }
  auto query = createTableCopyFromAndSelect("txt_2 TEXT ENCODING NONE",
                                            file_id,
                                            "SELECT * FROM import_test_new;",
                                            "(.+)",
                                            long_str.size());

  auto expected_values = std::vector<std::vector<NullableTargetValue>>{{long_str}};

  validateImportStatus(1, 0, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

namespace {
// Omit s3_public from the generated sanity matrix. The public bucket
// currently returns AccessDenied before import behavior is exercised.
auto print_import_and_select_test_param = [](const auto& param_info) {
  std::string file_type, data_source_type;
  int32_t fragment_size;
  int32_t num_elements_per_chunk;
  std::string code_path;
  std::tie(file_type, data_source_type, fragment_size, num_elements_per_chunk) =
      param_info.param;
  return file_type + "_" + data_source_type + "_fragmentSize_" +
         std::to_string(fragment_size) + "_numElementsPerChunk_" +
         std::to_string(num_elements_per_chunk);
};
}  // namespace

INSTANTIATE_TEST_SUITE_P(FileAndDataSourceTypes,
                         ImportAndSelectTest,
                         ::testing::Combine(::testing::Values("csv",
                                                              "regex_parser"
#ifdef ENABLE_IMPORT_PARQUET
                                                              ,
                                                              "parquet"
#endif
#ifdef EE_FSI_ODBC
                                                              ,
                                                              "postgres",
                                                              "sqlite",
                                                              "redshift",
                                                              "snowflake",
                                                              "bigquery",
                                                              "hive"
#endif
                                                              ),
                                            ::testing::Values("local"
#ifdef HAVE_AWS_S3
                                                              ,
                                                              "s3_private"
#endif
                                                              ),
                                            ::testing::Values(1, DEFAULT_FRAGMENT_ROWS),
                                            ::testing::Values(1, 1000000)),
                         print_import_and_select_test_param);

using FileTypeOnlyImportAndSelectTestParameters = DataSourceType;

class FileTypeOnlyImportAndSelectTest
    : public ImportAndSelectTestBase,
      public ::testing::WithParamInterface<DataSourceType> {
 protected:
  ImportAndSelectTestParameters TestParam() override {
    return {GetParam(), "local", DEFAULT_FRAGMENT_ROWS, 1000000};
  }

 public:
  static std::string toString(
      const ::testing::TestParamInfo<FileTypeOnlyImportAndSelectTestParameters>&
          param_info) {
    auto file_type = param_info.param;
    return file_type;
  }
};

class LowProxyForeignTableFragmentSizeImportTest
    : public FileTypeOnlyImportAndSelectTest {
 protected:
  void SetUp() override {
    FileTypeOnlyImportAndSelectTest::SetUp();
    saved_proxy_foreign_table_fragment_size_ =
        import_export::ForeignDataImporter::proxy_foreign_table_fragment_size_;
    import_export::ForeignDataImporter::proxy_foreign_table_fragment_size_ = 2;
  }

  void TearDown() override {
    import_export::ForeignDataImporter::proxy_foreign_table_fragment_size_ =
        saved_proxy_foreign_table_fragment_size_;
    FileTypeOnlyImportAndSelectTest::TearDown();
  }

  size_t saved_proxy_foreign_table_fragment_size_;
};

TEST_P(LowProxyForeignTableFragmentSizeImportTest, ImportWithSmallProxyFragmentSize) {
  auto query = createTableCopyFromAndSelect(
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, "
      "dc DECIMAL(10,5), tm TIME, tp TIMESTAMP, d DATE, txt TEXT, "
      "txt_2 TEXT ENCODING NONE",
      "scalar_types",
      "SELECT * FROM import_test_new ORDER BY s;",
      get_line_regex(12),
      14);

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f, 2.1234,
        "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000),  1000.123f, 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
      {Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null}
  };
  // clang-format on

  validateImportStatus(4, 0, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

TEST_P(LowProxyForeignTableFragmentSizeImportTest, LargeNumberOfFragments) {
  auto query = createTableCopyFromAndSelect(
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, "
      "dc DECIMAL(10,5), tm TIME, tp TIMESTAMP, d DATE, txt TEXT, "
      "txt_2 TEXT ENCODING NONE",
      "scalar_types_many_rows",
      "SELECT count(*) FROM import_test_new;",
      get_line_regex(12),
      14,
      false,
      {},
      {},
      {},
      {},
      {},
      {},
      /*threads=*/2,
      /*buffer_size=*/1024);

  auto expected_values = std::vector<std::vector<NullableTargetValue>>{{i(17)}};

  validateImportStatus(17, 0, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

INSTANTIATE_TEST_SUITE_P(LocalFiles,
                         LowProxyForeignTableFragmentSizeImportTest,
                         ::testing::Values("csv", "regex_parser", "parquet"),
                         FileTypeOnlyImportAndSelectTest::toString);

TEST_P(FileTypeOnlyImportAndSelectTest, DropColumnsThenReadd) {
  std::string sql_select_stmt =
#ifdef EE_FSI_ODBC
      "'SELECT b, t, s, i, bi, f, dc, tm, tp, d, txt, txt_2 FROM " +
      DBHandlerTestFixture::getOdbcTableName("import_test", param_.import_type) + ";'";
#else
      "";
#endif
  std::string schema =
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, dc "
      "DECIMAL(10,5), tm " +
      std::string(param_.import_type == "hive" ? "TEXT" : "TIME") +
      ", tp TIMESTAMP, d DATE, txt TEXT, txt_2 TEXT ENCODING NONE";
  auto query = createTableCopyFromAndSelect(schema,
                                            "scalar_types",
                                            "SELECT * FROM import_test_new ORDER BY s;",
                                            get_line_regex(12),
                                            14,
                                            false,
                                            sql_select_stmt,
                                            "s");

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f, 2.1234,
        "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000), (param_.import_type == "redshift" ? 1000.12f : 1000.123f), 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
      {Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null},
  };
  // clang-format on

  validateImportStatus(4, 0, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);

  sql("ALTER TABLE import_test_new DROP COLUMN txt, txt_2;");
  sql("ALTER TABLE import_test_new ADD COLUMN txt TEXT, txt_2 TEXT ENCODING NONE;");

  auto second_query = copyFromAndSelect(schema,
                                        "scalar_types",
                                        "SELECT * FROM import_test_new ORDER BY s;",
                                        get_line_regex(12),
                                        false,
                                        sql_select_stmt,
                                        "s");

  // clang-format off
  auto second_expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", Null, Null},
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f, 2.1234,
        "00:10:00", "6/15/2020 00:59:59", "6/15/2020", Null, Null},
      {False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f, 2.1234,
        "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000), (param_.import_type == "redshift" ? 1000.12f : 1000.123f), 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", Null, Null},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000), (param_.import_type == "redshift" ? 1000.12f : 1000.123f), 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
      {Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null},
      {Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null, Null},
  };
  // clang-format on

  validateImportStatus(
      4, 0, false, "import_test_new", 4);  // Alter operations increment epoch as well
  assertResultSetEqual(second_expected_values, second_query);
}

INSTANTIATE_TEST_SUITE_P(DataSourceTypes,
                         FileTypeOnlyImportAndSelectTest,
                         ::testing::Values("csv",
                                           "regex_parser"
#ifdef ENABLE_IMPORT_PARQUET
                                           ,
                                           "parquet"
#endif
#ifdef EE_FSI_ODBC
                                           ,
                                           "postgres",
                                           "sqlite",
                                           "redshift",
                                           "snowflake",
                                           "bigquery",
                                           "hive"
#endif
                                           ),
                         [](const auto& info) { return info.param; });

class ParquetSpecificImportAndSelectTest : public ImportAndSelectTestBase {
 protected:
  ImportAndSelectTestParameters TestParam() override {
    return {"parquet", "local", DEFAULT_FRAGMENT_ROWS, 1000000};
  }
};

TEST_F(ParquetSpecificImportAndSelectTest, SparkCreatedEmptyParquetFile) {
  auto query = createTableCopyFromAndSelect("i INT, txt TEXT",
                                            "spark-empty-file.snappy",
                                            "SELECT * FROM import_test_new ORDER by i;",
                                            {},
                                            14);
  validateImportStatus(0, 0, false, "import_test_new", 1);
  assertResultSetEqual({}, query);
}

TEST_F(ParquetSpecificImportAndSelectTest, NullLogicalTypeUnsupported) {
  const std::string expected_error_message =
      "Conversion from Parquet type \"Null\" to HeavyDB type \"INTEGER\" is not allowed. "
      "Please use an appropriate column type. Parquet column: i, HeavyDB column: i, "
      "Parquet file: ../../Tests/FsiDataFiles/null_logical_type.parquet.";
  executeLambdaAndAssertException(
      [&] {
        auto query =
            createTableCopyFromAndSelect("i INT",
                                         "null_logical_type",
                                         "SELECT * FROM import_test_new ORDER by i;",
                                         {},
                                         14);
      },
      expected_error_message);
  validateImportStatus(0, 0, true, "import_test_new", 0, expected_error_message);
  sqlAndCompareResult("SELECT * FROM import_test_new ORDER by i;", {});
}

TEST_F(ParquetSpecificImportAndSelectTest, ZeroMaxDefinitionLevelScalars) {
  auto query = createTableCopyFromAndSelect(
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, "
      "dc DECIMAL(10,5), tm TIME, tp TIMESTAMP, d DATE, txt TEXT, "
      "txt_2 TEXT ENCODING NONE",
      "scalar_types_max_def_level_zero",
      "SELECT * FROM import_test_new ORDER by s;",
      {},
      14);

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f, 2.1234,
        "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000), 1000.123f, 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
  };
  // clang-format on

  validateImportStatus(3, 0, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

TEST_F(ParquetSpecificImportAndSelectTest, NoMetadataStatistics) {
  auto query = createTableCopyFromAndSelect("a BIGINT, b BIGINT, c TEXT, d DOUBLE",
                                            "no_stats",
                                            "SELECT * FROM import_test_new ORDER by a;",
                                            {},
                                            14);

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {i(1),i(3),"5",7.1},
      {i(2),i(4),"stuff",Null},
      {i(3),i(5),"8",1.1},
      {i(4),i(6),"9",0.022123},
      {i(5),i(7),"10",-1.0},
      {i(6),i(8),"1",-100.0},
  };
  // clang-format on

  validateImportStatus(6, 0, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

class ParquetSpecificS3PublicImportAndSelectTest : public ImportAndSelectTestBase {
 protected:
  void SetUp() override {
    saved_debug_timers_enabled_ = g_enable_debug_timer;
    ImportAndSelectTestBase::SetUp();
  }

  void TearDown() override {
    ImportAndSelectTestBase::TearDown();
    g_enable_debug_timer = saved_debug_timers_enabled_;
  }

  ImportAndSelectTestParameters TestParam() override {
    return {"parquet", "s3_public", DEFAULT_FRAGMENT_ROWS, 1000000};
  }

 private:
  bool saved_debug_timers_enabled_;
};

TEST_F(ParquetSpecificS3PublicImportAndSelectTest, WithDebugTimersEnabled) {
#ifndef HAVE_AWS_S3
  GTEST_SKIP() << "S3 import requires AWS S3 support enabled at build time.";
#endif
  g_enable_debug_timer = true;
  std::string schema =
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, dc "
      "DECIMAL(10,5), tm TIME "
      ", tp TIMESTAMP, d DATE, txt TEXT, txt_2 TEXT ENCODING NONE";
  auto query = createTableCopyFromAndSelect(
      schema, "scalar_types", "SELECT * FROM import_test_new ORDER BY s;", {}, 14);

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f, 2.1234,
        "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"},
      {True, i(120), i(31000), i(2100000000), i(9100000000000000000), 1000.123f, 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
  };
  // clang-format on

  validateImportStatus(3, 0, false, "import_test_new", 1);
  assertResultSetEqual(expected_values, query);
}

const char* create_table_timestamps = R"(
    CREATE TABLE import_test_timestamps(
      id INT,
      ts_0 TIMESTAMP(0),
      ts_0_i32 TIMESTAMP ENCODING FIXED(32),
      ts_0_not_null TIMESTAMP NOT NULL,
      ts_3 TIMESTAMP(3),
      ts_3_not_null TIMESTAMP(3) NOT NULL,
      ts_6 TIMESTAMP(6),
      ts_6_not_null TIMESTAMP(6) NOT NULL,
      ts_9 TIMESTAMP(9),
      ts_9_not_null TIMESTAMP(9) NOT NULL
    );
)";

class ImportTestTimestamps : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists import_test_timestamps;");
    sql(create_table_timestamps);
  }

  void TearDown() override {
    sql("drop table if exists import_test_date;");
    ImportExportTestBase::TearDown();
  }
};

TEST_F(ImportTestTimestamps, ImportMixedTimestamps) {
  ASSERT_NO_THROW(
      sql("COPY import_test_timestamps FROM "
          "'../../Tests/Import/datafiles/mixed_timestamps.txt';"));

  // clang-format off
  sqlAndCompareResult("SELECT * FROM import_test_timestamps ORDER BY id;",
                      {{i(1),
                        "01/07/2019 12:07:31",
                        "01/07/2019 12:07:31",
                        "01/07/2019 12:07:31",
                        "01/07/2019 12:07:31.000",
                        "01/07/2019 12:07:31.000",
                        "01/07/2019 12:07:31.000000",
                        "01/07/2019 12:07:31.000000",
                        "01/07/2019 12:07:31.000000000",
                        "01/07/2019 12:07:31.000000000"},
                       {i(2),
                        "01/07/2019 12:07:31",
                        "01/07/2019 12:07:31",
                        "01/07/2019 12:07:31",
                        "01/07/2019 12:07:31.123",
                        "01/07/2019 12:07:31.123",
                        "01/07/2019 12:07:31.123456",
                        "01/07/2019 12:07:31.123456",
                        "01/07/2019 12:07:31.123456789",
                        "01/07/2019 12:07:31.123456789"},
                       {i(3),
                        "08/15/1947 00:00:00",
                        "08/15/1947 00:00:00",
                        "08/15/1947 00:00:00",
                        "08/15/1947 00:00:00.000",
                        "08/15/1947 00:00:00.000",
                        "08/15/1947 00:00:00.000000",
                        "08/15/1947 00:00:00.000000",
                        "08/15/1947 00:00:00.000000000",
                        "08/15/1947 00:00:00.000000000"},
                       {i(4),
                        "08/15/1947 00:00:00",
                        "08/15/1947 00:00:00",
                        "08/15/1947 00:00:00",
                        "08/15/1947 00:00:00.123",
                        "08/15/1947 00:00:00.123",
                        "08/15/1947 00:00:00.123456",
                        "08/15/1947 00:00:00.123456",
                        "08/15/1947 00:00:00.123456000",
                        "08/15/1947 00:00:00.123456000"},
                       {i(5),
                        "11/30/2037 23:22:12",
                        "11/30/2037 23:22:12",
                        "11/30/2037 23:22:12",
                        "11/30/2037 23:22:12.123",
                        "11/30/2037 23:22:12.123",
                        "11/30/2037 23:22:12.123000",
                        "11/30/2037 23:22:12.123000",
                        "11/30/2037 23:22:12.123000000",
                        "11/30/2037 23:22:12.123000000"},
                       {i(6),
                        "11/30/2037 23:22:12",
                        "11/30/2037 23:22:12",
                        "11/30/2037 23:22:12",
                        "11/30/2037 23:22:12.100",
                        "11/30/2037 23:22:12.100",
                        "11/30/2037 23:22:12.100000",
                        "11/30/2037 23:22:12.100000",
                        "11/30/2037 23:22:12.100000000",
                        "11/30/2037 23:22:12.100000000"},
                       {i(7),
                        "02/03/1937 01:02:00",
                        "02/03/1937 01:02:00",
                        "02/03/1937 01:02:00",
                        "02/03/1937 01:02:00.000",
                        "02/03/1937 01:02:00.000",
                        "02/03/1937 01:02:00.000000",
                        "02/03/1937 01:02:00.000000",
                        "02/03/1937 01:02:00.000000000",
                        "02/03/1937 01:02:00.000000000"},
                       {i(8),
                        "02/03/1937 01:02:04",
                        "02/03/1937 01:02:04",
                        "02/03/1937 01:02:04",
                        "02/03/1937 01:02:04.300",
                        "02/03/1937 01:02:04.300",
                        "02/03/1937 01:02:04.300000",
                        "02/03/1937 01:02:04.300000",
                        "02/03/1937 01:02:04.300000000",
                        "02/03/1937 01:02:04.300000000"},
                       {i(9),
                        "02/03/1937 01:02:04",
                        "02/03/1937 01:02:04",
                        "02/03/1937 01:02:04",
                        "02/03/1937 01:02:04.300",
                        "02/03/1937 01:02:04.300",
                        "02/03/1937 01:02:04.300000",
                        "02/03/1937 01:02:04.300000",
                        "02/03/1937 01:02:04.300000000",
                        "02/03/1937 01:02:04.300000000"},
                       {i(10),
                        "02/03/1937 13:02:04",
                        "02/03/1937 13:02:04",
                        "02/03/1937 13:02:04",
                        "02/03/1937 13:02:04.300",
                        "02/03/1937 13:02:04.300",
                        "02/03/1937 13:02:04.300000",
                        "02/03/1937 13:02:04.300000",
                        "02/03/1937 13:02:04.300000000",
                        "02/03/1937 13:02:04.300000000"},
                       {i(11),
                        Null,
                        Null,
                        "05/23/2010 13:34:23",
                        Null,
                        "05/23/2010 13:34:23.000",
                        Null,
                        "05/23/2010 13:34:23.000000",
                        Null,
                        "05/23/2010 13:34:23.000000000"}});
  // clang-format on
}

const char* create_table_trips = R"(
    CREATE TABLE trips (
      medallion               TEXT ENCODING DICT,
      hack_license            TEXT ENCODING DICT,
      vendor_id               TEXT ENCODING DICT,
      rate_code_id            SMALLINT,
      store_and_fwd_flag      TEXT ENCODING DICT,
      pickup_datetime         TIMESTAMP,
      dropoff_datetime        TIMESTAMP,
      passenger_count         SMALLINT,
      trip_time_in_secs       INTEGER,
      trip_distance           DECIMAL(5,2),
      pickup_longitude        DECIMAL(14,2),
      pickup_latitude         DECIMAL(14,2),
      dropoff_longitude       DECIMAL(14,2),
      dropoff_latitude        DECIMAL(14,2)
    ) WITH (FRAGMENT_SIZE=75000000);
  )";

const char* create_table_with_array_including_quoted_fields = R"(
  CREATE TABLE array_including_quoted_fields (
    i1            INTEGER,
    t1            TEXT,
    t2            TEXT,
    stringArray   TEXT[]
  ) WITH (FRAGMENT_SIZE=75000000);
)";

const char* create_table_with_two_arrays = R"(
  CREATE TABLE two_text_arrays (
    id   INTEGER,
    arr1   TEXT[],
    arr2   TEXT[]
  );
)";

const char* create_table_with_null_text_arrays = R"(
  CREATE TABLE null_text_arrays (
    id INTEGER,
    txt1 TEXT[],
    txt2 TEXT[],
    txt3 TEXT[2]
  );
)";

const char* create_table_random_strings_with_line_endings = R"(
    CREATE TABLE random_strings_with_line_endings (
      random_string TEXT
    ) WITH (FRAGMENT_SIZE=75000000);
  )";

const char* create_table_with_quoted_fields = R"(
    CREATE TABLE with_quoted_fields (
      id        INTEGER,
      dt1       DATE ENCODING DAYS(32),
      str1      TEXT,
      bool1     BOOLEAN,
      smallint1 SMALLINT,
      ts0       TIMESTAMP
    ) WITH (FRAGMENT_SIZE=75000000);
  )";

const char* create_table_with_side_spaces = R"(
    CREATE TABLE with_side_spaces (
      id        INTEGER,
      str1      TEXT,
      bool1     BOOLEAN,
      smallint1 SMALLINT
    ) WITH (FRAGMENT_SIZE=75000000);
  )";

const char* create_table_with_quoted_fields_and_side_spaces = R"(
    CREATE TABLE with_quoted_fields_and_side_spaces (
      id        INTEGER,
      str1      TEXT,
      bool1     BOOLEAN,
      smallint1 SMALLINT
    ) WITH (FRAGMENT_SIZE=75000000);
  )";

const char* create_table_with_side_spaced_array = R"(
    CREATE TABLE array_with_side_spaces (
      id        INTEGER,
      str_arr1  TEXT[],
      bool1     BOOLEAN,
      smallint1 SMALLINT
    ) WITH (FRAGMENT_SIZE=75000000);
  )";

const char* create_table_nulls = R"(
    CREATE TABLE null_table (
      int1        INTEGER,
      var_arr2    INTEGER[],
      fixed_arr3  INTEGER[2],
      point4      POINT
    );
  )";

const char* create_table_example_2 = R"(
    CREATE TABLE example_2 (
      t           TEXT,
      i           INTEGER,
      f           DOUBLE
    );
  )";

class ImportTest : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists trips;");
    sql(create_table_trips);
    sql("drop table if exists random_strings_with_line_endings;");
    sql(create_table_random_strings_with_line_endings);
    sql("drop table if exists with_quoted_fields;");
    sql(create_table_with_quoted_fields);
    sql("drop table if exists array_including_quoted_fields;");
    sql(create_table_with_array_including_quoted_fields);
    sql("drop table if exists two_text_arrays;");
    sql(create_table_with_two_arrays);
    sql("drop table if exists null_text_arrays;");
    sql(create_table_with_null_text_arrays);
    sql("drop table if exists with_side_spaces;");
    sql(create_table_with_side_spaces);
    sql("drop table if exists with_quoted_fields_and_side_spaces;");
    sql(create_table_with_quoted_fields_and_side_spaces);
    sql("drop table if exists array_with_side_spaces;");
    sql(create_table_with_side_spaced_array);
    sql("drop table if exists null_table;");
    sql(create_table_nulls);
    sql("drop table if exists example_2;");
    sql(create_table_example_2);
  }

  void TearDown() override {
    sql("drop table trips;");
    sql("drop table random_strings_with_line_endings;");
    sql("drop table with_quoted_fields;");
    sql("drop table if exists geo;");
    sql("drop table if exists array_including_quoted_fields;");
    sql("drop table if exists unique_rowgroups;");
    sql("drop table if exists two_text_arrays;");
    sql("drop table if exists null_text_arrays;");
    sql("drop table if exists with_side_spaces;");
    sql("drop table if exists array_with_side_spaces;");
    sql("drop table if exists null_table;");
    sql("drop table if exists example_2;");
    ImportExportTestBase::TearDown();
  }

#ifdef ENABLE_IMPORT_PARQUET
  bool importTestLocalParquet(const string& prefix,
                              const string& filename,
                              const int64_t cnt,
                              const double avg,
                              const std::map<std::string, std::string>& options = {}) {
    return importTestLocal(prefix + "/" + filename, cnt, avg, options);
  }

  bool importTestParquetWithNull(const int64_t cnt) {
    sqlAndCompareResult("select count(*) from trips where rate_code_id is null;",
                        {{ cnt }});
    return true;
  }

  bool importTestLocalParquetWithGeoPoint(const string& prefix,
                                          const string& filename,
                                          const int64_t cnt,
                                          const double avg) {
    sql("alter table trips add column pt_dropoff point;");
    EXPECT_TRUE(importTestLocalParquet(prefix, filename, cnt, avg));
    std::string query_str =
        "select count(*) from trips where abs(dropoff_longitude-st_x(pt_dropoff))<0.01 "
        "and "
        "abs(dropoff_latitude-st_y(pt_dropoff))<0.01;";
    sqlAndCompareResult(query_str, {{ cnt }});
    return true;
  }

#endif

  void importTestWithQuotedFields(const std::string& filename,
                                  const std::string& quoted) {
    string query_str = "COPY with_quoted_fields FROM '../../Tests/Import/datafiles/" +
                       filename + "' WITH (header='true', quoted='" + quoted + "');";
    sql(query_str);
  }

  bool importTestLineEndingsInQuotesLocal(const string& filename, const int64_t cnt) {
    string query_str =
        "COPY random_strings_with_line_endings FROM '../../Tests/Import/datafiles/" +
        filename +
        "' WITH (header='false', quoted='true', max_reject=1, buffer_size=1048576);";
    sql(query_str);
    std::string select_query_str =
        "SELECT COUNT(*) FROM random_strings_with_line_endings;";
    sqlAndCompareResult(select_query_str, {{cnt}});
    return true;
  }

  bool importTestArrayIncludingQuotedFieldsLocal(const string& filename,
                                                 const int64_t row_count,
                                                 const string& other_options) {
    string query_str =
        "COPY array_including_quoted_fields FROM '../../Tests/Import/datafiles/" +
        filename + "' WITH (header='false', quoted='true', " + other_options + ");";
    sql(query_str);

    std::string select_query_str = "SELECT * FROM array_including_quoted_fields;";
    sqlAndCompareResult(select_query_str,
                        {{i(1),
                          "field1",
                          "field2_part1,field2_part2",
                          array({"field1", "field2_part1,field2_part2"})},
                         {i(2),
                          "\"field1\"",
                          "\"field2_part1,field2_part2\"",
                          array({"\"field1\"", "\"field2_part1,field2_part2\""})}});

    return true;
  }

  bool importTestWithSideSpaces(const string& filename, const string& trim) {
    sql("TRUNCATE TABLE with_side_spaces;");
    string query_str = "COPY with_side_spaces FROM '../../Tests/Import/datafiles/" +
                       filename + "' WITH (trim_spaces='" + trim + "');";
    sql(query_str);
    string select_query_str = "SELECT * FROM with_side_spaces ORDER BY id;";
    string result = (trim == "true" ? "test1" : "  test1   ");
    sqlAndCompareResult(select_query_str,
                        {{i(1), result, True, i(1)}, {i(2), "test2", False, i(2)}});
    return true;
  }

  void importTestWithQuotedFieldsAndSideSpaces(const std::string& filename,
                                               const std::string& quoted,
                                               const std::string& trim) {
    sql("TRUNCATE TABLE with_quoted_fields_and_side_spaces;");
    string query_str =
        "COPY with_quoted_fields_and_side_spaces FROM '../../Tests/Import/datafiles/" +
        filename + "' WITH (quoted='" + quoted + "',trim_spaces='" + trim + "');";
    sql(query_str);
    string select_query_str =
        "SELECT * FROM with_quoted_fields_and_side_spaces ORDER BY id;";
    string test1 = (trim == "true" ? "test1" : "  test1   ");
    string test4 = (trim == "true" ? "test4" : " test4  ");
    sqlAndCompareResult(select_query_str,
                        {{i(1), test1, True, i(1)},
                         {i(2), "test2", False, i(2)},
                         {i(3), Null, True, i(3)},
                         {i(4), test4, False, i(4)}});
  }

  bool importTestArrayWithSideSpaces(const string& filename, const string& trim) {
    sql("TRUNCATE TABLE array_with_side_spaces;");
    string query_str = "COPY array_with_side_spaces FROM '../../Tests/Import/datafiles/" +
                       filename + "' WITH (trim_spaces='" + trim + "');";
    sql(query_str);
    string select_query_str =
        "SELECT str_arr1[1], str_arr1[2], str_arr1[3] FROM array_with_side_spaces ORDER "
        "BY id;";
    if (trim == "true") {
      sqlAndCompareResult(select_query_str,
                          {{"test1", "test2", "test3"}, {"test1", "test2", "test3"}});
    } else {
      sqlAndCompareResult(
          select_query_str,
          {{"test1", "   test2 ", " test3  "}, {"test1", "test2", "test3"}});
    }
    return true;
  }
};

#ifdef ENABLE_IMPORT_PARQUET

// parquet test cases
TEST_F(ImportTest, One_parquet_file_1k_rows_in_10_groups) {
  executeLambdaAndAssertException(
      [&]() {
        EXPECT_TRUE(importTestLocalParquet(
            ".", "trip_data_dir/trip_data_1k_rows_in_10_grps.parquet", 1000, 1.0));
      },
      "Conversion from Parquet type \"INT96\" to HeavyDB type \"TIMESTAMP(0)\" is not "
      "allowed. Please use an appropriate column type. Parquet column: _c5, HeavyDB "
      "column: pickup_datetime, Parquet file: "
      "../../Tests/Import/datafiles/./trip_data_dir/"
      "trip_data_1k_rows_in_10_grps.parquet.");
}
TEST_F(ImportTest, One_parquet_file) {
  executeLambdaAndAssertException(
      [&]() {
        EXPECT_TRUE(importTestLocalParquet(
            "trip.parquet",
            "part-00000-027865e6-e4d9-40b9-97ff-83c5c5531154-c000.snappy.parquet",
            100,
            1.0));
        EXPECT_TRUE(importTestParquetWithNull(100));
      },
      "Conversion from Parquet type \"INT96\" to HeavyDB type \"TIMESTAMP(0)\" is not "
      "allowed. Please use an appropriate column type. Parquet column: pickup_datetime, "
      "HeavyDB column: pickup_datetime, Parquet file: "
      "../../Tests/Import/datafiles/trip.parquet/"
      "part-00000-027865e6-e4d9-40b9-97ff-83c5c5531154-c000.snappy.parquet.");
}
TEST_F(ImportTest, One_parquet_file_gzip) {
  executeLambdaAndAssertException(
      [&]() {
        EXPECT_TRUE(importTestLocalParquet(
            "trip_gzip.parquet",
            "part-00000-10535b0e-9ae5-4d8d-9045-3c70593cc34b-c000.gz.parquet",
            100,
            1.0));
        EXPECT_TRUE(importTestParquetWithNull(100));
      },
      "Conversion from Parquet type \"INT96\" to HeavyDB type \"TIMESTAMP(0)\" is not "
      "allowed. Please use an appropriate column type. Parquet column: pickup_datetime, "
      "HeavyDB column: pickup_datetime, Parquet file: "
      "../../Tests/Import/datafiles/trip_gzip.parquet/"
      "part-00000-10535b0e-9ae5-4d8d-9045-3c70593cc34b-c000.gz.parquet.");
}
TEST_F(ImportTest, One_parquet_file_drop) {
  executeLambdaAndAssertException(
      [&]() {
        EXPECT_TRUE(importTestLocalParquet(
            "trip+1.parquet",
            "part-00000-00496d78-a271-4067-b637-cf955cc1cece-c000.snappy.parquet",
            100,
            1.0));
      },
      "Conversion from Parquet type \"String\" to HeavyDB type \"SMALLINT\" is not "
      "allowed. Please use an appropriate column type. Parquet column: _c3, HeavyDB "
      "column: rate_code_id, Parquet file: "
      "../../Tests/Import/datafiles/trip+1.parquet/"
      "part-00000-00496d78-a271-4067-b637-cf955cc1cece-c000.snappy.parquet.");
}
TEST_F(ImportTest, All_parquet_file) {
  executeLambdaAndAssertException(
      [&]() {
        EXPECT_TRUE(importTestLocalParquet("trip.parquet", "*.parquet", 1200, 1.0));
        EXPECT_TRUE(importTestParquetWithNull(1200));
      },
      "Conversion from Parquet type \"INT96\" to HeavyDB type \"TIMESTAMP(0)\" is not "
      "allowed. Please use an appropriate column type. Parquet column: pickup_datetime, "
      "HeavyDB column: pickup_datetime, Parquet file: "
      "../../Tests/Import/datafiles/trip.parquet/"
      "part-00000-027865e6-e4d9-40b9-97ff-83c5c5531154-c000.snappy.parquet.");
}
TEST_F(ImportTest, All_parquet_file_gzip) {
  executeLambdaAndAssertException(
      [&]() {
        EXPECT_TRUE(importTestLocalParquet("trip_gzip.parquet", "*.parquet", 1200, 1.0));
      },
      "Conversion from Parquet type \"INT96\" to HeavyDB type \"TIMESTAMP(0)\" is not "
      "allowed. Please use an appropriate column type. Parquet column: pickup_datetime, "
      "HeavyDB column: pickup_datetime, Parquet file: "
      "../../Tests/Import/datafiles/trip_gzip.parquet/"
      "part-00000-10535b0e-9ae5-4d8d-9045-3c70593cc34b-c000.gz.parquet.");
}
TEST_F(ImportTest, All_parquet_file_drop) {
  executeLambdaAndAssertException(
      [&]() {
        EXPECT_TRUE(importTestLocalParquet("trip+1.parquet", "*.parquet", 1200, 1.0));
      },
      "Conversion from Parquet type \"String\" to HeavyDB type \"SMALLINT\" is not "
      "allowed. Please use an appropriate column type. Parquet column: _c3, HeavyDB "
      "column: rate_code_id, Parquet file: "
      "../../Tests/Import/datafiles/trip+1.parquet/"
      "part-00000-00496d78-a271-4067-b637-cf955cc1cece-c000.snappy.parquet.");
}
TEST_F(ImportTest, One_parquet_file_with_geo_point) {
  executeLambdaAndAssertException(
      [&]() {
        sql("alter table trips add column pt_dropoff point;");
        EXPECT_TRUE(importTestLocalParquet(
            "trip_data_with_point.parquet",
            "part-00000-6dbefb0c-abbd-4c39-93e7-0026e36b7b7c-c000.snappy.parquet",
            100,
            1.0));
        std::string query_str =
            "select count(*) from trips where "
            "abs(dropoff_longitude-st_x(pt_dropoff))<0.01 and "
            "abs(dropoff_latitude-st_y(pt_dropoff))<0.01;";

        sqlAndCompareResult(query_str, {{i(100)}});
      },
      "Conversion from Parquet type \"INT96\" to HeavyDB type \"TIMESTAMP(0)\" is not "
      "allowed. Please use an appropriate column type. Parquet column: pickup_datetime, "
      "HeavyDB column: pickup_datetime, Parquet file: "
      "../../Tests/Import/datafiles/trip_data_with_point.parquet/"
      "part-00000-6dbefb0c-abbd-4c39-93e7-0026e36b7b7c-c000.snappy.parquet.");
}
TEST_F(ImportTest, One_parquet_file_with_geo_multipoint) {
  EXPECT_NO_THROW(sql("DROP TABLE IF EXISTS parquet_multipoint;"));
  EXPECT_NO_THROW(sql("CREATE TABLE parquet_multipoint (geom MULTIPOINT);"));
  EXPECT_NO_THROW(
      sql("COPY parquet_multipoint FROM "
          "'../../Tests/Import/datafiles/multipoint/multipoint.parquet' WITH "
          "(source_type='parquet_file');"));
  EXPECT_NO_THROW(
      sqlAndCompareResult("SELECT COUNT(*) FROM parquet_multipoint;", {{i(2)}}));
}
TEST_F(ImportTest, One_parquet_file_with_geo_multilinestring) {
  EXPECT_NO_THROW(sql("DROP TABLE IF EXISTS parquet_multilinestring;"));
  EXPECT_NO_THROW(sql("CREATE TABLE parquet_multilinestring (geom MULTILINESTRING);"));
  EXPECT_NO_THROW(
      sql("COPY parquet_multilinestring FROM "
          "'../../Tests/Import/datafiles/multilinestring/multilinestring.parquet' WITH "
          "(source_type='parquet_file');"));
  EXPECT_NO_THROW(
      sqlAndCompareResult("SELECT COUNT(*) FROM parquet_multilinestring;", {{i(2)}}));
}
TEST_F(ImportTest, ParquetImportRequiresFragmentBuffer) {
  const auto saved_buffers = g_max_import_num_fragment_buffered;
  const auto saved_legacy = g_enable_legacy_parquet_import;
  ScopeGuard restore = [&] {
    g_max_import_num_fragment_buffered = saved_buffers;
    g_enable_legacy_parquet_import = saved_legacy;
  };
  g_enable_legacy_parquet_import = false;
  g_max_import_num_fragment_buffered = 0;
  sql("DROP TABLE IF EXISTS zero_buffers;");
  sql("CREATE TABLE zero_buffers (a BIGINT, b BIGINT, c TEXT ENCODING NONE, d DOUBLE);");
  queryAndAssertException(
      "COPY zero_buffers FROM '../../Tests/Import/datafiles/unique_rowgroups.parquet' "
      "WITH (source_type='parquet_file', threads=8);",
      "Import requires at least one fragment buffer");
  sqlAndCompareResult("SELECT COUNT(*) FROM zero_buffers;", {{i(0)}});
  sql("DROP TABLE zero_buffers;");
}

TEST_F(ImportTest, OneParquetFileWithUniqueRowGroups) {
  executeLambdaAndAssertException(
      [&]() {
        sql("DROP TABLE IF EXISTS unique_rowgroups;");
        sql("CREATE TABLE unique_rowgroups (a float, b float, c float, d float);");
        sql("COPY unique_rowgroups FROM "
            "'../../Tests/Import/datafiles/unique_rowgroups.parquet' "
            "WITH (source_type='parquet_file');");
        std::string select_query_str = "SELECT * FROM unique_rowgroups ORDER BY a;";
        sqlAndCompareResult(select_query_str,
                            {{1.f, 3.f, 6.f, 7.1f},
                             {2.f, 4.f, 7.f, 5.91e-4f},
                             {3.f, 5.f, 8.f, 1.1f},
                             {4.f, 6.f, 9.f, 2.2123e-2f},
                             {5.f, 7.f, 10.f, -1.f},
                             {6.f, 8.f, 1.f, -100.f}});
        sql("DROP TABLE unique_rowgroups;");
      },
      "Conversion from Parquet type \"INT64\" to HeavyDB type \"FLOAT\" is not allowed. "
      "Please use an appropriate column type. Parquet column: a, HeavyDB column: a, "
      "Parquet file: ../../Tests/Import/datafiles/unique_rowgroups.parquet.");
}

TEST_F(ImportTest, ExplicitThreadsImportAllParquetFragments) {
  const auto saved_legacy_parquet_import = g_enable_legacy_parquet_import;
  const auto saved_proxy_fragment_size =
      import_export::ForeignDataImporter::proxy_foreign_table_fragment_size_;
  const auto saved_max_fragments_buffered = g_max_import_num_fragment_buffered;
  g_enable_legacy_parquet_import = false;
  import_export::ForeignDataImporter::proxy_foreign_table_fragment_size_ = 1;
  const auto old_schedule = g_enable_parquet_import_scheduling;
  ScopeGuard restore_import_settings = [&] {
    g_enable_parquet_import_scheduling = old_schedule;
    g_enable_legacy_parquet_import = saved_legacy_parquet_import;
    import_export::ForeignDataImporter::proxy_foreign_table_fragment_size_ =
        saved_proxy_fragment_size;
    g_max_import_num_fragment_buffered = saved_max_fragments_buffered;
  };

  for (bool schedule : {false, true}) {
    g_enable_parquet_import_scheduling = schedule;
    for (const auto& [buffers, explicit_threads] :
         {std::pair{2u, true}, std::pair{4u, true}, std::pair{4u, false}}) {
      SCOPED_TRACE(testing::Message() << "schedule=" << schedule << " buffers=" << buffers
                                      << " explicit_threads=" << explicit_threads);
      g_max_import_num_fragment_buffered = buffers;
      sql("DROP TABLE IF EXISTS concurrent_parquet_fragments;");
      sql("CREATE TABLE concurrent_parquet_fragments "
          "(a BIGINT, b BIGINT, c TEXT ENCODING NONE, d DOUBLE);");
      sql("COPY concurrent_parquet_fragments FROM "
          "'../../Tests/Import/datafiles/unique_rowgroups.parquet' "
          "WITH (source_type='parquet_file'" +
          std::string(explicit_threads ? ", threads=8);" : ");"));

      sqlAndCompareResult(
          "SELECT a, b, c, d FROM concurrent_parquet_fragments ORDER BY rowid;",
          {{i(1), i(3), "6", 7.1},
           {i(2), i(4), "7", 0.000591},
           {i(3), i(5), "8", 1.1},
           {i(4), i(6), "9", 0.022123},
           {i(5), i(7), "10", -1.0},
           {i(6), i(8), "1", -100.0}});
      sql("DROP TABLE concurrent_parquet_fragments;");
    }
  }
}

TEST_F(ImportTest, LegacyParquetReadsAllRowGroupsOnce) {
  const auto saved_legacy_parquet_import = g_enable_legacy_parquet_import;
  g_enable_legacy_parquet_import = true;
  ScopeGuard restore_legacy_parquet_import = [&] {
    g_enable_legacy_parquet_import = saved_legacy_parquet_import;
  };

  TCopyParams copy_params;
  copy_params.source_type = TSourceType::PARQUET_FILE;
  TDetectResult detect_result;
  const auto [db_handler, session_id] = getDbHandlerAndSessionId();
  const auto parquet_path = boost::filesystem::canonical(
      "../../Tests/Import/datafiles/unique_rowgroups.parquet");
  db_handler->detect_column_types(
      detect_result, session_id, parquet_path.string(), copy_params);
  ASSERT_EQ(detect_result.row_set.rows.size(), size_t{6});

  sql("DROP TABLE IF EXISTS legacy_unique_rowgroups;");
  sql("CREATE TABLE legacy_unique_rowgroups "
      "(a BIGINT, b BIGINT, c TEXT ENCODING NONE, d DOUBLE);");
  sql("COPY legacy_unique_rowgroups FROM "
      "'../../Tests/Import/datafiles/unique_rowgroups.parquet' "
      "WITH (source_type='parquet_file', threads=4);");

  sqlAndCompareResult("SELECT a, b, c, d FROM legacy_unique_rowgroups ORDER BY a;",
                      {{i(1), i(3), "6", 7.1},
                       {i(2), i(4), "7", 0.000591},
                       {i(3), i(5), "8", 1.1},
                       {i(4), i(6), "9", 0.022123},
                       {i(5), i(7), "10", -1.0},
                       {i(6), i(8), "1", -100.0}});
  sql("DROP TABLE legacy_unique_rowgroups;");
}
#ifdef HAVE_AWS_S3
// s3 parquet test cases
TEST_F(ImportTest, S3_Regex_path_filter_parquet_match) {
  executeLambdaAndAssertException(
      [&]() {
        EXPECT_TRUE(importTestS3("Parquet",
                                 "",
                                 100,
                                 1.0,
                                 {{"REGEX_PATH_FILTER",
                                   ".*part-00000-027865e6-e4d9-40b9-97ff-83c5c5531154-"
                                   "c000.snappy.parquet$"}}));
      },
      "Conversion from Parquet type \"INT96\" to HeavyDB type \"TIMESTAMP(0)\" is not "
      "allowed. Please use an appropriate column type. Parquet column: pickup_datetime, "
      "HeavyDB column: pickup_datetime, Parquet file: "
      "heavyai-import-test/Trips/Parquet/"
      "part-00000-027865e6-e4d9-40b9-97ff-83c5c5531154-c000.snappy.parquet.");
}
TEST_F(ImportTest, S3_Regex_path_filter_parquet_no_match) {
  executeLambdaAndAssertPartialException(
      [this] {
        importTestS3(
            "Parquet", "", -1, -1.0, {{"REGEX_PATH_FILTER", "very?obscure?pattern"}});
      },
      "No files matched the regex file path");
}
TEST_F(ImportTest, S3_Null_Prefix) {
  EXPECT_THROW(sql("copy trips from 's3://omnisci_ficticiousbucket/' WITH "
                   "(s3_region='us-west-1');"),
               TDBException);
}
TEST_F(ImportTest, S3_Wildcard_Prefix) {
  EXPECT_THROW(sql("copy trips from 's3://omnisci_ficticiousbucket/*' WITH "
                   "(s3_region='us-west-1');"),
               TDBException);
}
#endif  // HAVE_AWS_S3
#endif  // ENABLE_IMPORT_PARQUET

TEST_F(ImportTest, One_csv_file) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/csv/trip_data_9.csv", 100, 1.0));
}

TEST_F(ImportTest, tsv_file) {
  // Test the delimeter option
  EXPECT_TRUE(importTestCommon(
      string("COPY trips FROM ") +
          "'../../Tests/Import/datafiles/trip_data_dir/csv/trip_data.tsv'" +
          " WITH (header='true', delimiter = '\t');",
      100,
      1.0));

  // Test: Via omnisql the delimiter can get flattened/escaped
  EXPECT_TRUE(importTestCommon(
      string("COPY trips FROM ") +
          "'../../Tests/Import/datafiles/trip_data_dir/csv/trip_data.tsv'" +
          " WITH (header='true', delimiter = '\\t');",
      200,
      1.0));

  // Test: Delimiter as numeric value
  EXPECT_TRUE(importTestCommon(
      string("COPY trips FROM ") +
          "'../../Tests/Import/datafiles/trip_data_dir/csv/trip_data.tsv'" +
          " WITH (header='true', delimiter = '\x09');",
      300,
      1.0));

  // Test: Delimiter as unicode numeric value
  EXPECT_TRUE(importTestCommon(
      string("COPY trips FROM ") +
          "'../../Tests/Import/datafiles/trip_data_dir/csv/trip_data.tsv'" +
          " WITH (header='true', delimiter = '\u0009');",
      400,
      1.0));
}

TEST_F(ImportTest, array_including_quoted_fields) {
  EXPECT_TRUE(importTestArrayIncludingQuotedFieldsLocal(
      "array_including_quoted_fields.csv", 2, "array_delimiter=','"));
}

TEST_F(ImportTest, empty_text_arrays) {
  std::string query_str =
      "COPY two_text_arrays FROM '../../Tests/FsiDataFiles/empty_text_arrays.csv' "
      "WITH (header='false', quoted='true', array_delimiter=',');";
  sql(query_str);

  std::string select_query_str = "SELECT * FROM two_text_arrays ORDER BY id;";
  sqlAndCompareResult(select_query_str,
                      {
                          {i(1), array({}), array({"string 1", "string 2"})},
                          {i(2), array({"string 1", "string 2"}), array({})},
                      });
}

TEST_F(ImportTest, null_text_arrays) {
  sql("COPY null_text_arrays FROM '../../Tests/FsiDataFiles/null_text_arrays.csv';");

  std::string select_query_str = "SELECT * FROM null_text_arrays ORDER BY id;";
  sqlAndCompareResult(select_query_str,
                      {
                          {i(1), array({Null, Null}), array({Null}), Null},
                          {i(2), array({Null}), array({Null, Null}), Null},
                          {i(3), Null, array({Null, Null}), array({Null, Null})},
                          {i(4), array({Null, Null}), Null, Null},
                      });
}

TEST_F(ImportTest, array_including_quoted_fields_different_delimiter) {
  sql("drop table if exists array_including_quoted_fields;");
  sql(create_table_with_array_including_quoted_fields);
  EXPECT_TRUE(importTestArrayIncludingQuotedFieldsLocal(
      "array_including_quoted_fields_different_delimiter.csv", 2, "array_delimiter='|'"));
}

TEST_F(ImportTest, random_strings_with_line_endings) {
  EXPECT_TRUE(
      importTestLineEndingsInQuotesLocal("random_strings_with_line_endings.7z", 19261));
}

// TODO: expose and validate rows imported/rejected count
TEST_F(ImportTest, with_quoted_fields) {
  for (auto quoted : {"false", "true"}) {
    EXPECT_NO_THROW(
        importTestWithQuotedFields("with_quoted_fields_doublequotes.csv", quoted));
    EXPECT_NO_THROW(
        importTestWithQuotedFields("with_quoted_fields_noquotes.csv", quoted));
  }
}

TEST_F(ImportTest, with_quoted_fields_unmatched_quote) {
  std::string error_msg{
      "Unable to find a matching end quote for the quote character '\"' after reading 60 "
      "characters. Please ensure that all data fields are correctly formatted or update "
      "the \"buffer_size\" option appropriately. Row number: 2. First few characters in "
      "row:              "};
  queryAndAssertException(
      "COPY with_quoted_fields FROM "
      "'../../Tests/Import/datafiles/with_quoted_fields_unmatched_left_quote.csv' WITH "
      "(header='true', quoted='true');",
      error_msg + "\"2\",\"test2,\"false\",\"2\"   \n\"3\", \"\", \"t");
  queryAndAssertException(
      "COPY with_quoted_fields FROM "
      "'../../Tests/Import/datafiles/with_quoted_fields_unmatched_right_quote.csv' WITH "
      "(header='true', quoted='true');",
      error_msg + "\"2\",test2\",\"false\",\"2\"   \n\"3\", \"\", \"t");
}

TEST_F(ImportTest, with_side_spaces) {
  for (auto trim : {"false", "true"}) {
    EXPECT_NO_THROW(importTestWithSideSpaces("with_side_spaces.csv", trim));
  }
}

TEST_F(ImportTest, with_quoted_fields_and_side_spaces) {
  for (auto trim : {"false", "true"}) {
    EXPECT_NO_THROW(importTestWithQuotedFieldsAndSideSpaces(
        "with_quoted_fields_and_side_spaces.csv", "true", trim));
  }
}

TEST_F(ImportTest, with_side_spaced_array) {
  for (auto trim : {"false", "true"}) {
    EXPECT_NO_THROW(importTestArrayWithSideSpaces("array_with_side_spaces.csv", trim));
  }
}

TEST_F(ImportTest, One_csv_file_no_newline) {
  EXPECT_TRUE(importTestLocal(
      "trip_data_dir/csv/no_newline/trip_data_no_newline_1.csv", 100, 1.0));
}

TEST_F(ImportTest, Many_csv_file) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/csv/trip_data_*.csv", 1000, 1.0));
}

TEST_F(ImportTest, Many_csv_file_no_newline) {
  EXPECT_TRUE(importTestLocal(
      "trip_data_dir/csv/no_newline/trip_data_no_newline_*.csv", 200, 1.0));
}

TEST_F(ImportTest, One_gz_file) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/compressed/trip_data_9.gz", 100, 1.0));
}

TEST_F(ImportTest, One_bz2_file) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/compressed/trip_data_9.bz2", 100, 1.0));
}

TEST_F(ImportTest, One_tar_with_many_csv_files) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/compressed/trip_data.tar", 1000, 1.0));
}

TEST_F(ImportTest, One_tgz_with_many_csv_files) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/compressed/trip_data.tgz", 100000, 1.0));
}

TEST_F(ImportTest, One_rar_with_many_csv_files) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/compressed/trip_data.rar", 1000, 1.0));
}

TEST_F(ImportTest, One_zip_with_many_csv_files) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/compressed/trip_data.zip", 1000, 1.0));
}

TEST_F(ImportTest, One_7z_with_many_csv_files) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/compressed/trip_data.7z", 1000, 1.0));
}

TEST_F(ImportTest, One_tgz_with_many_csv_files_no_newline) {
  EXPECT_TRUE(importTestLocal(
      "trip_data_dir/compressed/trip_data_some_with_no_newline.tgz", 500, 1.0));
}

TEST_F(ImportTest, No_match_wildcard) {
  std::string expected_error_message{
      "File or directory \"../../Tests/Import/datafiles/no_match*\" "
      "does not exist."};
  queryAndAssertException("COPY trips FROM '../../Tests/Import/datafiles/no_match*';",
                          expected_error_message);
}

TEST_F(ImportTest, Many_files_directory) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/csv", 1200, 1.0));
}

TEST_F(ImportTest, Regex_path_filter_match) {
  EXPECT_TRUE(importTestLocal(
      "trip_data_dir/csv", 300, 1.0, {{"REGEX_PATH_FILTER", ".*trip_data_[5-7]\\.csv"}}));
}

TEST_F(ImportTest, Regex_path_filter_no_match) {
  EXPECT_THROW(
      importTestLocal(
          "trip_data_dir/csv", -1, -1.0, {{"REGEX_PATH_FILTER", "very?obscure?path"}}),
      TDBException);
}

TEST_F(ImportTest, csv_nulls) {
  sql("COPY null_table FROM '../../Tests/FsiDataFiles/csv_nulls.csv' WITH "
      "(HEADER='false',nulls='do_not_match')");
  TQueryResult result;
  sqlAndCompareResult("SELECT * FROM null_table;",
                      {{Null, Null, Null, Null}, {Null, Null, Null, Null}});
}

// Sharding tests
const char* create_table_trips_sharded = R"(
    CREATE TABLE trips (
      id                      INTEGER,
      medallion               TEXT ENCODING DICT,
      hack_license            TEXT ENCODING DICT,
      vendor_id               TEXT ENCODING DICT,
      rate_code_id            SMALLINT,
      store_and_fwd_flag      TEXT ENCODING DICT,
      pickup_date             DATE,
      drop_date               DATE ENCODING FIXED(16),
      pickup_datetime         TIMESTAMP,
      dropoff_datetime        TIMESTAMP,
      passenger_count         SMALLINT,
      trip_time_in_secs       INTEGER,
      trip_distance           DECIMAL(14,2),
      pickup_longitude        DECIMAL(14,2),
      pickup_latitude         DECIMAL(14,2),
      dropoff_longitude       DECIMAL(14,2),
      dropoff_latitude        DECIMAL(14,2),
      shard key (id)
    ) WITH (FRAGMENT_SIZE=75000000, SHARD_COUNT=2);
  )";
class ImportTestSharded : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists trips;");
    sql(create_table_trips_sharded);
  }

  void TearDown() override {
    sql("drop table trips;");
    sql("drop table if exists geo;");
    ImportExportTestBase::TearDown();
  }
};

TEST_F(ImportTestSharded, One_csv_file) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/sharded_trip_data_9.csv", 100, 1.0));
}

const char* create_table_trips_dict_sharded_text = R"(
    CREATE TABLE trips (
      id                      INTEGER,
      medallion               TEXT ENCODING DICT,
      hack_license            TEXT ENCODING DICT,
      vendor_id               TEXT ENCODING DICT,
      rate_code_id            SMALLINT,
      store_and_fwd_flag      TEXT ENCODING DICT,
      pickup_date             DATE,
      drop_date               DATE ENCODING FIXED(16),
      pickup_datetime         TIMESTAMP,
      dropoff_datetime        TIMESTAMP,
      passenger_count         SMALLINT,
      trip_time_in_secs       INTEGER,
      trip_distance           DECIMAL(14,2),
      pickup_longitude        DECIMAL(14,2),
      pickup_latitude         DECIMAL(14,2),
      dropoff_longitude       DECIMAL(14,2),
      dropoff_latitude        DECIMAL(14,2),
      shard key (medallion)
    ) WITH (FRAGMENT_SIZE=75000000, SHARD_COUNT=2);
  )";
class ImportTestShardedText : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists trips;");
    sql(create_table_trips_dict_sharded_text);
  }

  void TearDown() override {
    sql("drop table trips;");
    sql("drop table if exists geo;");
    ImportExportTestBase::TearDown();
  }
};

TEST_F(ImportTestShardedText, One_csv_file) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/sharded_trip_data_9.csv", 100, 1.0));
}

const char* create_table_trips_dict_sharded_text_8bit = R"(
    CREATE TABLE trips (
      id                      INTEGER,
      medallion               TEXT ENCODING DICT (8),
      hack_license            TEXT ENCODING DICT,
      vendor_id               TEXT ENCODING DICT,
      rate_code_id            SMALLINT,
      store_and_fwd_flag      TEXT ENCODING DICT,
      pickup_date             DATE,
      drop_date               DATE ENCODING FIXED(16),
      pickup_datetime         TIMESTAMP,
      dropoff_datetime        TIMESTAMP,
      passenger_count         SMALLINT,
      trip_time_in_secs       INTEGER,
      trip_distance           DECIMAL(14,2),
      pickup_longitude        DECIMAL(14,2),
      pickup_latitude         DECIMAL(14,2),
      dropoff_longitude       DECIMAL(14,2),
      dropoff_latitude        DECIMAL(14,2),
      shard key (medallion)
    ) WITH (FRAGMENT_SIZE=75000000, SHARD_COUNT=2);
  )";
class ImportTestShardedText8 : public ImportExportTestBase {
 protected:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists trips;");
    sql(create_table_trips_dict_sharded_text_8bit);
  }

  void TearDown() override {
    sql("drop table trips;");
    sql("drop table if exists geo;");
    ImportExportTestBase::TearDown();
  }
};

TEST_F(ImportTestShardedText8, One_csv_file) {
  EXPECT_TRUE(importTestLocal("trip_data_dir/sharded_trip_data_9.csv", 100, 1.0));
}

namespace {
const char* create_table_geo = R"(
    CREATE TABLE geospatial (
      p1 POINT,
      mpoint MULTIPOINT,
      line LINESTRING,
      mline MULTILINESTRING,
      poly POLYGON NOT NULL,
      mpoly MULTIPOLYGON,
      p2 GEOMETRY(POINT, 4326) ENCODING NONE,
      p3 GEOMETRY(POINT, 4326) NOT NULL ENCODING NONE,
      p4 GEOMETRY(POINT) NOT NULL,
      trip_distance DOUBLE
    ) WITH (FRAGMENT_SIZE=65000000);
  )";

const char* create_table_geo_promoted = R"(
    CREATE TABLE geospatial_promoted (
      p1 MULTIPOINT,
      mpoint MULTIPOINT,
      line MULTILINESTRING,
      mline MULTILINESTRING,
      poly MULTIPOLYGON NOT NULL,
      mpoly MULTIPOLYGON,
      p2 GEOMETRY(POINT, 4326) ENCODING NONE,
      p3 GEOMETRY(POINT, 4326) NOT NULL ENCODING NONE,
      p4 GEOMETRY(POINT) NOT NULL,
      trip_distance DOUBLE
    ) WITH (FRAGMENT_SIZE=65000000);
  )";

const char* create_table_geo_transform = R"(
    CREATE TABLE geospatial_transform (
      pt0 GEOMETRY(POINT, 4326),
      pt1 GEOMETRY(POINT)
    ) WITH (FRAGMENT_SIZE=65000000);
  )";

}  // namespace

class ImportTestGeo : public ImportExportTestBase {
 protected:
  void checkEpsg2263Import() {
    // PROJ can select different datum operations depending on the installed grids.
    // Compare all seven points within 3 microdegrees (less than 0.34 m).
    sqlAndCompareResult(R"(
      SELECT count(*),
             count(CASE WHEN ST_Distance(pt0, ST_SetSRID(pt1, 4326))
                             < 0.000003 THEN 1 END)
      FROM geospatial_transform;
    )",
                        {{i(7), i(7)}});
  }

  void SetUp() override {
    ImportExportTestBase::SetUp();
    import_export::delimited_parser::set_max_buffer_resize(max_buffer_resize_);
    sql("drop table if exists geospatial;");
    sql(create_table_geo);
    sql("drop table if exists geospatial_promoted;");
    sql(create_table_geo_promoted);
    sql("drop table if exists geospatial_transform;");
    sql(create_table_geo_transform);
  }

  void TearDown() override {
    sql("drop table if exists geospatial;");
    sql("drop table if exists geospatial_promoted;");
    sql("drop table if exists geospatial_transform;");
    ImportExportTestBase::TearDown();
  }

  inline static size_t max_buffer_resize_ =
      import_export::delimited_parser::get_max_buffer_resize();

  bool importTestCommonGeo(const string& query_str) {
    sql(query_str);
    return true;
  }

  bool importTestLocalGeo(const string& filename, const string& other_options) {
    bool is_csv = boost::iends_with(filename, ".csv");
    return importTestCommonGeo(
        string("COPY geospatial FROM '") +
        boost::filesystem::canonical("../../Tests/Import/datafiles/" + filename)
            .string() +
        "' WITH (source_type=" + (is_csv ? "'delimited_file'" : "'geo_file'") + " " +
        other_options + ");");
  }

  void checkGeoNumRows(const std::string& project_columns,
                       const size_t num_expected_rows,
                       const bool promoted = false) {
    TQueryResult result;
    const std::string table_name = promoted ? "geospatial_promoted" : "geospatial";
    sql(result, "SELECT " + project_columns + " FROM " + table_name);
    ASSERT_EQ(getRowCount(result), num_expected_rows);
  }

  void checkGeoImport(const bool expect_nulls = false, const bool promoted = false) {
    const std::string table_name = promoted ? "geospatial_promoted" : "geospatial";
    const std::string select_query_str =
        "SELECT p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance FROM " +
        table_name + " WHERE trip_distance = 1.0;";

    if (expect_nulls) {
      sqlAndCompareResult(select_query_str,
                          {{Null,
                            "MULTIPOINT (1 0,2 2,3 3)",
                            Null,
                            "MULTILINESTRING ((0 0,2 0,0 2,0 0))",
                            "POLYGON ((0 0,2 0,0 2,0 0))",
                            Null,
                            Null,
                            "POINT (1 1)",
                            "POINT (1 1)",
                            1.0f}});
    } else if (promoted) {
      sqlAndCompareResult(select_query_str,
                          {{"MULTIPOINT (1 1)",
                            "MULTIPOINT (1 0,2 2,3 3)",
                            "MULTILINESTRING ((1 0,2 2,3 3))",
                            "MULTILINESTRING ((0 0,2 0,0 2,0 0))",
                            "MULTIPOLYGON (((0 0,2 0,0 2,0 0)))",
                            "MULTIPOLYGON (((0 0,2 0,0 2,0 0)))",
                            "POINT (1 1)",
                            "POINT (1 1)",
                            "POINT (1 1)",
                            1.0f}});
    } else {
      sqlAndCompareResult(select_query_str,
                          {{"POINT (1 1)",
                            "MULTIPOINT (1 0,2 2,3 3)",
                            "LINESTRING (1 0,2 2,3 3)",
                            "MULTILINESTRING ((0 0,2 0,0 2,0 0))",
                            "POLYGON ((0 0,2 0,0 2,0 0))",
                            "MULTIPOLYGON (((0 0,2 0,0 2,0 0)))",
                            "POINT (1 1)",
                            "POINT (1 1)",
                            "POINT (1 1)",
                            1.0f}});
    }
  }
};

TEST_F(ImportTestGeo, CSV_Import) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial.csv");
  sql("COPY geospatial FROM '" + file_path.string() + "';");
  checkGeoImport();
  checkGeoNumRows("p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance", 10);
}

TEST_F(ImportTestGeo, CSV_Import_Promoted) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial.csv");
  sql("COPY geospatial_promoted FROM '" + file_path.string() + "';");
  checkGeoImport(false, true);
  checkGeoNumRows(
      "p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance", 10, true);
}

TEST_F(ImportTestGeo, CSV_Import_Buffer_Size_Less_Than_Row_Size) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial.csv");
  sql("COPY geospatial FROM '" + file_path.string() + "' WITH (buffer_size = 80);");
  checkGeoImport();
  checkGeoNumRows("p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance", 10);
}

TEST_F(ImportTestGeo, CSV_Import_Max_Buffer_Resize_Less_Than_Row_Size) {
  // this value must be the line length up to right before the open quote of
  // "trip_distance" on row 10
  import_export::delimited_parser::set_max_buffer_resize(242);
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial.csv");

  std::string expected_error_message{
      "Unable to find an end of line character after reading "};
  // adapt value based on which importer we're testing as they have different buffer size
  // management heuristics
  if (g_enable_legacy_delimited_import) {
    expected_error_message += "242";
  } else {
    expected_error_message += "241";
  }
  expected_error_message +=
      " characters. "
      "Please ensure that the correct \"line_delimiter\" option is specified "
      "or update the \"buffer_size\" option appropriately. Row number: 10. "
      "First few characters in row: "
      "\"POINT(9 9)\", \"MULTIPOINT(9 0, 18 18, 19 19)\", \"LI";
  queryAndAssertException(
      "COPY geospatial FROM '" + file_path.string() + "' WITH (buffer_size = 80);",
      expected_error_message);
}

TEST_F(ImportTestGeo, CSV_Import_Empties) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial_empties.csv");
  sql("COPY geospatial FROM '" + file_path.string() + "';");
  checkGeoImport();
  checkGeoNumRows("p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance",
                  4);  // we expect it to drop the 6 rows containing 'EMPTY'
}

TEST_F(ImportTestGeo, CSV_Import_Nulls) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial_nulls.csv");
  sql("COPY geospatial FROM '" + file_path.string() + "';");
  checkGeoImport(true);
  checkGeoNumRows("p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance",
                  7);  // drop 3 rows containing NULL geo for NOT NULL columns
}

TEST_F(ImportTestGeo, CSV_Import_Degenerate) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial_degenerate.csv");
  sql("COPY geospatial FROM '" + file_path.string() + "';");
  checkGeoImport();
  checkGeoNumRows("p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance",
                  6);  // we expect it to drop the 4 rows containing degenerate polys
}

TEST_F(ImportTestGeo, CSV_Import_Invalid_Disabled) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial_invalid.csv");
  sql("COPY geospatial FROM '" + file_path.string() + "';");
  checkGeoNumRows("p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance",
                  4);  // we expect it to keep all the rows
}

TEST_F(ImportTestGeo, CSV_Import_Invalid_Enabled) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial_invalid.csv");
  sql("COPY geospatial FROM '" + file_path.string() +
      "' WITH (geo_validate_geometry='true');");
  checkGeoNumRows("p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance",
                  2);  // we expect it to reject the two rows with invalid geo
}

TEST_F(ImportTestGeo, CSV_Import_Transform_Point_2263) {
  const auto file_path = boost::filesystem::path(
      "../../Tests/Import/datafiles/geospatial_transform/point_2263.csv");
  sql("COPY geospatial_transform FROM '" + file_path.string() +
      "' WITH (source_srid=2263);");
  checkEpsg2263Import();
}

TEST_F(ImportTestGeo, CSV_Import_Transform_Point_Coords_2263) {
  const auto file_path = boost::filesystem::path(
      "../../Tests/Import/datafiles/geospatial_transform/point_coords_2263.csv");
  sql("COPY geospatial_transform FROM '" + file_path.string() +
      "' WITH (source_srid=2263);");
  checkEpsg2263Import();
}

// the remaining tests in this group are incomplete but leave them as placeholders

TEST_F(ImportTestGeo, Geo_CSV_Local_Type_Geometry) {
  EXPECT_TRUE(importTestLocalGeo("geospatial.csv", ", geo_coords_type='geometry'"));
}

TEST_F(ImportTestGeo, Geo_CSV_Local_Type_Geography) {
  EXPECT_THROW(importTestLocalGeo("geospatial.csv", ", geo_coords_type='geography'"),
               TDBException);
}

TEST_F(ImportTestGeo, Geo_CSV_Local_Type_Other) {
  EXPECT_THROW(importTestLocalGeo("geospatial.csv", ", geo_coords_type='other'"),
               TDBException);
}

TEST_F(ImportTestGeo, Geo_CSV_Local_Encoding_NONE) {
  EXPECT_TRUE(importTestLocalGeo("geospatial.csv", ", geo_coords_encoding='none'"));
}

TEST_F(ImportTestGeo, Geo_CSV_Local_Encoding_GEOINT32) {
  EXPECT_TRUE(
      importTestLocalGeo("geospatial.csv", ", geo_coords_encoding='compressed(32)'"));
}

TEST_F(ImportTestGeo, Geo_CSV_Local_Encoding_Other) {
  EXPECT_THROW(importTestLocalGeo("geospatial.csv", ", geo_coords_encoding='other'"),
               TDBException);
}

TEST_F(ImportTestGeo, Geo_CSV_Local_SRID_LonLat) {
  EXPECT_TRUE(importTestLocalGeo("geospatial.csv", ", geo_coords_srid=4326"));
}

TEST_F(ImportTestGeo, Geo_CSV_Local_SRID_Mercator) {
  EXPECT_TRUE(importTestLocalGeo("geospatial.csv", ", geo_coords_srid=900913"));
}

TEST_F(ImportTestGeo, Geo_CSV_Local_SRID_Other) {
  EXPECT_THROW(importTestLocalGeo("geospatial.csv", ", geo_coords_srid=12345"),
               TDBException);
}

TEST_F(ImportTestGeo, Geo_CSV_WKB) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/geospatial_wkb.csv");
  sql("COPY geospatial FROM '" + file_path.string() + "';");
  checkGeoImport();
  checkGeoNumRows("p1, mpoint, line, mline, poly, mpoly, p2, p3, p4, trip_distance", 1);
}

class ImportTestGDAL : public ImportTestGeo {
 protected:
  void SetUp() override {
    ImportTestGeo::SetUp();
    sql("drop table if exists geospatial;");
  }

  void TearDown() override {
    sql("drop table if exists geospatial;");
    ImportTestGeo::TearDown();
  }

  void importGeoTable(const std::string& file_path,
                      const std::string& table_name,
                      const bool compression,
                      const bool explode_collections,
                      const std::string& regex_path_filter = "",
                      const std::string& file_sort_order_by = "",
                      const std::string& file_sort_regex = "") {
    std::string options = "";
    if (compression) {
      options += ", geo_coords_encoding = 'COMPRESSED(32)'";
    } else {
      options += ", geo_coords_encoding = 'none'";
    }
    if (explode_collections) {
      options += ", geo_explode_collections = 'true'";
    } else {
      options += ", geo_explode_collections = 'false'";
    }
    if (regex_path_filter.length()) {
      options += ", regex_path_filter = '" + regex_path_filter + "'";
    }
    if (file_sort_order_by.length()) {
      options += ", file_sort_order_by = '" + file_sort_order_by + "'";
    }
    if (file_sort_regex.length()) {
      options += ", file_sort_regex = '" + file_sort_regex + "'";
    }
    std::string copy_query = "COPY " + table_name + " FROM '" + file_path +
                             "' WITH (source_type='geo_file'" + options + ");";
    sql(copy_query);
  }

  void importTestGeofileImporter(const std::string& file_str,
                                 const std::string& table_name,
                                 const bool compression,
                                 const bool explode_collections,
                                 const bool assert_exists = true,
                                 const std::string& regex_path_filter = "",
                                 const std::string& file_sort_order_by = "",
                                 const std::string& file_sort_regex = "") {
    auto file_path =
        boost::filesystem::weakly_canonical("../../Tests/Import/datafiles/" + file_str);

    if (assert_exists) {
      ASSERT_TRUE(boost::filesystem::exists(file_path));
    }

    ASSERT_NO_THROW(importGeoTable(file_path.string(),
                                   table_name,
                                   compression,
                                   explode_collections,
                                   regex_path_filter,
                                   file_sort_order_by,
                                   file_sort_regex));
  }

  void checkGeoGdalPointImport(const float trip = 1.0f) {
    const int itrip = static_cast<int>(trip);
    checkGeoGdalAgainstWktString(
        "POINT (" + std::to_string(itrip) + " " + std::to_string(itrip) + ")", trip);
  }

  void checkGeoGdalPointImportNoRows(const float trip) {
    sqlAndCompareResult("SELECT " + Geospatial::kGeoColumnName +
                            ", trip FROM geospatial WHERE trip = " + std::to_string(trip),
                        {});
  }

  void checkGeoGdalPolyOrMpolyImport(const bool mpoly, const bool exploded) {
    TQueryResult result;
    sql(result,
        "SELECT " + Geospatial::kGeoColumnName +
            ", trip FROM geospatial WHERE trip = 1.0");

    if (mpoly && exploded) {
      // mpoly explodes to poly (not promoted)
      assertResultSetEqual(
          {{"POLYGON ((0 0,2 0,0 2,0 0))", 1.0f}, {"POLYGON ((0 0,2 0,0 2,0 0))", 1.0f}},
          result);
    } else if (mpoly) {
      // mpoly imports as mpoly
      assertResultSetEqual(
          {{"MULTIPOLYGON (((0 0,2 0,0 2,0 0)),((0 0,2 0,0 2,0 0)))", 1.0f}}, result);
    } else {
      // poly imports as mpoly (promoted)
      assertResultSetEqual({{"MULTIPOLYGON (((0 0,2 0,0 2,0 0)))", 1.0f}}, result);
    }
  }

  void checkGeoGdalAgainstWktString(const std::string wkt_string, const float trip) {
    sqlAndCompareResult("SELECT " + Geospatial::kGeoColumnName +
                            ", trip FROM geospatial WHERE trip = " + std::to_string(trip),
                        {{wkt_string, trip}});
  }

  void checkGeoGdalPointImport(const std::string wkt_string) {
    checkGeoGdalAgainstWktString(wkt_string, 1.0f);
  }

  void checkGeoGdalMpolyImport(const std::string wkt_string) {
    checkGeoGdalAgainstWktString(wkt_string, 1.0f);
  }
};

TEST_F(ImportTestGDAL, Geojson_Point_Import) {
  const auto file_path =
      boost::filesystem::path("geospatial_point/geospatial_point.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPointImport();
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Geojson_Poly_Import) {
  const auto file_path =
      boost::filesystem::path("geospatial_mpoly/geospatial_poly.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPolyOrMpolyImport(false, false);  // poly, not exploded
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Geojson_MultiPolygon_Import) {
  const auto file_path =
      boost::filesystem::path("geospatial_mpoly/geospatial_mpoly.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPolyOrMpolyImport(true, false);  // mpoly, not exploded
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Geojson_MultiPolygon_Mixed_Import) {
  // this file contains 5 MULTIPOLYGON and 5 POLYGON
  // so is a test of automatic data promotion
  const auto file_path =
      boost::filesystem::path("geospatial_mpoly/geospatial_mixed.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPolyOrMpolyImport(true, false);  // mpoly, not exploded
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Geojson_MultiPolygon_Explode_MPoly_Import) {
  const auto file_path =
      boost::filesystem::path("geospatial_mpoly/geospatial_mpoly.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, true);
  checkGeoGdalPolyOrMpolyImport(true, true);                   // mpoly, exploded
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 20);  // 10M -> 20P
}

TEST_F(ImportTestGDAL, Geojson_MultiPolygon_Explode_Mixed_Import) {
  const auto file_path =
      boost::filesystem::path("geospatial_mpoly/geospatial_mixed.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, true);
  checkGeoGdalPolyOrMpolyImport(true, true);                   // mpoly, exploded
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 15);  // 5M + 5P -> 15P
}

TEST_F(ImportTestGDAL, Geojson_MultiPolygon_Import_Empties) {
  const auto file_path =
      boost::filesystem::path("geospatial_mpoly/geospatial_mpoly_empties.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPolyOrMpolyImport(true, false);  // mpoly, not exploded
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip",
                  8);  // we expect it to drop 2 of the 10 rows
}

TEST_F(ImportTestGDAL, Geojson_MultiPolygon_Import_Degenerate) {
  const auto file_path =
      boost::filesystem::path("geospatial_mpoly/geospatial_mpoly_degenerate.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPolyOrMpolyImport(true, false);  // mpoly, not exploded
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip",
                  8);  // we expect it to drop 2 of the 10 rows
}

TEST_F(ImportTestGDAL, Shapefile_Point_Import) {
  const auto file_path = boost::filesystem::path("geospatial_point/geospatial_point.shp");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPointImport();
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Shapefile_MultiPolygon_Import) {
  const auto file_path = boost::filesystem::path("geospatial_mpoly/geospatial_mpoly.shp");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPolyOrMpolyImport(false, false);  // poly, not exploded
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Shapefile_Point_Import_Compressed) {
  const auto file_path = boost::filesystem::path("geospatial_point/geospatial_point.shp");
  importTestGeofileImporter(file_path.string(), "geospatial", true, false);
  checkGeoGdalPointImport("POINT (0.999999940861017 0.999999982770532)");
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Shapefile_MultiPolygon_Import_Compressed) {
  const auto file_path = boost::filesystem::path("geospatial_mpoly/geospatial_mpoly.shp");
  importTestGeofileImporter(file_path.string(), "geospatial", true, false);
  checkGeoGdalMpolyImport(
      "MULTIPOLYGON (((0 0,1.99999996554106 0.0,0.0 1.99999996554106,0 0)))");
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Shapefile_Point_Import_3857) {
  const auto file_path =
      boost::filesystem::path("geospatial_point/geospatial_point_3857.shp");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPointImport("POINT (1.0 1.0)");
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Shapefile_MultiPolygon_Import_3857) {
  const auto file_path =
      boost::filesystem::path("geospatial_mpoly/geospatial_mpoly_3857.shp");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalMpolyImport("MULTIPOLYGON (((0 0,2.0 0.0,0.0 2.0,0 0)))");
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Shapefile_Invalid_CRS) {
  // this file has a CRS (WKT text in the .prj file) which will cause GDAL's
  // OGRSpatialReference::Validate() function to return an error. As of SIO-1713
  // this function is no longer called, so this file should import without error.
  const auto file_path = boost::filesystem::path("shapefile_with_invalid_crs.zip");
  EXPECT_NO_THROW(
      importTestGeofileImporter(file_path.string(), "geospatial", false, false));
}

TEST_F(ImportTestGDAL, Geojson_MultiPolygon_Append) {
  const auto file_path =
      boost::filesystem::path("geospatial_mpoly/geospatial_mpoly.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
  ASSERT_NO_THROW(
      importTestGeofileImporter(file_path.string(), "geospatial", false, false));
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 20);
}

TEST_F(ImportTestGDAL, Geodatabase_Simple) {
  const auto file_path =
      boost::filesystem::path("geodatabase/S_USA.Experimental_Area_Locations.gdb.zip");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoNumRows(Geospatial::kGeoColumnName + ", ESTABLISHED", 87);
}

TEST_F(ImportTestGDAL, KML_Simple) {
  if (!Geospatial::GDAL::supportsDriver("libkml")) {
    LOG(ERROR) << "Test requires LibKML support in GDAL";
  } else {
    const auto file_path = boost::filesystem::path("KML/test.kml");
    importTestGeofileImporter(file_path.string(), "geospatial", false, false);
    checkGeoNumRows(Geospatial::kGeoColumnName + ", FID", 10);
  }
}

TEST_F(ImportTestGDAL, FlatGeobuf_Point_Import) {
  const auto file_path = boost::filesystem::path("geospatial_point/geospatial_point.fgb");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPointImport();
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, FlatGeobuf_MultiPolygon_Import) {
  const auto file_path = boost::filesystem::path("geospatial_mpoly/geospatial_mpoly.fgb");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoGdalPolyOrMpolyImport(false, false);  // poly, not exploded
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 10);
}

TEST_F(ImportTestGDAL, Geojson_Point_Import_Glob) {
  auto const file_path =
      boost::filesystem::path("geospatial_point/geospatial_point_*.geojson");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false, false);
  // all three files must be present, order not checked
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 30);
  EXPECT_NO_THROW(checkGeoGdalPointImport(3.0));
  EXPECT_NO_THROW(checkGeoGdalPointImport(13.0));
  EXPECT_NO_THROW(checkGeoGdalPointImport(23.0));
}

TEST_F(ImportTestGDAL, Geojson_Point_Import_Regex) {
  auto const file_path = boost::filesystem::path("geospatial_point/*");
  auto const regex_path_filter = ".*\\/geospatial_point_[02].*\\.geojson";
  importTestGeofileImporter(
      file_path.string(), "geospatial", false, false, false, regex_path_filter, "", "");
  // only files 0 and 2 must be present, order not checked
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 20);
  EXPECT_NO_THROW(checkGeoGdalPointImport(3.0));
  EXPECT_NO_THROW(checkGeoGdalPointImportNoRows(13.0));
  EXPECT_NO_THROW(checkGeoGdalPointImport(23.0));
}

TEST_F(ImportTestGDAL, Geojson_Point_Import_Sort) {
  auto const file_path =
      boost::filesystem::path("geospatial_point/geospatial_point_*.geojson");
  auto const file_sort_order_by = "regex";
  auto const file_sort_regex = ".*\\/geospatial_point_[0-2]_([0-2]).*\\.geojson";
  importTestGeofileImporter(file_path.string(),
                            "geospatial",
                            false,
                            false,
                            false,
                            "",
                            file_sort_order_by,
                            file_sort_regex);
  // all three files must be present
  checkGeoNumRows(Geospatial::kGeoColumnName + ", trip", 30);
  EXPECT_NO_THROW(checkGeoGdalPointImport(3.0));
  EXPECT_NO_THROW(checkGeoGdalPointImport(13.0));
  EXPECT_NO_THROW(checkGeoGdalPointImport(23.0));
  // check sort order
  // file geospatial_point_2_0.geojson should have imported first
  // hence first database row "trip" should be 20.0
  // this test does not run on distributed, so safe to use "rowid"
  EXPECT_NO_THROW(
      sqlAndCompareResult("SELECT trip FROM geospatial WHERE rowid=0", {{20.0}}));
}

TEST_F(ImportTestGDAL, GeoJSON_MultiPoint_Import) {
  // second feature in this file is non-MULTI, hence this also tests auto data promotion
  const auto file_path = boost::filesystem::path("multipoint/multipoint.geojson.gz");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoNumRows(Geospatial::kGeoColumnName, 5);
  EXPECT_NO_THROW(sqlAndCompareResult(
      "SELECT ST_NPoints(geom) FROM geospatial WHERE rowid=0", {{i(1000)}}));
}

TEST_F(ImportTestGDAL, GeoJSON_MultiLineString_Import) {
  // second feature in this file is non-MULTI, hence this also tests auto data promotion
  const auto file_path =
      boost::filesystem::path("multilinestring/multilinestring.geojson.gz");
  importTestGeofileImporter(file_path.string(), "geospatial", false, false);
  checkGeoNumRows(Geospatial::kGeoColumnName, 98);
  EXPECT_NO_THROW(sqlAndCompareResult(
      "SELECT ST_NPoints(geom) FROM geospatial WHERE rowid=0", {{i(76)}}));
}

TEST_F(ImportTestGDAL, GeoJSON_Polygon_Import_Invalid_Disabled) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_invalid_polygon.geojson");
  sql("COPY geospatial FROM '" + file_path.string() + "' WITH (source_type='geo_file');");
  checkGeoNumRows("geom", 2);  // we expect it to keep both rows
}

TEST_F(ImportTestGDAL, GeoJSON_Polygon_Import_Invalid_Enabled) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_invalid_polygon.geojson");
  sql("COPY geospatial FROM '" + file_path.string() +
      "' WITH (source_type='geo_file', geo_validate_geometry='true');");
  checkGeoNumRows("geom", 1);  // we expect it to reject the row with invalid geo
}

TEST_F(ImportTestGDAL, GeoJSON_MultiPolygon_Import_Invalid_Disabled) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_invalid_multipolygon.geojson");
  sql("COPY geospatial FROM '" + file_path.string() + "' WITH (source_type='geo_file');");
  checkGeoNumRows("geom", 2);  // we expect it to keep both rows
}

TEST_F(ImportTestGDAL, GeoJSON_MultiPolygon_Import_Invalid_Enabled) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_invalid_multipolygon.geojson");
  sql("COPY geospatial FROM '" + file_path.string() +
      "' WITH (source_type='geo_file', geo_validate_geometry='true');");
  checkGeoNumRows("geom", 1);  // we expect it to reject the row with invalid geo
}

TEST_F(ImportTestGDAL, Bounding_Box_Clip1) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_mpoly/geospatial_mpoly.geojson");
  sql("COPY geospatial FROM '" + file_path.string() +
      "' WITH (source_type='geo_file', bounding_box_clip='5.0,0.0,10.0,10.0');");
  checkGeoNumRows("geom", 6);  // we expect it to reject the rows outside the clip
}

TEST_F(ImportTestGDAL, Bounding_Box_Clip2) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_mpoly/geospatial_mpoly.geojson");
  sql("COPY geospatial FROM '" + file_path.string() +
      "' WITH (source_type='geo_file', bounding_box_clip='5.1,0.0,10.0,10.0');");
  checkGeoNumRows("geom", 5);  // we expect it to reject the rows outside the clip
}

TEST_F(ImportTestGDAL, Bounding_Box_Invalid1) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_mpoly/geospatial_mpoly.geojson");
  queryAndAssertPartialException(
      "COPY geospatial FROM '" + file_path.string() +
          "' WITH (source_type='geo_file', bounding_box_clip='1,2,3');",
      "must be 4 comma-separated numeric values");
}

TEST_F(ImportTestGDAL, Bounding_Box_Invalid2) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_mpoly/geospatial_mpoly.geojson");
  queryAndAssertPartialException(
      "COPY geospatial FROM '" + file_path.string() +
          "' WITH (source_type='geo_file', bounding_box_clip='foo,bar,42,3.1415');",
      "is not numeric");
}

TEST_F(ImportTestGDAL, Bounding_Box_Invalid3) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_mpoly/geospatial_mpoly.geojson");
  queryAndAssertPartialException(
      "COPY geospatial FROM '" + file_path.string() +
          "' WITH (source_type='geo_file', bounding_box_clip='-1000,-1000,1000,1000');",
      "one or more values out of range");
}

TEST_F(ImportTestGDAL, Bounding_Box_Invalid4) {
  const auto file_path = boost::filesystem::weakly_canonical(
      "../../Tests/Import/datafiles/geospatial_mpoly/geospatial_mpoly.geojson");
  queryAndAssertPartialException(
      "COPY geospatial FROM '" + file_path.string() +
          "' WITH (source_type='geo_file', bounding_box_clip='10,10,-10,-10');",
      "one or more overlapping min/max values");
}

#ifdef HAVE_AWS_S3
// s3 compressed (non-parquet) test cases
TEST_F(ImportTest, S3_One_csv_file) {
  EXPECT_TRUE(importTestS3("CSV", "trip_data_9.csv", 100, 1.0, {}));
}

TEST_F(ImportTest, S3_One_gz_file) {
  EXPECT_TRUE(importTestS3Compressed("trip_data_9.gz", 100, 1.0));
}

TEST_F(ImportTest, S3_One_bz2_file) {
  EXPECT_TRUE(importTestS3Compressed("trip_data_9.bz2", 100, 1.0));
}

TEST_F(ImportTest, S3_One_tar_with_many_csv_files) {
  EXPECT_TRUE(importTestS3Compressed("trip_data.tar", 1000, 1.0));
}

TEST_F(ImportTest, S3_One_tgz_with_many_csv_files) {
  EXPECT_TRUE(importTestS3Compressed("trip_data.tgz", 100000, 1.0));
}

TEST_F(ImportTest, S3_One_rar_with_many_csv_files) {
  EXPECT_TRUE(importTestS3Compressed("trip_data.rar", 1000, 1.0));
}

TEST_F(ImportTest, S3_One_zip_with_many_csv_files) {
  EXPECT_TRUE(importTestS3Compressed("trip_data.zip", 1000, 1.0));
}

TEST_F(ImportTest, S3_One_7z_with_many_csv_files) {
  EXPECT_TRUE(importTestS3Compressed("trip_data.7z", 1000, 1.0));
}

TEST_F(ImportTest, S3_All_files) {
  EXPECT_TRUE(importTestS3Compressed("", 104200, 1.0));
}

TEST_F(ImportTest, S3_Regex_path_filter_match) {
  EXPECT_TRUE(importTestS3(
      "CSV", "", 300, 1.0, {{"REGEX_PATH_FILTER", ".*trip_data_[5-7]\\.csv"}}));
}

TEST_F(ImportTest, S3_Regex_path_filter_no_match) {
  executeLambdaAndAssertPartialException(
      [this] {
        importTestS3Compressed(
            "", -1, -1.0, {{"REGEX_PATH_FILTER", "very?obscure?pattern"}});
      },
      "No files matched the regex file path");
}

// TODO(IAM): the next 8 tests all import from buckets/files not granted
// to the current CI IAM user (omnisci-importtest-data and specific files
// under omnisci-fsi-test-public). Re-enable when a dedicated CI IAM
// user/role with read on these test buckets is provisioned.
TEST_F(ImportTest, DISABLED_S3_GCS_One_gz_file) {
  EXPECT_TRUE(importTestCommon(
      std::string(
          "COPY trips FROM 's3://heavyai-importtest-data/trip-data/trip_data_9.gz' "
          "WITH (header='true', s3_endpoint='storage.googleapis.com', "
          "s3_region='us-west-1');"),
      100,
      1.0));
}

TEST_F(ImportTestGeo, DISABLED_S3_GCS_One_geo_file) {
  EXPECT_TRUE(importTestCommonGeo(
      "COPY geopatial FROM "
      "'s3://heavyai-importtest-data/geo-data/"
      "S_USA.Experimental_Area_Locations.gdb.zip' "
      "WITH (source_type='geo_file', s3_endpoint='storage.googleapis.com', "
      "s3_region='us-west-1');"));
}

TEST_F(ImportTest, DISABLED_NonS3_Endpoint_csv) {
  EXPECT_TRUE(importTestCommon(
      std::string(
          "COPY example_2 FROM 's3://heavyai-importtest-data/FsiDataFiles/example_2.csv' "
          "WITH (header='true', s3_endpoint='storage.googleapis.com', "
          "s3_region='us-west-1');"),
      0,
      2.2250738585072014e-308));
}

TEST_F(ImportTest, DISABLED_NonS3_Endpoint_regex_parsed) {
  EXPECT_TRUE(importTestCommon(
      std::string(
          "COPY example_2 FROM 's3://heavyai-importtest-data/FsiDataFiles/example_2.csv' "
          "WITH (header='true', s3_endpoint='storage.googleapis.com', "
          "source_type='regex_parsed_file', "
          "line_regex='" +
          get_line_regex(3) + "', s3_region='us-west-1');"),
      0,
      2.2250738585072014e-308));
}

TEST_F(ImportTest, DISABLED_NonS3_Endpoint_parquet) {
  EXPECT_TRUE(importTestCommon(
      std::string("COPY example_2 FROM "
                  "'s3://heavyai-importtest-data/FsiDataFiles/example_2.parquet' "
                  "WITH (header='true', s3_endpoint='storage.googleapis.com', "
                  "source_type='PARQUET_FILE', "
                  "s3_region='us-west-1');"),
      0,
      2.2250738585072014e-308));
}

TEST_F(ImportTest, DISABLED_S3_Endpoint_csv) {
  EXPECT_TRUE(importTestCommon(
      std::string(
          "COPY example_2 FROM 's3://omnisci-fsi-test-public/FsiDataFiles/example_2.csv' "
          "WITH (header='true', s3_endpoint='s3.us-west-1.amazonaws.com', "
          "s3_region='us-west-1');"),
      0,
      2.2250738585072014e-308));
}

TEST_F(ImportTest, DISABLED_S3_Endpoint_regex_parsed) {
  EXPECT_TRUE(importTestCommon(
      std::string(
          "COPY example_2 FROM 's3://omnisci-fsi-test-public/FsiDataFiles/example_2.csv' "
          "WITH (header='true', s3_endpoint='s3.us-west-1.amazonaws.com', "
          "source_type='regex_parsed_file', "
          "line_regex='" +
          get_line_regex(3) + "', s3_region='us-west-1');"),
      0,
      2.2250738585072014e-308));
}

TEST_F(ImportTest, DISABLED_S3_Endpoint_parquet) {
  EXPECT_TRUE(importTestCommon(
      std::string("COPY example_2 FROM "
                  "'s3://omnisci-fsi-test-public/FsiDataFiles/example_2.parquet' "
                  "WITH (header='true', s3_endpoint='s3.us-west-1.amazonaws.com', "
                  "source_type='PARQUET_FILE', "
                  "s3_region='us-west-1');"),
      0,
      2.2250738585072014e-308));
}

class MinioTest : public ImportTest, public ::testing::WithParamInterface<std::string> {
 public:
  void SetUp() override {
    if (!g_run_minio) {
      GTEST_SKIP() << "Minio tests disabled";
      return;
    }
    stored_enable_legacy_parquet_import_ = g_enable_legacy_parquet_import;
    stored_enable_legacy_delimited_import_ = g_enable_legacy_delimited_import;
    if (GetParam() == "parquet") {
      g_enable_legacy_parquet_import = false;
    } else if (GetParam() == "legacy_parquet") {
      g_enable_legacy_parquet_import = true;
    } else if (GetParam() == "legacy_csv") {
      g_enable_legacy_delimited_import = true;
    } else if (GetParam() == "csv") {
      g_enable_legacy_delimited_import = false;
    }
    ImportTest::SetUp();
  }
  void TearDown() override {
    if (!g_run_minio) {
      return;
    }
    ImportTest::TearDown();
    g_enable_legacy_parquet_import = stored_enable_legacy_parquet_import_;
    g_enable_legacy_delimited_import = stored_enable_legacy_delimited_import_;
  }

  std::string getLineRegexOptionIfApplicable() {
    if (GetParam() == "regex_parser") {
      return ",line_regex='" + get_line_regex(3) + "'";
    }
    return {};
  }

  bool runImportTestCommon(const bool virtual_addressing) {
    return importTestCommon(
        std::string("COPY example_2 FROM "
                    "'s3://omnisci-fsi-test-public/FsiDataFiles/example_2." +
                    get_extension(GetParam()) +
                    "' "
                    "WITH (header='true', "
                    "source_type='" +
                    get_source_type(GetParam()) +
                    "', "
                    "s3_region='us-east-1', "
                    "s3_endpoint='http://" +
                    g_minio_hostname +
                    ":9000', "
                    "s3_use_virtual_addressing='" +
                    (virtual_addressing ? "true" : "false") + "'" +
                    getLineRegexOptionIfApplicable() + ");"),
        0,
        2.2250738585072014e-308);
  }

 private:
  bool stored_enable_legacy_parquet_import_;
  bool stored_enable_legacy_delimited_import_;
};

TEST_P(MinioTest, VirtualAddressing) {
  if (GetParam() == "legacy_parquet") {
    // Legacy parquet appears to be an outlier where virtual addressing works without
    // error in this case
    EXPECT_TRUE(runImportTestCommon(true));
  } else {
    executeLambdaAndAssertPartialException([&] { runImportTestCommon(true); },
                                           "Couldn't resolve host name");
  }
}

TEST_P(MinioTest, NoVirtualAddressing) {
  EXPECT_TRUE(runImportTestCommon(false));
}

INSTANTIATE_TEST_SUITE_P(
    MinioTest,
    MinioTest,
    testing::Values("csv", "parquet", "legacy_csv", "legacy_parquet", "regex_parser"),
    [](const auto& param_info) { return param_info.param; });

class ImportServerPrivilegeTest : public ImportExportTestBase {
 protected:
  inline const static std::string AWS_DUMMY_CREDENTIALS_DIR =
      to_string(BASE_PATH) + "/aws";
  inline static std::map<std::string, std::string> aws_environment_;
  inline static std::optional<std::string> aws_region_ = std::nullopt;

  static void SetUpTestSuite() {
    g_allow_s3_server_privileges = true;
    aws_environment_ = unset_aws_env();
    create_stub_aws_profile(AWS_DUMMY_CREDENTIALS_DIR);
    aws_region_ = unsetAwsRegion();
  }

  static void TearDownTestSuite() {
    if (aws_region_.has_value()) {
      setAwsRegion(aws_region_.value());
    }
    g_allow_s3_server_privileges = false;
    restore_aws_env(aws_environment_);
    boost::filesystem::remove_all(AWS_DUMMY_CREDENTIALS_DIR);
  }

  static std::optional<std::string> unsetAwsRegion() {
    std::optional<std::string> aws_region = std::nullopt;
    char* env = std::getenv("AWS_REGION");
    if (env != nullptr) {
      aws_region = std::string(env);
      unsetenv("AWS_REGION");
    }
    return aws_region;
  }

  static void setAwsRegion(const std::string& aws_region) {
    setenv("AWS_REGION", aws_region.c_str(), true);
  }

  void SetUp() override {
    ImportExportTestBase::SetUp();
    sql("drop table if exists test_table_1;");
    sql("create table test_table_1(C1 Int, C2 Text "
        "Encoding None, C3 Text Encoding None)");
  }

  void TearDown() override {
    sql("drop table test_table_1;");
    ImportExportTestBase::TearDown();
  }

  void importPublicBucket(bool set_s3_region = true,
                          std::string s3_region = "us-west-1") {
    std::string query_stmt =
        "copy test_table_1 from 's3://omnisci-fsi-test-public/FsiDataFiles/0_255.csv'";
    if (set_s3_region) {
      query_stmt += "WITH (s3_region='" + s3_region + "')";
    }
    query_stmt += ";";
    sql(query_stmt);
  }

  void importPrivateBucket(std::string s3_access_key = "",
                           std::string s3_secret_key = "",
                           std::string s3_session_token = "",
                           std::string s3_region = "us-west-1") {
    std::string query_stmt =
        "copy test_table_1 from 's3://omnisci-fsi-test/FsiDataFiles/0_255.csv' WITH(";
    if (s3_access_key.size()) {
      query_stmt += "s3_access_key='" + s3_access_key + "', ";
    }
    if (s3_secret_key.size()) {
      query_stmt += "s3_secret_key='" + s3_secret_key + "', ";
    }
    if (s3_session_token.size()) {
      query_stmt += "s3_session_token='" + s3_session_token + "', ";
    }
    if (s3_region.size()) {
      query_stmt += "s3_region='" + s3_region + "'";
    }
    query_stmt += ");";
    sql(query_stmt);
  }
};

// TODO(IAM): re-enable once anonymous access on omnisci-fsi-test-public
// is restored (the bucket previously allowed unsigned reads but now
// returns AccessDenied to --no-sign-request callers).
TEST_F(ImportServerPrivilegeTest, DISABLED_S3_Public_without_credentials) {
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_NO_THROW(importPublicBucket());
}

TEST_F(ImportServerPrivilegeTest, S3_Public_without_credentials_NoRegion) {
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  executeLambdaAndAssertException([&] { importPublicBucket(false, ""); },
                                  "Required parameter \"s3_region\" not set. Please "
                                  "specify the \"s3_region\" configuration parameter.");
}

TEST_F(ImportServerPrivilegeTest, S3_Public_without_credentials_EmptyRegion) {
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  executeLambdaAndAssertException([&] { importPublicBucket(true, ""); },
                                  "Required parameter \"s3_region\" not set. Please "
                                  "specify the \"s3_region\" configuration parameter.");
}

TEST_F(ImportServerPrivilegeTest, S3_Private_without_credentials) {
  if (is_valid_aws_role()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_THROW(importPrivateBucket(), TDBException);
}

TEST_F(ImportServerPrivilegeTest, S3_Private_with_invalid_specified_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_THROW(importPrivateBucket("invalid_key", "invalid_secret"), TDBException);
}

TEST_F(ImportServerPrivilegeTest, S3_Private_with_valid_specified_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  const auto aws_access_key_id = aws_environment_.find("AWS_ACCESS_KEY_ID")->second;
  const auto aws_secret_access_key =
      aws_environment_.find("AWS_SECRET_ACCESS_KEY")->second;
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_NO_THROW(importPrivateBucket(aws_access_key_id, aws_secret_access_key));
}

TEST_F(ImportServerPrivilegeTest, S3_Private_with_env_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  restore_aws_keys(aws_environment_);
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_NO_THROW(importPrivateBucket());
  unset_aws_keys();
}

TEST_F(ImportServerPrivilegeTest, S3_Private_with_profile_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, true, aws_environment_);
  EXPECT_NO_THROW(importPrivateBucket());
}

TEST_F(ImportServerPrivilegeTest, S3_Private_with_role_credentials) {
  if (!is_valid_aws_role()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_NO_THROW(importPrivateBucket());
}
#endif  // HAVE_AWS_S3

class SortedImportTest
    : public ImportExportTestBase,
      public testing::WithParamInterface<std::tuple<std::string, std::string>> {
 public:
  void SetUp() override {
    ImportExportTestBase::SetUp();
    locality_ = get<0>(GetParam());
    file_type_ = get<1>(GetParam());
    ASSERT_NO_THROW(sql("drop table if exists test_table_1;"));
    ASSERT_NO_THROW(sql("create table test_table_1(C1 Int);"));
  }

  void TearDown() override {
    ASSERT_NO_THROW(sql("drop table test_table_1;"));
    ImportExportTestBase::TearDown();
  }

 protected:
  string locality_;
  string file_type_;

  std::string getSourceDir() {
    if (locality_ == "local") {
      return "../../Tests/FsiDataFiles/sorted_dir/" + file_type_ + "/";
    }
    CHECK(locality_ == "s3");
    return "s3://omnisci-fsi-test-public/FsiDataFiles/sorted_dir/" + file_type_ + "/";
  }

  std::string createCopyFromQuery(map<std::string, std::string> options = {},
                                  std::string source_dir = "") {
    source_dir = source_dir.empty() ? getSourceDir() : source_dir;
#ifdef ENABLE_IMPORT_PARQUET
    if (file_type_ == "csv") {
      options.emplace("parquet", "false");
    } else {
      CHECK(file_type_ == "parquet");
      options.emplace("parquet", "true");
    }
#endif
    options.emplace("HEADER", "true");
    if (locality_ == "s3") {
      options.emplace("s3_region", "us-west-1");
    }
    return "COPY test_table_1 FROM '" + source_dir + "' WITH (" +
           options_to_string(options, false) + ");";
  }
};

INSTANTIATE_TEST_SUITE_P(SortedImportTest,
                         SortedImportTest,
                         testing::Combine(testing::Values("local"),
                                          testing::Values("csv"
#ifdef ENABLE_IMPORT_PARQUET
                                                          ,
                                                          "parquet"
#endif
                                                          )));

#ifdef HAVE_AWS_S3
// TODO(IAM): re-enable once the CI IAM user has read on the
// omnisci-fsi-test-public/FsiDataFiles/sorted_dir/{csv,parquet}/
// prefixes. The "local" instantiation above continues to run.
INSTANTIATE_TEST_SUITE_P(DISABLED_S3SortedImportTest,
                         SortedImportTest,
                         testing::Combine(testing::Values("s3"),
                                          testing::Values("csv"
#ifdef ENABLE_IMPORT_PARQUET
                                                          ,
                                                          "parquet"
#endif
                                                          )));
#endif  // HAVE_AWS_S3

TEST_P(SortedImportTest, SortedOnPathname) {
  sql(createCopyFromQuery({{"FILE_SORT_ORDER_BY", "pathNAME"}}));
  sqlAndCompareResult("SELECT * FROM test_table_1;", {{i(2)}, {i(1)}, {i(0)}, {i(9)}});
}

TEST_P(SortedImportTest, SortedOnDateModified) {
  if (locality_ == "local") {
    auto source_dir =
        boost::filesystem::absolute("../../Tests/FsiDataFiles/sorted_dir/" + file_type_);
    auto temp_dir = boost::filesystem::absolute("temp_sorted_on_date_modified");
    boost::filesystem::remove_all(temp_dir);
    boost::filesystem::copy(source_dir, temp_dir);

    // some platforms won't copy directory contents on a directory copy
    for (auto& file : boost::filesystem::recursive_directory_iterator(source_dir)) {
      auto source_file = file.path();
      auto dest_file = temp_dir / file.path().filename();
      if (!boost::filesystem::exists(dest_file)) {
        boost::filesystem::copy(file.path(), temp_dir / file.path().filename());
      }
    }
    auto reference_time = boost::filesystem::last_write_time(temp_dir);
    boost::filesystem::last_write_time(temp_dir / ("zzz." + file_type_),
                                       reference_time - 2);
    boost::filesystem::last_write_time(temp_dir / ("a_21_2021-01-01." + file_type_),
                                       reference_time - 1);
    boost::filesystem::last_write_time(temp_dir / ("c_00_2021-02-15." + file_type_),
                                       reference_time);
    boost::filesystem::last_write_time(temp_dir / ("b_15_2021-12-31." + file_type_),
                                       reference_time + 1);

    sql(createCopyFromQuery({{"FILE_SORT_ORDER_BY", "DATE_MODIFIED"}},
                            temp_dir.string()));
    sqlAndCompareResult("SELECT * FROM test_table_1;", {{i(9)}, {i(2)}, {i(0)}, {i(1)}});

    boost::filesystem::remove_all(temp_dir);
  } else {
    sql(createCopyFromQuery({{"FILE_SORT_ORDER_BY", "DATE_MODIFIED"}}));
    sqlAndCompareResult("SELECT * FROM test_table_1;", {{i(9)}, {i(2)}, {i(0)}, {i(1)}});
  }
}

TEST_P(SortedImportTest, SortedOnRegex) {
  sql(createCopyFromQuery(
      {{"FILE_SORT_ORDER_BY", "REGEX"}, {"FILE_SORT_REGEX", ".*[a-z]_[0-9]([0-9])_.*"}}));
  sqlAndCompareResult("SELECT * FROM test_table_1;", {{i(9)}, {i(0)}, {i(2)}, {i(1)}});
}

TEST_P(SortedImportTest, SortedOnRegexDate) {
  sql(createCopyFromQuery({{"FILE_SORT_ORDER_BY", "REGEX_DATE"},
                           {"FILE_SORT_REGEX", ".*[a-z]_[0-9][0-9]_(.*)\\..*"}}));
  sqlAndCompareResult("SELECT * FROM test_table_1;", {{i(9)}, {i(2)}, {i(0)}, {i(1)}});
}

TEST_P(SortedImportTest, SortedOnRegexNumberAndMultiCaptureGroup) {
  sql(createCopyFromQuery({{"FILE_SORT_ORDER_BY", "REGEX_NUMBER"},
                           {"FILE_SORT_REGEX", ".*[a-z]_(.*)_(.*)-(.*)-(.*)\\..*"}}));
  sqlAndCompareResult("SELECT * FROM test_table_1;", {{i(9)}, {i(0)}, {i(1)}, {i(2)}});
}

TEST_P(SortedImportTest, SortedOnNonRegexWithSortRegex) {
  queryAndAssertException(
      createCopyFromQuery({{"FILE_SORT_REGEX", "xxx"}}),
      "Option \"FILE_SORT_REGEX\" must not be set for selected option "
      "\"FILE_SORT_ORDER_BY='PATHNAME'\".");
}

TEST_P(SortedImportTest, SortedOnRegexWithoutSortRegex) {
  queryAndAssertException(createCopyFromQuery({{"FILE_SORT_ORDER_BY", "REGEX"}}),
                          "Option \"FILE_SORT_REGEX\" must be set for selected option "
                          "\"FILE_SORT_ORDER_BY='REGEX'\".");
}

namespace {
void remove_all_files_from_export() {
  boost::filesystem::path path_to_remove(BASE_PATH "/" + shared::kDefaultExportDirName +
                                         "/");
  if (boost::filesystem::exists(path_to_remove)) {
    for (boost::filesystem::directory_iterator end_dir_it, it(path_to_remove);
         it != end_dir_it;
         ++it) {
      boost::filesystem::remove_all(it->path());
    }
  }
}
}  // namespace

class ExportTest : public ImportTestGDAL {
 protected:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    sql("drop table if exists query_export_test;");
    sql("drop table if exists query_export_test_reimport;");
    ASSERT_NO_THROW(remove_all_files_from_export());
  }

  void TearDown() override {
    sql("drop table if exists query_export_test;");
    sql("drop table if exists query_export_test_reimport;");
    ASSERT_NO_THROW(remove_all_files_from_export());
    DBHandlerTestFixture::TearDown();
  }

  // clang-format off
  constexpr static const char* NON_GEO_COLUMN_NAMES_AND_TYPES =
    "col_big BIGINT,"
    "col_big_var_array BIGINT[],"
    "col_boolean BOOLEAN,"
    "col_boolean_var_array BOOLEAN[],"
    "col_date DATE ENCODING DAYS(32),"
    "col_date_var_array DATE[],"
    "col_decimal DECIMAL(8,2) ENCODING FIXED(32),"
    "col_decimal_var_array DECIMAL(8,2)[],"
    "col_dict_none1 TEXT ENCODING NONE,"
    "col_dict_text1 TEXT ENCODING DICT(32),"
    "col_dict_var_array TEXT[] ENCODING DICT(32),"
    "col_double DOUBLE,"
    "col_double_var_array DOUBLE[],"
    "col_float FLOAT,"
    "col_float_var_array FLOAT[],"
    "col_integer INTEGER,"
    "col_integer_var_array INTEGER[],"
    "col_numeric DECIMAL(8,2) ENCODING FIXED(32),"
    "col_numeric_var_array DECIMAL(8,2)[],"
    "col_small SMALLINT,"
    "col_small_var_array SMALLINT[],"
    "col_time TIME,"
    "col_time_var_array TIME[],"
    "col_tiny TINYINT,"
    "col_tiny_var_array TINYINT[],"
    "col_ts0 TIMESTAMP(0),"
    "col_ts0_var_array TIMESTAMP[],"
    "col_ts3 TIMESTAMP(3),"
    "col_ts6 TIMESTAMP(6),"
    "col_ts9 TIMESTAMP(9)";
  constexpr static const char* GEO_COLUMN_NAMES_AND_TYPES =
    "col_point GEOMETRY(POINT, 4326),"
    "col_linestring GEOMETRY(LINESTRING, 4326),"
    "col_polygon GEOMETRY(POLYGON, 4326),"
    "col_multipolygon GEOMETRY(MULTIPOLYGON, 4326)";
  constexpr static const char* NON_GEO_COLUMN_NAMES =
    "col_big,"
    "col_big_var_array,"
    "col_boolean,"
    "col_boolean_var_array,"
    "col_date,"
    "col_date_var_array,"
    "col_decimal,"
    "col_decimal_var_array,"
    "col_dict_none1,"
    "col_dict_text1,"
    "col_dict_var_array,"
    "col_double,"
    "col_double_var_array,"
    "col_float,"
    "col_float_var_array,"
    "col_integer,"
    "col_integer_var_array,"
    "col_numeric,"
    "col_numeric_var_array,"
    "col_small,"
    "col_small_var_array,"
    "col_time,"
    "col_time_var_array,"
    "col_tiny,"
    "col_tiny_var_array,"
    "col_ts0,"
    "col_ts0_var_array,"
    "col_ts3,"
    "col_ts6,"
    "col_ts9";
  constexpr static const char* NON_GEO_COLUMN_NAMES_NO_ARRAYS =
    "col_big,"
    "col_boolean,"
    "col_date,"
    "col_decimal,"
    "col_dict_none1,"
    "col_dict_text1,"
    "col_double,"
    "col_float,"
    "col_integer,"
    "col_numeric,"
    "col_small,"
    "col_time,"
    "col_tiny,"
    "col_ts0,"
    "col_ts3,"
    "col_ts6,"
    "col_ts9";
  // clang-format on

  enum class Compression { kNone, kGZip, kZip };

  void doCreateAndImport() {
    ASSERT_NO_THROW(sql(std::string("CREATE TABLE query_export_test (") +
                        NON_GEO_COLUMN_NAMES_AND_TYPES + ", " +
                        GEO_COLUMN_NAMES_AND_TYPES + ");"));
    ASSERT_NO_THROW(sql(
        "COPY query_export_test FROM "
        "'../../Tests/Export/QueryExport/datafiles/query_export_test_source.csv' WITH "
        "(header='true', array_delimiter='|');"));
  }

  void doExport(const std::string& file_path,
                const std::string& file_type,
                const std::string& file_compression,
                const std::string& geo_type,
                const bool with_array_columns,
                const bool force_invalid_srid) {
    std::string ddl = "COPY (SELECT ";
    ddl += (with_array_columns ? NON_GEO_COLUMN_NAMES : NON_GEO_COLUMN_NAMES_NO_ARRAYS);
    ddl += ", ";
    if (force_invalid_srid) {
      ddl += "ST_SetSRID(col_" + geo_type + ", 0)";
    } else {
      ddl += "col_" + geo_type;
    }
    ddl += " FROM query_export_test) TO '" + file_path + "'";

    auto f = (file_type.size() > 0);
    auto c = (file_compression.size() > 0);
    if (f || c) {
      ddl += " WITH (";
      if (f) {
        ddl += "file_type='" + file_type + "'";
        if (file_type == "CSV") {
          ddl += ", header='true'";
        }
      }
      if (f && c) {
        ddl += ", ";
      }
      if (c) {
        ddl += "file_compression='" + file_compression + "'";
      }
      ddl += ")";
    }

    ddl += ";";

    sql(ddl);
  }

  void doImportAgainAndCompare(const std::string& file,
                               const std::string& file_type,
                               const std::string& geo_type,
                               const bool with_array_columns) {
    // re-import exported file(s) to new table
    auto actual_file = BASE_PATH "/" + shared::kDefaultExportDirName + "/" +
                       getDbHandlerAndSessionId().second + "/" + file;
    actual_file = boost::filesystem::canonical(actual_file).string();
    if (file_type == "" || file_type == "CSV") {
      // create table
      std::string ddl = "CREATE TABLE query_export_test_reimport (";
      ddl += NON_GEO_COLUMN_NAMES_AND_TYPES;
      if (geo_type == "point") {
        ddl += ", col_point GEOMETRY(POINT, 4326));";
      } else if (geo_type == "linestring") {
        ddl += ", col_linestring GEOMETRY(LINESTRING, 4326));";
      } else if (geo_type == "polygon") {
        ddl += ", col_polygon GEOMETRY(POLYGON, 4326));";
      } else if (geo_type == "multipolygon") {
        ddl += ", col_multipolygon GEOMETRY(MULTIPOLYGON, 4326));";
      } else {
        CHECK(false);
      }
      ASSERT_NO_THROW(sql(ddl));

      // import to that table
      std::string import_options = "array_delimiter='|'";
      if (file_type == "" || file_type == "CSV") {
        import_options += ", header='true'";
      }
      ASSERT_NO_THROW(sql("COPY query_export_test_reimport FROM '" + actual_file +
                          "' WITH (" + import_options + ");"));
    } else {
      ASSERT_NO_THROW(
          importGeoTable(actual_file, "query_export_test_reimport", false, false));
    }

    // select a comparable value from the first row
    // tolerate any re-ordering due to export query non-determinism
    // scope this block so that the ResultSet is destroyed before the table is dropped
    {
      sqlAndCompareResult(
          "SELECT col_big FROM query_export_test_reimport ORDER BY col_big",
          {{i(20395569495)},
           {i(31334726270)},
           {i(31851544292)},
           {i(53000912292)},
           {i(84212876526)}});
    }

    // drop the table
    ASSERT_NO_THROW(sql("drop table query_export_test_reimport;"));
  }

  void doCompareText(const std::string& file, const Compression compression) {
    if (!g_regenerate_export_test_reference_files) {
      auto actual_exported_file = BASE_PATH "/" + shared::kDefaultExportDirName + "/" +
                                  getDbHandlerAndSessionId().second + "/" + file;
      auto actual_reference_file = "../../Tests/Export/QueryExport/datafiles/" + file;
      auto exported_lines = readTextFile(actual_exported_file, compression);
      auto reference_lines = readTextFile(actual_reference_file, compression);
      auto path = boost::filesystem::path(file);
      if (compression != Compression::kNone) {
        path.replace_extension();
      }
      if (path.extension() == ".geojson" || path.extension() == ".json") {
        for (auto* lines : {&exported_lines, &reference_lines}) {
          for (auto& line : *lines) {
            line = remove_json_whitespace(line);
          }
        }
      }
      // sort lines to account for query output order non-determinism
      std::sort(exported_lines.begin(), exported_lines.end());
      std::sort(reference_lines.begin(), reference_lines.end());
      // compare, ignoring any comma moved by the sort
      compareLines(exported_lines, reference_lines, COMPARE_IGNORING_COMMA_DIFF);
    }
  }

  void removeExportedFile(const std::string& file) {
    auto exported_file = BASE_PATH "/" + shared::kDefaultExportDirName + "/" +
                         getDbHandlerAndSessionId().second + "/" + file;
    if (g_regenerate_export_test_reference_files) {
      auto reference_file = "../../Tests/Export/QueryExport/datafiles/" + file;
      ASSERT_NO_THROW(boost::filesystem::copy_file(
          exported_file,
          reference_file,
#if 107400 <= BOOST_VERSION
          boost::filesystem::copy_options::overwrite_existing
#else
          boost::filesystem::copy_option::overwrite_if_exists
#endif
          ));
    }
    ASSERT_NO_THROW(boost::filesystem::remove(exported_file));
  }

  void doTestArrayNullHandling(const std::string& file,
                               const std::string& other_options) {
    std::string exp_file = BASE_PATH "/" + shared::kDefaultExportDirName + "/" +
                           getDbHandlerAndSessionId().second + "/" + file;
    ASSERT_NO_THROW(
        sql("CREATE TABLE query_export_test (col_int INTEGER, "
            "col_int_var_array INTEGER[], col_point GEOMETRY(POINT, 4326));"));
    ASSERT_NO_THROW(
        sql("COPY query_export_test FROM "
            "'../../Tests/Export/QueryExport/datafiles/"
            "query_export_test_array_null_handling.csv' WITH "
            "(header='true', array_delimiter='|');"));
    // this may or may not throw
    sql("COPY (SELECT * FROM query_export_test) TO '" + exp_file +
        "' WITH (file_type='GeoJSON'" + other_options + ");");
    ASSERT_NO_THROW(doCompareText(file, Compression::kNone));
    ASSERT_NO_THROW(removeExportedFile(file));
  }

  void doTestNulls(const std::string& file,
                   const std::string& file_type,
                   const std::string& select) {
    std::string exp_file = BASE_PATH "/" + shared::kDefaultExportDirName + "/" +
                           getDbHandlerAndSessionId().second + "/" + file;
    ASSERT_NO_THROW(
        sql("CREATE TABLE query_export_test (a GEOMETRY(POINT, 4326), b "
            "GEOMETRY(LINESTRING, 4326), c GEOMETRY(POLYGON, 4326), d "
            "GEOMETRY(MULTIPOLYGON, 4326));"));
    ASSERT_NO_THROW(
        sql("COPY query_export_test FROM "
            "'../../Tests/Export/QueryExport/datafiles/"
            "query_export_test_nulls.csv' WITH (header='true');"));
    auto copy_stmt = "COPY (SELECT " + select + " FROM query_export_test) TO '" +
                     exp_file + "' WITH (file_type='" + file_type + "'";
    if (file_type == "CSV") {
      copy_stmt += ", header='false'";
    }
    copy_stmt += ");";
    ASSERT_NO_THROW(sql(copy_stmt));
    ASSERT_NO_THROW(doCompareText(file, Compression::kNone));
    ASSERT_NO_THROW(removeExportedFile(file));
    ASSERT_NO_THROW(sql("DROP TABLE query_export_test;"));
  }

  constexpr static bool WITH_ARRAYS = true;
  constexpr static bool NO_ARRAYS = false;
  constexpr static bool INVALID_SRID = true;
  constexpr static bool DEFAULT_SRID = false;
  constexpr static bool COMPARE_IGNORING_COMMA_DIFF = true;

  constexpr static std::array<const char*, 4> GEO_TYPES = {"point",
                                                           "linestring",
                                                           "polygon",
                                                           "multipolygon"};

 private:
  std::vector<std::string> readTextFile(
      const std::string& file,
      const Compression compression,
      const std::vector<std::string>& skip_lines_containing_any_of = {}) {
    std::vector<std::string> lines;
    if (compression == Compression::kGZip) {
      // gzip compressed
      std::ifstream in_stream(file, std::ios_base::in | std::ios_base::binary);
      boost::iostreams::filtering_streambuf<boost::iostreams::input> in_buf;
      in_buf.push(boost::iostreams::gzip_decompressor());
      in_buf.push(in_stream);
      std::istream in_stream_gunzip(&in_buf);
      std::string line;
      while (std::getline(in_stream_gunzip, line)) {
        if (!lineContainsAnyOf(line, skip_lines_containing_any_of)) {
          lines.push_back(line);
        }
      }
      in_stream.close();
    } else {
      // zip compressed, or uncompressed
      boost::filesystem::path path_to_read(file);
      boost::filesystem::path path_to_remove;
      // delete any active temp path on exit
      ScopeGuard remove_temp_path = [&] {
        if (compression == Compression::kZip &&
            boost::filesystem::exists(path_to_remove)) {
          boost::filesystem::remove_all(path_to_remove);
        }
      };
      if (compression == Compression::kZip) {
        // generate name of temp dir of the form /tmp/xxxx-xxxx-xxxx-xxxx
        auto const temp_path =
            boost::filesystem::temp_directory_path() / boost::filesystem::unique_path();
        // absolute path to zipped file
        auto const abs_file =
            boost::filesystem::canonical(boost::filesystem::path(file)).string();
        // absolute path to assumed unzipped file (remove .zip suffix)
        path_to_read = temp_path / boost::filesystem::path(file).stem();
        // absolute path to what to remove
        path_to_remove = temp_path;
        // create the temp dir
        boost::filesystem::create_directories(temp_path);
        // do the unzip
        boost::process::system("unzip " + abs_file,
                               boost::process::start_dir(temp_path),
                               boost::process::std_out > boost::process::null,
                               boost::process::std_err > boost::process::null);
      }
      // read the file (original uncompressed, or the unzipped file in the temp dir)
      std::ifstream in_stream(path_to_read.string(), std::ios_base::in);
      std::string line;
      while (std::getline(in_stream, line)) {
        if (!lineContainsAnyOf(line, skip_lines_containing_any_of)) {
          lines.push_back(line);
        }
      }
      in_stream.close();
    }
    return lines;
  }

  void compareLines(const std::vector<std::string>& exported_lines,
                    const std::vector<std::string>& reference_lines,
                    const bool ignore_trailing_comma_diff) {
    ASSERT_NE(exported_lines.size(), 0U);
    ASSERT_NE(reference_lines.size(), 0U);
    ASSERT_EQ(exported_lines.size(), reference_lines.size());
    for (uint32_t i = 0; i < exported_lines.size(); i++) {
      auto const& exported_line = exported_lines[i];
      auto const& reference_line = reference_lines[i];
      // lines from a GeoJSON may differ by trailing comma if the non-deterministic
      // query export row order was different from that of the reference file, as
      // the last data line in the export will not have a trailing comma, so that
      // comma will move after sort even though there are no other differences
      if (ignore_trailing_comma_diff &&
          exported_line.size() == reference_line.size() + 1) {
        ASSERT_EQ(exported_line.substr(0, reference_line.size()), reference_line);
        ASSERT_EQ(exported_line[exported_line.size() - 1], ',');
      } else if (ignore_trailing_comma_diff &&
                 reference_line.size() == exported_line.size() + 1) {
        ASSERT_EQ(exported_line, reference_line.substr(0, exported_line.size()));
        ASSERT_EQ(reference_line[reference_line.size() - 1], ',');
      } else {
        ASSERT_EQ(exported_line, reference_line);
      }
    }
  }

  bool lineContainsAnyOf(const std::string& line,
                         const std::vector<std::string>& tokens) {
    for (auto const& token : tokens) {
      if (line.find(token) != std::string::npos) {
        return true;
      }
    }
    return false;
  }
};

#define RUN_TEST_ON_ALL_GEO_TYPES()        \
  for (const char* geo_type : GEO_TYPES) { \
    run_test(std::string(geo_type));       \
  }

TEST_F(ExportTest, Default) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_csv_" + geo_type + ".csv";
    ASSERT_NO_THROW(doExport(exp_file, "", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kNone));
    doImportAgainAndCompare(exp_file, "", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, InvalidFileType) {
  doCreateAndImport();
  std::string geo_type = "point";
  std::string exp_file = "query_export_test_csv_" + geo_type + ".csv";
  EXPECT_THROW(doExport(exp_file, "Fred", "", geo_type, WITH_ARRAYS, DEFAULT_SRID),
               TDBException);
}

TEST_F(ExportTest, InvalidCompressionType) {
  doCreateAndImport();
  std::string geo_type = "point";
  std::string exp_file = "query_export_test_csv_" + geo_type + ".csv";
  EXPECT_THROW(doExport(exp_file, "", "Fred", geo_type, WITH_ARRAYS, DEFAULT_SRID),
               TDBException);
}

TEST_F(ExportTest, CSV) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_csv_" + geo_type + ".csv";
    ASSERT_NO_THROW(doExport(exp_file, "CSV", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kNone));
    doImportAgainAndCompare(exp_file, "CSV", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, CSV_Overwrite) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_csv_" + geo_type + ".csv";
    ASSERT_NO_THROW(doExport(exp_file, "CSV", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doExport(exp_file, "CSV", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, CSV_InvalidName) {
  doCreateAndImport();
  std::string geo_type = "point";
  std::string exp_file = "query_export_test_csv_" + geo_type + ".jpg";
  EXPECT_THROW(doExport(exp_file, "CSV", "", geo_type, WITH_ARRAYS, DEFAULT_SRID),
               TDBException);
}

TEST_F(ExportTest, DISABLED_CSV_Zip) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string req_file = "query_export_test_csv_" + geo_type + ".csv";
    std::string exp_file = req_file + ".zip";
    ASSERT_NO_THROW(
        doExport(req_file, "CSV", "Zip", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kZip));
    doImportAgainAndCompare(exp_file, "CSV", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, CSV_GZip) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string req_file = "query_export_test_csv_" + geo_type + ".csv";
    std::string exp_file = req_file + ".gz";
    ASSERT_NO_THROW(
        doExport(req_file, "CSV", "GZip", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kGZip));
    doImportAgainAndCompare(exp_file, "CSV", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, CSV_Nulls) {
  ASSERT_NO_THROW(doTestNulls("query_export_test_csv_nulls.csv", "CSV", "*"));
}

TEST_F(ExportTest, GeoJSON) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_geojson_" + geo_type + ".geojson";
    ASSERT_NO_THROW(
        doExport(exp_file, "GeoJSON", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kNone));
    doImportAgainAndCompare(exp_file, "GeoJSON", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, GeoJSON_Overwrite) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_geojson_" + geo_type + ".geojson";
    ASSERT_NO_THROW(
        doExport(exp_file, "GeoJSON", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(
        doExport(exp_file, "GeoJSON", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, GeoJSON_InvalidName) {
  doCreateAndImport();
  std::string geo_type = "point";
  std::string exp_file = "query_export_test_geojson_" + geo_type + ".jpg";
  EXPECT_THROW(doExport(exp_file, "GeoJSON", "", geo_type, WITH_ARRAYS, DEFAULT_SRID),
               TDBException);
}

TEST_F(ExportTest, GeoJSON_Invalid_SRID) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_geojson_" + geo_type + ".geojson";
    EXPECT_THROW(doExport(exp_file, "GeoJSON", "", geo_type, WITH_ARRAYS, INVALID_SRID),
                 TDBException);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, GeoJSON_GZip) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string req_file = "query_export_test_geojson_" + geo_type + ".geojson";
    std::string exp_file = req_file + ".gz";
    ASSERT_NO_THROW(
        doExport(req_file, "GeoJSON", "GZip", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kGZip));
    doImportAgainAndCompare(exp_file, "GeoJSON", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, DISABLED_GeoJSON_Zip) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string req_file = "query_export_test_geojson_" + geo_type + ".geojson";
    std::string exp_file = req_file + ".zip";
    ASSERT_NO_THROW(
        doExport(req_file, "GeoJSON", "Zip", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kZip));
    doImportAgainAndCompare(exp_file, "GeoJSON", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, GeoJSON_Nulls) {
  ASSERT_NO_THROW(
      doTestNulls("query_export_test_geojson_nulls_point.geojson", "GeoJSON", "a"));
  ASSERT_NO_THROW(
      doTestNulls("query_export_test_geojson_nulls_linestring.geojson", "GeoJSON", "b"));
  ASSERT_NO_THROW(
      doTestNulls("query_export_test_geojson_nulls_polygon.geojson", "GeoJSON", "c"));
  ASSERT_NO_THROW(doTestNulls(
      "query_export_test_geojson_nulls_multipolygon.geojson", "GeoJSON", "d"));
}

TEST_F(ExportTest, GeoJSONL_GeoJSON) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_geojsonl_" + geo_type + ".geojson";
    ASSERT_NO_THROW(
        doExport(exp_file, "GeoJSONL", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kNone));
    doImportAgainAndCompare(exp_file, "GeoJSONL", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, GeoJSONL_Json) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_geojsonl_" + geo_type + ".json";
    ASSERT_NO_THROW(
        doExport(exp_file, "GeoJSONL", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kNone));
    doImportAgainAndCompare(exp_file, "GeoJSONL", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, GeoJSONL_Overwrite) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_geojsonl_" + geo_type + ".geojson";
    ASSERT_NO_THROW(
        doExport(exp_file, "GeoJSONL", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(
        doExport(exp_file, "GeoJSONL", "", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, GeoJSONL_InvalidName) {
  doCreateAndImport();
  std::string geo_type = "point";
  std::string exp_file = "query_export_test_geojsonl_" + geo_type + ".jpg";
  EXPECT_THROW(doExport(exp_file, "GeoJSONL", "", geo_type, WITH_ARRAYS, DEFAULT_SRID),
               TDBException);
}

TEST_F(ExportTest, GeoJSONL_Invalid_SRID) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_geojsonl_" + geo_type + ".geojson";
    EXPECT_THROW(doExport(exp_file, "GeoJSONL", "", geo_type, WITH_ARRAYS, INVALID_SRID),
                 TDBException);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, GeoJSONL_GZip) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string req_file = "query_export_test_geojsonl_" + geo_type + ".geojson";
    std::string exp_file = req_file + ".gz";
    ASSERT_NO_THROW(
        doExport(req_file, "GeoJSONL", "GZip", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kGZip));
    doImportAgainAndCompare(exp_file, "GeoJSONL", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, DISABLED_GeoJSONL_Zip) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string req_file = "query_export_test_geojsonl_" + geo_type + ".geojson";
    std::string exp_file = req_file + ".zip";
    ASSERT_NO_THROW(
        doExport(req_file, "GeoJSONL", "Zip", geo_type, WITH_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(doCompareText(exp_file, Compression::kZip));
    doImportAgainAndCompare(exp_file, "GeoJSONL", geo_type, WITH_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, GeoJSONL_Nulls) {
  ASSERT_NO_THROW(
      doTestNulls("query_export_test_geojsonl_nulls_point.geojson", "GeoJSONL", "a"));
  ASSERT_NO_THROW(doTestNulls(
      "query_export_test_geojsonl_nulls_linestring.geojson", "GeoJSONL", "b"));
  ASSERT_NO_THROW(
      doTestNulls("query_export_test_geojsonl_nulls_polygon.geojson", "GeoJSONL", "c"));
  ASSERT_NO_THROW(doTestNulls(
      "query_export_test_geojsonl_nulls_multipolygon.geojson", "GeoJSONL", "d"));
}

TEST_F(ExportTest, Shapefile) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string shp_file = "query_export_test_shapefile_" + geo_type + ".shp";
    std::string shx_file = "query_export_test_shapefile_" + geo_type + ".shx";
    std::string prj_file = "query_export_test_shapefile_" + geo_type + ".prj";
    std::string dbf_file = "query_export_test_shapefile_" + geo_type + ".dbf";
    ASSERT_NO_THROW(
        doExport(shp_file, "Shapefile", "", geo_type, NO_ARRAYS, DEFAULT_SRID));
    doImportAgainAndCompare(shp_file, "Shapefile", geo_type, NO_ARRAYS);
    removeExportedFile(shp_file);
    removeExportedFile(shx_file);
    removeExportedFile(prj_file);
    removeExportedFile(dbf_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, Shapefile_Zip) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string shp_file = "query_export_test_shapefile_" + geo_type + ".shp";
    std::string shp_zip_file = "query_export_test_shapefile_" + geo_type + ".shp.zip";
    ASSERT_NO_THROW(
        doExport(shp_file, "Shapefile", "Zip", geo_type, NO_ARRAYS, DEFAULT_SRID));
    doImportAgainAndCompare(shp_zip_file, "Shapefile", geo_type, NO_ARRAYS);
    removeExportedFile(shp_zip_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, Shapefile_Overwrite) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string shp_file = "query_export_test_shapefile_" + geo_type + ".shp";
    std::string shx_file = "query_export_test_shapefile_" + geo_type + ".shx";
    std::string prj_file = "query_export_test_shapefile_" + geo_type + ".prj";
    std::string dbf_file = "query_export_test_shapefile_" + geo_type + ".dbf";
    ASSERT_NO_THROW(
        doExport(shp_file, "Shapefile", "", geo_type, NO_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(
        doExport(shp_file, "Shapefile", "", geo_type, NO_ARRAYS, DEFAULT_SRID));
    removeExportedFile(shp_file);
    removeExportedFile(shx_file);
    removeExportedFile(prj_file);
    removeExportedFile(dbf_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, Shapefile_InvalidName) {
  doCreateAndImport();
  std::string geo_type = "point";
  std::string shp_file = "query_export_test_shapefile_" + geo_type + ".jpg";
  EXPECT_THROW(doExport(shp_file, "Shapefile", "", geo_type, NO_ARRAYS, DEFAULT_SRID),
               TDBException);
}

TEST_F(ExportTest, Shapefile_Invalid_SRID) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string shp_file = "query_export_test_shapefile_" + geo_type + ".shp";
    EXPECT_THROW(doExport(shp_file, "Shapefile", "", geo_type, NO_ARRAYS, INVALID_SRID),
                 TDBException);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, Shapefile_RejectArrayColumns) {
  doCreateAndImport();
  std::string geo_type = "point";
  std::string shp_file = "query_export_test_shapefile_" + geo_type + ".shp";
  EXPECT_THROW(doExport(shp_file, "Shapefile", "", geo_type, WITH_ARRAYS, DEFAULT_SRID),
               TDBException);
}

TEST_F(ExportTest, Shapefile_GZip_Unimplemented) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string shp_file = "query_export_test_shapefile_" + geo_type + ".shp";
    EXPECT_THROW(
        doExport(shp_file, "Shapefile", "GZip", geo_type, NO_ARRAYS, DEFAULT_SRID),
        TDBException);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, FlatGeobuf) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_fgb_" + geo_type + ".fgb";
    ASSERT_NO_THROW(
        doExport(exp_file, "FlatGeobuf", "", geo_type, NO_ARRAYS, DEFAULT_SRID));
    doImportAgainAndCompare(exp_file, "FlatGeobuf", geo_type, NO_ARRAYS);
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, FlatGeobuf_Overwrite) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_fgb_" + geo_type + ".fgb";
    ASSERT_NO_THROW(
        doExport(exp_file, "FlatGeobuf", "", geo_type, NO_ARRAYS, DEFAULT_SRID));
    ASSERT_NO_THROW(
        doExport(exp_file, "FlatGeobuf", "", geo_type, NO_ARRAYS, DEFAULT_SRID));
    removeExportedFile(exp_file);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, FlatGeobuf_InvalidName) {
  doCreateAndImport();
  std::string geo_type = "point";
  std::string exp_file = "query_export_test_fgb_" + geo_type + ".jpg";
  EXPECT_THROW(doExport(exp_file, "FlatGeobuf", "", geo_type, NO_ARRAYS, DEFAULT_SRID),
               TDBException);
}

TEST_F(ExportTest, FlatGeobuf_Invalid_SRID) {
  doCreateAndImport();
  auto run_test = [&](const std::string& geo_type) {
    std::string exp_file = "query_export_test_geojsonl_" + geo_type + ".fgb";
    EXPECT_THROW(doExport(exp_file, "FlatGeobuf", "", geo_type, NO_ARRAYS, INVALID_SRID),
                 TDBException);
  };
  RUN_TEST_ON_ALL_GEO_TYPES();
}

TEST_F(ExportTest, Array_Null_Handling_Default) {
  EXPECT_THROW(doTestArrayNullHandling(
                   "query_export_test_array_null_handling_default.geojson", ""),
               TDBException);
}

TEST_F(ExportTest, Array_Null_Handling_Raw) {
  ASSERT_NO_THROW(
      doTestArrayNullHandling("query_export_test_array_null_handling_raw.geojson",
                              ", array_null_handling='raw'"));
}

TEST_F(ExportTest, Array_Null_Handling_Zero) {
  ASSERT_NO_THROW(
      doTestArrayNullHandling("query_export_test_array_null_handling_zero.geojson",
                              ", array_null_handling='zero'"));
}

TEST_F(ExportTest, Array_Null_Handling_NullField) {
  ASSERT_NO_THROW(
      doTestArrayNullHandling("query_export_test_array_null_handling_nullfield.geojson",
                              ", array_null_handling='nullfield'"));
}

class TemporalColumnExportTest : public DBHandlerTestFixture,
                                 public ::testing::WithParamInterface<bool> {
 protected:
  static void SetupTestSuite() {
    orig_g_export_timestamps_in_iso_format_ = g_export_timestamps_in_iso_format;
  }

  static void TearDownTestSuite() {
    g_export_timestamps_in_iso_format = orig_g_export_timestamps_in_iso_format_;
  }

  void SetUp() override {
    g_export_timestamps_in_iso_format = GetParam();

    DBHandlerTestFixture::SetUp();
    remove_all_files_from_export();
    sql("DROP TABLE IF EXISTS test_table;");
    sql("CREATE TABLE test_table (index INTEGER, time_col TIME, date_col DATE, "
        "timestamp_0_col TIMESTAMP(0), timestamp_3_col TIMESTAMP(3), timestamp_6_col "
        "TIMESTAMP(6), timestamp_9_col TIMESTAMP(9), time_arr_col TIME[], "
        "date_arr_col DATE[], timestamp_9_arr_col TIMESTAMP(9)[]);");
    sql("INSERT INTO test_table VALUES (0, '00:00:00', '1000-01-01', "
        "'1000-01-01T00:00:00Z', '1000-01-01T00:00:00.000Z', "
        "'1000-01-01T00:00:00.000000Z', '1677-09-21T00:12:43.145224193Z',"
        "{'00:00:00'}, {'1000-01-01'}, {'1677-09-21T00:12:43.145224193Z'});");
    sql("INSERT INTO test_table VALUES (1, '00:50:00', '1900-06-06', "
        "'1900-06-06T01:50:50Z', '1900-06-06T01:50:50.123Z', "
        "'1900-06-06T01:50:50.123456Z', '1900-06-06T01:50:50.123456789Z',"
        "{'00:50:00'}, {'1900-06-06'}, {'1900-06-06T01:50:50.123456789Z'});");
    sql("INSERT INTO test_table VALUES (2, '12:00:00', '1970-01-01', "
        "'1970-01-01T00:00:00Z', '1970-01-01T00:00:00.000Z', "
        "'1970-01-01T00:00:00.000000Z', '1970-01-01T00:00:00.000000000Z',"
        "{'12:00:00', '12:30:00'}, {'1000-01-01', '2000-01-01'}, "
        "{'1677-09-21T00:12:43.145224193Z', '1800-01-01T00:12:43.145224193Z'});");
    sql("INSERT INTO test_table VALUES (3, '00:00:50', '2022-06-06', "
        "'2022-06-06T00:00:50Z', '2022-06-06T00:00:50.123Z', "
        "'2022-06-06T00:00:50.123456Z', '2022-06-06T00:00:50.123456789Z',"
        "{'00:00:50'}, {'2022-06-06'}, {'2022-06-06T00:00:50.123456789Z'});");
    sql("INSERT INTO test_table VALUES (4, '23:59:59', '9999-12-31', "
        "'2900-12-31T23:59:59Z', '2900-12-31T23:59:59.999Z', "
        "'2900-12-31T23:59:59.999999Z', '2262-04-11T23:47:16.854775807Z',"
        "{'23:59:59'}, {'9999-12-31'}, {'2262-04-11T23:47:16.854775807Z'});");
  }

  void TearDown() override {
    sql("DROP TABLE IF EXISTS test_table;");
    remove_all_files_from_export();
    DBHandlerTestFixture::TearDown();
  }

  void assertExpectedFileContent(const std::string& file_name,
                                 const std::vector<std::string>& rows) {
    auto file_path = BASE_PATH "/" + shared::kDefaultExportDirName + "/" +
                     getDbHandlerAndSessionId().second + "/" + file_name;
    ASSERT_TRUE(boost::filesystem::exists(file_path));
    std::ifstream file{file_path};
    ASSERT_TRUE(file.is_open());
    std::string line;
    size_t line_index{};
    while (std::getline(file, line)) {
      ASSERT_LT(line_index, rows.size());
      EXPECT_EQ(reformatLineIfNeeded(rows[line_index]), line)
          << "At line: " << line_index;
      line_index++;
    }
  }

  std::string reformatLineIfNeeded(const std::string& line) {
    if (g_export_timestamps_in_iso_format) {
      return line;
    }

    std::string result{line};
    std::replace(result.begin(), result.end(), 'T', ' ');
    result.erase(std::remove(result.begin(), result.end(), 'Z'), result.end());
    return result;
  }

  static inline bool orig_g_export_timestamps_in_iso_format_;
};

TEST_P(TemporalColumnExportTest, Quoted) {
  sql("COPY (SELECT * FROM test_table ORDER BY index) TO 'temporal_columns_quoted.csv' "
      "WITH(header='false');");
  assertExpectedFileContent(
      "temporal_columns_quoted.csv",
      {"\"0\",\"00:00:00\",\"1000-01-01\",\"1000-01-01T00:00:00Z\",\"1000-01-01T00:00:00."
       "000Z\",\"1000-01-01T00:00:00.000000Z\",\"1677-09-21T00:12:43.145224193Z\","
       "\"{00:00:00}\",\"{1000-01-01}\",\"{1677-09-21T00:12:43.145224193Z}\"",
       "\"1\",\"00:50:00\",\"1900-06-06\",\"1900-06-06T01:50:50Z\",\"1900-06-06T01:50:50."
       "123Z\",\"1900-06-06T01:50:50.123456Z\",\"1900-06-06T01:50:50.123456789Z\","
       "\"{00:50:00}\",\"{1900-06-06}\",\"{1900-06-06T01:50:50.123456789Z}\"",
       "\"2\",\"12:00:00\",\"1970-01-01\",\"1970-01-01T00:00:00Z\",\"1970-01-01T00:00:00."
       "000Z\",\"1970-01-01T00:00:00.000000Z\",\"1970-01-01T00:00:00.000000000Z\","
       "\"{12:00:00 | 12:30:00}\",\"{1000-01-01 | 2000-01-01}\","
       "\"{1677-09-21T00:12:43.145224193Z | 1800-01-01T00:12:43.145224193Z}\"",
       "\"3\",\"00:00:50\",\"2022-06-06\",\"2022-06-06T00:00:50Z\",\"2022-06-06T00:00:50."
       "123Z\",\"2022-06-06T00:00:50.123456Z\",\"2022-06-06T00:00:50.123456789Z\","
       "\"{00:00:50}\",\"{2022-06-06}\",\"{2022-06-06T00:00:50.123456789Z}\"",
       "\"4\",\"23:59:59\",\"9999-12-31\",\"2900-12-31T23:59:59Z\",\"2900-12-31T23:59:59."
       "999Z\",\"2900-12-31T23:59:59.999999Z\",\"2262-04-11T23:47:16.854775807Z\","
       "\"{23:59:59}\",\"{9999-12-31}\",\"{2262-04-11T23:47:16.854775807Z}\""});
}

TEST_P(TemporalColumnExportTest, Unquoted) {
  sql("COPY (SELECT * FROM test_table ORDER BY index) TO 'temporal_columns_unquoted.csv' "
      "WITH (quoted='false', header='false');");
  assertExpectedFileContent(
      "temporal_columns_unquoted.csv",
      {"0,00:00:00,1000-01-01,1000-01-01T00:00:00Z,1000-01-01T00:00:00."
       "000Z,1000-01-01T00:00:00.000000Z,1677-09-21T00:12:43.145224193Z,"
       "{00:00:00},{1000-01-01},{1677-09-21T00:12:43.145224193Z}",
       "1,00:50:00,1900-06-06,1900-06-06T01:50:50Z,1900-06-06T01:50:50."
       "123Z,1900-06-06T01:50:50.123456Z,1900-06-06T01:50:50.123456789Z,"
       "{00:50:00},{1900-06-06},{1900-06-06T01:50:50.123456789Z}",
       "2,12:00:00,1970-01-01,1970-01-01T00:00:00Z,1970-01-01T00:00:00."
       "000Z,1970-01-01T00:00:00.000000Z,1970-01-01T00:00:00.000000000Z,"
       "{12:00:00 | 12:30:00},{1000-01-01 | 2000-01-01},"
       "{1677-09-21T00:12:43.145224193Z | 1800-01-01T00:12:43.145224193Z}",
       "3,00:00:50,2022-06-06,2022-06-06T00:00:50Z,2022-06-06T00:00:50."
       "123Z,2022-06-06T00:00:50.123456Z,2022-06-06T00:00:50.123456789Z,"
       "{00:00:50},{2022-06-06},{2022-06-06T00:00:50.123456789Z}",
       "4,23:59:59,9999-12-31,2900-12-31T23:59:59Z,2900-12-31T23:59:59."
       "999Z,2900-12-31T23:59:59.999999Z,2262-04-11T23:47:16.854775807Z,"
       "{23:59:59},{9999-12-31},{2262-04-11T23:47:16.854775807Z}"});
}

INSTANTIATE_TEST_SUITE_P(TemporalColumnExportTest,
                         TemporalColumnExportTest,
                         ::testing::Values(true, false),
                         [](const auto& param_info) {
                           return param_info.param ? "IsoTimestampFormat"
                                                   : "NonIsoTimestampFormat";
                         });

//
// Raster Tests
//

class BasicRasterImporterTest : public DBHandlerTestFixture,
                                public ::testing::WithParamInterface<bool> {
 public:
  static void TearDownTestSuite() {
    DBHandlerTestFixture::TearDownTestSuite();
    g_enable_legacy_raster_import = false;
  }

 protected:
  void SetUp() override {
    g_enable_legacy_raster_import = GetParam();
    DBHandlerTestFixture::SetUp();
    sql("DROP TABLE IF EXISTS import_test_table;");
  }

  void TearDown() override {
    sql("DROP TABLE IF EXISTS import_test_table;");
    DBHandlerTestFixture::TearDown();
  }
};

INSTANTIATE_TEST_SUITE_P(BasicRasterImporterTest,
                         BasicRasterImporterTest,
                         ::testing::Values(true, false),
                         [](const auto& param_info) {
                           return std::to_string(param_info.param);
                         });

TEST_P(BasicRasterImporterTest, HDF5Image) {
  auto hdf5_filename =
      boost::filesystem::canonical(
          "../../Tests/Import/datafiles/raster/Q2012034.L3m_DAY_SCI_V5.0_SSS_1deg.hdf5")
          .string();
  sql("CREATE table import_test_table (raster_x smallint, raster_y smallint, band_1_1 "
      "float);");
  sql("COPY import_test_table FROM '" + hdf5_filename +
      "' WITH (source_type='raster_file', raster_import_bands='band_1_1', threads=1);");

  sqlAndCompareResult("SELECT COUNT(*) FROM import_test_table;", {{i(64800)}});
}

TEST_P(BasicRasterImporterTest, HDF5ImageDefaultThreads) {
  auto hdf5_filename =
      boost::filesystem::canonical(
          "../../Tests/Import/datafiles/raster/Q2012034.L3m_DAY_SCI_V5.0_SSS_1deg.hdf5")
          .string();
  sql("CREATE table import_test_table (raster_x smallint, raster_y smallint, band_1_1 "
      "float);");
  sql("COPY import_test_table FROM '" + hdf5_filename +
      "' WITH (source_type='raster_file', raster_import_bands='band_1_1');");

  sqlAndCompareResult("SELECT COUNT(*) FROM import_test_table;", {{i(64800)}});
}

TEST_P(BasicRasterImporterTest, HDF5ImageMultiThreaded) {
  if (!GetParam()) {
    GTEST_SKIP() << "FSI Raster import is currently single-threaded";
  }
  auto hdf5_filename =
      boost::filesystem::canonical(
          "../../Tests/Import/datafiles/raster/Q2012034.L3m_DAY_SCI_V5.0_SSS_1deg.hdf5")
          .string();
  // NOTE: A partial exception is checked for below due to the exception
  // arising from DBHandler, which is not typical in most cases of COPY FROM,
  // however, raster import is unique.
  sql("CREATE table import_test_table (raster_x smallint, raster_y smallint, band_1_1 "
      "float);");
  queryAndAssertPartialException(
      "COPY import_test_table FROM '" + hdf5_filename +
          "' WITH (source_type='raster_file', raster_import_bands='band_1_1', "
          "threads=32);",
      "GDAL driver HDF5Image "
      "requires use of HDF5 library which is incompatible with multithreading.");
}

#define DEBUG_RASTER_TESTS 0

static constexpr const char* kPNG = "beach.png";
// Allow sub-meter differences from GDAL/PROJ datum operation selection.
static constexpr double kGeographicProjectionTolerance = 3e-6;
static constexpr const char* kGeoTIFF = "USGS_1m_x30y441_OH_Columbus_2019_small.tif";
static constexpr const char* kGeoTIFFLastPixelNull =
    "USGS_1m_x30y441_OH_Columbus_2019_small_last_pixel_null.tif";
static constexpr const char* kGeoTIFFTruncated =
    "USGS_1m_x30y441_OH_Columbus_2019_small_truncated.tif";
static constexpr const char* kGeoTIFFDir = "geotif/";
static constexpr const char* kGRIB = "hrrr.t00z.wrfsubhf00_small.grib2";
static constexpr const char* kZARRArchive = "small.zarr.tgz";
static constexpr const char* kZARRFile = "small.zarr";
static constexpr const char* kS1B = "s1b_small.tiff";
static constexpr const char* kS2A =
    "S2A_MSIL1C_20231118T190701_N0509_R013_T10SEG_20231118T220618.SAFE.zip";
static constexpr const char* kSimpleSizesDir = "SimpleSizes/";

// RasterImporter Class Tests

class RasterImporterTest : public DBHandlerTestFixture {
 protected:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    raster_importer_.reset(new import_export::RasterImporter());
  }

  void TearDown() override { DBHandlerTestFixture::TearDown(); }

  void deletePropertiesFile() {
    auto properties_file_name =
        boost::filesystem::canonical("../../Tests/Import/datafiles/raster/" +
                                     std::string(kZARRArchive) + ".properties")
            .string();
    if (boost::filesystem::exists(properties_file_name)) {
      boost::filesystem::remove(properties_file_name);
    }
  }

  void doDetect(const std::string& file_name,
                const std::string& import_bands,
                const std::string& import_dimensions,
                const import_export::RasterImporter::PointType point_type,
                const import_export::RasterImporter::PointTransform point_transform) {
    // get absolute filename
    auto abs_file_name = get_raster_dir() + file_name;

    // special case ZARR
    if (file_name == kZARRArchive) {
      abs_file_name = "/vsitar/" + abs_file_name + "/" + kZARRFile;
    }

    // run a detect
    raster_importer_->detect(abs_file_name,
                             import_bands,
                             import_dimensions,
                             point_type,
                             point_transform,
                             true,
                             {});

#if DEBUG_RASTER_TESTS
    auto const& band_names_and_sql_types = raster_importer_->getBandNamesAndSQLTypes();
    std::cout << "Found " << band_names_and_sql_types.size() << " bands" << std::endl;
    for (auto const [band_name, sql_type] : band_names_and_sql_types) {
      std::cout << "  " << band_name << " (" << to_string(sql_type) << ")" << std::endl;
    }
#endif
  }

  void doImport(const int max_threads) {
    size_t max_threads_in = max_threads;
    raster_importer_->import(max_threads_in, false);
    CHECK_EQ(static_cast<size_t>(max_threads), max_threads_in);
  }

  static constexpr float kFloatEpsilon = 1.0E-3;
  static constexpr double kDoubleEpsilon = 1.0E-6;

  void runDetectTest(const std::string& file_name,
                     const std::string& import_bands,
                     const std::string& import_dimensions,
                     const import_export::RasterImporter::NamesAndSQLTypes&
                         expected_band_names_and_sql_types,
                     const int expected_width,
                     const int expected_height) {
    // detect phase
    doDetect(file_name,
             import_bands,
             import_dimensions,
             import_export::RasterImporter::PointType::kNone,
             import_export::RasterImporter::PointTransform::kNone);

    // check band names?
    if (expected_band_names_and_sql_types.size()) {
      auto const& band_names_and_sql_types = raster_importer_->getBandNamesAndSQLTypes();
      EXPECT_EQ(band_names_and_sql_types, expected_band_names_and_sql_types);
    }

    // check dimensions
    auto const w = raster_importer_->getBandsWidth();
    auto const h = raster_importer_->getBandsHeight();
    EXPECT_EQ(expected_width, w);
    EXPECT_EQ(expected_height, h);
  }

  void runProjectionTest(
      const std::string& file_name,
      const import_export::RasterImporter::PointType point_type,
      const import_export::RasterImporter::PointTransform point_transform,
      const int pixel_x,
      const int pixel_y,
      const double expected_proj_x,
      const double expected_proj_y,
      const double tolerance = kDoubleEpsilon) {
    // detect phase
    doDetect(file_name, "", "", point_type, point_transform);

    // import phase
    static constexpr int max_threads{1};
    doImport(max_threads);

    // get projected scan-line positions
    auto const coords = raster_importer_->getProjectedPixelCoords(0u, pixel_y);

    // get for this pixel
    auto const [x, y] = coords[pixel_x];

#if DEBUG_RASTER_TESTS
    std::cout << "Pixel (" << pixel_x << ", " << pixel_y << ") projects to (" << x << ", "
              << y << ")" << std::endl;
#endif

    // check projection
    EXPECT_NEAR(x, expected_proj_x, tolerance);
    EXPECT_NEAR(y, expected_proj_y, tolerance);
  }

  void runValueTest(const std::string& file_name,
                    const std::string& single_band_name,
                    const int pixel_x,
                    const int pixel_y,
                    const SQLTypes value_type,
                    const double value) {
    // detect phase
    doDetect(file_name,
             single_band_name,
             "",
             import_export::RasterImporter::PointType::kNone,
             import_export::RasterImporter::PointTransform::kNone);

    // validate band name and type
    auto const band_names_and_sql_types = raster_importer_->getBandNamesAndSQLTypes();
    EXPECT_EQ(band_names_and_sql_types.size(), 1u);
    auto const& [band_name, sql_type] = band_names_and_sql_types[0];
    EXPECT_EQ(band_name, single_band_name);
    EXPECT_EQ(sql_type, value_type);

    // get dimensions
    auto const width = raster_importer_->getBandsWidth();
    auto const height = raster_importer_->getBandsHeight();

    // avoid overflow
    CHECK_LT(pixel_x, width);
    CHECK_LT(pixel_y, height);

    // import phase
    static constexpr int max_threads{1};
    doImport(max_threads);

    // get a scanline
    std::vector<std::byte> raw_bytes(width * sizeof(double));
    static constexpr uint32_t thread_idx{0u};
    static constexpr uint32_t band_idx{0u};
    static constexpr uint32_t num_rows{1u};
    raster_importer_->getRawPixels(
        thread_idx, band_idx, pixel_y, num_rows, value_type, raw_bytes);

    // extract the pixel and check the value
    switch (value_type) {
      case kSMALLINT: {
        auto const* values = reinterpret_cast<const int16_t*>(raw_bytes.data());
#if DEBUG_RASTER_TESTS
        std::cout << "Band Pixel Value is " << values[pixel_x] << std::endl;
#endif
        EXPECT_EQ(values[pixel_x], static_cast<int16_t>(value));
      } break;
      case kFLOAT: {
        auto const* values = reinterpret_cast<const float*>(raw_bytes.data());
#if DEBUG_RASTER_TESTS
        std::cout << "Band Pixel Value is " << values[pixel_x] << std::endl;
#endif
        EXPECT_NEAR(values[pixel_x], value, kFloatEpsilon);
      } break;
      case kDOUBLE: {
        auto const* values = reinterpret_cast<const double*>(raw_bytes.data());
#if DEBUG_RASTER_TESTS
        std::cout << "Band Pixel Value is " << values[pixel_x] << std::endl;
#endif
        EXPECT_NEAR(values[pixel_x], value, kDoubleEpsilon);
      } break;
      default:
        CHECK(false);
    }
  }

  void runEnumsTest(const std::string& file_name,
                    const import_export::RasterImporter::PointType point_type,
                    const import_export::RasterImporter::PointTransform point_transform) {
    doDetect(file_name, "", "", point_type, point_transform);
  }

  using TY = import_export::RasterImporter::PointType;
  using TR = import_export::RasterImporter::PointTransform;

 private:
  std::unique_ptr<import_export::RasterImporter> raster_importer_;
};

TEST_F(RasterImporterTest, PNGDetectTest) {
  ASSERT_NO_THROW(runDetectTest(
      kPNG,
      "",
      "",
      {{"band_1_1", kSMALLINT}, {"band_1_2", kSMALLINT}, {"band_1_3", kSMALLINT}},
      320,
      225));
}

TEST_F(RasterImporterTest, GeoTIFFDetectTest) {
  ASSERT_NO_THROW(runDetectTest(kGeoTIFF, "", "", {{"band_1_1", kFLOAT}}, 200, 200));
}

TEST_F(RasterImporterTest, GRIB2DetectTest) {
  ASSERT_NO_THROW(
      runDetectTest(kGRIB,
                    "Maximum___Composite_radar_reflectivity__dB_,Echo_Top__m_",
                    "",
                    {{"Maximum___Composite_radar_reflectivity__dB_", kDOUBLE},
                     {"Echo_Top__m_", kDOUBLE}},
                    20,
                    20));
}

TEST_F(RasterImporterTest, DISABLED_ZARRDetectTest) {
  ASSERT_NO_THROW(runDetectTest(
      kZARRArchive, "", "1799x1", {{"projection_x_coordinate", kDOUBLE}}, 1799, 1));
  deletePropertiesFile();
}

TEST_F(RasterImporterTest, DISABLED_ZARRDetectFailTest) {
  EXPECT_THROW(runDetectTest(kZARRArchive, "", "", {}, 0, 0), std::runtime_error);
  deletePropertiesFile();
}

TEST_F(RasterImporterTest, PNGProjectionTest) {
  ASSERT_NO_THROW(runProjectionTest(kPNG, TY::kNone, TR::kNone, 100, 100, 100.0, 100.0));
}

TEST_F(RasterImporterTest, GeoTIFFProjectionTest) {
  ASSERT_NO_THROW(runProjectionTest(kGeoTIFF,
                                    TY::kDouble,
                                    TR::kWorld,
                                    100,
                                    100,
                                    -83.223951477975234,
                                    39.817841877096328,
                                    kGeographicProjectionTolerance));
}

TEST_F(RasterImporterTest, S1BProjectionTest) {
  ASSERT_NO_THROW(runProjectionTest(
      kS1B, TY::kDouble, TR::kWorld, 100, 100, 45.009807508249182, 62.641101973988086));
}

TEST_F(RasterImporterTest, PNGValueTest) {
  ASSERT_NO_THROW(runValueTest(kPNG, "band_1_1", 100, 100, kSMALLINT, 124));
}

TEST_F(RasterImporterTest, GeoTIFFValueTest) {
  ASSERT_NO_THROW(runValueTest(kGeoTIFF, "band_1_1", 50, 50, kFLOAT, 287.12179565429688));
}

TEST_F(RasterImporterTest, GRIB2ValueTest) {
  ASSERT_NO_THROW(
      runValueTest(kGRIB, "Temperature__C_", 10, 10, kDOUBLE, 32.112359619140648));
}

TEST_F(RasterImporterTest, NonGeoEnumsTest) {
  // for non-geo rasters, we reject:
  //   float/double/point/world - no geospatial coordinate system to transform to
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kNone, TR::kNone));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kAuto, TR::kNone));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kSmallInt, TR::kNone));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kInt, TR::kNone));
  EXPECT_THROW(runEnumsTest(kPNG, TY::kFloat, TR::kNone), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kDouble, TR::kNone), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kPoint, TR::kNone), std::runtime_error);

  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kNone, TR::kAuto));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kAuto, TR::kAuto));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kSmallInt, TR::kAuto));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kInt, TR::kAuto));
  EXPECT_THROW(runEnumsTest(kPNG, TY::kFloat, TR::kAuto), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kDouble, TR::kAuto), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kPoint, TR::kAuto), std::runtime_error);

  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kNone, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kAuto, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kSmallInt, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kInt, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kFloat, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kPNG, TY::kDouble, TR::kFile));
  EXPECT_THROW(runEnumsTest(kPNG, TY::kPoint, TR::kFile), std::runtime_error);

  EXPECT_THROW(runEnumsTest(kPNG, TY::kNone, TR::kWorld), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kAuto, TR::kWorld), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kSmallInt, TR::kWorld), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kInt, TR::kWorld), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kFloat, TR::kWorld), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kDouble, TR::kWorld), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kPNG, TY::kPoint, TR::kWorld), std::runtime_error);
}

TEST_F(RasterImporterTest, GeoEnumsTest) {
  // for geo rasters, we reject:
  //   point/none and /file - point cannot [yet] store non-world coords
  //   [small]int/auto and /world- auto would be world, which ints cannot store
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kNone, TR::kNone));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kAuto, TR::kNone));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kSmallInt, TR::kNone));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kInt, TR::kNone));
  EXPECT_THROW(runEnumsTest(kGeoTIFF, TY::kFloat, TR::kNone), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kGeoTIFF, TY::kDouble, TR::kNone), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kGeoTIFF, TY::kPoint, TR::kNone), std::runtime_error);

  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kNone, TR::kAuto));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kAuto, TR::kAuto));
  EXPECT_THROW(runEnumsTest(kGeoTIFF, TY::kSmallInt, TR::kAuto), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kGeoTIFF, TY::kInt, TR::kAuto), std::runtime_error);
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kFloat, TR::kAuto));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kDouble, TR::kAuto));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kPoint, TR::kAuto));

  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kNone, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kAuto, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kSmallInt, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kInt, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kFloat, TR::kFile));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kDouble, TR::kFile));
  EXPECT_THROW(runEnumsTest(kGeoTIFF, TY::kPoint, TR::kFile), std::runtime_error);

  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kNone, TR::kWorld));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kAuto, TR::kWorld));
  EXPECT_THROW(runEnumsTest(kGeoTIFF, TY::kSmallInt, TR::kWorld), std::runtime_error);
  EXPECT_THROW(runEnumsTest(kGeoTIFF, TY::kInt, TR::kWorld), std::runtime_error);
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kFloat, TR::kWorld));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kDouble, TR::kWorld));
  ASSERT_NO_THROW(runEnumsTest(kGeoTIFF, TY::kPoint, TR::kWorld));
}

// Raster Import Tests

class RasterImportTest : public DBHandlerTestFixture,
                         public ::testing::WithParamInterface<bool> {
 public:
  static void TearDownTestSuite() {
    DBHandlerTestFixture::TearDownTestSuite();
    g_enable_legacy_raster_import = false;
  }

 protected:
  void SetUp() override {
    g_enable_legacy_raster_import = GetParam();
    DBHandlerTestFixture::SetUp();
    sql("drop table if exists raster;");
  }

  void TearDown() override {
    sql("drop table if exists raster;");
    DBHandlerTestFixture::TearDown();
  }

  void importRaster(const std::string& file_name,
                    const std::string& schema,
                    const std::string& extra_with_options) {
    auto const abs_file_name = get_raster_dir() + file_name;
    sql("CREATE table raster (" + schema + ")");
    sql("COPY raster FROM '" + abs_file_name + "' WITH (source_type='raster_file'" +
        extra_with_options + ");");
  }

  void importTestCommon(
      const std::string& file_name,
      const std::string& schema,
      const std::string& extra_with_options,
      const std::string& check_str,
      const std::vector<std::vector<NullableTargetValue>>& expected_result_set) {
    importRaster(file_name, schema, extra_with_options);
    sqlAndCompareResult(check_str, expected_result_set);
  }

  void checkGeoTIFFExtrema(const std::string& sql_query,
                           const double expected_lon,
                           const double expected_lat) {
    TQueryResult result;
    sql(result, sql_query);
    ASSERT_EQ(getRowCount(result), 1U);
    ASSERT_EQ(getColumnCount(result), 3U);
    const auto row = getRow(result, 0);
    ASSERT_FALSE(row[0].is_null);
    ASSERT_FALSE(row[1].is_null);
    ASSERT_FALSE(row[2].is_null);
    EXPECT_NEAR(row[0].val.real_val, expected_lon, kGeographicProjectionTolerance);
    EXPECT_NEAR(row[1].val.real_val, expected_lat, kGeographicProjectionTolerance);
    EXPECT_DOUBLE_EQ(row[2].val.real_val, 287.54092407226562);
  }

  void importGeoTIFFWorldCoordinates(const std::string& extra_with_options) {
    importRaster(kGeoTIFF,
                 "raster_lon DOUBLE, raster_lat DOUBLE, band_1 FLOAT",
                 extra_with_options);
    checkGeoTIFFExtrema(
        "SELECT max(raster_lon), max(raster_lat), max(band_1) FROM raster",
        -83.222766892364277,
        39.818764365787992);
  }

  void importTestCommonWithDir(
      const std::string& dirname,
      const std::string& schema,
      const std::string& suffix,
      const std::string& extra_with_options,
      const std::string& check_str,
      const std::vector<std::vector<NullableTargetValue>>& expected_result_set) {
    auto const abs_file_name = get_raster_dir() + dirname + suffix;
    sql("CREATE table raster (" + schema + ")");
    sql("COPY raster FROM '" + abs_file_name + "' WITH (source_type='raster_file'" +
        extra_with_options + ");");
    sqlAndCompareResult(check_str, expected_result_set);
  }

  std::multiset<int> getFragsWithNumRowsForTable(
      const std::string& table_name = "raster") {
    auto& cat = getCatalog();
    auto table = cat.getMetadataForTable(table_name, false);
    CHECK(table);
    std::multiset<int> fragments_with_num_rows;
    auto fragmenter = table->fragmenter;
    // It is possible for fragmenter to be a nullptr if an exception occured, in such a
    // case, repopulate fragmenter
    if (!fragmenter.get()) {
      table = cat.getMetadataForTable(table_name, true);
      CHECK(table);
      fragmenter = table->fragmenter;
    }
    for (int i = 0; i < static_cast<int>(fragmenter->getNumFragments()); ++i) {
      fragments_with_num_rows.emplace(fragmenter->getFragmentInfo(i)->getNumTuples());
    }
    return fragments_with_num_rows;
  }
};

INSTANTIATE_TEST_SUITE_P(RasterImportTest,
                         RasterImportTest,
                         ::testing::Values(true, false),
                         [](const auto& param_info) {
                           return (param_info.param ? "Legacy" : "FSI");
                         });

TEST_P(RasterImportTest, MissingColumnNameInSecondFile) {
  ASSERT_NO_THROW(
      importTestCommonWithDir(kGeoTIFFDir,
                              "raster_lon double, raster_lat double, band_1_1 float",
                              "*.tif",
                              "",
                              "SELECT count(*) FROM raster;",
                              {{i(93312)}}));
}

TEST_P(RasterImportTest, ImportPNGTest) {
  ASSERT_NO_THROW(
      importTestCommon(kPNG,
                       "raster_x SMALLINT, raster_y SMALLINT, band_1_1 SMALLINT, "
                       "band_1_2 SMALLINT, band_1_3 SMALLINT",
                       "",
                       "SELECT max(raster_x), max(raster_y), max(band_1_1) FROM raster;",
                       {{i(319), i(224), i(243)}}));
}

TEST_P(RasterImportTest, ImportGeoTIFFTest) {
  ASSERT_NO_THROW(importGeoTIFFWorldCoordinates(""));
}

TEST_P(RasterImportTest, ImportGeoTIFFDropNullsTest) {
  ASSERT_NO_THROW(importTestCommon(kGeoTIFFLastPixelNull,
                                   "raster_lon double, raster_lat double, band_1_1 float",
                                   ", raster_drop_if_all_null='true'",
                                   "SELECT COUNT(*) FROM raster;",
                                   {{i(39999)}}));
}

TEST_P(RasterImportTest, ImportGeoTIFFPointTest) {
  ASSERT_NO_THROW(importRaster(
      kGeoTIFF,
      "raster_point GEOMETRY(POINT, 4326) ENCODING COMPRESSED(32), band_1_1 FLOAT",
      ", raster_point_type='point'"));
  checkGeoTIFFExtrema(
      "SELECT max(ST_X(raster_point)), max(ST_Y(raster_point)), max(band_1_1) FROM raster",
      -83.222766883309362,
      39.818764333528826);
}

TEST_P(RasterImportTest, ImportGRIBTest) {
  std::string band_columns{"raster_lon double, raster_lat double"};
  for (size_t i = 0; i < 49; ++i) {
    band_columns += ", band_1_" + std::to_string(i) + " double";
  }
  ASSERT_NO_THROW(importTestCommon(kGRIB,
                                   band_columns,
                                   "",
                                   "SELECT max(raster_lon), max(raster_lat) FROM raster;",
                                   {{-110.58529479972468, 38.556625347271748}}));
}

TEST_P(RasterImportTest, ImportSpecifiedBandsTest) {
  ASSERT_NO_THROW(importTestCommon(
      kGRIB,
      "raster_lon double, raster_lat double, Pressure__Pa_ double, "
      "Frozen_Rain__kg__m_2__ double, Temperature__C_ double",
      ", raster_import_bands='Pressure__Pa_,Frozen_Rain__kg__m_2__,Temperature__C_'",
      "SELECT max(Pressure__Pa_), max(Frozen_Rain__kg__m_2__), max(Temperature__C_) FROM "
      "raster;",
      {{86880.0, 0.0, 33.674859619140648}}));
}

TEST_P(RasterImportTest, ImportSpecifiedBandsBadTest) {
  EXPECT_THROW(importTestCommon(kGRIB,
                                "raster_lon double, raster_lat double, bad double, worse "
                                "double, terrible double",
                                ", "
                                "raster_import_bands='bad,worse,terrible'",
                                "",
                                {}),
               TDBException);
}

TEST_P(RasterImportTest, ImportSpecifiedBandsRenameTest) {
  ASSERT_NO_THROW(importTestCommon(
      kGRIB,
      "raster_lon double, raster_lat double, p double, r double, t double",
      ", "
      "raster_import_bands='p=Pressure__Pa_,r=Frozen_Rain__kg__m_2__,t=Temperature__C_'",
      "SELECT max(p), max(r), max(t) FROM raster;",
      {{86880.0, 0.0, 33.674859619140648}}));
}

TEST_P(RasterImportTest, ImportSpecifiedBandsRepeatedTest) {
  EXPECT_THROW(
      importTestCommon(
          kGRIB,
          "raster_lon double, raster_lat double, p double, r double, t double, p2 double",
          ", "
          "raster_import_bands='p=Pressure__Pa_,r=Frozen_Rain__kg__m_2__,t=Temperature__"
          "C_,p2=Pressure__Pa_'",
          "SELECT max(p), max(r), max(t) FROM raster;",
          {{86880.0, 0.0, 33.674859619140648}}),
      TDBException);
}

TEST_P(RasterImportTest, CaseInsensitiveBandNamesTest) {
  auto do_test = []() {
    auto const abs_file_name =
        get_raster_dir() + "band_names_differing_only_by_case.grib2";
    sql("CREATE table raster (raster_lon double, raster_lat double,"
        "Convective_precipitation_rate__kg__m_2_s__ DOUBLE,"
        "Convective_Precipitation_Rate__kg__m_2_s___2 DOUBLE);");
    sql("COPY raster FROM '" + abs_file_name + "' WITH (source_type='raster_file');");
  };
  ASSERT_NO_THROW(do_test());
}

TEST_P(RasterImportTest, Filter) {
  importTestCommon(kPNG,
                   "raster_x SMALLINT, raster_y SMALLINT, band_1_2 SMALLINT",
                   ", raster_import_bands='band_1_2'",
                   "SELECT max(raster_x), max(raster_y), max(band_1_2) FROM raster",
                   {{i(319), i(224), i(255)}});
}

TEST_P(RasterImportTest, FilterRemap) {
  importTestCommon(kPNG,
                   "raster_x SMALLINT, raster_y SMALLINT, band_2 SMALLINT",
                   ", raster_import_bands='band_2=band_1_2'",
                   "SELECT max(raster_x), max(raster_y), max(band_2) FROM raster",
                   {{i(319), i(224), i(255)}});
}

TEST_P(RasterImportTest, PointTransformNone) {
  importTestCommon(kGeoTIFF,
                   "raster_x SMALLINT, raster_y SMALLINT, band_1 FLOAT",
                   ", raster_point_transform='none'",
                   "SELECT max(raster_x), max(raster_y), max(band_1) FROM raster",
                   {{i(199), i(199), 287.54092407226562}});
}

TEST_P(RasterImportTest, PointTransformAuto) {
  importGeoTIFFWorldCoordinates(", raster_point_transform='auto'");
}

TEST_P(RasterImportTest, PointTransformFile) {
  importTestCommon(kGeoTIFF,
                   "raster_x DOUBLE, raster_y DOUBLE, band_1 FLOAT",
                   ", raster_point_transform='file'",
                   "SELECT max(raster_x), max(raster_y), max(band_1) FROM raster",
                   {{309751.0, 4410006.0, 287.54092407226562}});
}

TEST_P(RasterImportTest, PointTransformWorld) {
  importGeoTIFFWorldCoordinates(", raster_point_transform='world'");
}

TEST_P(RasterImportTest, ImportFetchCRSFromSubDataset) {
  // if the CRS is correctly fetched from the sub-dataset then the longitudes will be
  // in the range -120 to -130 (Bay Area) as opposed to positive pixel coordinates
  // @TODO try to construct a smaller test file bundle
  ASSERT_NO_THROW(importTestCommon(
      kS2A,
      "raster_lon double, raster_lat double, band_1_1 INTEGER, band_1_2 "
      "INTEGER, band_1_3 INTEGER, band_1_4 INTEGER, band_4_1 SMALLINT, "
      "band_4_2 SMALLINT, band_4_3 SMALLINT",
      ", "
      "raster_import_bands='band_1_1,band_1_2,band_1_3,band_1_4,band_4_"
      "1,band_4_2,band_4_3'",
      "SELECT COUNT(*) FROM raster WHERE raster_lon < -120.0 AND raster_lon > -130.0;",
      {{i(120560400)}}));
}

TEST_P(RasterImportTest, DISABLED_ImportNoBandsFromFirstSubDataset) {
  // this is a test for the crash fixed by SIO-1794
  // also leave disabled due to same issue as above
  // @TODO as above
  ASSERT_NO_THROW(importTestCommon(
      kS2A,
      "raster_lon double, raster_lat double, band_4_1 SMALLINT, band_4_2 SMALLINT, "
      "band_4_3 SMALLINT",
      ", "
      "raster_import_bands='band_4_1,band_4_2,band_4_3'",
      "SELECT COUNT(*) FROM raster WHERE raster_lon < -120.0 AND raster_lon > -130.0;",
      {{i(120560400)}}));
}

TEST_P(RasterImportTest, ImportPNGTwiceSameSize) {
  ASSERT_NO_THROW(
      importTestCommon(kPNG,
                       "raster_x SMALLINT, raster_y SMALLINT, band_1_1 SMALLINT, "
                       "band_1_2 SMALLINT, band_1_3 SMALLINT",
                       "",
                       "SELECT max(raster_x), max(raster_y), max(band_1_1) FROM raster;",
                       {{i(319), i(224), i(243)}}));
  sqlAndCompareResult("select count(*) from raster", {{i(72000)}});

  auto const abs_file_name = get_raster_dir() + kPNG;
  sql("COPY raster FROM '" + abs_file_name + "' WITH (source_type='raster_file')");
  sqlAndCompareResult("select count(*) from raster", {{i(144000)}});
  sqlAndCompareResult("SELECT max(raster_x), max(raster_y), max(band_1_1) FROM raster;",
                      {{i(319), i(224), i(243)}});
}

class RasterImportFsiOnlyTest : public RasterImportTest {};

// This test has different behaviour between legacy and fsi import, so it needs custom
// testing.  Specifically, the legacy import throws an exception, whereas the fsi import
// logs an error and does not import any rows, but does not throw.  This is to keep raster
// import consistent with the rest of fsi-import.
TEST_P(RasterImportFsiOnlyTest, ImportGeoTIFFTruncatedThrowException) {
  importTestCommon(kGeoTIFFTruncated,
                   "raster_lon double, raster_lat double, band_1_1 float",
                   ", max_reject=1000",
                   "SELECT count(*) > 10000 FROM raster;",
                   {{i(0)}});

  // Check to make sure we did not import any rows.
  sqlAndCompareResult("SELECT count(*) from raster", {{i(0)}});
}

TEST_P(RasterImportFsiOnlyTest, BoundingBoxClip) {
  // file is 200x200 with tiling 200x10, so clip by latitude to have an effect
  // clips 9 out of 20 tiles, leaving 22K points out of 40K
  ASSERT_NO_THROW(importTestCommon(
      kGeoTIFF,
      "raster_lon DOUBLE, raster_lat DOUBLE, band_1 FLOAT",
      ", raster_point_transform='world', bounding_box_clip='-84,39.8178,-83,40'",
      "SELECT count(*) FROM raster",
      {{i(22000)}}));
}

TEST_P(RasterImportFsiOnlyTest, ImportGeoTIFFTruncatedTest) {
  ASSERT_NO_THROW(importTestCommon(kGeoTIFFTruncated,
                                   "raster_lon double, raster_lat double, band_1_1 float",
                                   ", max_reject=1000000",
                                   "SELECT count(*) > 10000 FROM raster;",
                                   {{i(1)}}));
  sqlAndCompareResult("select count(*) from raster", {{i(12000)}});
}

TEST_P(RasterImportFsiOnlyTest, ImportPackedColorTest) {
  ASSERT_NO_THROW(importTestCommon(
      kPNG,
      "raster_x SMALLINT, raster_y SMALLINT, packed_color INT",
      ", raster_import_bands='packed_color=band_1_1/band_1_2/band_1_3/sRGB'",
      "SELECT max(raster_x), max(raster_y), min(packed_color), "
      "max(packed_color) FROM raster;",
      {{i(319), i(224), i(-2140321537), i(2143986943)}}));
}

TEST_P(RasterImportFsiOnlyTest, ImportPackedColorMultipleFailTest) {
  executeLambdaAndAssertPartialException(
      [&]() {
        (importTestCommon(
            kPNG,
            "raster_x SMALLINT, raster_y SMALLINT, packed_color1 INT, packed_color2 INT",
            ", "
            "raster_import_bands='packed_color1=band_1_1/band_1_2/band_1_3/"
            "sRGB,packed_color2=band_1_1/band_1_2/band_1_3/sRGB'",
            "SELECT max(raster_x), max(raster_y), min(packed_color1), "
            "max(packed_color1) FROM raster;",
            {{i(319), i(224), i(-2140321537), i(2143986943)}}));
      },
      "found multiple packed-color expressions");
}

TEST_P(RasterImportFsiOnlyTest, ImportPackedColorBandDoesNotExistFailTest) {
  executeLambdaAndAssertPartialException(
      [&]() {
        (importTestCommon(
            kPNG,
            "raster_x SMALLINT, raster_y SMALLINT, packed_color INT",
            ", raster_import_bands='packed_color=band_1_1/band_1_2/band_1_4/sRGB'",
            "SELECT max(raster_x), max(raster_y), min(packed_color), "
            "max(packed_color) FROM raster;",
            {{i(319), i(224), i(-2140321537), i(2143986943)}}));
      },
      "was not found in the input raster file");
}

TEST_P(RasterImportFsiOnlyTest, ImportSpecifiedBandsReorder1Test) {
  // bands in file order, columns not
  importTestCommon(
      kGRIB,
      "raster_lon double, raster_lat double, t double, p double, r double",
      ", "
      "raster_import_bands='p=Pressure__Pa_,r=Frozen_Rain__kg__m_2__,t=Temperature__C_'",
      "SELECT max(p), max(r), max(t) FROM raster;",
      {{86880.0, 0.0, 33.674859619140648}});
}

TEST_P(RasterImportFsiOnlyTest, ImportSpecifiedBandsReorder2Test) {
  // neither columns nor bands in file order
  importTestCommon(
      kGRIB,
      "raster_lon double, raster_lat double, t double, p double, r double",
      ", "
      "raster_import_bands='r=Frozen_Rain__kg__m_2__,t=Temperature__C_,p=Pressure__Pa_'",
      "SELECT max(p), max(r), max(t) FROM raster;",
      {{86880.0, 0.0, 33.674859619140648}});
}

TEST_P(RasterImportFsiOnlyTest, FragmentSizeAuto) {
  ASSERT_NO_THROW(
      importTestCommon(kPNG,
                       "raster_x SMALLINT, raster_y SMALLINT, band_1_1 SMALLINT, "
                       "band_1_2 SMALLINT, band_1_3 SMALLINT",
                       "",
                       "SELECT max(raster_x), max(raster_y), max(band_1_1) FROM raster;",
                       {{i(319), i(224), i(243)}}));
  // PNG drivers can expose scanlines or the whole image as blocks.
  const auto dataset = Geospatial::GDAL::openDataSource(
      get_raster_dir() + kPNG, import_export::SourceType::kRasterFile);
  ASSERT_NE(dataset, nullptr);
  const auto band = dataset->GetRasterBand(1);
  ASSERT_NE(band, nullptr);
  int block_width, block_height;
  band->GetBlockSize(&block_width, &block_height);
  ASSERT_GT(block_width, 0);
  ASSERT_GT(block_height, 0);
  ASSERT_EQ(band->GetXSize() % block_width, 0);
  ASSERT_EQ(band->GetYSize() % block_height, 0);
  const auto expected_fragments =
      (band->GetXSize() / block_width) * (band->GetYSize() / block_height);
  const auto fragment_rows = getFragsWithNumRowsForTable();
  EXPECT_EQ(fragment_rows.size(), expected_fragments);
  EXPECT_EQ(fragment_rows.count(block_width * block_height), expected_fragments);
}

// Importing multiple files of different block size, but all block sizes are larger than
// default so we should be fine.
TEST_P(RasterImportFsiOnlyTest, FragmentSizeAutoBlockSizeMismatch) {
  importTestCommon(kSimpleSizesDir,
                   "raster_x DOUBLE, raster_y DOUBLE, band_1_1 INT",
                   "",
                   "SELECT count(*) FROM raster;",
                   {{i(8192)}});

  auto fragments_with_num_rows = getFragsWithNumRowsForTable();
  EXPECT_EQ(fragments_with_num_rows.size(), 20U);
  EXPECT_EQ(fragments_with_num_rows.count(16 * 16), 16U);
  EXPECT_EQ(fragments_with_num_rows.count(32 * 32), 4U);
}

// Importing a single file who's block size is larger than the maxFragRows set on the
// table, however, since the table has no data we are allowed to change it.
TEST_P(RasterImportFsiOnlyTest, FragmentTooSmall) {
  auto const file_name = get_raster_dir() + "SimpleSizes/simple_16x16.tif";
  sql("CREATE table raster (raster_x DOUBLE, raster_y DOUBLE, band_1_1 INT) WITH "
      "(fragment_size=100)");
  sql("COPY raster FROM '" + file_name + "' WITH (source_type='raster_file')");

  auto fragments_with_num_rows = getFragsWithNumRowsForTable();
  EXPECT_EQ(fragments_with_num_rows.size(), 16U);
  EXPECT_EQ(fragments_with_num_rows.count(16 * 16), 16U);
}

// Importing multiple files into a table where the fragment size has been set to small.
// The first import will reset the size, but is still to small for the second, so we fail.
TEST_P(RasterImportFsiOnlyTest, FragmentTooSmallSecondImport) {
  auto const file_name = get_raster_dir() + "SimpleSizes/simple_16x16.tif";
  sql("CREATE table raster (raster_x DOUBLE, raster_y DOUBLE, band_1_1 INT) WITH "
      "(fragment_size=100)");
  sql("COPY raster FROM '" + file_name + "' WITH (source_type='raster_file')");

  auto const big_file_name = get_raster_dir() + "SimpleSizes/simple_32x32.tif";

  queryAndAssertPartialException(
      "COPY raster FROM '" + big_file_name + "' WITH (source_type='raster_file')",
      "Cannot import raster data.  New raster data tile size is too big for the table's "
      "existing fragmentation.  Select a smaller tile size or import into a new table.  "
      "Table 'raster' has maximum fragment size '256' raster file has tile size '1024'");

  auto fragments_with_num_rows = getFragsWithNumRowsForTable();
  EXPECT_EQ(fragments_with_num_rows.size(), 16U);
  EXPECT_EQ(fragments_with_num_rows.count(16 * 16), 16U);
}

// Importing multiple files into a table where the fragment size has been set to small.
// The first import will reset the size which is large enough for the second, so we are
// ok.
TEST_P(RasterImportFsiOnlyTest, FragmentTooSmallSecondImportBigFirst) {
  auto const file_name = get_raster_dir() + "SimpleSizes/simple_32x32.tif";
  sql("CREATE table raster (raster_x DOUBLE, raster_y DOUBLE, band_1_1 INT) WITH "
      "(fragment_size=100)");
  sql("COPY raster FROM '" + file_name + "' WITH (source_type='raster_file')");

  auto const small_file_name = get_raster_dir() + "SimpleSizes/simple_16x16.tif";

  sql("COPY raster FROM '" + small_file_name + "' WITH (source_type='raster_file')");

  auto fragments_with_num_rows = getFragsWithNumRowsForTable();
  EXPECT_EQ(fragments_with_num_rows.size(), 20U);
  EXPECT_EQ(fragments_with_num_rows.count(16 * 16), 16U);
  EXPECT_EQ(fragments_with_num_rows.count(32 * 32), 4U);
}

TEST_P(RasterImportFsiOnlyTest, ImportPNGTwiceDifferentSize) {
  ASSERT_NO_THROW(
      importTestCommon(kPNG,
                       "raster_x SMALLINT, raster_y SMALLINT, band_1_1 SMALLINT, "
                       "band_1_2 SMALLINT, band_1_3 SMALLINT",
                       "",
                       "SELECT max(raster_x), max(raster_y), max(band_1_1) FROM raster;",
                       {{i(319), i(224), i(243)}}));
  sqlAndCompareResult("select count(*) from raster", {{i(72000)}});

  auto const abs_file_name = get_raster_dir() + kPNG;
  sql("COPY raster FROM '" + abs_file_name +
      "' WITH (source_type='raster_file', raster_tile_width=100, "
      "raster_tile_height=100)");
  sqlAndCompareResult("select count(*) from raster", {{i(144000)}});
  sqlAndCompareResult("SELECT max(raster_x), max(raster_y), max(band_1_1) FROM raster;",
                      {{i(319), i(224), i(243)}});
}

TEST_P(RasterImportFsiOnlyTest, FragmentsAlignToTiles) {
  ASSERT_NO_THROW(
      importTestCommon(kPNG,
                       "raster_x SMALLINT, raster_y SMALLINT, band_1_1 SMALLINT, "
                       "band_1_2 SMALLINT, band_1_3 SMALLINT",
                       ", raster_tile_width=100, raster_tile_height=100",
                       "SELECT max(band_1_1) FROM raster;",
                       {{i(243)}}));
  auto fragments_with_num_rows = getFragsWithNumRowsForTable();
  EXPECT_EQ(fragments_with_num_rows.size(), 12U);
  // File is 320x225 pixels, so we should have 6 100x100 fragments, 2 20x100 fragments, 3
  // 100x25 fragments, and 1 20x25 fragment.  We don't have a guarantee for the order of
  // the fragments.
  EXPECT_EQ(fragments_with_num_rows.count(100 * 100), 6U);
  EXPECT_EQ(fragments_with_num_rows.count(20 * 100), 2U);
  EXPECT_EQ(fragments_with_num_rows.count(100 * 25), 3U);
  EXPECT_EQ(fragments_with_num_rows.count(20 * 25), 1U);
}

TEST_P(RasterImportFsiOnlyTest, FragmentsAlignToTilesMultiImport) {
  ASSERT_NO_THROW(
      importTestCommon(kPNG,
                       "raster_x SMALLINT, raster_y SMALLINT, band_1_1 SMALLINT, "
                       "band_1_2 SMALLINT, band_1_3 SMALLINT",
                       ", raster_tile_width=100, raster_tile_height=100",
                       "SELECT max(band_1_1) FROM raster;",
                       {{i(243)}}));

  auto const abs_file_name = get_raster_dir() + kPNG;
  sql("COPY raster FROM '" + abs_file_name +
      "' WITH (source_type='raster_file', raster_tile_width=100, "
      "raster_tile_height=100)");

  auto fragments_with_num_rows = getFragsWithNumRowsForTable();
  EXPECT_EQ(fragments_with_num_rows.size(), 24U);
  // Fragments should the same layout for both imports.
  EXPECT_EQ(fragments_with_num_rows.count(100 * 100), 12U);
  EXPECT_EQ(fragments_with_num_rows.count(20 * 100), 4U);
  EXPECT_EQ(fragments_with_num_rows.count(100 * 25), 6U);
  EXPECT_EQ(fragments_with_num_rows.count(20 * 25), 2U);
}

// We need to test that the fragmenter properly appends new fragment neighbour metadata
// when data is imported through multiple import steps.
TEST_P(RasterImportFsiOnlyTest, NeighbourMetadataMultiImport) {
  auto& cat = getCatalog();
  ASSERT_NO_THROW(
      importTestCommon(kPNG,
                       "raster_x SMALLINT, raster_y SMALLINT, band_1_1 SMALLINT, "
                       "band_1_2 SMALLINT, band_1_3 SMALLINT",
                       ", raster_tile_width=320, raster_tile_height=225",
                       "SELECT max(raster_x), max(raster_y), max(band_1_1) FROM raster;",
                       {{i(319), i(224), i(243)}}));
  auto td = cat.getMetadataForTable("raster", false);
  {
    // Raster metadata will be the same for all columns in a table, so just take the first
    // column.
    auto meta_vec =
        dynamic_cast<Fragmenter_Namespace::RasterFragmenter*>(td->fragmenter.get())
            ->computeRasterMeshRenderingMetadata();
    std::vector<Fragmenter_Namespace::RasterMeshRenderingMetadata> expected{
        {320, 225, 0, {-1, -1, -1, -1}}};
    EXPECT_EQ(meta_vec, expected);
  }

  auto const abs_file_name = get_raster_dir() + kPNG;
  sql("COPY raster FROM '" + abs_file_name +
      "' WITH (source_type='raster_file', raster_tile_width=200, "
      "raster_tile_height=200)");

  auto meta_vec =
      dynamic_cast<Fragmenter_Namespace::RasterFragmenter*>(td->fragmenter.get())
          ->computeRasterMeshRenderingMetadata();

  std::vector<Fragmenter_Namespace::RasterMeshRenderingMetadata> expected{
      {320, 225, 0, {-1, -1, -1, -1}},  // first file.
      {200, 200, 1, {-1, 2, -1, 3}},
      {120, 200, 2, {1, -1, -1, 4}},
      {200, 25, 3, {-1, 4, 1, -1}},
      {120, 25, 4, {3, -1, 2, -1}}};
  EXPECT_EQ(meta_vec, expected);
}

TEST_P(RasterImportFsiOnlyTest, NeighbourMetadataMultiImportWithRestart) {
  auto& cat = getCatalog();
  ASSERT_NO_THROW(
      importTestCommon(kPNG,
                       "raster_x SMALLINT, raster_y SMALLINT, band_1_1 SMALLINT, "
                       "band_1_2 SMALLINT, band_1_3 SMALLINT",
                       ", raster_tile_width=320, raster_tile_height=225",
                       "SELECT max(raster_x), max(raster_y), max(band_1_1) FROM raster;",
                       {{i(319), i(224), i(243)}}));
  auto td = cat.getMetadataForTable("raster", false);
  {
    // Raster metadata will be the same for all columns in a table, so just take the first
    // column.
    auto meta_vec =
        dynamic_cast<Fragmenter_Namespace::RasterFragmenter*>(td->fragmenter.get())
            ->computeRasterMeshRenderingMetadata();
    std::vector<Fragmenter_Namespace::RasterMeshRenderingMetadata> expected{
        {320, 225, 0, {-1, -1, -1, -1}}};
    EXPECT_EQ(meta_vec, expected);
  }

  cat.removeFragmenterForTable(td->tableId);

  auto const abs_file_name = get_raster_dir() + kPNG;
  sql("COPY raster FROM '" + abs_file_name +
      "' WITH (source_type='raster_file', raster_tile_width=200, "
      "raster_tile_height=200)");

  cat.removeFragmenterForTable(td->tableId);
  cat.getMetadataForTable("raster", true);

  auto meta_vec =
      dynamic_cast<Fragmenter_Namespace::RasterFragmenter*>(td->fragmenter.get())
          ->computeRasterMeshRenderingMetadata();

  std::vector<Fragmenter_Namespace::RasterMeshRenderingMetadata> expected{
      {320, 225, 0, {-1, -1, -1, -1}},  // first file.
      {200, 200, 1, {-1, 2, -1, 3}},
      {120, 200, 2, {1, -1, -1, 4}},
      {200, 25, 3, {-1, 4, 1, -1}},
      {120, 25, 4, {3, -1, 2, -1}}};
  EXPECT_EQ(meta_vec, expected);
}

INSTANTIATE_TEST_SUITE_P(RasterImportTest,
                         RasterImportFsiOnlyTest,
                         ::testing::Values(false),
                         [](const auto& param_info) {
                           return (param_info.param ? "Legacy" : "FSI");
                         });

class RasterImportLegacyOnlyTest : public RasterImportTest {};

TEST_P(RasterImportLegacyOnlyTest, ImportGeoTIFFTruncatedImportNone) {
  executeLambdaAndAssertPartialException(
      [&]() {
        importTestCommon(kGeoTIFFTruncated,
                         "raster_lon double, raster_lat double, band_1_1 float",
                         ", max_reject=1000",
                         "SELECT count(*) > 10000 FROM raster;",
                         {{i(0)}});
      },
      "Import aborted after failing to read");
}

TEST_P(RasterImportLegacyOnlyTest, BoundingBoxClip) {
  // option not supported by legacy raster importer
  executeLambdaAndAssertPartialException(
      [&]() {
        importTestCommon(
            kGeoTIFF,
            "raster_lon DOUBLE, raster_lat DOUBLE, band_1 FLOAT",
            ", raster_point_transform='world', bounding_box_clip='-84,39.8178,-83,40'",
            "SELECT count(*) FROM raster",
            {{i(22000)}});
      },
      "Bounding Box Clip option not supported by Legacy Raster Importer");
}

// TODO(IAM): re-enable once the CI IAM user has read on the truncated
// raster fixtures in omnisci-fsi-test-public; the BoundingBoxClip and
// other LegacyOnly tests above use different fixtures and continue to
// pass.
TEST_P(RasterImportLegacyOnlyTest, DISABLED_ImportGeoTIFFTruncatedTest) {
  ASSERT_NO_THROW(importTestCommon(kGeoTIFFTruncated,
                                   "raster_lon double, raster_lat double, band_1_1 float",
                                   ", max_reject=1000000",
                                   "SELECT count(*) > 10000 FROM raster;",
                                   {{i(1)}}));
}

TEST_P(RasterImportLegacyOnlyTest, ImportPackedColorTest) {
  executeLambdaAndAssertPartialException(
      [&]() {
        importTestCommon(
            kPNG,
            "raster_x SMALLINT, raster_y SMALLINT, packed_color INT",
            ", raster_import_bands='packed_color=band_1_1/band_1_2/band_1_3/sRGB'",
            "SELECT max(raster_x), max(raster_y), min(packed_color), "
            "max(packed_color) FROM raster;",
            {{i(319), i(224), i(-2140321537), i(2143986943)}});
      },
      "Advanced Raster Import Bands syntax not supported by Legacy Raster Importer");
}

TEST_P(RasterImportLegacyOnlyTest, ImportSpecifiedBandsReorder1Test) {
  // bands in file order, columns not
  // legacy cannot handle this, it will always import the bands in file order
  importTestCommon(kGRIB,
                   "raster_lon double, raster_lat double, t double, p double, r double",
                   ", "
                   "raster_import_bands='p=Pressure__Pa_,r=Frozen_Rain__kg__m_2__,t="
                   "Temperature__C_'",
                   "SELECT max(p), max(r), max(t) FROM raster;",
                   {{0.0, 33.674859619140648, 86880.0}});
}

TEST_P(RasterImportLegacyOnlyTest, ImportSpecifiedBandsReorder2Test) {
  // neither columns nor bands in file order
  // legacy cannot handle this, it will always import the bands in file order
  importTestCommon(kGRIB,
                   "raster_lon double, raster_lat double, t double, p double, r double",
                   ", "
                   "raster_import_bands='r=Frozen_Rain__kg__m_2__,t=Temperature__C_,p="
                   "Pressure__Pa_'",
                   "SELECT max(p), max(r), max(t) FROM raster;",
                   {{33.674859619140648, 86880.0, 0.0}});
}

INSTANTIATE_TEST_SUITE_P(RasterImportTest,
                         RasterImportLegacyOnlyTest,
                         ::testing::Values(true),
                         [](const auto& param_info) {
                           return (param_info.param ? "Legacy" : "FSI");
                         });

#ifdef HAVE_AWS_S3

class S3PublicImportAndSelectTest : public ImportAndSelectTest {
 protected:
  void SetUp() override { ImportAndSelectTest::SetUp(); }

  void TearDown() override { ImportAndSelectTest::TearDown(); }

  ImportAndSelectTestParameters TestParam() override {
    ImportAndSelectTestParameters param = ImportAndSelectTest::TestParam();
    std::get<1>(param) = "s3_public";
    return param;
  }

  std::string getExpectedExceptionForDatawarpper() {
    if (param_.import_type == "parquet") {
      return "Mismatched number of logical columns: (expected 12 columns, has 1): in "
             "file "
             "'omnisci-fsi-test-public/FsiDataFiles/"
             "multifile_scalar_one_invalid_schema_parquet_dir/"
             "scalar_types_zzlastzz_invalid.parquet'";
    } else if (param_.import_type == "csv") {
      return "Unable to find a matching end quote for the quote character '\"' after "
             "reading 143 characters. Please ensure that all data fields are correctly "
             "formatted or update the \"buffer_size\" option appropriately.";
    } else if (param_.import_type == "regex_parser") {
      return "First line in file "
             "\"omnisci-fsi-test-public/FsiDataFiles/"
             "multifile_scalar_one_invalid_schema_csv_dir/"
             "scalar_types_zzlastzz_invalid.csv\" does not match line start regex "
             "\"^[^,]*,\"";
    }
    UNREACHABLE() << "Unexpected data wrapper type";
    return {};
  }
};

TEST_P(S3PublicImportAndSelectTest, OneInvalidSchema) {
  // Note, this test is designed to fail in different ways for different data
  // wrappers. There does not exist a single failure mode that would work
  // exactly the same in each case. Please see
  // `getExpectedExceptionForDatawarpper` for more information on what the
  // expected error is in each case.

  std::string schema =
      "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, dc "
      "DECIMAL(10,5), tm TIME "
      ", tp TIMESTAMP, d DATE, txt TEXT, txt_2 TEXT ENCODING NONE";
  executeLambdaAndAssertPartialException(
      [&] {
        createTableCopyFromAndSelect(schema,
                                     "multifile_scalar_one_invalid_schema",
                                     "SELECT * FROM import_test_new ORDER BY s;",
                                     get_line_regex(12),
                                     14,
                                     false,
                                     {},
                                     {},
                                     {},
                                     /*is_dir=*/true,
                                     std::nullopt,
                                     {},
                                     std::nullopt,
                                     std::nullopt,
                                     /*line_start_regex=*/"^[^,]*,");
      },
      getExpectedExceptionForDatawarpper());
  validate_table_epoch(0, getTableId("import_test_new"), &getCatalog());
  sqlAndCompareResult("SELECT count(*) FROM import_test_new;", {{i(0)}});
}

INSTANTIATE_TEST_SUITE_P(FileTypeS3PublicImportAndSelectTest,
                         S3PublicImportAndSelectTest,
                         ::testing::Combine(::testing::Values("csv",
                                                              "regex_parser"
#ifdef ENABLE_IMPORT_PARQUET
                                                              ,
                                                              "parquet"
#endif
                                                              ),
                                            ::testing::Values("s3_public"),
                                            ::testing::Values(DEFAULT_FRAGMENT_ROWS),
                                            ::testing::Values(1000000)),
                         print_import_and_select_test_param);

// Raster test mirroring the test above

class RasterImportS3Test : public RasterImportTest {
 protected:
  int32_t getTableId(const std::string& table_name) {
    auto opt_tid = getCatalog().getTableId(table_name);
    CHECK(opt_tid.has_value());
    return opt_tid.value();
  }
};

// TODO(IAM): re-enable once the CI IAM user has read on the
// omnisci-fsi-test-public/FsiDataFiles/raster/one_invalid_schema/
// prefix.
TEST_P(RasterImportS3Test, DISABLED_OneInvalidSchema) {
  std::string schema =
      "raster_x SMALLINT, raster_y SMALLINT, band_1_1 SMALLINT, "
      "band_1_2 SMALLINT, band_1_3 SMALLINT";

  sql("CREATE table raster (" + schema + ")");

  const std::string s3_file_name =
      "s3://omnisci-fsi-test-public/FsiDataFiles/raster/one_invalid_schema/";

  executeLambdaAndAssertException(
      [&] {
        sql("COPY raster FROM '" + s3_file_name +
            "' WITH (source_type='raster_file', s3_region='us-west-1')");
      },
      "Raster Importer: Cannot do World Transform with SMALLINT/INT Point type");

  validate_table_epoch(0, getTableId("raster"), &getCatalog());
  sqlAndCompareResult("SELECT count(*) FROM raster;", {{i(0)}});
}

INSTANTIATE_TEST_SUITE_P(RasterImportTest,
                         RasterImportS3Test,
                         ::testing::Values(false),
                         [](const auto& param_info) {
                           return (param_info.param ? "Legacy" : "FSI");
                         });

#endif  // HAVE_AWS_S3

//
// Metadata Column Tests
//

class MetadataColumnsTest : public DBHandlerTestFixture {
 protected:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    sql("drop table if exists metadata_geo;");
    sql("drop table if exists metadata_raster;");
  }

  void TearDown() override {
    sql("drop table if exists metadata_geo;");
    sql("drop table if exists metadata_raster;");
    DBHandlerTestFixture::TearDown();
  }

  void metadataColumnsTestGeo(
      const std::string& add_metadata_columns,
      const std::string& select_metadata_columns = "",
      const std::vector<std::vector<NullableTargetValue>>& expected_result_set = {}) {
    auto const file_name = boost::filesystem::canonical(
                               "../../Tests/Import/datafiles/geodatabase/"
                               "S_USA.Experimental_Area_Locations.gdb.zip")
                               .string();
    auto const copy_str = "COPY metadata_geo FROM '" + file_name +
                          "' WITH (source_type='geo_file', add_metadata_columns='" +
                          add_metadata_columns + "');";
    sql(copy_str);
    if (select_metadata_columns.length()) {
      auto const check_str =
          "SELECT " + select_metadata_columns + " FROM metadata_geo WHERE STATE = 'HI';";
      sqlAndCompareResult(check_str, expected_result_set);
    }
  }

  void metadataColumnsTestRaster(
      const std::string& add_metadata_columns,
      const std::string& select_metadata_columns = "",
      const std::vector<std::vector<NullableTargetValue>>& expected_result_set = {}) {
    auto const file_name = get_raster_dir() + "beach.png";
    auto const copy_str = "COPY metadata_raster FROM '" + file_name +
                          "' WITH (source_type='raster_file', add_metadata_columns='" +
                          add_metadata_columns + "');";
    sql(copy_str);
    if (select_metadata_columns.length()) {
      auto const check_str =
          "SELECT " + select_metadata_columns +
          " FROM metadata_raster WHERE raster_x = 319 AND raster_y = 224;";
      sqlAndCompareResult(check_str, expected_result_set);
    }
  }

  // @TODO(se)
  // add CSV and Parquet when they support metadata columns

  void testPass(const std::string& add_metadata_columns,
                const std::string& select_metadata_columns,
                const std::vector<std::vector<NullableTargetValue>>& expected_result_set,
                const bool raster_only = false) {
    if (!raster_only) {
      ASSERT_NO_THROW(metadataColumnsTestGeo(
          add_metadata_columns, select_metadata_columns, expected_result_set));
    }
    ASSERT_NO_THROW(metadataColumnsTestRaster(
        add_metadata_columns, select_metadata_columns, expected_result_set));
  }

  void testFail(const std::string& add_metadata_columns, const bool raster_only = false) {
    if (!raster_only) {
      EXPECT_THROW(metadataColumnsTestGeo(add_metadata_columns), TDBException);
    }
    EXPECT_THROW(metadataColumnsTestRaster(add_metadata_columns), TDBException);
  }
};

TEST_F(MetadataColumnsTest, TypeTINYINTTest) {
  testPass("a,tinyint,42", "a", {{i(42)}});
}

TEST_F(MetadataColumnsTest, TypeSMALLINTTest) {
  testPass("a,smallint,42", "a", {{i(42)}});
}

TEST_F(MetadataColumnsTest, TypeINTTest) {
  testPass("a,int,42", "a", {{i(42)}});
}

TEST_F(MetadataColumnsTest, TypeBIGINTTest) {
  testPass("a,bigint,42", "a", {{i(42)}});
}

TEST_F(MetadataColumnsTest, TypeFLOATTest) {
  testPass("a,float,2.0", "a", {{2.0}});
}

TEST_F(MetadataColumnsTest, TypeDOUBLETest) {
  testPass("a,double,2.0", "a", {{2.0}});
}

TEST_F(MetadataColumnsTest, TypeTEXTTest) {
  testPass("a,text,\"hello\"", "a", {{"hello"}});
}

TEST_F(MetadataColumnsTest, TypeTIMETest) {
  testPass("a,time,\"12:34:56\"", "a", {{"12:34:56"}});
}

TEST_F(MetadataColumnsTest, TypeDATEest) {
  testPass("a,date,\"2021-11-30\"", "a", {{"2021-11-30"}});
}

TEST_F(MetadataColumnsTest, TypeTIMESTAMPTest) {
  testPass("a,timestamp,\"2021-11-30 12:34:56\"", "a", {{"2021-11-30 12:34:56"}});
}

TEST_F(MetadataColumnsTest, CastStringTest) {
  testPass("a,text,str(42) || str(29)", "a", {{"4229"}});
}

TEST_F(MetadataColumnsTest, CastIntTest) {
  testPass("a,int,int(\"42\")+int(\"29\")", "a", {{i(71)}});
}

TEST_F(MetadataColumnsTest, MultiTest) {
  testPass("a,int,42;b,float,2.0;c,text,\"hello\"", "a, b, c", {{i(42), 2.0, "hello"}});
}

TEST_F(MetadataColumnsTest, FunctionSubstrTest) {
  testPass("a,text,substr(filename,1,5)", "a", {{"beach"}}, true);  // raster only
}

TEST_F(MetadataColumnsTest, FunctionSubstrRemainderTest) {
  testPass("a,text,substr(filename,5)", "a", {{"h.png"}}, true);  // raster only
}

TEST_F(MetadataColumnsTest, FunctionSplitPartTest) {
  testPass(
      "a,text,split_part(filepath,\"/\",-2)", "a", {{"raster"}}, true);  // raster only
}

TEST_F(MetadataColumnsTest, FunctionSplitPartMultiTest) {
  testPass("a,text,split_part(\"12abc34abc56abc78\",\"abc\",2)",
           "a",
           {{"34"}},
           true);  // raster only
}

TEST_F(MetadataColumnsTest, FunctionRegexMatchTest) {
  // regex_match uses POSIX extended syntax.
  testPass("a,text,regex_match(filepath,\".*/raster/([^/]+)[.]png\")",
           "a",
           {{"beach"}},
           true);  // raster only
}

TEST_F(MetadataColumnsTest, MathAddTest) {
  testPass("a,int,2+2", "a", {{i(4)}});
}

TEST_F(MetadataColumnsTest, MathSqrtTest) {
  testPass("a,float,sqrt(49.0)", "a", {{7.0}});
}

TEST_F(MetadataColumnsTest, StringConcatTest) {
  testPass("a,text,\"a\"||\"b\"", "a", {{"ab"}});
}

TEST_F(MetadataColumnsTest, StringIntConcatTest) {
  testPass("a,text,\"a\"||3", "a", {{"a3"}});
}

TEST_F(MetadataColumnsTest, IntStringConcatTest) {
  testPass("a,text,3||\"b\"", "a", {{"3b"}});
}

TEST_F(MetadataColumnsTest, LogicGTIntTest) {
  testPass("a,int,int(3 > 2)", "a", {{i(1)}});
}

TEST_F(MetadataColumnsTest, LogicLTIntTest) {
  testPass("a,int,int(3 < 2)", "a", {{i(0)}});
}

TEST_F(MetadataColumnsTest, LogicGTTextTest) {
  testPass("a,text,3 > 2", "a", {{"true"}});
}

TEST_F(MetadataColumnsTest, LogicLTTextTest) {
  testPass("a,text,3 < 2", "a", {{"false"}});
}

TEST_F(MetadataColumnsTest, LogicMultiTest) {
  testPass("a,text,(3 > 2) and not (3 < 2)", "a", {{"true"}});
}

TEST_F(MetadataColumnsTest, LogicTernaryTest) {
  testPass("a,float,(3 > 2) ? 2.0 : 3.0", "a", {{2.0}});
}

TEST_F(MetadataColumnsTest, BadStringTest) {
  testFail("badstring");
}

TEST_F(MetadataColumnsTest, BadNameTest) {
  testFail("raster_x,int,42", true);  // raster only
}

TEST_F(MetadataColumnsTest, BadTypeTest) {
  testFail("a,badtype,42");
}

TEST_F(MetadataColumnsTest, BadExpressionTest) {
  testFail("a,int,badexpression");
}

TEST_F(MetadataColumnsTest, BadINTTest) {
  testFail("a,int,\"badint\"");
}

TEST_F(MetadataColumnsTest, BadFLOATTest) {
  testFail("a,float,\"badfloat\"");
}

TEST_F(MetadataColumnsTest, BadDOUBLETest) {
  testFail("a,double,\"baddouble\"");
}

TEST_F(MetadataColumnsTest, BadDateTest) {
  testFail("a,date,\"baddate\"");
}

TEST_F(MetadataColumnsTest, BadTimeTest) {
  testFail("a,time,\"badtime\"");
}

TEST_F(MetadataColumnsTest, BadTimestampTest) {
  testFail("a,timestamp,\"badtimestamp\"");
}

TEST_F(MetadataColumnsTest, BadSubstrTest) {
  testFail("a,text,substr(\"only11chars\",11,3)");
}

TEST_F(MetadataColumnsTest, BadSplitPartPosTest) {
  testFail("a,text,split_part(\"only-three-tokens\",\"-\",5)");
}

TEST_F(MetadataColumnsTest, BadSplitPartNegTest) {
  testFail("a,text,split_part(\"only-three-tokens\",\"-\",-5)");
}

TEST_F(MetadataColumnsTest, BadRegexMatchTest) {
  testFail("a,text,regex_match(\"foo\",\"@#!&$badregex@#!&$\")");
}

TEST_F(MetadataColumnsTest, OutOfRangeTINYINTTest) {
  testFail("a,tinyint,128");
}

TEST_F(MetadataColumnsTest, OutOfRangeSMALLINTTest) {
  testFail("a,smallint,32768");
}

TEST_F(MetadataColumnsTest, OutOfRangeINTTest) {
  testFail("a,int,2147483648");
}

TEST_F(MetadataColumnsTest, OutOfRangeBIGINTTest) {
  testFail("a,bigint,100000000000000000000");
}

TEST_F(MetadataColumnsTest, OutOfRangeFLOATTest) {
  testFail("a,float,1.0E100");
}

class ImportStatusTest : public DBHandlerTestFixture {};

TEST_F(ImportStatusTest, InvalidImportId) {
  executeLambdaAndAssertException(
      [] {
        const auto& [db_handler, session_id] = getDbHandlerAndSessionId();
        TImportStatus import_status;
        db_handler->import_table_status(import_status, session_id, "invalid_import_id");
      },
      "Import status not found for id: invalid_import_id");
}

class GeoInsertErrorTest : public DBHandlerTestFixture,
                           public ::testing::WithParamInterface<std::string> {
 protected:
  void TearDown() override { sql("DROP TABLE IF EXISTS test_table;"); }
};

TEST_P(GeoInsertErrorTest, EmptyString) {
  sql("CREATE TABLE test_table (col " + GetParam() + ");");
  queryAndAssertException("INSERT INTO test_table VALUES ('');",
                          "Empty values are not allowed for geospatial column \"col\"");
}

INSTANTIATE_TEST_SUITE_P(GeoColumns,
                         GeoInsertErrorTest,
                         ::testing::Values("POINT",
                                           "MULTIPOINT",
                                           "LINESTRING",
                                           "MULTILINESTRING",
                                           "POLYGON",
                                           "MULTIPOLYGON"),
                         [](const auto& param_info) { return param_info.param; });

}  // namespace

int main(int argc, char** argv) {
  // enable FSI code paths by default since new parquet import requires it
  g_enable_fsi = true;
  g_enable_s3_fsi = true;
  testing::InitGoogleTest(&argc, argv);

  namespace po = boost::program_options;

  po::options_description desc("Options");

  // these two are here to allow passing correctly google testing parameters
  desc.add_options()("gtest_list_tests", "list all tests");
  desc.add_options()("gtest_filter", "filters tests, use --help for details");

  desc.add_options()(
      "test-help",
      "Print all ImportExportTest specific options (for gtest options use `--help`).");

  desc.add_options()(
      "regenerate-export-test-reference-files",
      po::bool_switch(&g_regenerate_export_test_reference_files)
          ->default_value(g_regenerate_export_test_reference_files)
          ->implicit_value(true),
      "Regenerate Export Test Reference Files (writes to source tree, use with care!)");

  desc.add_options()("run-odbc-tests", "Run ODBC Import tests.");
  desc.add_options()(
      "run-minio-tests",
      po::bool_switch(&g_run_minio)->default_value(g_run_minio)->implicit_value(true),
      "Run Minio tests.");
  desc.add_options()(
      "minio-hostname",
      po::value<std::string>(&g_minio_hostname)->default_value(g_minio_hostname),
      "the hostname of the Minio storage server, only used by tests using it.");

  logger::LogOptions log_options(argv[0]);
  log_options.max_files_ = 0;  // stderr only by default
  log_options.set_base_path(BASE_PATH);
  desc.add(log_options.get_options());

  po::variables_map vm;
  po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
  po::notify(vm);

  if (vm.count("test-help")) {
    std::cout << "Usage: ImportExportTest" << std::endl << std::endl;
    std::cout << desc << std::endl;
    return 0;
  }

  if (vm.count("run-odbc-tests")) {
    g_run_odbc = true;
  }

  if (g_regenerate_export_test_reference_files) {
    // first check we're running in the right directory
    auto write_path =
        boost::filesystem::canonical("../../Tests/Export/QueryExport/datafiles");
    if (!boost::filesystem::is_directory(write_path)) {
      std::cerr << "Failed to locate Export Test Reference Files directory!" << std::endl;
      std::cerr << "Ensure you are running ImportExportTest from $BUILD/Tests!"
                << std::endl;
      return 1;
    }

    // are you sure?
    std::cout << "Will overwrite Export Test Reference Files in:" << std::endl;
    std::cout << "  " << write_path.string() << std::endl;
    std::cout << "Please enter the response 'yes' to confirm:" << std::endl << "> ";
    std::string response;
    std::getline(std::cin, response);
    if (response != "yes") {
      return 0;
    }
    std::cout << std::endl;
  }

  logger::init(log_options);

  PkiEncryptor::setKeyStorePath("../../Tests/Encryption/ValidCert/");

  import_export::ForeignDataImporter::setDefaultImportPath(BASE_PATH);

  g_enable_legacy_raster_import = true;

#ifdef HAVE_AWS_S3
  heavydb_aws_sdk::init_sdk();
#endif

  Geospatial::GDAL::init();

  int err{0};
  try {
    testing::AddGlobalTestEnvironment(new DBHandlerTestEnvironment);
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }

#ifdef HAVE_AWS_S3
  heavydb_aws_sdk::shutdown_sdk();
#endif

  g_enable_fsi = false;
  g_enable_s3_fsi = false;
  return err;
}
