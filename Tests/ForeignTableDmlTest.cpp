/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file ForeignTableDmlTest.cpp
 * @brief Test suite for DML SQL queries on foreign tables
 */

#include <fstream>
#include <regex>
#include <string>

#include <arrow/io/file.h>
#include <gtest/gtest.h>
#include <parquet/stream_writer.h>
#include <boost/algorithm/string.hpp>
#include <boost/filesystem.hpp>
#include <boost/filesystem/fstream.hpp>
#include <boost/program_options.hpp>
#include <boost/uuid/uuid_generators.hpp>
#include <boost/uuid/uuid_io.hpp>

#include "Catalog/OptionsContainer.h"
#include "Catalog/RefreshTimeCalculator.h"
#include "DBHandlerTestHelpers.h"
#include "DataMgr/ChunkMetadata.h"
#include "DataMgr/FileMgr/FileBuffer.h"
#include "DataMgr/ForeignStorage/DataPreview.h"
#include "DataMgr/ForeignStorage/ForeignStorageCache.h"
#include "DataMgr/ForeignStorage/ForeignStorageException.h"
#include "DataMgr/ForeignStorage/RegexFileBufferParser.h"
#include "ImportExport/DelimitedParserUtils.h"
#include "Shared/Encryption.h"
#include "ThriftHandler/ForeignTableRefreshScheduler.h"
#if defined(HAVE_AWS_S3)
#include "AwsHelpers.h"
#include "DataMgr/HeavyDbAwsSdk.h"
#endif  // defined(HAVE_AWS_S3)
#include "Geospatial/Types.h"
#include "OdbcFsiTestHelper.h"
#include "Tests/ForeignTableTestHelpers.h"
#include "Tests/TestHelpers.h"
#ifdef EE_FSI_ODBC
#include "DataMgr/ForeignStorage/ODBC/OdbcDataWrapper.h"
#include "DataMgr/ForeignStorage/ODBC/odbc_utils.h"
extern bool g_enable_odbc_stats_scan;
#endif  // def(EE_FSI_ODBC)
#include "Shared/StringTransform.h"
#include "Shared/SysDefinitions.h"
#include "Shared/scope.h"

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

extern bool g_enable_fsi;
extern bool g_enable_gpu_input_cpu_buffer_bypass;
extern bool g_enable_s3_fsi;
extern bool g_enable_seconds_refresh;
extern bool g_allow_s3_server_privileges;
extern std::optional<size_t> g_detect_test_sample_size;

std::string test_binary_file_path;
std::string test_temp_dir;
bool g_run_odbc{false};
bool g_run_minio{false};
std::string g_minio_hostname{"localhost"};

namespace bp = boost::process;
namespace bf = boost::filesystem;
namespace po = boost::program_options;

// Typedefs for clarity.
using path = bf::path;
using WrapperType = std::string;
using FragmentSizeType = int32_t;
using ChunkSizeType = int64_t;
using FileNameType = std::string;
using RecoverCacheFlag = bool;
using EvictCacheFlag = bool;
using RowGroupSizeType = int32_t;
using ScheduledRefreshFlag = bool;
using AnnotationType = std::string;
using UseDsnFlag = bool;
using DsnType = std::string;
using FileExtType = std::string;
using EvictCacheString = std::string;
using ImportFlag = bool;
using NameTypePair = std::pair<std::string, std::string>;

// sets of wrappers for parametarized testing
static const std::vector<WrapperType> local_wrappers{"csv",
                                                     "parquet",
                                                     "sqlite",
                                                     "postgres",
                                                     "regex_parser"};
static const std::vector<WrapperType> file_wrappers{"csv", "parquet", "regex_parser"};
static const std::vector<WrapperType> s3_wrappers{"csv",
                                                  "parquet",
                                                  "csv_s3_select",
                                                  "regex_parser"};
static const std::vector<WrapperType> csv_s3_wrappers{"csv", "csv_s3_select"};
static const std::vector<WrapperType> odbc_wrappers{"snowflake",
                                                    "sqlite",
                                                    "postgres",
                                                    "redshift",
                                                    "bigquery",
                                                    "hive"};

static const std::string default_table_name = "test_foreign_table";
static const std::string default_table_name_2 = "test_foreign_table_2";
static const std::string default_file_name = "temp_file";

static const std::string default_select = "SELECT * FROM " + default_table_name + ";";

namespace {
// Needs to be a macro since GTEST_SKIP() breaks by invoking "return".

// These need to be done as macros because GTEST_SKIP() invokes "return" in the function
// it is called in as well as setting IsSkipped().
#ifdef EE_FSI_ODBC
#define SKIP_SETUP_IF_ODBC_DISABLED()                                             \
  if (!g_run_odbc) {                                                              \
    skip_teardown_ = true;                                                        \
    GTEST_SKIP()                                                                  \
        << "ODBC tests are disabled by default (enable with '--run-odbc-tests')"; \
  }
#else
#define SKIP_SETUP_IF_ODBC_DISABLED() \
  GTEST_SKIP() << "ODBC tests not supported with this build configuration."
#endif

bool is_regex(const std::string& wrapper_type) {
  return (wrapper_type == "regex_parser");
}

std::string wrapper_file_type(const std::string& wrapper_type) {
  return (is_odbc(wrapper_type) || wrapper_type == "regex_parser") ? "csv" : wrapper_type;
}

FileExtType wrapper_ext(const std::string& wrapper_type) {
  return "." + wrapper_file_type(wrapper_type);
}

void recursive_copy(const std::string& origin, const std::string& dest) {
  bf::create_directory(dest);
  for (bf::directory_iterator file(origin); file != bf::directory_iterator(); ++file) {
    const auto& path = file->path();
    if (bf::is_directory(path)) {
      recursive_copy(path.string(), dest + "/" + path.filename().string());
    } else {
      bf::copy_file(path.string(), dest + "/" + path.filename().string());
    }
  }
}

bool does_cache_contain_chunks(Catalog_Namespace::Catalog* cat,
                               const std::string& table_name,
                               const std::vector<std::vector<int>>& subkeys) {
  // subkey is chunkey without db, table ids
  auto td = cat->getMetadataForTable(table_name, false);
  ChunkKey table_key{cat->getCurrentDB().dbId, td->tableId};
  auto cache = cat->getDataMgr().getPersistentStorageMgr()->getDiskCache();

  for (const auto& subkey : subkeys) {
    auto chunk_key = table_key;
    chunk_key.insert(chunk_key.end(), subkey.begin(), subkey.end());
    if (cache->getCachedChunkIfExists(chunk_key) == nullptr) {
      return false;
    }
  }
  return true;
}

// compare files, adjusting for basepath
bool compare_json_files(const std::string& generated,
                        const std::string& reference,
                        const std::string& basepath) {
  std::ifstream gen_file(generated);
  std::ifstream ref_file(reference);
  // Compare each file line by line
  while (gen_file && ref_file) {
    std::string gen_line;
    std::getline(gen_file, gen_line);
    std::string ref_line;
    std::getline(ref_file, ref_line);
    boost::replace_all(gen_line, basepath, "BASEPATH/");
    boost::algorithm::trim(gen_line);
    boost::algorithm::trim(ref_line);
    if (gen_line.compare(ref_line) != 0) {
      std::cout << "Mismatched json lines \n";
      std::cout << gen_line << "\n";
      std::cout << ref_line << "\n";
      return false;
    }
  }
  if (ref_file || gen_file) {
    std::cerr << "# of lines mismatch\n";
    std::cerr << generated << " vs " << reference << "\n";
    // # of lines mismatch
    return false;
  }
  return true;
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
                      "\"?((?:MULTI)?(?:POINT|LINESTRING|POLYGON)[^\"]+|\\\\N)\"?");
}

std::string get_default_server(const std::string& data_wrapper_type) {
  std::string suffix;
  if (data_wrapper_type == "parquet") {
    suffix = "parquet";
  } else if (data_wrapper_type == "csv") {
    suffix = "delimited";
  } else if (data_wrapper_type == "regex_parser") {
    suffix = "regex_parsed";
  } else {
    UNREACHABLE() << "Unexpected default server data wrapper type: " << data_wrapper_type;
  }
  return "default_local_" + suffix;
}

std::string get_data_wrapper_name(const std::string& data_wrapper_type) {
  std::string data_wrapper;
  if (is_regex(data_wrapper_type)) {
    data_wrapper = "regex_parsed_file";
  } else if (data_wrapper_type == "csv" || data_wrapper_type == "csv_s3_select") {
    data_wrapper = "delimited_file";
  } else if (data_wrapper_type == "parquet") {
    data_wrapper = "parquet_file";
  } else if (is_odbc(data_wrapper_type)) {
    data_wrapper = "odbc";
  } else {
    UNREACHABLE() << "Unexpected data wrapper type: " << data_wrapper_type;
  }
  return data_wrapper;
}

foreign_storage::OptionsMap add_missing_options_for_wrapper(
    const foreign_storage::OptionsMap& options,
    const std::string& data_wrapper_type,
    const std::vector<NameTypePair>& column_pairs,
    const std::string& table_name,
    const std::string& src_path,
    const int32_t order_by_column_index = 0) {
  foreign_storage::OptionsMap new_options = options;
  if (data_wrapper_type == "regex_parser") {
    if (options.find("LINE_REGEX") == options.end()) {
      new_options["LINE_REGEX"] = get_line_regex(column_pairs.size());
    }
    if (options.find("HEADER") == options.end()) {
      new_options["HEADER"] = "TRUE";
    }
  }

  if (is_odbc(data_wrapper_type)) {
    auto odbc_table_name =
        DBHandlerTestFixture::getOdbcTableName(table_name, data_wrapper_type);
    if (options.find("SQL_SELECT") == options.end()) {
      std::stringstream ss;
      ss << "select ";
      size_t i = 0;
      for (auto [name, type] : column_pairs) {
        ss << name << ((++i < column_pairs.size()) ? ", " : " from " + odbc_table_name);
      }
      new_options["SQL_SELECT"] = ss.str();
    }
    if (options.find("SQL_ORDER_BY") == options.end()) {
      CHECK_LT(static_cast<size_t>(order_by_column_index), column_pairs.size());
      std::stringstream ss;
      ss << column_pairs[order_by_column_index].first;
      new_options["SQL_ORDER_BY"] = ss.str();
    }
  } else {
    if (options.find("FILE_PATH") == options.end()) {
      new_options["FILE_PATH"] = src_path;
    }
  }
  return new_options;
}

void make_parquet_file(const std::string& file_name,
                       const std::vector<parquet::Type::type>& col_types,
                       const std::vector<std::vector<std::string>>& rows) {
  foreign_storage::SampleRows sample_rows{{"1", "2"}};
  parquet::WriterProperties::Builder builder;
  std::vector<std::shared_ptr<parquet::schema::Node>> fields;
  for (auto i = 0U; i < col_types.size(); ++i) {
    fields.emplace_back(parquet::schema::PrimitiveNode::Make(
        std::to_string(i), parquet::Repetition::OPTIONAL, col_types.at(i)));
  }
  std::shared_ptr<parquet::schema::GroupNode> schema =
      std::static_pointer_cast<parquet::schema::GroupNode>(
          parquet::schema::GroupNode::Make(
              "schema", parquet::Repetition::REQUIRED, fields));

  std::shared_ptr<arrow::io::FileOutputStream> outfile;
  PARQUET_ASSIGN_OR_THROW(outfile, arrow::io::FileOutputStream::Open(file_name));

  {
    parquet::StreamWriter os{
        parquet::ParquetFileWriter::Open(outfile, schema, builder.build())};
    for (const auto& row : rows) {
      CHECK_EQ(row.size(), col_types.size());
      for (auto i = 0U; i < row.size(); ++i) {
        if (col_types.at(i) == parquet::Type::DOUBLE) {
          os << std::stod(row.at(i));
        } else if (col_types.at(i) == parquet::Type::FLOAT) {
          os << std::stof(row.at(i));
        } else if (col_types.at(i) == parquet::Type::INT32) {
          os << std::stoi(row.at(i));
        } else if (col_types.at(i) == parquet::Type::INT64) {
          os << std::stol(row.at(i));
        } else {
          UNREACHABLE() << "Type unsupported or not yet implemented";
        }
      }
      os << parquet::EndRow;
    }
  }
  PARQUET_THROW_NOT_OK(outfile->Close());
}

std::string parquet_schema_mismatch_error(const std::string& file1,
                                          const std::string& file2) {
  std::stringstream ss;
  ss << "Parquet file \"" << file1
     << "\" has a different schema. Please ensure that all Parquet files use the same "
        "schema. Reference Parquet file: "
     << file2 << ", column name: 1. New Parquet file: " << file1 << ", column name: 1.";
  return ss.str();
}
}  // namespace

/**
 * Helper base class that creates and maintains a temporary directory
 */
class TempDirManager {
 public:
  TempDirManager() {
    bf::remove_all(test_temp_dir);
    bf::create_directory(test_temp_dir);
  }

  ~TempDirManager() { bf::remove_all(test_temp_dir); }

  static void overwriteTempDir(const std::string& source_path) {
    bf::remove_all(test_temp_dir);
    recursive_copy(source_path, test_temp_dir);
  }
};

/**
 * Helper class for creating foreign tables
 */
class ForeignTableTest : public DBHandlerTestFixture {
 protected:
  inline static const std::string DEFAULT_ODBC_SERVER_NAME_ = "temp_odbc";

  std::string wrapper_type_ = "csv";
  bool skip_teardown_ = false;

  void SetUp() override {
    if (is_odbc(wrapper_type_)) {
      SKIP_SETUP_IF_ODBC_DISABLED();
    }
    g_enable_fsi = true;
    DBHandlerTestFixture::SetUp();
#ifdef EE_FSI_ODBC
    setupOdbcIfEnabled();
#endif
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    g_enable_fsi = true;
#ifdef EE_FSI_ODBC
    teardownOdbcIfEnabled();
#endif
    DBHandlerTestFixture::TearDown();
  }

#ifdef EE_FSI_ODBC
  void setupOdbc() {
    CHECK(is_odbc(wrapper_type_));
    createLocalODBCServer(wrapper_type_);
    createODBCUserMapping(wrapper_type_);
    createODBCSchema(wrapper_type_);
  }

  void setupOdbcIfEnabled() {
    if (is_odbc(wrapper_type_)) {
      setupOdbc();
    }
  }

  void teardownOdbc() {
    CHECK(is_odbc(wrapper_type_));
    dropUserMappingIfExists();
    dropLocalODBCServerIfExists();
    dropODBCSchema(wrapper_type_);
  }

  void teardownOdbcIfEnabled() {
    if (is_odbc(wrapper_type_)) {
      teardownOdbc();
    }
  }

  void createLocalODBCServer(const std::string& dsn_name) {
    dropLocalODBCServerIfExists();
    sql("CREATE SERVER " + DEFAULT_ODBC_SERVER_NAME_ +
        " FOREIGN DATA WRAPPER odbc WITH (DATA_SOURCE_NAME = '" + dsn_name + "');");
  }

  void createODBCUserMapping(const std::string& dsn_name) {
    auto [username, password] = getODBCCredentials(dsn_name);
    createUserMappingForDsn(DEFAULT_ODBC_SERVER_NAME_, username, password);
  }

  void dropLocalODBCServerIfExists() {
    sql("DROP SERVER IF EXISTS " + DEFAULT_ODBC_SERVER_NAME_ + ";");
  }

  void dropUserMappingIfExists(
      const std::string& server_name = DEFAULT_ODBC_SERVER_NAME_) {
    std::string error_msg{"Foreign server with name \"" + server_name +
                          "\" does not exist."};
    try {
      sql("DROP USER MAPPING IF EXISTS FOR PUBLIC SERVER " + server_name + ";");
    } catch (const TDBException& e) {
      // If the server does not exist then this request will throw.  This can happen if we
      // skipped the setup for the test.
      assertExceptionMessage(e, error_msg);
    } catch (const std::runtime_error& e) {
      assertExceptionMessage(e, error_msg);
    }
  }
#endif

  static std::string getCreateForeignTableQuery(const std::string& columns,
                                                const std::string& file_name_base,
                                                const std::string& data_wrapper_type,
                                                const int table_number = 0) {
    return getCreateForeignTableQuery(
        columns, {}, file_name_base, data_wrapper_type, table_number);
  }

  static std::string getCreateForeignTableQuery(
      const std::string& columns,
      const foreign_storage::OptionsMap& options,
      const std::string& file_name_base,
      const std::string& data_wrapper_type,
      const int table_number = 0,
      const std::string& table_name = default_table_name,
      const std::string extension = "",
      const std::string& source_dir = getDataFilesPath()) {
    std::string query{"CREATE FOREIGN TABLE " + table_name};
    if (table_number) {
      query += "_" + std::to_string(table_number);
    }

    std::string filename = file_name_base;
    if (extension == "dir") {
      filename += "_" + data_wrapper_type + "_dir";
    } else if (extension.empty()) {
      filename += "." + data_wrapper_type;
    } else {
      filename += "." + extension;
    }

    query += " " + columns + " SERVER " + get_default_server(data_wrapper_type) +
             " WITH (file_path = '" + source_dir + filename + "'";
    for (auto& [key, value] : options) {
      query += ", " + key + " = '" + value + "'";
    }

    // If this is a regex wrapper then we should skip the header.
    if (is_regex(data_wrapper_type)) {
      if (options.find("HEADER") == options.end()) {
        query += ", HEADER = 'TRUE'";
      }
    }
    query += ");";
    return query;
  }

  static void createUserMappingForDsn(const std::string& server_name,
                                      const std::string& username,
                                      const std::string& password) {
    sql("CREATE USER MAPPING FOR PUBLIC SERVER " + server_name + " WITH (username='" +
        username + "', password='" + password + "');");
  }

  static void createUserMappingForCs(const std::string& server_name,
                                     const std::map<std::string, std::string>& pairs,
                                     const std::string& connection_string_suffix = "") {
    CHECK(!pairs.empty());
    auto statement = "CREATE USER MAPPING FOR PUBLIC SERVER " + server_name +
                     " WITH (credential_string='";
    for (auto const& [key, value] : pairs) {
      statement += key + "=" + value + ";";
    }
    statement.pop_back();
    statement += connection_string_suffix + "');";
    sql(statement);
  }

  static void createUserMappingForOdbc(const std::string& server_name,
                                       const std::map<std::string, std::string>& pairs,
                                       const bool use_dsn,
                                       const std::string& connection_string_suffix = "") {
    if (use_dsn) {
      auto username_it = pairs.find("USERNAME");
      auto password_it = pairs.find("PASSWORD");
      CHECK(username_it != pairs.end());
      CHECK(password_it != pairs.end());
      createUserMappingForDsn(server_name, username_it->second, password_it->second);
    } else {
      createUserMappingForCs(server_name, pairs, connection_string_suffix);
    }
  }

  static void createUserMappingForS3(const std::string& server_name,
                                     const std::string& access_key,
                                     const std::string& secret_key,
                                     const std::string session_token = "") {
    sql("CREATE USER MAPPING FOR PUBLIC SERVER " + server_name +
        " WITH (s3_access_key='" + access_key + "', s3_secret_key='" + secret_key +
        (session_token.empty() ? "" : "', s3_session_token='" + session_token) + "');");
  }

  /**
   * Returns a query to create a foreign table.  Creates a source odbc table for odbc
   * datawrappers.
   */
  static std::string createForeignTableQuery(
      const std::vector<NameTypePair>& column_pairs,
      const std::string& src_path,
      const std::string& data_wrapper_type,
      const foreign_storage::OptionsMap options = {},
      const std::string& table_name = default_table_name,
      const std::vector<NameTypePair>& db_specific_column_pairs = {},
      const int order_by_column_index = 0) {
    std::stringstream ss;
    ss << "CREATE FOREIGN TABLE " << table_name << " (";
    ss << column_pairs_to_schema_string(column_pairs) << ") ";
    const auto& stored_column_pairs =
        (db_specific_column_pairs.empty()) ? column_pairs : db_specific_column_pairs;
    if (is_odbc(data_wrapper_type)) {
      createODBCSourceTable(table_name, stored_column_pairs, src_path, data_wrapper_type);
      ss << "SERVER temp_odbc WITH (";
    } else {
      ss << "SERVER " + get_default_server(data_wrapper_type);
      ss << " WITH (";
    }
    auto filled_options = add_missing_options_for_wrapper(options,
                                                          data_wrapper_type,
                                                          stored_column_pairs,
                                                          table_name,
                                                          src_path,
                                                          order_by_column_index);
    size_t i = 0;
    for (auto& [key, value] : filled_options) {
      ss << key << " = '" << value << "'"
         << ((++i < filled_options.size()) ? ", " : ");");
    }
    return ss.str();
  }

  static std::string getDataFilesPath() {
    return bf::canonical(test_binary_file_path + "/../../Tests/FsiDataFiles").string() +
           "/";
  }

  static void sqlCreateForeignTable(const std::string& columns,
                                    const std::string& file_name,
                                    const std::string& data_wrapper_type,
                                    const foreign_storage::OptionsMap options = {},
                                    const int table_number = 0,
                                    const std::string& table_name = default_table_name) {
    sqlDropForeignTable(table_number, table_name);
    auto query = getCreateForeignTableQuery(
        columns, options, file_name, data_wrapper_type, table_number, table_name);
    sql(query);
  }

  static void sqlDropForeignTable(const int table_number = 0,
                                  const std::string& table_name = default_table_name) {
    std::string query{"DROP FOREIGN TABLE IF EXISTS " + table_name};
    if (table_number != 0) {
      query += "_" + std::to_string(table_number);
    }
    sql(query);
  }

  static ChunkKey getChunkKeyFromTable(const Catalog_Namespace::Catalog& cat,
                                       const std::string& table_name,
                                       const ChunkKey& key_suffix) {
    const TableDescriptor* fd = cat.getMetadataForTable(table_name, false);
    ChunkKey key{cat.getCurrentDB().dbId, fd->tableId};
    for (auto i : key_suffix) {
      key.push_back(i);
    }
    return key;
  }

  void queryAndAssertFileNotFoundException(const std::string& file_path,
                                           const std::string& query = "SELECT * FROM " +
                                                                      default_table_name +
                                                                      ";") {
    queryAndAssertException(query,
                            "File or directory \"" + file_path + "\" does not exist.");
  }

  void queryAndAssertExample2Result() {
    std::string query = "SELECT * FROM " + default_table_name + " ORDER BY t, i;";
    TQueryResult result;
    sql(result, query);
    assertResultSetEqual({{"a", i(1), 1.1},
                          {"aa", i(1), 1.1},
                          {"aa", i(2), 2.2},
                          {"aaa", i(1), 1.1},
                          {"aaa", i(2), 2.2},
                          {"aaa", i(3), 3.3}},
                         result);
  }

  void queryAndAssertExample2Count() {
    TQueryResult result;
    sql(result, "SELECT COUNT(*) FROM " + default_table_name + ";");
    assertResultSetEqual({{i(6)}}, result);
  }

  std::vector<std::vector<NullableTargetValue>> getExpectedScalarTypesResult(
      bool allow_coercion) {
    // clang-format off
    std::vector<std::vector<NullableTargetValue>> expected{
        {
         True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f,
         100.1234, "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"
        },
        {
         False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f,
         2.1234, "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"
        },
        {
         True, i(120), i(31000), i(2100000000), i(9100000000000000000),
         (wrapper_type_ == "redshift" ? 1000.12f : 1000.123f),
         100.1, "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"
        },
        {
         i(NULL_BOOLEAN),
         ((!allow_coercion && wrapper_type_ == "postgres") ? i(NULL_SMALLINT) : i(NULL_TINYINT)), // TINYINT
         i(NULL_SMALLINT), i(NULL_INT), i(NULL_BIGINT),
         ((!allow_coercion && wrapper_type_ == "sqlite") ? NULL_DOUBLE : NULL_FLOAT), // FLOAT
         NULL_DOUBLE, Null, Null, Null, Null, Null
        }
      };
    // clang-format on
    return expected;
  }

  void queryAndAssertScalarTypesResult(bool allow_coercion = false) {
    sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY s;",
                        getExpectedScalarTypesResult(allow_coercion));
  }

  void queryAndAssertGeoTypesResult() {
    sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY id;",
                        getExpectedGeoTypesResult());
  }

  std::vector<std::vector<NullableTargetValue>> getExpectedGeoTypesResult() {
    // clang-format off
    return {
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
        i(4), "POINT (2 2)", "MULTIPOINT (5 5,2 2,1 0)", "LINESTRING (2 2,3 3)", "MULTILINESTRING ((2 2,3 3),(4 4,5 5))", "POLYGON ((1 1,3 1,2 3,1 1))",
        "MULTIPOLYGON (((5 5,8 8,5 8,5 5)),((0 0,3 0,0 3,0 0)),((11 11,10 12,10 10,11 11)))"
      },
      {
        i(5), Null, Null, Null, Null, Null, Null
      }
    };
    // clang-format on
  }

  void createForeignTableForGeoTypes(const std::string& data_wrapper_type,
                                     const std::string& extension,
                                     size_t fragment_size = DEFAULT_FRAGMENT_ROWS) {
    // geotypes in odbc data wrappers are currently only supported by text data types
    std::vector<NameTypePair> odbc_columns{};
    if (is_odbc(data_wrapper_type)) {
      odbc_columns = {{"id", "INT"},
                      {"p", "TEXT"},
                      {"mp", "TEXT"},
                      {"l", "TEXT"},
                      {"ml", "TEXT"},
                      {"poly", "TEXT"},
                      {"multipoly", "TEXT"}};
    }
    foreign_storage::OptionsMap options{{"FRAGMENT_SIZE", std::to_string(fragment_size)}};
    if (data_wrapper_type == "regex_parser") {
      options["LINE_REGEX"] = "(\\d+),\\s*" + get_line_geo_regex(6);
    }
    sql(createForeignTableQuery({{"id", "INT"},
                                 {"p", "POINT"},
                                 {"mp", "MULTIPOINT"},
                                 {"l", "LINESTRING"},
                                 {"ml", "MULTILINESTRING"},
                                 {"poly", "POLYGON"},
                                 {"multipoly", "MULTIPOLYGON"}},
                                getDataFilesPath() + "geo_types_valid" + extension,
                                data_wrapper_type,
                                options,
                                default_table_name,
                                odbc_columns,
                                is_odbc(data_wrapper_type) ? true : false));
  }

  void queryAndAssertQuotedIdentifierPairs() {
    TQueryResult result;
    // clang-format off
    sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY id;",{
      {1L}
      });
    // clang-format on
  }
};

class SelectQueryTest : public ForeignTableTest {
 protected:
  void SetUp() override {
    ForeignTableTest::SetUp();
    import_export::delimited_parser::set_max_buffer_resize(max_buffer_resize_);
    sqlDropForeignTable();
    sqlDropForeignTable(0, default_table_name_2);
    sql("DROP SERVER IF EXISTS test_server;");
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    g_enable_fsi = true;
    sqlDropForeignTable();
    sqlDropForeignTable(0, default_table_name_2);
    sql("DROP SERVER IF EXISTS test_server;");
    ForeignTableTest::TearDown();
  }

  template <typename T>
  inline static std::unique_ptr<ChunkMetadata> createChunkMetadata(
      const int column_id,
      const size_t num_bytes,
      const size_t num_elements,
      const T& min,
      const T& max,
      bool has_nulls,
      const std::string& table_name) {
    auto chunk_metadata =
        createChunkMetadata(column_id, num_bytes, num_elements, has_nulls, table_name);
    if (chunk_metadata->sqlType.is_array()) {
      auto saved_sql_type = chunk_metadata->sqlType;
      chunk_metadata->sqlType = saved_sql_type.get_elem_type();
      chunk_metadata->fillChunkStats(min, max, has_nulls);
      chunk_metadata->sqlType = saved_sql_type;
    } else {
      chunk_metadata->fillChunkStats(min, max, has_nulls);
    }
    return chunk_metadata;
  }

  template <typename T>
  inline static std::unique_ptr<ChunkMetadata> createChunkMetadata(
      const int column_id,
      const size_t num_bytes,
      const size_t num_elements,
      const T& min,
      const T& max,
      bool has_nulls) {
    return createChunkMetadata(
        column_id, num_bytes, num_elements, min, max, has_nulls, default_table_name);
  }

  inline static std::unique_ptr<ChunkMetadata> createChunkMetadata(
      const int column_id,
      const size_t num_bytes,
      const size_t num_elements,
      bool has_nulls,
      const std::string& table_name) {
    auto& cat = getCatalog();
    auto foreign_table = cat.getMetadataForTable(table_name, false);
    auto column_descriptor = cat.getMetadataForColumn(foreign_table->tableId, column_id);
    auto chunk_metadata = std::make_unique<ChunkMetadata>();
    chunk_metadata->sqlType = column_descriptor->columnType;
    chunk_metadata->numElements = num_elements;
    chunk_metadata->numBytes = num_bytes;
    chunk_metadata->chunkStats.has_nulls = has_nulls;
    chunk_metadata->chunkStats.min.stringval = nullptr;
    chunk_metadata->chunkStats.max.stringval = nullptr;
    return chunk_metadata;
  }

  inline static std::unique_ptr<ChunkMetadata> createChunkMetadata(
      const int column_id,
      const size_t num_bytes,
      const size_t num_elements,
      bool has_nulls) {
    return createChunkMetadata(
        column_id, num_bytes, num_elements, has_nulls, default_table_name);
  }

  void assertExpectedChunkMetadata(
      const std::map<std::pair<int, int>, std::unique_ptr<ChunkMetadata>>&
          expected_metadata) const {
    assertExpectedChunkMetadata(expected_metadata, default_table_name);
  }

  void assertExpectedChunkMetadata(
      const std::map<std::pair<int, int>, std::unique_ptr<ChunkMetadata>>&
          expected_metadata,
      const std::string& table_name) const {
    auto& cat = getCatalog();
    auto foreign_table = cat.getMetadataForTable(table_name, false);
    if (!foreign_table) {
      throw std::runtime_error("Could not find foreign table: " + table_name);
    }
    auto fragmenter = foreign_table->fragmenter;
    if (!fragmenter) {
      throw std::runtime_error("Fragmenter does not exist for foreign table: " +
                               table_name);
    }
    std::map<std::pair<int, int>, bool> expected_metadata_found;
    for (auto& [k, v] : expected_metadata) {
      expected_metadata_found[k] = false;
    }

    auto query_info = fragmenter->getFragmentsForQuery();
    for (const auto& fragment : query_info.fragments) {
      auto& chunk_metadata_map = fragment.getChunkMetadataMapPhysical();
      for (auto& [col_id, chunk_metadata] : chunk_metadata_map) {
        auto fragment_id = fragment.fragmentId;
        auto column_id = col_id;
        auto fragment_column_ids = std::make_pair(fragment_id, column_id);
        auto expected_metadata_iter = expected_metadata.find(fragment_column_ids);
        EXPECT_NE(expected_metadata_iter, expected_metadata.end())
            << boost::format(
                   "Foreign table chunk metadata not found in expected metadata: "
                   "fragment_id: %d, column_id: %d") %
                   fragment_id % column_id;
        expected_metadata_found[fragment_column_ids] = true;
        EXPECT_EQ(*chunk_metadata, *expected_metadata_iter->second)
            << (boost::format("At fragment_id: %d, column_id: %d") % fragment_id %
                column_id)
            << " Expected: " << *expected_metadata_iter->second
            << ", Found: " << *chunk_metadata;
      }
    }

    for (auto& [k, v] : expected_metadata_found) {
      auto fragment_id = k.first;
      auto column_id = k.second;
      if (!v) {
        ASSERT_TRUE(false) << boost::format(
                                  "Expected chunk metadata not found in foreign table "
                                  "metadata: fragment_id: %d, column_id: %d") %
                                  fragment_id % column_id;
      }
    }
  }

  inline static size_t max_buffer_resize_ =
      import_export::delimited_parser::get_max_buffer_resize();
};

class CacheControllingSelectQueryBaseTest : public SelectQueryTest {
 public:
  inline static std::string cache_path_ =
      to_string(BASE_PATH) + "/" + shared::kDefaultDiskCacheDirName;
  std::optional<File_Namespace::DiskCacheLevel> starting_cache_level_;
  File_Namespace::DiskCacheLevel cache_level_;

  CacheControllingSelectQueryBaseTest(const File_Namespace::DiskCacheLevel& cache_level)
      : cache_level_(cache_level) {}

 protected:
  void resetPersistentStorageMgr(File_Namespace::DiskCacheLevel cache_level) {
    for (auto table_it : getCatalog().getAllTableMetadata()) {
      getCatalog().removeFragmenterForTable(table_it->tableId);
    }
    getCatalog().getDataMgr().resetBufferMgrs(
        {cache_path_, cache_level}, 0, getSystemParameters());
  }

  void SetUp() override {
    // Disable/enable the cache as test param requires
    starting_cache_level_ = getCatalog()
                                .getDataMgr()
                                .getPersistentStorageMgr()
                                ->getDiskCacheConfig()
                                .enabled_level;
    if (starting_cache_level_ && (*starting_cache_level_ != cache_level_)) {
      resetPersistentStorageMgr(cache_level_);
    }
    SelectQueryTest::SetUp();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    SelectQueryTest::TearDown();
    // Reset cache to pre-test conditions
    if (starting_cache_level_ && (*starting_cache_level_ != cache_level_)) {
      resetPersistentStorageMgr(*starting_cache_level_);
    }
  }
};

class CacheControllingSelectQueryTest
    : public CacheControllingSelectQueryBaseTest,
      public ::testing::WithParamInterface<File_Namespace::DiskCacheLevel> {
 public:
  CacheControllingSelectQueryTest() : CacheControllingSelectQueryBaseTest(GetParam()) {}
};

class RecoverCacheQueryTest : public ForeignTableTest {
 public:
  inline static std::string cache_path_ =
      to_string(BASE_PATH) + "/" + shared::kDefaultDiskCacheDirName;
  Catalog_Namespace::Catalog* cat_;
  PersistentStorageMgr* psm_;
  foreign_storage::ForeignStorageCache* cache_ = nullptr;

 protected:
  void resetPersistentStorageMgr(File_Namespace::DiskCacheConfig cache_config) {
    for (auto table_it : cat_->getAllTableMetadata()) {
      cat_->removeFragmenterForTable(table_it->tableId);
    }
    cat_->getDataMgr().resetBufferMgrs(cache_config, 0, getSystemParameters());
    psm_ = cat_->getDataMgr().getPersistentStorageMgr();
    cache_ = psm_->getDiskCache();
  }

  bool isTableDatawrapperRestored(const std::string& name) {
    auto td = getCatalog().getMetadataForTable(name, false);
    ChunkKey table_key{getCatalog().getCurrentDB().dbId, td->tableId};
    return getCatalog()
        .getDataMgr()
        .getPersistentStorageMgr()
        ->getForeignStorageMgr()
        ->isDatawrapperRestored(table_key);
  }

  bool isTableDatawrapperDataOnDisk(const std::string& name) {
    auto td = getCatalog().getMetadataForTable(name, false);
    auto db_id = getCatalog().getCurrentDB().dbId;
    ChunkKey table_key{db_id, td->tableId};
    return bf::exists(getCatalog()
                          .getDataMgr()
                          .getPersistentStorageMgr()
                          ->getDiskCache()
                          ->getSerializedWrapperPath(db_id, td->tableId));
  }

  bool compareTableDatawrapperMetadataToFile(const std::string& name,
                                             const std::string& filepath) {
    auto td = getCatalog().getMetadataForTable(name, false);
    auto db_id = getCatalog().getCurrentDB().dbId;
    ChunkKey table_key{db_id, td->tableId};
    return compare_json_files(getCatalog()
                                  .getDataMgr()
                                  .getPersistentStorageMgr()
                                  ->getDiskCache()
                                  ->getSerializedWrapperPath(db_id, td->tableId),
                              filepath,
                              getDataFilesPath());
  }

  void resetStorageManagerAndClearTableMemory(const ChunkKey& table_key) {
    // Reset cache and clear memory representations.
    resetPersistentStorageMgr({cache_path_, File_Namespace::DiskCacheLevel::fsi});
    cat_->getDataMgr().deleteChunksWithPrefix(table_key, MemoryLevel::CPU_LEVEL);
    cat_->getDataMgr().deleteChunksWithPrefix(table_key, MemoryLevel::GPU_LEVEL);
  }

  std::string getWrapperMetadataPath(const std::string& prefix,
                                     const std::string& data_wrapper_type = {}) {
    std::string path = getDataFilesPath() + "/wrapper_metadata/" + prefix;
    if (!data_wrapper_type.empty()) {
      path += "_" + data_wrapper_type;
    }
    return path + ".json";
  }

  ChunkKey getTestTableKey() {
    auto& catalog = getCatalog();
    auto td = catalog.getMetadataForTable(default_table_name, false);
    CHECK(td);
    return ChunkKey{catalog.getDatabaseId(), td->tableId};
  }

  void setOldDataWrapperMetadata(const std::string& table_name,
                                 const std::string& file_name_prefix) {
    auto& catalog = getCatalog();
    auto disk_cache = catalog.getDataMgr().getPersistentStorageMgr()->getDiskCache();
    ASSERT_NE(disk_cache, nullptr);
    auto db_id = catalog.getDatabaseId();
    auto td = getCatalog().getMetadataForTable(table_name, false);
    ASSERT_NE(td, nullptr);
    auto wrapper_metadata_path = disk_cache->getSerializedWrapperPath(db_id, td->tableId);
    ASSERT_TRUE(boost::filesystem::exists(wrapper_metadata_path));

    auto file_name_suffix = is_regex(wrapper_type_) ? "csv" : wrapper_type_;
    auto prefix = (boost::filesystem::path("old") / file_name_prefix).string();
    auto old_wrapper_metadata_path = getWrapperMetadataPath(prefix, file_name_suffix);
    ASSERT_TRUE(boost::filesystem::exists(old_wrapper_metadata_path));

    // Write content from the old wrapper metadata test file, replacing "BASEPATH" with
    // the actual base path value.
    boost::filesystem::remove(wrapper_metadata_path);
    std::ofstream new_file{wrapper_metadata_path};
    std::ifstream old_file{old_wrapper_metadata_path};
    std::string line;
    while (std::getline(old_file, line)) {
      static std::regex base_path_regex{"BASEPATH"};
      new_file << std::regex_replace(line, base_path_regex, getDataFilesPath());
    }
  }

  void SetUp() override {
    ForeignTableTest::SetUp();
    cat_ = &getCatalog();
    psm_ = cat_->getDataMgr().getPersistentStorageMgr();
    cache_ = psm_->getDiskCache();
    sqlDropForeignTable();
    cache_->clear();
  }

  void TearDown() override {
    if (boost::filesystem::exists(test_dir_)) {
      boost::filesystem::remove_all(test_dir_);
    }
    if (skip_teardown_) {
      return;
    }
    sqlDropForeignTable();
    if (cache_) {
      // Cache may not exist if SetUp() was skipped.
      cache_->clear();
    }
    ForeignTableTest::TearDown();
  }

  inline static boost::filesystem::path test_dir_{test_temp_dir + "recover_test_dir"};
};

TEST_F(RecoverCacheQueryTest, RecoverWithoutWrappers) {
  std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                      " (t TEXT, i BIGINT[]) "s +
                      "SERVER default_local_delimited WITH (file_path = '" +
                      getDataFilesPath() + "/" + "example_1_dir_archives/');";
  sql(query);
  auto td = cat_->getMetadataForTable(default_table_name, false);
  ChunkKey key{cat_->getCurrentDB().dbId, td->tableId, 1, 0};
  ChunkKey table_key{cat_->getCurrentDB().dbId, td->tableId};

  sqlAndCompareResult("SELECT * FROM " + default_table_name + "  ORDER BY t;",
                      {{"a", array({i(1), i(1), i(1)})},
                       {"aa", array({NULL_BIGINT, i(2), i(2)})},
                       {"aaa", array({i(3), NULL_BIGINT, i(3)})}});

  // Reset cache and clear memory representations.
  resetStorageManagerAndClearTableMemory(table_key);
  ASSERT_FALSE(isTableDatawrapperRestored(default_table_name));

  sqlAndCompareResult("SELECT * FROM " + default_table_name + "  ORDER BY t;",
                      {{"a", array({i(1), i(1), i(1)})},
                       {"aa", array({NULL_BIGINT, i(2), i(2)})},
                       {"aaa", array({i(3), NULL_BIGINT, i(3)})}});

  ASSERT_EQ(cache_->getNumCachedChunks(), 3U);    // 2 data + 1 index chunk
  ASSERT_EQ(cache_->getNumCachedMetadata(), 2U);  // Only 2 metadata
  ASSERT_TRUE(isTableDatawrapperRestored(default_table_name));
}

TEST_F(RecoverCacheQueryTest, ErrorDuringRecovery) {
  boost::filesystem::create_directory(test_dir_);
  boost::filesystem::copy_file(getDataFilesPath() + "0.csv", test_dir_ / "0.csv");
  boost::filesystem::copy_file(getDataFilesPath() + "1.csv", test_dir_ / "1.csv");

  std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                      " (i INTEGER) SERVER default_local_delimited "
                      "WITH (file_path = '" +
                      test_dir_.string() + "');";
  sql(query);
  auto td = cat_->getMetadataForTable(default_table_name, false);
  ChunkKey table_key{cat_->getCurrentDB().dbId, td->tableId};

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY i;",
                      {{i(0)}, {i(1)}});

  // Clear cached table chunks and reset cache.
  ChunkMetadataVector metadata_vector;
  cache_->getCachedMetadataVecForKeyPrefix(metadata_vector, table_key);
  for (const auto& [chunk_key, metadata] : metadata_vector) {
    cache_->eraseChunk(chunk_key);
  }
  resetStorageManagerAndClearTableMemory(table_key);
  ASSERT_FALSE(isTableDatawrapperRestored(default_table_name));

  // Removing one of the referenced files should cause an error during cache recovery.
  // Error should be gracefully handled without interrupting the query.
  auto deleted_file_path = test_dir_ / "0.csv";
  boost::filesystem::remove_all(deleted_file_path);
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";", {{i(1)}});

  ASSERT_EQ(cache_->getNumCachedChunks(), size_t(1));
  ASSERT_EQ(cache_->getNumCachedMetadata(), size_t(1));
  ASSERT_FALSE(isTableDatawrapperRestored(default_table_name));

  // Subsequent query after cache recovery error would previously cause a crash.
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";", {{i(1)}});

  ASSERT_EQ(cache_->getNumCachedChunks(), size_t(1));
  ASSERT_EQ(cache_->getNumCachedMetadata(), size_t(1));
}

#ifdef EE_FSI_ODBC
class OdbcConnectTest : public RecoverCacheQueryTest {
 protected:
  inline static const std::string UNAUTHORIZED_USER_ = "odbc_auth_test_unauthorized_user";
  inline static const std::string AUTHORIZED_USER_ = "odbc_auth_test_authorized_user";
  inline static const std::string USER_PASSWORD_ = "odbc_auth_test_user_password";

  inline static const std::string SERVER_NAME_ = "odbc_server";
  inline static const std::string DATA_WRAPPER_NAME_ = "odbc";

  static void SetUpTestSuite() {
    if (!g_run_odbc) {
      return;
    }
    // clang-format off
    /*
    Test tables and test users in (Postgres, ...) required by this test suite are
    automatically setup. This setup stage has a number of pre-requisites such as
    privileges & configurations to function properly. The setup varies depending on the
    db.

    Postgres:
      Overall Requirements:
        -A database where test tables can be created.
        -A user which has 'Create role' attribute as well as connect/select privilege on tables in the database.
        -'.odbc.ini' file which points to the afformentioned database and user.
        -'pg_hba.conf' without peer authentication method (this allows postges to be used
          with users other than your current unix user).

      example ~/.odbc.ini:
        [postgres]                 # or postgis
        Driver=/.../psqlodbca.so
        host=localhost             # not required
        port=5432
        Database={$db_name}        # set to a db which exists

      example /etc/postgresql/13/main/pg_hba.conf:
        local   all             postgres                                trust       # default: 'peer'
        local   all             all                                     trust       # default: 'peer'
        host    all             all             127.0.0.1/32            md5
        host    all             all             ::1/128                 md5
        local   replication     all                                     trust       # default: 'peer'
        host    replication     all             127.0.0.1/32            md5
        host    replication     all             ::1/128                 md5
      NOTE: run 'sudo service postgresql restart` in order to reload configuration changes.
    */
    // clang-format on
    DBHandlerTestFixture::SetUpTestSuite();
    dropUsers();
    dropTables();
    createTables();
    createUsers();
  }

  static void TearDownTestSuite() {
    if (!g_run_odbc) {
      return;
    }
    dropUsers();
    dropTables();
    DBHandlerTestFixture::TearDownTestSuite();
  }

  void SetUp() override { RecoverCacheQueryTest::SetUp(); }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sql("DROP FOREIGN TABLE IF EXISTS foreign_selectable_table;");
    dropUserMappingIfExists(SERVER_NAME_);
    sql("DROP SERVER IF EXISTS " + SERVER_NAME_ + ";");
    RecoverCacheQueryTest::TearDown();
  }

  static void runSqlNoException(
      const std::unique_ptr<foreign_storage::OdbcConnection>& pg_connection,
      const std::string& sql) {
    try {
      pg_connection->runSqlAllowSuccessWithInfo(sql);
    } catch (const foreign_storage::ForeignStorageException& e) {
      // some odbc drivers will throw a -1 on an "if exists" type of query.
    }
  }

  static void dropUsers() {
    auto pg_connection = createODBCConnection("postgres");
    runSqlNoException(pg_connection, "DROP OWNED BY " + UNAUTHORIZED_USER_ + ";");
    runSqlNoException(pg_connection, "DROP OWNED BY " + AUTHORIZED_USER_ + ";");

    runSqlNoException(pg_connection, "DROP USER IF EXISTS " + UNAUTHORIZED_USER_ + ";");
    runSqlNoException(pg_connection, "DROP USER IF EXISTS " + AUTHORIZED_USER_ + ";");
  }

  static void createUsers() {
    auto pg_connection = createODBCConnection("postgres");
    pg_connection->runSqlAllowSuccessWithInfo("CREATE USER " + UNAUTHORIZED_USER_ + ";");
    pg_connection->runSqlAllowSuccessWithInfo("CREATE USER " + AUTHORIZED_USER_ +
                                              " WITH PASSWORD '" + USER_PASSWORD_ + "';");
    pg_connection->runSqlAllowSuccessWithInfo(
        "do $$ begin execute format('grant create, connect on database %I to %I', "
        "current_database(), '" +
        AUTHORIZED_USER_ + "'); end; $$;");
    pg_connection->runSqlAllowSuccessWithInfo("GRANT USAGE ON SCHEMA public TO " +
                                              AUTHORIZED_USER_ + ";");
    pg_connection->runSqlAllowSuccessWithInfo(
        "GRANT SELECT ON public.selectable_table TO " + AUTHORIZED_USER_ + ";");
  }

  static void dropTables() {
    auto pg_connection = createODBCConnection("postgres");
    runSqlNoException(pg_connection, "DROP TABLE IF EXISTS public.selectable_table;"s);
  }

  static void createTables() {
    auto pg_connection = createODBCConnection("postgres");
    pg_connection->runSqlAllowSuccessWithInfo(
        "CREATE TABLE public.selectable_table(i int);");
    pg_connection->runSqlAllowSuccessWithInfo(
        "INSERT INTO public.selectable_table VALUES(1);");
    pg_connection->runSqlAllowSuccessWithInfo(
        "INSERT INTO public.selectable_table VALUES(2);");
    pg_connection->runSqlAllowSuccessWithInfo(
        "INSERT INTO public.selectable_table VALUES(3);");
    pg_connection->runSqlAllowSuccessWithInfo(
        "INSERT INTO public.selectable_table VALUES(4);");
  }

  void setupForeignServer(const std::string& dsn_name, const bool use_dsn) {
    sql("DROP SERVER IF EXISTS " + SERVER_NAME_ + ";");
    sql("CREATE SERVER " + SERVER_NAME_ + " FOREIGN DATA WRAPPER " + DATA_WRAPPER_NAME_ +
        " WITH (" + (use_dsn ? "DATA_SOURCE_NAME='" : "CONNECTION_STRING='DSN=") +
        dsn_name + "');");
    sql("CREATE FOREIGN TABLE foreign_selectable_table(i INTEGER) SERVER " +
        SERVER_NAME_ +
        " WITH (sql_select = 'select * from public.selectable_table', sql_order_by = "
        "'i');");
  }

  void sqlSelectAndAssertSuccess() {
    TQueryResult result;
    sql(result, "SELECT * FROM foreign_selectable_table;");
    assertResultSetEqual({{i(1)}, {i(2)}, {i(3)}, {i(4)}}, result);
  }

  void sqlSelectAndAssertRoleDoesNotExist() {
    try {
      sql("SELECT * FROM foreign_selectable_table;");
    } catch (const TDBException& e) {
      std::regex pattern{"role \".*\" does not exist"};
      std::string msg{e.what()};
      ASSERT_TRUE(std::regex_search(msg, pattern));
    }
  }

  void sqlSelectAndAssertPermissionDeniedFailure(const std::string& username) {
    try {
      sql("SELECT * FROM foreign_selectable_table;");
    } catch (const TDBException& e) {
      std::string expected_errPostgres{
          "TException - service has thrown: TDBException(error_msg="
          "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] [Odbc error "
          "SQLSTATE = [42501]. Native Error Code = [1]. Details:\"ERROR: permission "
          "denied for table selectable_table;\nError while executing the query\"] .Extra "
          "details [select count(1) from (select * from public.selectable_table) as "
          "alias_name])"};
      std::string msg{e.what()};
      ASSERT_EQ(msg, expected_errPostgres);
    }
  }
};

class OdbcConnectAuthenticateTest
    : public OdbcConnectTest,
      public ::testing::WithParamInterface<std::tuple<DsnType, UseDsnFlag>> {
 protected:
  void SetUp() override {
    const auto [dsn_name, use_dsn] = GetParam();
    wrapper_type_ = dsn_name;
    SKIP_SETUP_IF_ODBC_DISABLED();
    OdbcConnectTest::SetUp();
    setupForeignServer(dsn_name, use_dsn);
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    OdbcConnectTest::TearDown();
  }
};

// '/Tests/FsiDataFiles/sqlite.db' does not support authentication
INSTANTIATE_TEST_SUITE_P(OdbcConnectAuthenticateTest,
                         OdbcConnectAuthenticateTest,
                         ::testing::Combine(::testing::Values("postgres"),
                                            ::testing::Values(true, false)),
                         [](const auto& info) {
                           std::stringstream ss;
                           ss << std::get<0>(info.param) << "_"
                              << std::get<1>(info.param);
                           return ss.str();
                         });

TEST_P(OdbcConnectAuthenticateTest, WithoutUserMapping) {
  sqlSelectAndAssertRoleDoesNotExist();
}

TEST_P(OdbcConnectAuthenticateTest, UnauthorizedUser) {
  createUserMappingForOdbc(
      SERVER_NAME_,
      {{"USERNAME", UNAUTHORIZED_USER_}, {"PASSWORD", USER_PASSWORD_}},
      std::get<1>(GetParam()));
  sqlSelectAndAssertPermissionDeniedFailure(UNAUTHORIZED_USER_);
}

TEST_P(OdbcConnectAuthenticateTest, AuthorizedUser) {
  createUserMappingForOdbc(SERVER_NAME_,
                           {{"USERNAME", AUTHORIZED_USER_}, {"PASSWORD", USER_PASSWORD_}},
                           std::get<1>(GetParam()));
  sqlSelectAndAssertSuccess();
}

class OdbcConnectionStringValidityTest : public OdbcConnectTest,
                                         public ::testing::WithParamInterface<DsnType> {
 protected:
  void SetUp() override {
    wrapper_type_ = GetParam();
    SKIP_SETUP_IF_ODBC_DISABLED();
    OdbcConnectTest::SetUp();
    setupForeignServer(GetParam(), false);
  }
};

// '/Tests/FsiDataFiles/sqlite.db' does not support authentication
INSTANTIATE_TEST_SUITE_P(OdbcConnectionStringValidityTest,
                         OdbcConnectionStringValidityTest,
                         ::testing::Values("postgres"),
                         [](const auto& info) { return info.param; });

TEST_P(OdbcConnectionStringValidityTest, ValidSuffix1) {
  createUserMappingForCs(
      SERVER_NAME_, {{"USERNAME", AUTHORIZED_USER_}, {"PASSWORD", USER_PASSWORD_}}, "");
  sqlSelectAndAssertSuccess();
}

TEST_P(OdbcConnectionStringValidityTest, ValidSuffix2) {
  createUserMappingForCs(
      SERVER_NAME_, {{"USERNAME", AUTHORIZED_USER_}, {"PASSWORD", USER_PASSWORD_}}, ";");
  sqlSelectAndAssertSuccess();
}

TEST_P(OdbcConnectionStringValidityTest, ValidSuffix3) {
  createUserMappingForCs(SERVER_NAME_,
                         {{"USERNAME", AUTHORIZED_USER_}, {"PASSWORD", USER_PASSWORD_}},
                         ";    ");
  sqlSelectAndAssertSuccess();
}

class OdbcSelectTest : public SelectQueryTest,
                       public ::testing::WithParamInterface<WrapperType> {
 protected:
  void SetUp() override {
    wrapper_type_ = GetParam();
    SKIP_SETUP_IF_ODBC_DISABLED();
    SelectQueryTest::SetUp();
  }
};

INSTANTIATE_TEST_SUITE_P(OdbcSelect,
                         OdbcSelectTest,
                         ::testing::ValuesIn(odbc_wrappers),
                         [](const auto& info) { return info.param; });

TEST_P(OdbcSelectTest, NegativeDecimal) {
  if (wrapper_type_ == "sqlite") {
    GTEST_SKIP() << "test not valid for sqlite";
  }
  std::vector<NameTypePair> column_pairs = {{"negative_decimal", "DECIMAL(9,6)"}};
  sql(createForeignTableQuery(
      column_pairs, getDataFilesPath() + "negative_decimal.csv", GetParam()));
  sqlAndCompareResult(
      "SELECT * FROM " + default_table_name + " ORDER BY negative_decimal;",
      {
          {-123.234},
          {678.912345},
      });
}

TEST_P(OdbcSelectTest, SmallDictNulls) {
  sql(createForeignTableQuery({{"a", "TEXT ENCODING DICT(8)"},
                               {"b", "TEXT ENCODING DICT(16)"},
                               {"c", "TEXT ENCODING DICT(32)"},
                               {"d", "TEXT"}},
                              getDataFilesPath() + "csv_nulls.csv",
                              GetParam()));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY a;",
                      {{Null, Null, Null, Null}});
}

TEST_P(OdbcSelectTest, SelectCharColumn) {
  if (wrapper_type_ == "bigquery") {
    GTEST_SKIP() << "char data type not supported.";
  }
  sql(createForeignTableQuery({{"c", "TEXT"}},
                              getDataFilesPath() + "a.csv",
                              GetParam(),
                              {},
                              default_table_name,
                              {{"c", "CHAR"}}));
  std::string query = "SELECT * FROM " + default_table_name + ";";
  TQueryResult result;
  sql(result, query);
  assertResultSetEqual({{"a"}}, result);
}

TEST_P(OdbcSelectTest, QuotedIdentifier) {
  sql(createForeignTableQuery({{"id", "BIGINT"}},
                              getDataFilesPath() + "1.csv",
                              GetParam(),
                              {},
                              default_table_name,
                              {{quoted_identifier(wrapper_type_, "iD"), "BIGINT"}}));
  std::string query = "SELECT * FROM " + default_table_name + ";";
  TQueryResult result;
  sql(result, query);
  assertResultSetEqual({{1L}}, result);
}

TEST_P(OdbcSelectTest, GroupByQueryHighPrecisionTimestamp) {
  if (GetParam() == "sqlite") {
    GTEST_SKIP();
  }

  sql(createForeignTableQuery(
      {{"pickup_datetime", "TIMESTAMP (6)"}, {"passenger_count", "SMALLINT"}},
      getDataFilesPath() + "trips_mq03.csv",
      GetParam()));
  std::string query =
      "SELECT passenger_count, extract( year from pickup_datetime ) AS pickup_year, "
      "count(*) FROM " +
      default_table_name +
      " GROUP BY passenger_count, pickup_year ORDER BY passenger_count;";
  TQueryResult result;
  sql(result, query);
  assertResultSetEqual({{1L, 2011L, 4L}, {2L, 2011L, 1L}}, result);
}

TEST_P(OdbcSelectTest, WithoutOrderBy) {
  queryAndAssertException(
      "CREATE FOREIGN TABLE " + default_table_name +
          " (i BIGINT) SERVER temp_odbc WITH (SQL_SELECT = 'select * from table');",
      "Foreign table options must contain a value for \"SQL_ORDER_BY\".");
}

TEST_P(OdbcSelectTest, WithoutSqlSelect) {
  queryAndAssertException(
      "CREATE FOREIGN TABLE " + default_table_name +
          " (i BIGINT) SERVER temp_odbc WITH (SQL_ORDER_BY = 'i');",
      "Foreign table options must contain a value for \"SQL_SELECT\".");
}

TEST_P(OdbcSelectTest, WithBufferSizeOption) {
  if (GetParam() == "snowflake") {
    GTEST_SKIP() << "Test expects INTEGER size of 4 rather than snowflake's 38";
  }
  sql(createForeignTableQuery(
      {{"i", "INT"}},
      getDataFilesPath() + "two_row_1_2.csv",
      GetParam(),
      {{"buffer_size", wrapper_type_ == "bigquery" ? "8" : "4"}}));

  TQueryResult result;
  sql(result, "SELECT i FROM " + default_table_name + " order by i;");

  // clang-format off
  assertResultSetEqual({{i(1)},
                        {i(2)}},
                       result);
  // clang-format on
}

TEST_P(OdbcSelectTest, WithBufferSizeLessThanRowSize) {
  if (GetParam() == "snowflake") {
    GTEST_SKIP() << "Test expects INTEGER size of 4 rather than snowflake's 38";
  }
  sql(createForeignTableQuery({{"i", "INT"}},
                              getDataFilesPath() + "two_row_1_2.csv",
                              GetParam(),
                              {{"buffer_size", "1"}}));

  std::string exception_msg =
      "`BUFFER_SIZE` specified is too small to fetch at least one element of required "
      "size ";
  exception_msg += wrapper_type_ == "bigquery" ? "8" : "4";
  exception_msg +=
      " bytes in HeavyDB column 'i', please specify larger `BUFFER_SIZE` currently it is "
      "1 bytes. Foreign table: test_foreign_table";

  queryAndAssertException("SELECT i FROM " + default_table_name + " order by i;",
                          exception_msg);
}

TEST_P(OdbcSelectTest, WithBufferSizeOptionAndStringData) {
  sql(createForeignTableQuery({{"txt", "TEXT"}, {"quoted_txt", "TEXT"}},
                              getDataFilesPath() + "non_quoted.csv",
                              GetParam(),
                              {{"buffer_size", "100"}}));

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY txt;");

  // clang-format off
  assertResultSetEqual({{"text_1","text_1"},
                        {"text_2","text_2"},
                        {"text_3","text_3"}},
                       result);
  // clang-format on
}

TEST_P(OdbcSelectTest, WithBufferSizeOptionLessThanRowSizeAndStringData) {
  sql(createForeignTableQuery({{"txt", "TEXT"}, {"quoted_txt", "TEXT"}},
                              getDataFilesPath() + "non_quoted.csv",
                              GetParam(),
                              {{"buffer_size", "1"}}));

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY txt;");

  // clang-format off
  assertResultSetEqual({{"text_1","text_1"},
                        {"text_2","text_2"},
                        {"text_3","text_3"}},
                       result);
  // clang-format on
}

TEST_P(OdbcSelectTest, OdbcSqlSelectWithQuoteEscape) {
  sql(createForeignTableQuery(
      {{"pickup_datetime", "TIMESTAMP (0)"}, {"passenger_count", "INT"}},
      getDataFilesPath() + "trips_mq03.csv",
      GetParam(),
      {{"sql_select",
        "select pickup_datetime, passenger_count from " +
            getOdbcTableName(default_table_name, wrapper_type_) +
            " where pickup_datetime > ''2011-06-19 00:00:00'' AND pickup_datetime < "
            "''2011-06-28 00:00:00''"}}));

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY pickup_datetime;");

  assertResultSetEqual({{"2011-06-19 17:52:31", i(1)}, {"2011-06-27 16:54:41", i(1)}},
                       result);
}

TEST_P(OdbcSelectTest, OdbcWithMaxBufferSizeOptionLessThanRowSizeAndStringData) {
  foreign_storage::OdbcConnection::max_buffer_resize_limit_ = 4;
  sql(createForeignTableQuery({{"txt", "TEXT"}, {"quoted_txt", "TEXT"}},
                              getDataFilesPath() + "non_quoted.csv",
                              GetParam(),
                              {{"buffer_size", "1"}}));

  queryAndAssertException(
      "SELECT * FROM " + default_table_name + " ORDER BY txt;",
      "`BUFFER_SIZE` specified is too small to fetch at "
      "least one element of required size 7 bytes in HeavyDB column "
      "'txt', please specify "
      "larger `BUFFER_SIZE` currently it is 1 bytes. Foreign table: test_foreign_table");
}

TEST_P(OdbcSelectTest, OdbcColumnTypeMismatch) {
  if (GetParam() == "snowflake") {
    GTEST_SKIP() << "Test expects column name as txt snowflake provides TXT";
  }
  sql(createForeignTableQuery({{"i", "INT"}},
                              getDataFilesPath() + "1" + wrapper_ext(GetParam()),
                              GetParam(),
                              {},
                              default_table_name,
                              {{"txt", "TEXT"}}));
  std::string msg =
      "Remote database column 'txt' mapped onto HeavyDB column 'i' not "
      "currently supported by ODBC foreign storage interface. Remote column type = "
      "[Column name [txt], dimension [0], type [";
  if (wrapper_type_ == "redshift") {
    msg += "-10";
  } else if (wrapper_type_ == "bigquery" || wrapper_type_ == "hive") {
    msg += "12";
  } else {
    msg += "-1";
  }
  msg +=
      "]] HeavyDB column type = [HeavyDB Catalog: column name [i], type [INTEGER], type "
      "code [INT], dimension [0]]";
  queryAndAssertException("SELECT * FROM " + default_table_name + ";", msg);
}

TEST_P(OdbcSelectTest, OdbcInvalidColumnName) {
  if (GetParam() == "snowflake") {
    GTEST_SKIP() << "snowflake error msg not implemented";
  }
  const std::string& table_name = default_table_name;
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "BIGINT"}, {"f", "DOUBLE"}},
                              getDataFilesPath() + "example_2" + wrapper_ext(GetParam()),
                              GetParam(),
                              {{"sql_select",
                                "select invalid_column from " +
                                    getOdbcTableName(table_name, wrapper_type_) + ";"}},
                              table_name));

  queryAndAssertExceptionWithParam(
      "SELECT * FROM " + table_name + ";",
      GetParam(),
      {{"sqlite",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] "
        "[Odbc error SQLSTATE = [HY000]. Native Error Code = [1]. Details:\"no such "
        "column: invalid_column (1)\"] .Extra details [select invalid_column from " +
            table_name + "]"},
       {"postgres",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] "
        "[Odbc error SQLSTATE = [42703]. Native Error Code = [1]. Details:\"ERROR: "
        "column \"invalid_column\" does not exist;\nNo query has been executed with that "
        "handle\"]"},
       {"redshift",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] "
        "[Odbc error SQLSTATE = [42703]. Native Error Code = [30]. "
        "Details:\"[Amazon][Amazon Redshift] (30) Error occurred while trying to execute "
        "a query: [SQLState 42703] ERROR:  column \"invalid_column\" does not exist in " +
            table_name + "\n\"] .Extra details [select invalid_column from " +
            getOdbcTableName(table_name, "redshift") + "]"},
       {"bigquery",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] [Odbc error "
        "SQLSTATE = [42000]. Native Error Code = [70]. Details:\"[Simba][BigQuery] (70) "
        "Invalid query: Unrecognized name: invalid_column at [1:8]\"] .Extra details "
        "[select invalid_column from " +
            getOdbcTableName(table_name, "bigquery") + "]"},
       {"hive",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] [Odbc error "
        "SQLSTATE = [42000]. Native Error Code = [80]. Details:\"[Cloudera][Hardy] (80) "
        "Syntax or semantic analysis error thrown in server while executing query. Error "
        "message from server: Error while compiling statement: FAILED: SemanticException "
        "[Error 10004]: Line 1:7 Invalid table alias or column reference "
        "'invalid_column': (possible column names are: t, i, f)\"] .Extra details "
        "[select invalid_column from " +
            getOdbcTableName(table_name, "hive") + "]"}});
}

TEST_P(OdbcSelectTest, ReloadDataWrapperOnDropUserMapping) {
  if (wrapper_type_ == "sqlite" || wrapper_type_ == "bigquery") {
    GTEST_SKIP() << "User mapping not required to access rdms";
  }

  sql(createForeignTableQuery(
      {{"i", "INT"}}, getDataFilesPath() + "two_row_1_2.csv", wrapper_type_));
  TQueryResult result;
  sql(result, "SELECT i FROM " + default_table_name + " order by i;");
  assertResultSetEqual({{i(1)}, {i(2)}}, result);
  sql("DROP USER MAPPING FOR PUBLIC SERVER temp_odbc;");

  std::regex pattern;
  if (wrapper_type_ == "postgres" || wrapper_type_ == "hive") {
    pattern = "role \".*\" does not exist";
  } else if (wrapper_type_ == "redshift") {
    pattern =
        "Unable to establish connection with data source\\. Missing settings: "
        "\\{\\[PWD\\] \\[UID\\]\\}";
  } else if (wrapper_type_ == "snowflake") {
    pattern = "Required setting 'UID' is not present in the connection settings.";
  } else {
    UNREACHABLE();
  }

  try {
    sql("SELECT i FROM " + default_table_name + " order by i;");
  } catch (const TDBException& e) {
    std::string msg{e.what()};
    ASSERT_TRUE(std::regex_search(msg, pattern));
  }
}

TEST_P(OdbcSelectTest, LegacyOrderBy) {
  sql(createForeignTableQuery(
      {{"i", "INT"}}, getDataFilesPath() + "two_row_1_2.csv", GetParam()));

  // Need to edit the options directly, since they are validated otherwise.
  auto cat = &getCatalog();
  auto td = const_cast<foreign_storage::ForeignTable*>(
      cat->getForeignTable(default_table_name));
  td->options.erase("SQL_ORDER_BY");

  queryAndAssertException(
      "SELECT count(*) FROM " + default_table_name,
      "Odbc-backed foreign tables require an \"SQL_ORDER_BY\" option to specify the odbc "
      "result order.  Please add one to table \"" +
          default_table_name +
          "\" using the \"ALTER FOREIGN TABLE SET (SQL_ORDER_BY='')\" command.");
}

TEST_P(OdbcSelectTest, LegacyOrderByAltered) {
  sql(createForeignTableQuery(
      {{"i", "INT"}}, getDataFilesPath() + "two_row_1_2.csv", GetParam()));
  auto cat = &getCatalog();
  auto td = const_cast<foreign_storage::ForeignTable*>(
      cat->getForeignTable(default_table_name));
  td->options.erase("SQL_ORDER_BY");

  sql("ALTER FOREIGN TABLE " + default_table_name + " SET (SQL_ORDER_BY = 'i');");
  sqlAndCompareResult("SELECT i FROM " + default_table_name, {{i(1)}, {i(2)}});
}

class OdbcSelectTimeTest : public SelectQueryTest,
                           public ::testing::WithParamInterface<WrapperType> {
 protected:
  void SetUp() override {
    wrapper_type_ = GetParam();
    SKIP_SETUP_IF_ODBC_DISABLED();
    SelectQueryTest::SetUp();
  }

  bool hasTimestamp9() { return wrapper_type_ == "snowflake"; }

  void testInvalidCoercions(const std::string& source_precision,
                            const std::string& target_precision,
                            const std::string& test_file,
                            const std::vector<NameTypePair>& remote_schema) {
    std::string column_name = "t_"s + source_precision;
    sqlDropForeignTable();
    sql(createForeignTableQuery(
        {{column_name, "TIMESTAMP(" + target_precision + ")"}},
        test_file,
        wrapper_type_,
        {{"sql_select",
          "SELECT " + column_name + " FROM " +
              getOdbcTableName(default_table_name, wrapper_type_) + " ORDER BY " +
              column_name + ";"}},
        default_table_name,
        remote_schema));

    queryAndAssertException(
        "SELECT * FROM " + default_table_name + " ORDER BY " + column_name + ";",
        "Remote database column '" + column_name + "' mapped onto HeavyDB column '" +
            column_name +
            "' not currently supported by ODBC foreign storage interface. Remote column "
            "type = [Column name [" +
            column_name + "], dimension [" + source_precision +
            "], type [93]] HeavyDB column type = [HeavyDB Catalog: column name [" +
            column_name + "], type [TIMESTAMP(" + target_precision +
            ")], type code [TIMESTAMP], dimension [" + target_precision + "]]",
        true);
  }

  // Remote Schemas for test files
  inline static const std::vector<NameTypePair> timestamp_range_validation_schema_ = {
      {"t_32fixed", "TIMESTAMP(0)"},
      {"t_0", "TIMESTAMP(0)"},
      {"t_1", "TIMESTAMP(1)"},
      {"t_2", "TIMESTAMP(2)"},
      {"t_3", "TIMESTAMP(3)"},
      {"t_4", "TIMESTAMP(4)"},
      {"t_5", "TIMESTAMP(5)"},
      {"t_6", "TIMESTAMP(6)"}};
  inline static const std::vector<NameTypePair> timestamp_coercion_32fixed_schema_ = {
      {"t_0", "TIMESTAMP(0)"},
      {"t_1", "TIMESTAMP(1)"},
      {"t_2", "TIMESTAMP(2)"},
      {"t_3", "TIMESTAMP(3)"},
      {"t_4", "TIMESTAMP(4)"},
      {"t_5", "TIMESTAMP(5)"},
      {"t_6", "TIMESTAMP(6)"}};
  inline static const std::vector<NameTypePair> extended_schema_ = {
      {"t_7", "TIMESTAMP(7)"},
      {"t_8", "TIMESTAMP(8)"},
      {"t_9", "TIMESTAMP(9)"}};
};

TEST_P(OdbcSelectTimeTest, TimestampRangeValidation) {
  sql(createForeignTableQuery(
      {{"t_32fixed", "TIMESTAMP ENCODING FIXED(32)"},
       {"t_0", "TIMESTAMP(0)"},
       {"t_3", "TIMESTAMP(3)"},
       {"t_6", "TIMESTAMP(6)"}},
      getDataFilesPath() + "timestamp_range_validation.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT t_32fixed, t_0, t_3, t_6 FROM " +
            getOdbcTableName(default_table_name, wrapper_type_) + ";"}},
      default_table_name,
      timestamp_range_validation_schema_));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t_32fixed;",
                      {{"1901-12-13 20:45:53",
                        "1000-01-01 00:00:00",
                        "1000-01-01 00:00:00.000",
                        "1000-01-01 00:00:00.000000"},
                       {"2038-01-19 03:14:07",
                        "2900-12-31 23:59:59",
                        "2900-12-31 23:59:59.999",
                        "2900-12-31 23:59:59.999999"}});
}

TEST_P(OdbcSelectTimeTest, CoercionToTimestamp32fixed) {
  sql(createForeignTableQuery(
      {{"t_0", "TIMESTAMP ENCODING FIXED(32)"},
       {"t_1", "TIMESTAMP ENCODING FIXED(32)"},
       {"t_2", "TIMESTAMP ENCODING FIXED(32)"},
       {"t_3", "TIMESTAMP ENCODING FIXED(32)"},
       {"t_4", "TIMESTAMP ENCODING FIXED(32)"},
       {"t_5", "TIMESTAMP ENCODING FIXED(32)"},
       {"t_6", "TIMESTAMP ENCODING FIXED(32)"}},
      getDataFilesPath() + "timestamp_coercion_32fixed.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT t_0, t_1, t_2, t_3, t_4, t_5, t_6 FROM " +
            getOdbcTableName(default_table_name, wrapper_type_) + ";"},
       {"sql_order_by", "t_0"}},
      default_table_name,
      timestamp_coercion_32fixed_schema_));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t_0;",
                      {{"1901-12-13 20:45:53",
                        "1901-12-13 20:45:53",
                        "1901-12-13 20:45:53",
                        "1901-12-13 20:45:53",
                        "1901-12-13 20:45:53",
                        "1901-12-13 20:45:53",
                        "1901-12-13 20:45:53"},
                       {"2038-01-19 03:14:07",
                        "2038-01-19 03:14:07",
                        "2038-01-19 03:14:07",
                        "2038-01-19 03:14:07",
                        "2038-01-19 03:14:07",
                        "2038-01-19 03:14:07",
                        "2038-01-19 03:14:07"}});
}

TEST_P(OdbcSelectTimeTest, CoercionToTimestamp0) {
  sql(createForeignTableQuery(
      {{"t_1", "TIMESTAMP(0)"},
       {"t_2", "TIMESTAMP(0)"},
       {"t_3", "TIMESTAMP(0)"},
       {"t_4", "TIMESTAMP(0)"},
       {"t_5", "TIMESTAMP(0)"},
       {"t_6", "TIMESTAMP(0)"}},
      getDataFilesPath() + "timestamp_range_validation.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT t_1, t_2, t_3, t_4, t_5, t_6 FROM " +
            getOdbcTableName(default_table_name, wrapper_type_) + ";"},
       {"sql_order_by", "t_1"}},
      default_table_name,
      timestamp_range_validation_schema_));

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t_1;",
                      {{"1000-01-01 00:00:00",
                        "1000-01-01 00:00:00",
                        "1000-01-01 00:00:00",
                        "1000-01-01 00:00:00",
                        "1000-01-01 00:00:00",
                        "1000-01-01 00:00:00"},
                       {"2900-12-31 23:59:59",
                        "2900-12-31 23:59:59",
                        "2900-12-31 23:59:59",
                        "2900-12-31 23:59:59",
                        "2900-12-31 23:59:59",
                        "2900-12-31 23:59:59"}});
}

TEST_P(OdbcSelectTimeTest, TimestampRangeValidationExtended) {
  if (!hasTimestamp9()) {
    GTEST_SKIP();
  }
  sql(createForeignTableQuery(
      {{"t_9", "TIMESTAMP(9)"}},
      getDataFilesPath() + "timestamp_range_validation_extended.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT t_9 FROM " + getOdbcTableName(default_table_name, wrapper_type_) + ";"},
       {"sql_order_by", "t_9"}},
      default_table_name,
      extended_schema_));
  sqlAndCompareResult(
      "SELECT * FROM " + default_table_name + " ORDER BY t_9;",
      {{"1677-09-21 00:12:43.145224193"}, {"2262-11-04 23:47:16.854775807"}});
}

TEST_P(OdbcSelectTimeTest, CoercionToTimestamp32fixedExtended) {
  if (!hasTimestamp9()) {
    GTEST_SKIP();
  }
  sql(createForeignTableQuery(
      {{"t_7", "TIMESTAMP ENCODING FIXED(32)"},
       {"t_8", "TIMESTAMP ENCODING FIXED(32)"},
       {"t_9", "TIMESTAMP ENCODING FIXED(32)"}},
      getDataFilesPath() + "timestamp_coercion_32fixed_extended.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT t_7, t_8, t_9 FROM " +
            getOdbcTableName(default_table_name, wrapper_type_) + ";"}},
      default_table_name,
      extended_schema_));
  sqlAndCompareResult(
      "SELECT * FROM " + default_table_name + " ORDER BY t_7;",
      {{"1901-12-13 20:45:53", "1901-12-13 20:45:53", "1901-12-13 20:45:53"},
       {"2038-01-19 03:14:07", "2038-01-19 03:14:07", "2038-01-19 03:14:07"}});
}

TEST_P(OdbcSelectTimeTest, CoercionToTimestamp0Extended) {
  if (!hasTimestamp9()) {
    GTEST_SKIP();
  }
  sql(createForeignTableQuery(
      {{"t_7", "TIMESTAMP(0)"}, {"t_8", "TIMESTAMP(0)"}, {"t_9", "TIMESTAMP(0)"}},
      getDataFilesPath() + "timestamp_range_validation_extended.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT t_7, t_8, t_9 FROM " +
            getOdbcTableName(default_table_name, wrapper_type_) + ";"}},
      default_table_name,
      extended_schema_));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t_7;",
                      {{"1677-09-21 00:12:43.1452241",
                        "1677-09-21 00:12:43.14522419",
                        "1677-09-21 00:12:43.145224193"},
                       {"2262-11-04 23:47:16.8547758",
                        "2262-11-04 23:47:16.85477580",
                        "2262-11-04 23:47:16.854775807"}});
}

TEST_P(OdbcSelectTimeTest, CoercionToTimestamp3) {
  sql(createForeignTableQuery(
      {{"t_1", "TIMESTAMP(3)"}, {"t_2", "TIMESTAMP(3)"}},
      getDataFilesPath() + "timestamp_range_validation.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT t_1, t_2 FROM " + getOdbcTableName(default_table_name, wrapper_type_) +
            ";"},
       {"sql_order_by", "t_1"}},
      default_table_name,
      timestamp_range_validation_schema_));

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t_1;",
                      {{"1000-01-01 00:00:00.000", "1000-01-01 00:00:00.000"},
                       {"2900-12-31 23:59:59.900", "2900-12-31 23:59:59.990"}});
}

TEST_P(OdbcSelectTimeTest, CoercionToTimestamp6) {
  sql(createForeignTableQuery(
      {{"t_4", "TIMESTAMP(6)"}, {"t_5", "TIMESTAMP(6)"}},
      getDataFilesPath() + "timestamp_range_validation.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT t_4, t_5 FROM " + getOdbcTableName(default_table_name, wrapper_type_) +
            ";"},
       {"sql_order_by", "t_4"}},
      default_table_name,
      timestamp_range_validation_schema_));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t_4;",
                      {{"1000-01-01 00:00:00.000000", "1000-01-01 00:00:00.000000"},
                       {"2900-12-31 23:59:59.999900", "2900-12-31 23:59:59.999990"}});
}

TEST_P(OdbcSelectTimeTest, CoercionToTimestamp9) {
  if (!hasTimestamp9()) {
    GTEST_SKIP() << "Currently, only snowflake supports timestamp precision > 6";
  }
  sql(createForeignTableQuery(
      {{"t_7", "TIMESTAMP(9)"}, {"t_8", "TIMESTAMP(9)"}},
      getDataFilesPath() + "timestamp_range_validation_extended.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT t_7, t_8 FROM " + getOdbcTableName(default_table_name, wrapper_type_) +
            ";"},
       {"sql_order_by", "t_7"}},
      default_table_name,
      extended_schema_));
  sqlAndCompareResult(
      "SELECT * FROM " + default_table_name + " ORDER BY t_7;",
      {{"2262-11-04 23:47:16.854775800", "2262-11-04 23:47:16.854775800"},
       {"1677-09-21 00:12:43.145224100", "1677-09-21 00:12:43.145224190"}});
}

TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion0To3) {
  testInvalidCoercions("0",
                       "3",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion4To3) {
  testInvalidCoercions("4",
                       "3",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion5To3) {
  testInvalidCoercions("5",
                       "3",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion6To3) {
  testInvalidCoercions("6",
                       "3",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion7To3) {
  if (!hasTimestamp9()) {
    GTEST_SKIP() << "Currently, only snowflake supports timestamp precision > 6";
  }
  testInvalidCoercions("7",
                       "3",
                       getDataFilesPath() + "timestamp_range_validation_extended.csv",
                       extended_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion8To3) {
  if (!hasTimestamp9()) {
    GTEST_SKIP() << "Currently, only snowflake supports timestamp precision > 6";
  }
  testInvalidCoercions("8",
                       "3",
                       getDataFilesPath() + "timestamp_range_validation_extended.csv",
                       extended_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion9To3) {
  if (!hasTimestamp9()) {
    GTEST_SKIP() << "Currently, only snowflake supports timestamp precision > 6";
  }
  testInvalidCoercions("9",
                       "3",
                       getDataFilesPath() + "timestamp_range_validation_extended.csv",
                       extended_schema_);
}

TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion0To6) {
  testInvalidCoercions("0",
                       "6",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion1To6) {
  testInvalidCoercions("1",
                       "6",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion2To6) {
  testInvalidCoercions("2",
                       "6",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion3To6) {
  testInvalidCoercions("3",
                       "6",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion7To6) {
  if (!hasTimestamp9()) {
    GTEST_SKIP() << "Currently, only snowflake supports timestamp precision > 6";
  }
  testInvalidCoercions("7",
                       "6",
                       getDataFilesPath() + "timestamp_range_validation_extended.csv",
                       extended_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion8To6) {
  if (!hasTimestamp9()) {
    GTEST_SKIP() << "Currently, only snowflake supports timestamp precision > 6";
  }
  testInvalidCoercions("8",
                       "6",
                       getDataFilesPath() + "timestamp_range_validation_extended.csv",
                       extended_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion9To6) {
  if (!hasTimestamp9()) {
    GTEST_SKIP() << "Currently, only snowflake supports timestamp precision > 6";
  }
  testInvalidCoercions("9",
                       "6",
                       getDataFilesPath() + "timestamp_range_validation_extended.csv",
                       extended_schema_);
}

TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion0To9) {
  testInvalidCoercions("0",
                       "9",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion1To9) {
  testInvalidCoercions("1",
                       "9",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion2To9) {
  testInvalidCoercions("2",
                       "9",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion3To9) {
  testInvalidCoercions("3",
                       "9",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion4To9) {
  testInvalidCoercions("4",
                       "9",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion5To9) {
  testInvalidCoercions("5",
                       "9",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}
TEST_P(OdbcSelectTimeTest, InvalidTimestampCoercion6To9) {
  testInvalidCoercions("6",
                       "9",
                       getDataFilesPath() + "timestamp_range_validation.csv",
                       timestamp_range_validation_schema_);
}

TEST_P(OdbcSelectTimeTest, DateRangeValidation) {
  // Odbc seems to follow ISO-8601 with a minimum of 4 year digits, more digits could be
  // specified but this must be a agreed upon fixed value between sender/reciever.
  if (wrapper_type_ == "snowflake") {
    // TODO (andrew-do): investigate [SIO-1013]
    GTEST_SKIP() << "snowflake seems to follow a different encoding for B.C. dates.";
  }
  sql(createForeignTableQuery(
      {{"d_16", "DATE ENCODING DAYS(16)"}, {"d_32", "DATE ENCODING DAYS(32)"}},
      getDataFilesPath() + "date_range_validation.csv",
      wrapper_type_,
      {{"sql_select",
        "SELECT * FROM " + getOdbcTableName(default_table_name, wrapper_type_) + ";"}},
      default_table_name,
      {{"d_16", "DATE"}, {"d_32", "DATE"}}));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{"1880-04-15", "4713-01-01 BC"}, {"2059-09-08", "9999-12-31"}});
}

INSTANTIATE_TEST_SUITE_P(OdbcSelectTimeTest,
                         OdbcSelectTimeTest,
                         testing::Values("postgres", "snowflake"),
                         [](const auto& param_info) { return param_info.param; });

#endif

class ThriftTest : public ForeignTableTest {
 protected:
  void SetUp() override { ForeignTableTest::SetUp(); }

  void TearDown() override { ForeignTableTest::TearDown(); }

  TDetectResult detect(const std::string& filename, const TCopyParams& copy_params) {
    auto [db_handler, session_id] = getDbHandlerAndSessionId();
    TDetectResult result;
    db_handler->detect_column_types(result, session_id, filename, copy_params);
    return result;
  }

  TDetectResult detect(const TCopyParams& copy_params) { return detect("", copy_params); }

  static void assertExpectedColumns(const TDetectResult& result,
                                    const std::vector<std::string>& column_names,
                                    const std::vector<SQLTypeInfo>& column_types) {
    const auto& row_desc = result.row_set.row_desc;
    ASSERT_EQ(row_desc.size(), column_types.size());
    ASSERT_EQ(row_desc.size(), column_names.size());
    for (size_t i = 0; i < row_desc.size(); i++) {
      EXPECT_EQ(column_names[i], row_desc[i].col_name);
      EXPECT_EQ(column_types[i].get_precision(), row_desc[i].col_type.precision);
      EXPECT_EQ(column_types[i].get_scale(), row_desc[i].col_type.scale);
      EXPECT_EQ(column_types[i].get_comp_param(), row_desc[i].col_type.comp_param);
      assertEqualColumnType(column_types[i], row_desc[i].col_type);
      assertEqualEncoding(column_types[i].get_compression(),
                          row_desc[i].col_type.encoding);
    }
  }

  static void assertEqualColumnType(SQLTypeInfo sql_type_info, TTypeInfo type) {
    auto datum_type = type.type;
    auto sql_type = sql_type_info.is_array() ? sql_type_info.get_elem_type().get_type()
                                             : sql_type_info.get_type();
    if (sql_type_info.is_array()) {
      ASSERT_TRUE(type.is_array);
    }
    auto it = sql_type_to_tdatum_type_.find(sql_type);
    ASSERT_TRUE(it != sql_type_to_tdatum_type_.end());
    EXPECT_EQ(it->second, datum_type);
  }

  static void assertEqualEncoding(EncodingType encoding_type,
                                  TEncodingType::type t_encoding_type) {
    auto it = sql_encoding_to_tencoding_.find(encoding_type);
    ASSERT_TRUE(it != sql_encoding_to_tencoding_.end());
    EXPECT_EQ(it->second, t_encoding_type);
  }

  static void assertExpectedSampleRows(const TDetectResult& result,
                                       const foreign_storage::SampleRows& sample_rows) {
    const auto& rows = result.row_set.rows;
    EXPECT_EQ(rows.size(), sample_rows.size());
    for (size_t row_index = 0; row_index < sample_rows.size(); row_index++) {
      const auto& sample_row = sample_rows[row_index];
      const auto& cols = rows[row_index].cols;
      EXPECT_EQ(cols.size(), sample_row.size());
      for (size_t col_index = 0; col_index < sample_row.size(); col_index++) {
        EXPECT_EQ(cols[col_index].val.str_val, sample_row[col_index])
            << "At row: " << row_index << ", column: " << col_index;
      }
    }
  }

  static void assertExpectedSampleRowsUnordered(
      const TDetectResult& result,
      std::vector<std::vector<std::string>> expected_rows) {
    // convert result into 2d matrix for sorting
    std::vector<std::vector<std::string>> actual_rows;
    for (const auto& t_row : result.row_set.rows) {
      std::vector<std::string> row;
      for (size_t column_index = 0; column_index < t_row.cols.size(); column_index++) {
        row.emplace_back(t_row.cols[column_index].val.str_val);
      }
      actual_rows.emplace_back(row);
    }
    std::stable_sort(actual_rows.begin(), actual_rows.end());
    std::stable_sort(expected_rows.begin(), expected_rows.end());
    EXPECT_EQ(actual_rows, expected_rows);
  }

  SQLTypeInfo getSqlType(
      SQLTypes type,
      EncodingType encoding_type = kENCODING_NONE,
      std::optional<std::pair<int, int>> precision_scale = std::nullopt,
      std::optional<int> comp_param = std::nullopt) {
    SQLTypeInfo sql_type;
    sql_type.set_type(type);
    if (precision_scale.has_value()) {
      sql_type.set_precision(precision_scale.value().first);
      sql_type.set_scale(precision_scale.value().second);
    }
    sql_type.set_compression(encoding_type);
    if (comp_param.has_value()) {
      sql_type.set_comp_param(comp_param.value());
    }
    sql_type.set_fixed_size();
    return sql_type;
  }

  SQLTypeInfo getArrayType(
      SQLTypes type,
      EncodingType encoding_type = kENCODING_NONE,
      std::optional<std::pair<int, int>> precision_scale = std::nullopt,
      std::optional<int> comp_param = std::nullopt) {
    return getSqlType(type, encoding_type, precision_scale, comp_param).get_array_type();
  }

  SQLTypeInfo getGeoColumnType(SQLTypes type) {
    import_export::CopyParams copy_params;
    return {type,
            copy_params.geo_coords_type,
            copy_params.geo_coords_srid,
            false,
            copy_params.geo_coords_encoding,
            copy_params.geo_coords_comp_param,
            kNULLT};
  }

  inline static const std::map<SQLTypes, TDatumType::type> sql_type_to_tdatum_type_{
      {kTINYINT, TDatumType::TINYINT},
      {kSMALLINT, TDatumType::SMALLINT},
      {kINT, TDatumType::INT},
      {kBIGINT, TDatumType::BIGINT},
      {kFLOAT, TDatumType::FLOAT},
      {kDECIMAL, TDatumType::DECIMAL},
      {kDOUBLE, TDatumType::DOUBLE},
      {kTEXT, TDatumType::STR},
      {kTIME, TDatumType::TIME},
      {kTIMESTAMP, TDatumType::TIMESTAMP},
      {kDATE, TDatumType::DATE},
      {kBOOLEAN, TDatumType::BOOL},
      {kPOINT, TDatumType::POINT},
      {kMULTIPOINT, TDatumType::MULTIPOINT},
      {kLINESTRING, TDatumType::LINESTRING},
      {kMULTILINESTRING, TDatumType::MULTILINESTRING},
      {kPOLYGON, TDatumType::POLYGON},
      {kMULTIPOLYGON, TDatumType::MULTIPOLYGON}};

  inline static const std::map<EncodingType, TEncodingType::type>
      sql_encoding_to_tencoding_{{kENCODING_NONE, TEncodingType::NONE},
                                 {kENCODING_DICT, TEncodingType::DICT},
                                 {kENCODING_GEOINT, TEncodingType::GEOINT},
                                 {kENCODING_DATE_IN_DAYS, TEncodingType::DATE_IN_DAYS}};
};

#ifdef EE_FSI_ODBC

class OdbcThriftTest : public ThriftTest {
 protected:
  void SetUp() override {
    if (!g_run_odbc) {
      GTEST_SKIP() << "ODBC tests are disabled.";
    }
    ThriftTest::SetUp();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    g_enable_fsi = true;
    ThriftTest::TearDown();
  }

  static TCopyParams getOdbcCopyParamsForDsn(const std::string& sql_select,
                                             const std::string& sql_order_by,
                                             const std::string& dsn_name) {
    auto [username, password] = getODBCCredentials(dsn_name);
    return getOdbcCopyParams(sql_select, sql_order_by, username, password);
  }

  static TCopyParams getOdbcCopyParams(const std::string& sql_select,
                                       const std::string& sql_order_by,
                                       const std::string& username = "admin",
                                       const std::string& password = "HyperInteractive") {
    TCopyParams copy_params;
    copy_params.source_type = TSourceType::ODBC;
    copy_params.odbc_sql_select = sql_select;
    copy_params.odbc_sql_order_by = sql_order_by;
    copy_params.odbc_username = username;
    copy_params.odbc_password = password;
    return copy_params;
  }

  std::vector<NameTypePair> getQuotedIdentifierPairs() {
    // clang-format off
    return {
      {quoted_identifier(dsn_,"iD"), dsn_ == "bigquery" ? "BIGINT" : "INTEGER"},
    };
    // clang-format on
  }

  std::vector<NameTypePair> getScalarColumnPairs() {
    // clang-format off
    return {
      {"b", "BOOLEAN"},
      {"t", ((dsn_ == "postgres" || dsn_ == "redshift") ? "SMALLINT" : (dsn_ == "bigquery" ? "BIGINT" : "TINYINT"))},
      {"s", dsn_ == "bigquery" ? "BIGINT" : "SMALLINT"},
      {"i", dsn_ == "bigquery" ? "BIGINT" : "INTEGER"},
      {"bi", "BIGINT"},
      {"f", (dsn_ == "sqlite" || dsn_ == "bigquery") ? "DOUBLE" : "FLOAT"},
      {"dc", (dsn_ == "sqlite") ? "DOUBLE" : (dsn_ == "bigquery") ? "DECIMAL(18, 9)" : "DECIMAL(10, 5)"},
      {"tm", dsn_ == "hive" ? "TEXT" : "TIME"},
      {"tp", "TIMESTAMP"},
      {"d", "DATE"},
      {"txt", "TEXT"},
      {"txt_2", "TEXT"}
    };
    // clang-format on
  }

  foreign_storage::SampleRows getScalarSampleRows() {
    // clang-format off
    return {
      {"true", "100", "30000", "2000000000", "9000000000000000000", "10.100000",
       dsn_ == "sqlite" ? "100.123400" : (dsn_ == "bigquery" ? "100.123400000" : "100.12340"), "00:00:10",
       "2000-01-01 00:00:59", "2000-01-01", "text_1","quoted text"},
      {"false", "110", "30500", "2000500000", "9000000050000000000",
       (dsn_ == "bigquery" ? "100.120000" : (dsn_ == "sqlite" || dsn_ == "snowflake" ? "100.120000" : "100.120003")),
       dsn_ == "sqlite" ? "2.123400" : (dsn_ == "bigquery" ? "2.123400000" : "2.12340"), "00:10:00",
       "2020-06-15 00:59:59", "2020-06-15", "text_2", "quoted text 2"},
      {"true", "120", "31000", "2100000000", "9100000000000000000",
       (dsn_ == "bigquery" ? "1000.123000" : (dsn_ == "sqlite" || dsn_ == "snowflake" ? "1000.123000" : (dsn_ == "postgres" || dsn_ == "hive" ? "1000.122986" : "1000.119995"))),
       dsn_ == "sqlite" ? "100.100000" : (dsn_ == "bigquery" ? "100.100000000" : "100.10000"), "10:00:00",
       "2500-12-31 23:59:59", "2500-12-31", "text_3", "quoted text 3"},
      {"NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL",
       "NULL", "NULL", "NULL"}
    };
    // clang-format on
  }

  std::vector<NameTypePair> getGeoColumnPairs() {
    // clang-format off
    return {
      {"id", "INTEGER"},
      {"p", "TEXT"},
      {"mp", "TEXT"},
      {"l", "TEXT"},
      {"ml", "TEXT"},
      {"poly", "TEXT"},
      {"multipoly", "TEXT"}
    };
    // clang-format on
  }

  foreign_storage::SampleRows getGeoSampleRows() {
    // clang-format off
    return {
      {"1", "POINT (0 0)", "MULTIPOINT (0 0,1 1)", "LINESTRING (0 0,1 1)", "MULTILINESTRING ((0 0,1 1),(5 5,2 2))", "POLYGON ((0 0,1 0,1 1,0 1,0 0))",
       "MULTIPOLYGON (((0 0,1 0,0 1,0 0)),((2 2,3 2,2 3,2 2)))"},
      {"2", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL"},
      {"3", "POINT (1 1)", "MULTIPOINT (0 0,1 2,3 2,0 4)", "LINESTRING (1 1,2 2,3 3)", "MULTILINESTRING ((1 1,2 2),(3 3,4 4))", "POLYGON ((5 4,7 4,6 5,5 4))",
       "MULTIPOLYGON (((0 0,1 0,0 1,0 0)),((2 2,3 2,2 3,2 2),(2.1 2.1,2.1 2.9,2.9 2.1,2.1 2.1)))"},
      {"4", "POINT (2 2)", "MULTIPOINT (5 5,2 2,1 0)", "LINESTRING (2 2,3 3)", "MULTILINESTRING ((2 2,3 3),(4 4,5 5))", "POLYGON ((1 1,3 1,2 3,1 1))",
       "MULTIPOLYGON (((5 5,8 8,5 8,5 5)),((0 0,3 0,0 3,0 0)),((11 11,10 12,10 10,11 11)))"},
      {"5", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL"}
    };
    // clang-format on
  }

  static std::string getSqlSelectQuery(const std::vector<NameTypePair>& column_types,
                                       const std::string& dsn) {
    std::string columns_str;
    for (const auto& [name, type] : column_types) {
      if (!columns_str.empty()) {
        columns_str += ", ";
      }
      columns_str += name;
    }
    return "SELECT " + columns_str + " FROM " +
           getOdbcTableName(default_table_name, dsn) + ";";
  }

  std::string getPostgresConnectionString() {
    return "Driver=PostgreSQL;Database=postgis;Servername=postgis;Port=5432";
  }

  std::string getSqliteConnectionString() {
    return "Driver=SQLite;Database=/odbc-fsi-src/Tests/FsiDataFiles/sqlite.db";
  }

  std::string getHiveConnectionString() {
    return "Driver=ApacheHive;HiveServerType=2;ServiceDiscoveryMode=0;Host=hive;Port="
           "10000;UseNativeQuery=1";
  }

  void dropTableIfExists() { sql("DROP TABLE IF EXISTS " + default_table_name + ";"); }

  void detectAndAssertException(const TCopyParams& copy_params,
                                const std::string& error_message) {
    executeLambdaAndAssertException([&, this] { detect(copy_params); }, error_message);
  }

  inline static const std::map<std::string, SQLTypes> sql_type_name_to_type_{
      {"TINYINT", kTINYINT},
      {"SMALLINT", kSMALLINT},
      {"INTEGER", kINT},
      {"BIGINT", kBIGINT},
      {"FLOAT", kFLOAT},
      {"DECIMAL", kDECIMAL},
      {"DOUBLE", kDOUBLE},
      {"TEXT", kTEXT},
      {"VARCHAR", kTEXT},
      {"WVARCHAR", kTEXT},
      {"STRING", kTEXT},
      {"TIME", kTIME},
      {"TIMESTAMP", kTIMESTAMP},
      {"DATE", kDATE},
      {"BOOLEAN", kBOOLEAN},
      {"POINT", kPOINT},
      {"MULTIPOINT", kMULTIPOINT},
      {"LINESTRING", kLINESTRING},
      {"MULTILINESTRING", kMULTILINESTRING},
      {"POLYGON", kPOLYGON},
      {"MULTIPOLYGON", kMULTIPOLYGON}};

  std::string dsn_;
};

class OdbcDetectAndImportTableValidationTest : public OdbcThriftTest,
                                               public testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    OdbcThriftTest::SetUp();
    dropTableIfExists();
    sql("CREATE TABLE " + default_table_name + " (i INTEGER);");
  }

  void TearDown() override {
    g_enable_fsi = true;
    g_enable_fsi_odbc_import = true;
    dropTableIfExists();
    OdbcThriftTest::TearDown();
  }

  bool isDetect() { return GetParam(); }

  void requestAndAssertException(const TCopyParams& copy_params,
                                 const std::string& error_message) {
    if (isDetect()) {
      detectAndAssertException(copy_params, error_message);
    } else {
      importAndAssertException(copy_params, error_message);
    }
  }

  void importAndAssertException(const TCopyParams& copy_params,
                                const std::string& error_message) {
    executeLambdaAndAssertException(
        [&] {
          auto [db_handler, session_id] = getDbHandlerAndSessionId();
          db_handler->import_table(session_id, default_table_name, "", copy_params);
        },
        error_message);
  }

  std::string getErrorMessage(const std::string& error_message_suffix) {
    std::string prefix;
    if (isDetect()) {
      prefix = "detect_column_types error: ";
    }
    return prefix + error_message_suffix;
  };
};

TEST_P(OdbcDetectAndImportTableValidationTest, MissingSqlSelect) {
  auto copy_params = getOdbcCopyParams("", "");
  copy_params.odbc_dsn = "test_dsn";
  requestAndAssertException(
      copy_params, getErrorMessage("ODBC options must contain a SQL select statement."));
}

TEST_P(OdbcDetectAndImportTableValidationTest, MissingSqlOrderBy) {
  auto copy_params = getOdbcCopyParams("SELECT i FROM test_table;", "");
  copy_params.odbc_dsn = "test_dsn";
  requestAndAssertException(
      copy_params,
      getErrorMessage("ODBC options must contain a SQL ORDER BY statement."));
}

TEST_P(OdbcDetectAndImportTableValidationTest, MissingDsnAndConnectionString) {
  auto copy_params = getOdbcCopyParams("SELECT i FROM test_table;", "i");
  requestAndAssertException(
      copy_params,
      getErrorMessage("ODBC options must contain either "
                      "a data source name or a connection string."));
}

TEST_P(OdbcDetectAndImportTableValidationTest, DsnAndConnectionStringSet) {
  auto copy_params = getOdbcCopyParams("SELECT i FROM test_table;", "i");
  copy_params.odbc_dsn = "test_dsn";
  copy_params.odbc_connection_string = getPostgresConnectionString();
  requestAndAssertException(copy_params,
                            getErrorMessage("ODBC options must contain only one "
                                            "of data source name or connection string."));
}

TEST_P(OdbcDetectAndImportTableValidationTest, UsernamePasswordAndCredentialStringSet) {
  auto copy_params = getOdbcCopyParams("SELECT i FROM test_table;", "i");
  copy_params.odbc_dsn = "test_dsn";
  copy_params.odbc_credential_string = getODBCCredentialString("test_dsn");
  requestAndAssertException(
      copy_params,
      getErrorMessage("ODBC options must contain only "
                      "one of username/password or credential string."));
}

TEST_P(OdbcDetectAndImportTableValidationTest, DsnAndCredentialStringSet) {
  auto copy_params = getOdbcCopyParams("SELECT i FROM test_table;", "i", "", "");
  copy_params.odbc_dsn = "postgres";
  copy_params.odbc_credential_string = getODBCCredentialString("postgres");
  requestAndAssertException(
      copy_params,
      getErrorMessage("The ODBC credential option \"credential_string\" is incompatible "
                      "with the ODBC connection option \"data_source_name\"."));
}

TEST_P(OdbcDetectAndImportTableValidationTest, ConnectionStringAndUsernamePasswordSet) {
  auto copy_params = getOdbcCopyParams("SELECT i FROM test_table;", "i");
  copy_params.odbc_connection_string = getPostgresConnectionString();
  requestAndAssertException(
      copy_params,
      getErrorMessage("The ODBC credential option \"username\" is incompatible with the "
                      "ODBC connection option \"connection_string\"."));
}

TEST_F(OdbcDetectAndImportTableValidationTest, FsiDisabledForDetect) {
  g_enable_fsi = false;
  auto copy_params = getOdbcCopyParams("SELECT i FROM test_table;", "i");
  detectAndAssertException(
      copy_params,
      "detect_column_types error: ODBC source is not supported when FSI is disabled.");
}

TEST_F(OdbcDetectAndImportTableValidationTest, FlagDisabledForImport) {
  g_enable_fsi_odbc_import = false;
  auto copy_params = getOdbcCopyParams("SELECT i FROM test_table;", "i");
  importAndAssertException(copy_params,
                           "ODBC import only supported using 'fsi-odbc-import' flag");
}

INSTANTIATE_TEST_SUITE_P(DifferentDatabaseTypes,
                         OdbcDetectAndImportTableValidationTest,
                         testing::Values(true, false),
                         [](const auto& param_info) {
                           return param_info.param ? "Detect" : "ImportTable";
                         });

class OdbcDetectColumnTestParamaterized
    : public OdbcThriftTest,
      public testing::WithParamInterface<std::string> {
 protected:
  void SetUp() override {
    if (!g_run_odbc) {
      GTEST_SKIP();
    }
    wrapper_type_ = GetParam();
    OdbcThriftTest::SetUp();
    dsn_ = GetParam();
  }

  TDetectResult detect(const std::string& sql_select,
                       const std::string& sql_order_by,
                       const std::string& dsn) {
    auto copy_params = getOdbcCopyParamsForDsn(sql_select, sql_order_by, dsn);
    copy_params.odbc_dsn = dsn;
    return OdbcThriftTest::detect(copy_params);
  }

  bool isSnowflakeDsn() { return GetParam() == "snowflake"; }
  bool isBigQueryDsn() { return GetParam() == "bigquery"; }
  bool isRedShiftDsn() { return GetParam() == "redshift"; }
  bool isHiveDsn() { return GetParam() == "hive"; }

  std::vector<std::string> getColumnNames(const std::vector<NameTypePair>& column_types) {
    std::vector<std::string> column_names;
    for (const auto& [name, type] : column_types) {
      std::string column_name;
      // Check for quoted identifier
      if (is_quoted_identifier(name)) {
        if (!isRedShiftDsn() && !isHiveDsn()) {
          column_name = strip_quoted_identifier(name);
        } else {
          // redshift: unless `enable_case_sensitive_identifier` is enabled,
          // redshift follows the SQL_IC_LOWER convention for quoted
          // identifiers and they are case insensitive. Note, this is in direct
          // contradiction to SQL-92, which requires any entry level-conformant
          // driver to to use the SQL_IC_SENSITIVE convention.
          // hive: also follow the SQL_IC_LOWER convention for quoted identifiers.
          column_name = strip_quoted_identifier(to_lower(name));
        }
      } else {
        if (isSnowflakeDsn()) {
          // Snowflake returns uppercase column names.
          column_name = to_upper(name);
        } else {
          column_name = name;
        }
      }
      column_names.emplace_back(column_name);
    }
    return column_names;
  }

  std::vector<SQLTypeInfo> getColumnTypes(const std::vector<NameTypePair>& column_types) {
    std::vector<SQLTypeInfo> types;
    for (const auto& [name, type] : column_types) {
      auto type_name = type;
      static std::regex decimal_regex{"DECIMAL\\((\\d+)\\s*,\\s*(\\d+)\\)"};
      std::smatch dec_match;
      if (std::regex_match(type_name, dec_match, decimal_regex)) {
        CHECK_EQ(dec_match.size(), static_cast<size_t>(3));
        type_name = "DECIMAL";
      }
      static std::regex varchar_regex{"VARCHAR\\((\\d+)\\s*\\)"};
      std::smatch var_match;
      if (std::regex_match(type_name, var_match, varchar_regex)) {
        CHECK_EQ(var_match.size(), static_cast<size_t>(2));
        type_name = "VARCHAR";
      }
      static std::regex string_regex{"STRING\\((\\d+)\\s*\\)"};
      std::smatch str_match;
      if (std::regex_match(type_name, str_match, string_regex)) {
        CHECK_EQ(str_match.size(), static_cast<size_t>(2));
        type_name = "STRING";
      }
      auto it = sql_type_name_to_type_.find(type_name);
      CHECK(it != sql_type_name_to_type_.end()) << "Remote name [" << type_name << "]";
      SQLTypeInfo type_info{it->second};
      if (type_info.is_string()) {
        type_info.set_compression(kENCODING_DICT);
      } else if (type_info.is_decimal()) {
        CHECK_EQ(dec_match.size(), static_cast<size_t>(3));
        type_info.set_precision(std::stoi(dec_match[1]));
        type_info.set_scale(std::stoi(dec_match[2]));
      } else if (isSnowflakeDsn()) {
        if (type_info.is_integer()) {
          type_info = {kBIGINT};
        } else if (type_info.is_fp()) {
          type_info = {kDOUBLE};
        }
      }
      types.emplace_back(type_info);
    }
    return types;
  }

  std::vector<SQLTypeInfo> getGeoColumnTypes() {
    auto id_type = (isSnowflakeDsn() || isBigQueryDsn() ? kBIGINT : kINT);
    return {{id_type},
            getGeoColumnType(kPOINT),
            getGeoColumnType(kMULTIPOINT),
            getGeoColumnType(kLINESTRING),
            getGeoColumnType(kMULTILINESTRING),
            getGeoColumnType(kPOLYGON),
            getGeoColumnType(kMULTIPOLYGON)};
  }

  const std::vector<NameTypePair> default_decimal_type_{{"d", "DECIMAL(18,9)"}};
};

TEST_P(OdbcDetectColumnTestParamaterized, VariableLengthCharacterColumn) {
  //  Test that the dynamic db fsi discovery process works for variable length fields
  //  with a specific emphasis on postgres.

  //  Postgres allows the declaration of its VARCHAR field with or without a dimension.
  //  For example VARCHAR or VARCHAR(12600). When declared with a dimension the ODBC
  //  reports the width appropriately and postgres will throw an error if a pgm
  //  attempts to insert a string that is longer than the column is wide.
  //
  //  When a column width is not defined, the max column width is is very large,
  //  however the postgres ODBC driver reports the width as 255
  //
  //  TEXT fields in postgres can also be of variable length, but do not take a width
  //  qualifier when created. Again, regardless of the actual width the postgres ODBC
  //  driver will report a TEXT column width as 8190.

  std::vector<NameTypePair> remote_column_pairs{{"txt_1", "TEXT"}, {"txt_2", "VARCHAR"}};
  if (wrapper_type_ == "redshift") {
    // Redshift TEXT columns cannot be created with width and can be up to 256 char wide.
    // Redshift VARCHAR columns have to be created with width.
    // In this case the code odbc_driver will correct the detected width of 12600 and
    // 'narrow' it to the actual max width of the columns - 12505.
    remote_column_pairs = {{"txt_1", "VARCHAR(12600)"}, {"txt_2", "VARCHAR(12600)"}};
  } else if (wrapper_type_ == "bigquery") {
    remote_column_pairs = {{"txt_1", "STRING"}, {"txt_2", "STRING(12600)"}};
  } else if (wrapper_type_ == "hive") {
    remote_column_pairs = {{"txt_1", "STRING"}, {"txt_2", "VARCHAR(12600)"}};
  }
  createODBCSourceTable(default_table_name,
                        remote_column_pairs,
                        getDataFilesPath() + "oversized_char_field.csv",
                        dsn_);
  auto q = getSqlSelectQuery(remote_column_pairs, dsn_);

  auto result = detect(getSqlSelectQuery(remote_column_pairs, dsn_), "txt_1", dsn_);

  assertExpectedColumns(
      result, getColumnNames(remote_column_pairs), getColumnTypes(remote_column_pairs));

  // Note the 12505 is the length of the long strings in the csv file
  std::string long_text_1{"12505"};
  std::string long_quoted_text_2{"12505"};
  for (int32_t i = 0; i < 2500; ++i) {
    long_text_1 += "text1";
    long_quoted_text_2 += "text2";
  }
  std::vector<std::vector<std::string>> reference_result{
      {long_text_1, "quoted text 2"},
      {"text1", long_quoted_text_2},
  };
  assertExpectedSampleRowsUnordered(result, reference_result);
}

TEST_P(OdbcDetectColumnTestParamaterized, ScalarTypes) {
  auto dsn = GetParam();
  const auto column_pairs = getScalarColumnPairs();
  createODBCSourceTable(
      default_table_name, column_pairs, getDataFilesPath() + "scalar_types.csv", dsn);
  auto result = detect(getSqlSelectQuery(column_pairs, dsn), "t", dsn);
  assertExpectedColumns(
      result, getColumnNames(column_pairs), getColumnTypes(column_pairs));
  assertExpectedSampleRowsUnordered(result, getScalarSampleRows());
}

TEST_P(OdbcDetectColumnTestParamaterized, QuotedIdentifier) {
  auto dsn = GetParam();
  const auto column_pairs = getQuotedIdentifierPairs();
  createODBCSourceTable(
      default_table_name, column_pairs, getDataFilesPath() + "1.csv", dsn);
  auto result =
      detect(getSqlSelectQuery(column_pairs, dsn), quoted_identifier(dsn, "iD"), dsn);
  assertExpectedColumns(
      result, getColumnNames(column_pairs), getColumnTypes(column_pairs));
  assertExpectedSampleRowsUnordered(result, {{"1"}});
}

TEST_P(OdbcDetectColumnTestParamaterized, GeoTypes) {
  auto dsn = GetParam();
  const auto column_pairs = getGeoColumnPairs();
  createODBCSourceTable(
      default_table_name, column_pairs, getDataFilesPath() + "geo_types_valid.csv", dsn);
  auto result = detect(getSqlSelectQuery(column_pairs, dsn), "id", dsn);
  assertExpectedColumns(result, getColumnNames(column_pairs), getGeoColumnTypes());
  assertExpectedSampleRowsUnordered(result, getGeoSampleRows());
}

TEST_P(OdbcDetectColumnTestParamaterized, UsingConnectionAndCredentialString) {
  auto dsn = GetParam();
  auto odbc_table_name = getOdbcTableName(default_table_name, dsn);

  createODBCSourceTable(
      default_table_name, {{"i", "INTEGER"}}, getDataFilesPath() + "1.csv", dsn);
  auto copy_params =
      getOdbcCopyParams("SELECT i FROM " + odbc_table_name + ";", "i", "", "");
  if (dsn == "postgres") {
    copy_params.odbc_connection_string = getPostgresConnectionString();
    copy_params.odbc_credential_string = getODBCCredentialString("postgres");
  } else if (dsn == "sqlite") {
    copy_params.odbc_connection_string = getSqliteConnectionString();
  } else if (dsn == "hive") {
    copy_params.odbc_connection_string = getHiveConnectionString();
  } else if (dsn == "redshift" || dsn == "snowflake" || dsn == "bigquery") {
    GTEST_SKIP() << "Connection string test case skipped for cloud/custom endpoints";
  } else {
    FAIL() << "Unexpected DSN: " << dsn;
  }
  auto result = ThriftTest::detect(copy_params);
  assertExpectedColumns(result, {"i"}, {{kINT}});
  assertExpectedSampleRows(result, {{"1"}});
}

TEST_P(OdbcDetectColumnTestParamaterized, DecimalsWithZeroScale) {
  auto dsn = GetParam();
  if (dsn == "bigquery") {
    GTEST_SKIP() << "Data wrapper always returns maximum decimal scale.";
  }
  std::vector<NameTypePair> column_pairs = {
      {"d1", dsn == "sqlite" ? "TINYINT" : "DECIMAL(2, 0)"},
      {"d2", dsn == "sqlite" ? "SMALLINT" : "DECIMAL(4, 0)"},
      {"d3", dsn == "sqlite" ? "INTEGER" : "DECIMAL(9, 0)"},
      {"d4", dsn == "sqlite" ? "BIGINT" : "DECIMAL(12, 0)"}};
  createODBCSourceTable(default_table_name,
                        column_pairs,
                        getDataFilesPath() + "zero_scale_decimals.csv",
                        dsn);
  auto result = detect(getSqlSelectQuery(column_pairs, dsn), "d1", dsn);

  std::vector<SQLTypeInfo> expected_column_types{
      {kTINYINT}, {kSMALLINT}, {kINT}, {kBIGINT}};
  assertExpectedColumns(result, getColumnNames(column_pairs), expected_column_types);

  foreign_storage::SampleRows expected_sample_rows{
      {"50", "5000", "500000000", "5000000000"},
      {"99", "9999", "999999999", "999999999999"},
      {"7", "100", "10000", "1000000000"}};
  assertExpectedSampleRowsUnordered(result, expected_sample_rows);
}

TEST_P(OdbcDetectColumnTestParamaterized, HighPrecisionDecimal) {
  if (dsn_ == "sqlite") {
    GTEST_SKIP() << "data wrapper doesn't have decimal data type.";
  }
  std::vector<NameTypePair> column_pairs{{"d", "DECIMAL(20, 5)"}};
  createODBCSourceTable(
      default_table_name, column_pairs, getDataFilesPath() + "decimal_20_5.csv", dsn_);
  auto result = detect(getSqlSelectQuery(column_pairs, dsn_), "d", dsn_);
  assertExpectedColumns(result,
                        getColumnNames(default_decimal_type_),
                        getColumnTypes(default_decimal_type_));
  assertExpectedSampleRowsUnordered(
      result,
      {{dsn_ == "bigquery" ? "-123456789.234560000" : "-123456789.23456"},
       {dsn_ == "bigquery" ? "-.123000000" : (dsn_ == "hive" ? "-.12300" : "-0.12300")},
       {dsn_ == "bigquery" ? ".234560000" : (dsn_ == "hive" ? ".23456" : "0.23456")},
       {dsn_ == "bigquery" ? "123456789.123450000" : "123456789.12345"}});
}

INSTANTIATE_TEST_SUITE_P(DifferentDatabaseTypes,
                         OdbcDetectColumnTestParamaterized,
                         testing::ValuesIn(odbc_wrappers),
                         [](const auto& param_info) { return param_info.param; });

class OdbcImportTableTest : public OdbcThriftTest,
                            public testing::WithParamInterface<std::string> {
 protected:
  void SetUp() override {
    if (!g_run_odbc) {
      GTEST_SKIP();
    }
    OdbcThriftTest::SetUp();
    dsn_ = GetParam();
    wrapper_type_ = GetParam();
    dropTableIfExists();
    createODBCSchema(dsn_);
  }

  void TearDown() override {
    if (!g_run_odbc) {
      GTEST_SKIP();
    }
    dropTableIfExists();
    dropODBCSchema(dsn_);
    OdbcThriftTest::TearDown();
  }

  void import(const std::string& sql_select, const std::string& sql_order_by) {
    auto copy_params = getOdbcCopyParamsForDsn(sql_select, sql_order_by, dsn_);
    copy_params.odbc_dsn = dsn_;
    auto [db_handler, session_id] = getDbHandlerAndSessionId();
    db_handler->import_table(session_id, default_table_name, "", copy_params);
  }
};

TEST_P(OdbcImportTableTest, QuotedIdentifier) {
  const auto column_pairs = getQuotedIdentifierPairs();
  createODBCSourceTable(
      default_table_name, column_pairs, getDataFilesPath() + "1.csv", dsn_);
  sql("CREATE TABLE " + default_table_name + " (id INT) ");
  import(getSqlSelectQuery(column_pairs, dsn_), quoted_identifier(dsn_, "iD"));
  queryAndAssertQuotedIdentifierPairs();
}

TEST_P(OdbcImportTableTest, ScalarTypes) {
  const auto column_pairs = getScalarColumnPairs();
  createODBCSourceTable(
      default_table_name, column_pairs, getDataFilesPath() + "scalar_types.csv", dsn_);
  sql("CREATE TABLE " + default_table_name +
      " (b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, "
      "dc " +
      (dsn_ == "sqlite" ? "DOUBLE" : "DECIMAL(10, 5)") + ", tm " +
      (dsn_ == "hive" ? "TEXT" : "TIME") +
      ", tp TIMESTAMP, d DATE, txt TEXT, "
      "txt_2 TEXT ENCODING NONE);");
  import(getSqlSelectQuery(column_pairs, dsn_), "t");
  queryAndAssertScalarTypesResult(true);
}

TEST_P(OdbcImportTableTest, GeoTypes) {
  const auto column_pairs = getGeoColumnPairs();
  createODBCSourceTable(
      default_table_name, column_pairs, getDataFilesPath() + "geo_types_valid.csv", dsn_);
  sql("CREATE TABLE " + default_table_name +
      " (id int, p POINT, mp MULTIPOINT, l LINESTRING, ml MULTILINESTRING, "
      "poly POLYGON, multipoly MULTIPOLYGON);");
  import(getSqlSelectQuery(column_pairs, dsn_), "id");
  queryAndAssertGeoTypesResult();
}

INSTANTIATE_TEST_SUITE_P(DifferentDatabaseTypes,
                         OdbcImportTableTest,
                         testing::ValuesIn(odbc_wrappers),
                         [](const auto& param_info) { return param_info.param; });

class OdbcCoercionSelectTest : public SelectQueryTest,
                               public ::testing::WithParamInterface<WrapperType> {
 protected:
  void SetUp() override {
    wrapper_type_ = GetParam();
    SKIP_SETUP_IF_ODBC_DISABLED();
    SelectQueryTest::SetUp();
  }
};

TEST_P(OdbcCoercionSelectTest, CoercionUnsignedIntegersToWiderInteger) {
  if (wrapper_type_ == "redshift" || wrapper_type_ == "postgres" ||
      wrapper_type_ == "snowflake" || wrapper_type_ == "bigquery" ||
      wrapper_type_ == "hive") {
    GTEST_SKIP() << "Data wrapper does not support unsigned integers";
  }

  sql(createForeignTableQuery({{"u32", "BIGINT"}, {"u16", "INTEGER"}, {"u8", "SMALLINT"}},
                              getDataFilesPath() + "ints_unsigned_widen_limits.csv",
                              wrapper_type_,
                              {},
                              default_table_name,
                              {{"u32", "INTEGER UNSIGNED"},
                               {"u16", "SMALLINT UNSIGNED"},
                               {"u8", "TINYINT UNSIGNED"}}));

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY u32;",
                      {{i(0), i(0), i(0)}, {i(4294967295), i(65535), i(255)}});
}

TEST_P(OdbcCoercionSelectTest, CoercionDoubleToFloat) {
  sql(createForeignTableQuery({{"f", "FLOAT"}},
                              getDataFilesPath() + "floating_point.csv",
                              wrapper_type_,
                              {},
                              default_table_name,
                              {{"f", "DOUBLE"}}));

  sqlAndCompareResult("SELECT f FROM " + default_table_name + " ORDER BY f;",
                      {{10.1f}, {100.12f}, {1000.123f}});
}

TEST_P(OdbcCoercionSelectTest, CoercionFloatToDouble) {
  if (wrapper_type_ == "redshift" || wrapper_type_ == "postgres" ||
      wrapper_type_ == "bigquery" || wrapper_type_ == "hive") {
    GTEST_SKIP() << (wrapper_type_ == "bigquery"
                         ? "Data wrapper does not have floating point"
                         : "Data wrapper does not map floating point to sql_float");
  }

  sql(createForeignTableQuery({{"d", "DOUBLE"}},
                              getDataFilesPath() + "floating_point.csv",
                              wrapper_type_,
                              {},
                              default_table_name,
                              {{"f", "FLOAT"}}));

  sqlAndCompareResult("SELECT d FROM " + default_table_name + " ORDER BY d;",
                      {{10.1f}, {100.12f}, {1000.123f}});
}

struct CoercionColumnTypes {
  std::vector<NameTypePair> remote_column_def;
  std::vector<NameTypePair> local_column_def;
};

// clang-format off
std::vector<CoercionColumnTypes> numeric_coercion_source{
// This vector parameterizes coercions from Integral and DECIMAL types to
// all versions of BIGINT, INTEGER, SMALLINT and TINYINT
// because of the way sqlite stores decimal and bigint, and to allow it to
// be included in some of the tests, text fields are used in some records
    {
      { {"dec_d", "DECIMAL(38)"}, {"dec_d32", "DECIMAL(37)"}, {"dec_d16", "DECIMAL(36)"}, {"dec_d8", "DECIMAL(35)"} },
      { {"i64", "BIGINT"}, {"i32", "BIGINT ENCODING FIXED (32)"}, {"i16", "BIGINT ENCODING FIXED (16)"}, {"i8", "BIGINT ENCODING FIXED (8)"} },
    },
    {
      { {"dec_ignore", "DECIMAL(38)"}, {"dec_d32", "DECIMAL(34)"}, {"dec_d16", "DECIMAL(33)"}, {"dec_d8", "DECIMAL(32)"} },
      { {"i64", "BIGINT"}, {"i32", "INTEGER"}, {"i16", "INTEGER ENCODING FIXED (16)"}, {"i8", "INTEGER ENCODING FIXED (8)"} },
    },
    {
      { {"dec_ignore", "DECIMAL(38)"}, {"dec_d32_ignore", "DECIMAL(31)"}, {"dec_d16", "DECIMAL(30)"}, {"dec_d8", "DECIMAL(29)"} },
      { {"i64", "BIGINT"}, {"i32", "INTEGER"}, {"i16", "SMALLINT"}, {"i8", "SMALLINT ENCODING FIXED (8)"} },
    },
    {
      { {"dec_ignore", "DECIMAL(38)"}, {"dec_d32_ignore", "DECIMAL(10)"}, {"dec_d16_ignore", "DECIMAL(9)"}, {"dec_d8", "DECIMAL(8)"} },
      { {"i64", "BIGINT"}, {"i32", "INTEGER"}, {"i16", "SMALLINT"}, {"i8", "TINYINT"} },
    },
    {
        { {"bi", "BIGINT"}, {"bi_d32", "BIGINT"}, {"bi_d16", "BIGINT"}, {"bi_d8", "BIGINT"} } ,
        { {"i64", "BIGINT"}, {"i32", "INTEGER"}, {"i16", "SMALLINT"}, {"i8", "TINYINT"} }
    },
    {
       // bigint as text allows sqlite to be tests
       { {"bi_ignore", "TEXT"}, {"bi_d32", "INTEGER"}, {"bi_d16", "INTEGER"}, {"bi_d8", "INTEGER"} } ,
       { {"i64", "TEXT"}, {"i32", "INTEGER"}, {"i16", "SMALLINT"}, {"i8", "TINYINT"} }
    },
    {
       { {"bi_ignore", "TEXT"}, {"bi_d32_ignore", "INTEGER"}, {"bi_d16", "SMALLINT"}, {"bi_d8", "SMALLINT"} } ,
       { {"i64", "TEXT"}, {"i32", "INTEGER"}, {"i16", "SMALLINT"}, {"i8", "TINYINT"} }
    },
    {
       // Note our postgres preprocessing will convert bi_d8 TINYINT to a SMALLINT
       { {"bi_ignore", "TEXT"}, {"bi_d32_ignore", "INTEGER"}, {"bi_d16_ignore", "SMALLINT"}, {"bi_d8", "TINYINT"} } ,
       { {"i64", "TEXT"}, {"i32", "INTEGER"}, {"i16", "SMALLINT"}, {"i8", "TINYINT"} }
    },
    {
       { {"i_unsigned", "INTEGER UNSIGNED"}, {"si_unsigned", "SMALLINT UNSIGNED"}, {"ti_unsigned", "TINYINT UNSIGNED"} },
       { {"i32", "INTEGER "}, {"i16", "SMALLINT "}, {"i8", "TINYINT"} }
    }
  };
// clang-format on

INSTANTIATE_TEST_SUITE_P(OdbcCoercionSelect,
                         OdbcCoercionSelectTest,
                         testing::ValuesIn(odbc_wrappers),
                         [](const auto& param_info) { return param_info.param; });

class OdbcCoercionSelectIntTest
    : public SelectQueryTest,
      public ::testing::WithParamInterface<std::tuple<CoercionColumnTypes, WrapperType>> {
  void SetUp() override {
    wrapper_type_ = std::get<std::string>(GetParam());
    SKIP_SETUP_IF_ODBC_DISABLED();
    SelectQueryTest::SetUp();
  }

 protected:
  std::vector<std::vector<NullableTargetValue>> getExpectedResultSet(
      const std::string& result_type) {
    if (result_type == "TEXT") {
      // clang-format off
      std::vector<std::vector<NullableTargetValue>> expected_result_set{
          { "-9223372036854775807", i(-2147483647), i(-32767), i(-127), },
          { "12", i(12), i(12), i(12), },
          { "9223372036854775807", i(2147483647), i(32767), i(127), }
      };
      // clang-format on
      return expected_result_set;
    } else if (result_type == "INTEGER UNSIGNED") {
      // clang-format off
      std::vector<std::vector<NullableTargetValue>> expected_result_set{
          { i(12), i(12), i(12), },
          { i(2147483647), i(32767), i(127), }
      };
      // clang-format on
      return expected_result_set;
    }
    // clang-format off
    std::vector<std::vector<NullableTargetValue>> expected_result_set{
        { i(-9223372036854775807), i(-2147483647), i(-32767), i(-127), },
        { i(12), i(12), i(12), i(12), },
        { i(9223372036854775807), i(2147483647), i(32767), i(127), }
    };
    // clang-format on
    return expected_result_set;
  }
};

INSTANTIATE_TEST_SUITE_P(OdbcCoercionSelect,
                         OdbcCoercionSelectIntTest,
                         ::testing::Combine(::testing::ValuesIn(numeric_coercion_source),
                                            ::testing::ValuesIn(odbc_wrappers)));

TEST_P(OdbcCoercionSelectIntTest, NumericConversion) {
  const auto& ct = std::get<CoercionColumnTypes>(GetParam());
  auto remote_column_def = ct.remote_column_def;
  std::string file_path = getDataFilesPath() + "ints.csv";
  if (wrapper_type_ == "sqlite") {
    if (ct.remote_column_def[0].second != "TEXT") {
      GTEST_SKIP() << " Data wrapper = [" << wrapper_type_ << "]";
    }
  }
  if (wrapper_type_ == "snowflake" && remote_column_def[0].second == "DECIMAL(38)") {
    // In snowflake an INTEGER column is actually implemented as DECIMAL(38,0)
    remote_column_def[0].second = "INTEGER";
  }
  if (remote_column_def[0].second == "INTEGER UNSIGNED") {
    if (wrapper_type_ != "sqlite") {
      GTEST_SKIP() << "Data wrapper does not support unsigned integers";
    }
    file_path = getDataFilesPath() + "ints_unsigned.csv";
  }

  auto local_column_def = ct.local_column_def;

  sql(createForeignTableQuery(local_column_def,
                              file_path,
                              wrapper_type_,
                              {},
                              default_table_name,
                              remote_column_def));
  TQueryResult result;
  sql(result, "SELECT i64, i32, i16, i8 from " + default_table_name + " ORDER BY i64;");

  std::vector<std::vector<NullableTargetValue>> ex =
      getExpectedResultSet(ct.remote_column_def[0].second);
  assertResultSetEqual(ex, result);
}

struct OdbcInvalidCoercionSelectTestParams {
  std::string remote_column_type;
  std::string column_type;
  std::string test_file;
};

class OdbcInvalidCoercionSelectTest
    : public SelectQueryTest,
      public ::testing::WithParamInterface<
          std::tuple<OdbcInvalidCoercionSelectTestParams, WrapperType>> {
 protected:
  void SetUp() override {
    wrapper_type_ = std::get<std::string>(GetParam());
    SKIP_SETUP_IF_ODBC_DISABLED();
    SelectQueryTest::SetUp();
  }

  std::pair<bool, std::string> shouldSkipTest(const std::string& remote_column_type) {
    if (wrapper_type_ == "snowflake" && !isDecimalType(remote_column_type)) {
      return {true,
              "Data wrapper backs integer types with numeric/decimal, integer coercion "
              "limitations do not apply."};
    }
    if (shared::contains(no_tinyint_, wrapper_type_) && remote_column_type == "TINYINT") {
      return {true, "Data wrapper does not support tinyint."};
    }
    if (shared::contains(no_smallint_, wrapper_type_) &&
        remote_column_type == "SMALLINT") {
      return {true, "Data wrapper does not support smallint."};
    }
    if (shared::contains(no_int_, wrapper_type_) && remote_column_type == "INTEGER") {
      return {true, "Data wrapper does not support integer 32."};
    }
    if (shared::contains(no_float_, wrapper_type_) && remote_column_type == "FLOAT") {
      return {true, "Data wrapper does not support float 32."};
    }
    if (shared::contains(no_sqlreal_, wrapper_type_) && remote_column_type == "FLOAT") {
      return {true,
              "Data wrapper maps float columns to odbc sql_double/sql_float, this test "
              "applies only to sql_real."};
    }
    if (shared::contains(no_unsigned_, wrapper_type_) &&
        std::regex_search(remote_column_type, std::regex("UNSIGNED"))) {
      return {true, "Data wrapper does not support unsigned integer."};
    }
    return {false, ""};
  }

  std::string getSqlTypeDisplayCode(const std::string& odbc_sql_type) {
    static const std::map<std::string, std::string> sql_type_display_code = {
        {"TINYINT", "-6"},
        {"SMALLINT", "5"},
        {"INTEGER", "4"},
        {"FLOAT", "7"},
        {"BIGINT UNSIGNED", "-5"},
    };

    if (const auto& dc_it = sql_type_display_code.find(odbc_sql_type);
        dc_it != sql_type_display_code.end()) {
      return dc_it->second;
    } else if (isDecimalType(odbc_sql_type)) {
      std::string odbc_type_code;
      if (wrapper_type_ == "sqlite") {
        odbc_type_code = "8";  // SQL_DOUBLE
      } else if (wrapper_type_ == "snowflake" || wrapper_type_ == "hive") {
        odbc_type_code = "3";  // SQL_DECIMAL
      } else {
        odbc_type_code = "2";  // SQL_NUMERIC
      }
      return odbc_type_code;
    }
    return odbc_sql_type;
  }

  std::string getColTypeCode(const std::string& col_type) {
    static const std::map<std::string, std::string> col_type_code = {
        {"INTEGER", "INT"},
    };

    if (const auto& ct_it = col_type_code.find(col_type); ct_it != col_type_code.end()) {
      return ct_it->second;
    } else if (isDecimalType(col_type)) {
      return "DECIMAL";
    }
    return col_type;
  }

  std::string getColumnMismatchMessage(const std::string& col_name,
                                       const std::string& odbc_sql_type,
                                       const std::string& col_type,
                                       const std::string& catalog_dimension,
                                       const std::string& remote_dimension) {
    std::stringstream ss;
    ss << "Remote database column '" << col_name << "' mapped onto HeavyDB column '"
       << col_name
       << "' not currently supported by ODBC foreign storage interface. Remote column "
          "type = [Column name ["
       << col_name << "], dimension [" << remote_dimension << "], type ["
       << getSqlTypeDisplayCode(odbc_sql_type)
       << "]] HeavyDB column type = [HeavyDB Catalog: column name [" << col_name
       << "], type [" << col_type << "], type code [" << getColTypeCode(col_type)
       << "], dimension [" << catalog_dimension << "]]";
    return ss.str();
  }

  bool isDecimalType(const std::string& column_type_str) {
    return to_upper(column_type_str).find("DECIMAL") != std::string::npos;
  }

  inline static const std::set<WrapperType> no_tinyint_ = {"postgres",
                                                           "redshift",
                                                           "bigquery"};
  inline static const std::set<WrapperType> no_smallint_ = {"bigquery"};
  inline static const std::set<WrapperType> no_int_ = {"bigquery"};
  inline static const std::set<WrapperType> no_sqlreal_ = {"sqlite", "snowflake"};
  inline static const std::set<WrapperType> no_float_ = {"bigquery"};
  inline static const std::set<WrapperType> no_unsigned_ = {"postgres",
                                                            "redshift",
                                                            "snowflake",
                                                            "bigquery",
                                                            "hive"};
};

TEST_P(OdbcInvalidCoercionSelectTest, InvalidCoercion) {
  auto test_param = std::get<OdbcInvalidCoercionSelectTestParams>(GetParam());
  if (auto [should_skip, skip_reason] = shouldSkipTest(test_param.remote_column_type);
      should_skip) {
    GTEST_SKIP() << skip_reason;
  }

  std::string col_name = "col";
  sql(createForeignTableQuery({{col_name, test_param.column_type}},
                              getDataFilesPath() + test_param.test_file,
                              wrapper_type_,
                              {},
                              default_table_name,
                              {{col_name, test_param.remote_column_type}}));

  auto query = "SELECT " + col_name + " from " + default_table_name + ";";
  std::string catalog_dimension_str;
  std::string remote_dimension_str;
  if (isDecimalType(test_param.column_type)) {
    catalog_dimension_str = "11";
    if (wrapper_type_ == "sqlite") {
      remote_dimension_str = "0";
    } else {
      remote_dimension_str = "38";
    }
  } else {
    catalog_dimension_str = "0";
    remote_dimension_str = "0";
  }
  auto expected_err = getColumnMismatchMessage(col_name,
                                               test_param.remote_column_type,
                                               test_param.column_type,
                                               catalog_dimension_str,
                                               remote_dimension_str);
  queryAndAssertException(query, expected_err, /*i_case=*/true);
}

const std::vector<OdbcInvalidCoercionSelectTestParams> invalid_coercion_tests = {
    {"TINYINT", "SMALLINT", "int8.csv"},
    {"TINYINT", "INTEGER", "int8.csv"},
    {"TINYINT", "BIGINT", "int8.csv"},

    {"SMALLINT", "INTEGER", "int16.csv"},
    {"SMALLINT", "BIGINT", "int16.csv"},

    {"INTEGER", "BIGINT", "int32.csv"},

    {"FLOAT", "DOUBLE", "floating_point.csv"},

    {"BIGINT UNSIGNED", "BIGINT", "int64.csv"},
    {"BIGINT UNSIGNED", "INTEGER", "int32.csv"},
    {"BIGINT UNSIGNED", "SMALLINT", "int16.csv"},
    {"BIGINT UNSIGNED", "TINYINT", "int8.csv"},

    {"DECIMAL(38,9)", "DECIMAL(11,10)", "0.csv"}};

INSTANTIATE_TEST_SUITE_P(OdbcCoercionSelect,
                         OdbcInvalidCoercionSelectTest,
                         ::testing::Combine(::testing::ValuesIn(invalid_coercion_tests),
                                            ::testing::ValuesIn(odbc_wrappers)),
                         [](const auto& info) {
                           std::stringstream ss;
                           OdbcInvalidCoercionSelectTestParams obj = {
                               std::get<0>(info.param)};
                           ss << obj.remote_column_type << "_to_" << obj.column_type;
                           ss << "_" << std::get<1>(info.param);
                           auto str = ss.str();
                           static const std::regex invalid_chars{"(\\s|\\(|\\)|\\,)"};
                           str = std::regex_replace(str, invalid_chars, "_");
                           return str;
                         });

struct OdbcColumnDefinitionCoercionRangeErr {
  std::string column_type;
  std::string column_name;
  std::string file_name;
  std::string remote_column_type;

  std::string toString() {
    std::stringstream ss;
    ss << remote_column_type << "_coercion_to_" << column_type;
    auto contents = ss.str();
    boost::replace_all(contents, " ", "_");
    boost::replace_all(contents, "(", "");
    boost::replace_all(contents, ")", "");
    return contents;
  }
};

static std::vector<OdbcColumnDefinitionCoercionRangeErr> odbc_definitions_for_range_err{
    {"BIGINT", "COERCION_BIGINT", "int64_err.csv", "DECIMAL (38)"},
    {"BIGINT ENCODING FIXED(32) ", "COERCION_BIGINT32", "int32_err.csv", "DECIMAL (38)"},
    {"BIGINT ENCODING FIXED(16) ", "COERCION_BIGINT16", "int16_err.csv", "DECIMAL (38)"},
    {"BIGINT ENCODING FIXED(8) ", "COERCION_BIGINT8", "int8_err.csv", "DECIMAL (38)"},

    {"INTEGER", "COERCION_INTEGER", "int32_err.csv", "DECIMAL (38)"},
    {"INTEGER ENCODING FIXED(16)", "COERCION_INTEGER16", "int16_err.csv", "DECIMAL (38)"},
    {"INTEGER ENCODING FIXED(8)", "COERCION_INTEGER8", "int8_err.csv", "DECIMAL (38)"},

    {"INTEGER", "COERCION_UNSIGNED", "int_val_2147483648.csv", "INTEGER UNSIGNED"},
    {"SMALLINT", "COERCION_UNSIGNED", "int16_err.csv", "SMALLINT UNSIGNED"},
    {"TINYINT", "COERCION_UNSIGNED", "int_val_128.csv", "TINYINT UNSIGNED"}};

class OdbcCoercionSelectTestRangeExceeded
    : public SelectQueryTest,
      public ::testing::WithParamInterface<
          std::tuple<OdbcColumnDefinitionCoercionRangeErr, WrapperType>> {
  void SetUp() override {
    wrapper_type_ = std::get<std::string>(GetParam());
    SKIP_SETUP_IF_ODBC_DISABLED();
    SelectQueryTest::SetUp();
  }

 protected:
  std::string decorateMessage(const std::string& encountered_value) {
    return "TException - service has thrown: TDBException(error_msg=" +
           encountered_value + ")";
  }

  std::string getExceptionMessage(const std::string& column_name,
                                  const std::string& column_type,
                                  const std::string& foreign_table) {
    std::map<std::pair<std::string, std::string>, std::string> possible_values{
        {{"COERCION_BIGINT", "DECIMAL (38)"},
         "Integer 9223372036854775808 is out of range for BIGINT"},
        {{"COERCION_BIGINT32", "DECIMAL (38)"},
         "Integer -2147483648 exceeds minimum value for nullable BIGINT(32)"},
        {{"COERCION_BIGINT16", "DECIMAL (38)"},
         "Integer 32768 exceeds maximum value for BIGINT(16)"},
        {{"COERCION_BIGINT8", "DECIMAL (38)"},
         "Integer -128 exceeds minimum value for nullable BIGINT(8)"},
        {{"COERCION_INTEGER", "DECIMAL (38)"},
         "Integer -2147483648 exceeds minimum value for nullable INTEGER(32)"},
        {{"COERCION_INTEGER16", "DECIMAL (38)"},
         "Integer 32768 exceeds maximum value for INTEGER(16)"},
        {{"COERCION_INTEGER8", "DECIMAL (38)"},
         "Integer -128 exceeds minimum value for nullable INTEGER(8)"},
        {{"COERCION_UNSIGNED", "INTEGER UNSIGNED"},
         "ODBC column contains values that are outside the range of the database column "
         "type INTEGER. Min allowed value: -2147483647. Max allowed value: 2147483647. "
         "Encountered value: 2147483648. Foreign table: " +
             foreign_table},
        {{"COERCION_UNSIGNED", "SMALLINT UNSIGNED"},
         "ODBC column contains values that are outside the range of the database column "
         "type SMALLINT. Min allowed value: -32767. Max allowed value: 32767. "
         "Encountered value: 32768. Foreign table: " +
             foreign_table},
        {{"COERCION_UNSIGNED", "TINYINT UNSIGNED"},
         "ODBC column contains values that are outside the range of the database column "
         "type TINYINT. Min allowed value: -127. Max allowed value: 127. Encountered "
         "value: 128. Foreign table: " +
             foreign_table}};

    auto idx = possible_values.find({column_name, column_type});
    CHECK(idx != possible_values.end()) << column_name << ":" << column_type;
    std::map<std::pair<std::string, std::string>, std::string> snowflake_addendum{
        {{"COERCION_INTEGER16", "INTEGER"},
         "Integer 32768 exceeds maximum value for INTEGER(16)"},
        {{"COERCION_INTEGER8", "INTEGER"},
         "Integer -128 exceeds minimum value for nullable INTEGER(8)"},
        {{"COERCION_BIGINT16", "INTEGER"},
         "Integer 32768 exceeds maximum value for BIGINT(16)"},
        {{"COERCION_BIGINT8", "INTEGER"},
         "Integer -128 exceeds minimum value for nullable BIGINT(8)"}};
    std::map<std::pair<std::string, std::string>, std::string> bigquery_addendum{
        {{"COERCION_BIGINT", "DECIMAL (38)"},
         "Integer 9223372036854775808.00000000000000000000000000000000000000 is out of "
         "range for BIGINT"},
        {{"COERCION_BIGINT32", "DECIMAL (38)"},
         "Integer -2147483648.00000000000000000000000000000000000000 exceeds minimum "
         "value for nullable BIGINT(32)"},
        {{"COERCION_BIGINT16", "DECIMAL (38)"},
         "Integer 32768.00000000000000000000000000000000000000 exceeds maximum value for "
         "BIGINT(16)"},
        {{"COERCION_BIGINT8", "DECIMAL (38)"},
         "Integer -128.00000000000000000000000000000000000000 exceeds minimum value for "
         "nullable BIGINT(8)"},
        {{"COERCION_INTEGER", "DECIMAL (38)"},
         "Integer -2147483648.00000000000000000000000000000000000000 exceeds minimum "
         "value for nullable INTEGER(32)"},
        {{"COERCION_INTEGER16", "DECIMAL (38)"},
         "Integer 32768.00000000000000000000000000000000000000 exceeds maximum value for "
         "INTEGER(16)"},
        {{"COERCION_INTEGER8", "DECIMAL (38)"},
         "Integer -128.00000000000000000000000000000000000000 exceeds minimum value for "
         "nullable INTEGER(8)"}};
    if (wrapper_type_ == "snowflake") {
      if (auto s_idx = snowflake_addendum.find({column_name, column_type});
          s_idx != snowflake_addendum.end()) {
        idx = s_idx;
      }
    }
    if (wrapper_type_ == "bigquery") {
      if (auto s_idx = bigquery_addendum.find({column_name, column_type});
          s_idx != bigquery_addendum.end()) {
        idx = s_idx;
      }
    }
    return decorateMessage(idx->second);
  }
};

INSTANTIATE_TEST_SUITE_P(
    OdbcCoercionSelectRangeExceeded,
    OdbcCoercionSelectTestRangeExceeded,
    ::testing::Combine(::testing::ValuesIn(odbc_definitions_for_range_err),
                       ::testing::ValuesIn(odbc_wrappers)),
    [](const auto& info) {
      std::stringstream ss;
      OdbcColumnDefinitionCoercionRangeErr obj = {std::get<0>(info.param)};
      ss << obj.toString() << "_" << std::get<1>(info.param);
      return ss.str();
    });

TEST_P(OdbcCoercionSelectTestRangeExceeded, RangeErrorTest) {
  const auto& test_column_definition =
      std::get<OdbcColumnDefinitionCoercionRangeErr>(GetParam());

  const auto& rcd_type = test_column_definition.remote_column_type;
  if (wrapper_type_ == "sqlite" && rcd_type == "DECIMAL (38)") {
    GTEST_SKIP() << " Data wrapper = [" << wrapper_type_ << "]";
  }
  if (wrapper_type_ != "sqlite" && std::regex_search(rcd_type, std::regex("UNSIGNED"))) {
    GTEST_SKIP() << "Data wrapper does not support unsigned integers";
  }

  const auto& file_name = getDataFilesPath() + test_column_definition.file_name;
  sql(createForeignTableQuery(
      {{test_column_definition.column_name, test_column_definition.column_type}},
      file_name,
      wrapper_type_,
      {},
      default_table_name,
      {{test_column_definition.column_name, test_column_definition.remote_column_type}}));
  std::string query = "SELECT " + test_column_definition.column_name + " from " +
                      default_table_name + ";";
  TQueryResult result;

  try {
    sql(result, query);
    FAIL() << "An exception should have been thrown for this test case.";
  } catch (apache::thrift::TException& e) {
    assertExceptionMessage(e,
                           getExceptionMessage(test_column_definition.column_name,
                                               test_column_definition.remote_column_type,
                                               default_table_name));
  }
}

#endif
#if defined(HAVE_AWS_S3)

size_t regex_match_count(const std::string& line, const std::string& regex) {
  size_t count{0};
  std::smatch match;
  auto search_str = line;
  while (std::regex_search(search_str, match, std::regex{regex})) {
    count++;
    search_str = match.suffix().str();
  }
  return count;
}

class S3QueryTest : public RecoverCacheQueryTest,
                    public ::testing::WithParamInterface<WrapperType> {
 protected:
  void SetUp() override {
    g_enable_s3_fsi = true;
    wrapper_type_ = GetParam();
    RecoverCacheQueryTest::SetUp();
    sqlDropForeignTable();
    dropServers();
    createServer("s3_public_server", "omnisci-fsi-test-public");
    createServer("s3_private_server", "omnisci-fsi-test");
    createServer("s3_invalid_server",
                 "nieph9keegh9chio3Kierieyae7Hoh2chai5ohph8xa1luothohshin4aish2saeWoe1Iet"
                 "a3zaevo5cahxi6raiphaes4aiS4ea1roh5si9ue5ieju6ioweexioH0ja");
    createServer("non_s3_server_custom_endpoint",
                 "heavyai-importtest-data",
                 "",
                 "storage.googleapis.com");
    createServer("s3_server_custom_endpoint",
                 "omnisci-fsi-test-public",
                 "",
                 "s3." + aws_region_ + ".amazonaws.com");
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    g_enable_s3_fsi = true;
    sqlDropForeignTable();
    sql("DROP USER MAPPING IF EXISTS FOR PUBLIC SERVER s3_private_server;");
    dropServers();
    RecoverCacheQueryTest::TearDown();
  }

  void createServer(const std::string& server_name,
                    const std::string& bucket_name,
                    const std::string& base_path = "",
                    const std::string& custom_endpoint = "") {
    std::string data_wrapper = get_data_wrapper_name(wrapper_type_);
    std::string file_type = getFileType();

    std::stringstream ss;
    ss << "CREATE SERVER " << server_name << " FOREIGN DATA WRAPPER " << data_wrapper
       << " WITH (storage_type = 'AWS_S3', s3_bucket = '" << bucket_name
       << "', AWS_REGION = '" + aws_region_ + "'";
    if (base_path.size() > 0) {
      ss << ", BASE_PATH = '" << base_path << "'";
    }
    if (custom_endpoint.size() > 0) {
      ss << ", S3_ENDPOINT = '" << custom_endpoint << "'";
    }
    ss << ");";
    sql(ss.str());
  }

  void dropServers() {
    sql("DROP SERVER IF EXISTS s3_public_server;");
    sql("DROP SERVER IF EXISTS s3_private_server;");
    sql("DROP SERVER IF EXISTS s3_invalid_server;");
    sql("DROP SERVER IF EXISTS non_s3_server_custom_endpoint;");
    sql("DROP SERVER IF EXISTS s3_server_custom_endpoint;");
  }

  void createForeignTable(const std::string& server_name,
                          const std::string& file_name,
                          const foreign_storage::OptionsMap options = {},
                          const std::string& directory_name = "FsiDataFiles/",
                          const std::string& schema = "t TEXT, i INTEGER, f DOUBLE") {
    std::string query = "CREATE FOREIGN TABLE " + default_table_name + " (" + schema +
                        ") "s + "SERVER " + server_name + " WITH (file_path = '" +
                        directory_name + file_name + "'";
    if (wrapper_type_ == "csv_s3_select") {
      query += ", S3_ACCESS_TYPE = 'S3_SELECT'";
    }

    if (is_regex(wrapper_type_)) {
      if (options.find("LINE_REGEX") == options.end()) {
        auto column_count =
            std::count(schema.begin(), schema.end(), ',') -
            // Exclude column definitions that have parenthesis e.g. decimal, etc.
            regex_match_count(schema, "\\(\\w+\\s*,\\s*\\d+\\)") + 1;
        query += ", LINE_REGEX = '" + get_line_regex(column_count) + "'";
      }

      if (options.find("HEADER") == options.end()) {
        query += ", HEADER = 'TRUE'";
      }
    }

    for (auto& [key, value] : options) {
      query += ", " + key + " = '" + value + "'";
    }
    query += ");";
    sql(query);

    // csv_s3_select needs a user mapping, even for public servers
    if (wrapper_type_ == "csv_s3_select" && server_name != "s3_private_server") {
      createUserMappingForS3FromEnv(server_name);
    }
  }

  void createUserMappingForS3FromEnv(const std::string& server = "s3_private_server") {
    const auto& env_key = get_aws_keys_from_env();
    createUserMappingForS3(server, env_key.first, env_key.second);
  }

  void createUserMappingForS3FromSts(const std::string& server = "s3_private_server") {
    const auto& env_key = get_aws_keys_from_env();
    const auto& server_options = getCatalog().getForeignServer(server);
    const auto& sts_credentials = generate_sts_credentials(env_key, server_options);
    createUserMappingForS3(server,
                           sts_credentials.GetAccessKeyId(),
                           sts_credentials.GetSecretAccessKey(),
                           sts_credentials.GetSessionToken());
  }

  std::string getFileType() {
    if (wrapper_type_ == "csv_s3_select" || is_regex(wrapper_type_)) {
      return "csv";
    } else {
      return wrapper_type_;
    }
  }

  std::string getExample2FileName() { return "example_2." + getFileType(); }

  std::string getExample2DirectoryName() { return "example_2_" + getFileType() + "_dir"; }

  void queryAndAssertExample2SingleColumn() {
    TQueryResult result;
    sql(result, "SELECT i FROM " + default_table_name + ";");
    assertResultSetEqual({{i(1)}, {i(1)}, {i(2)}, {i(1)}, {i(2)}, {i(3)}}, result);
  }

  void queryAndAssertFileAccessException(const std::string& file_path) {
    queryAndAssertPartialException(default_select,
                                   "Unable to access file \"" + file_path + "\".");
  }

  // Have necessary credentials to access private buckets
  bool insufficientPrivateCredentials() const {
    return !is_valid_aws_key(get_aws_keys_from_env());
  }
  // Have necessary credentials to access public buckets
  bool insufficientPublicCredentials() const {
    return (wrapper_type_ == "csv_s3_select") &&
           !is_valid_aws_key(get_aws_keys_from_env());
  }

  inline static const std::string& aws_region_{"us-west-1"};
};

TEST_P(S3QueryTest, NonS3CustomEndpoint) {
  if (wrapper_type_ == "csv_s3_select") {
    GTEST_SKIP() << "Custom Endpoint not supported by S3_SELECT.";
  }
  createForeignTable("non_s3_server_custom_endpoint", getExample2FileName());
  queryAndAssertExample2Result();
}

TEST_P(S3QueryTest, S3CustomEndpoint) {
  if (wrapper_type_ == "csv_s3_select") {
    GTEST_SKIP() << "Custom Endpoint not supported by S3_SELECT.";
  }
  createForeignTable("s3_server_custom_endpoint", getExample2FileName());
  queryAndAssertExample2Result();
}

class S3WithPublicCredentialsTest : public S3QueryTest {
 public:
  void SetUp() override {
    S3QueryTest::SetUp();
    if (insufficientPublicCredentials()) {
      GTEST_SKIP() << "Insufficient public credentials to run test";
    }
  }
};

class S3CsvWithPublicCredentialsTest : public S3WithPublicCredentialsTest {
 public:
  void SetUp() override {
    S3WithPublicCredentialsTest::SetUp();
    if (getFileType() != "csv") {
      GTEST_SKIP() << "Test only valid for CSV files";
    }
  }
};

class S3WithPrivateCredentialsTest : public S3QueryTest {
 public:
  void SetUp() override {
    S3QueryTest::SetUp();
    if (insufficientPrivateCredentials()) {
      GTEST_SKIP() << "Insufficient private credentials to run test";
    }
  }
};

TEST_P(S3WithPublicCredentialsTest, SingleFile) {
  createForeignTable("s3_public_server", getExample2FileName());
  queryAndAssertExample2Result();
}

TEST_P(S3CsvWithPublicCredentialsTest, LineDelimNewline) {
  createForeignTable("s3_public_server", "example_2.csv", {{"line_delimiter", "\\n"}});
  queryAndAssertExample2Result();
}

TEST_P(S3CsvWithPublicCredentialsTest, DelimTab) {
  createForeignTable("s3_public_server", "example_2.tsv", {{"delimiter", "\\t"}});
  queryAndAssertExample2Result();
}

TEST_P(S3CsvWithPublicCredentialsTest, FieldDelim) {
  createForeignTable(
      "s3_public_server", "example_2_field_delim.csv", {{"delimiter", "|"}});
  queryAndAssertExample2Result();
}

TEST_P(S3CsvWithPublicCredentialsTest, LineDelim) {
  createForeignTable(
      "s3_public_server", "example_2_line_delim.csv", {{"line_delimiter", "*"}});
  queryAndAssertExample2Result();
}

TEST_P(S3CsvWithPublicCredentialsTest, Quote) {
  createForeignTable("s3_public_server", "example_2_quote.csv", {{"quote", "~"}});
  queryAndAssertExample2Result();
}

TEST_P(S3CsvWithPublicCredentialsTest, QuoteEscape) {
  createForeignTable("s3_public_server",
                     "example_2_quote_escape.csv",
                     {{"quote", "a"}, {"escape", "$"}});
  // 'a' used as quote, so "a" is a$aa in csv file
  queryAndAssertExample2Result();
}

TEST_P(S3CsvWithPublicCredentialsTest, CarriageReturn) {
  createForeignTable("s3_public_server", "example_2_crlf.csv");
  queryAndAssertExample2Result();
}

TEST_P(S3WithPublicCredentialsTest, SingleFile_1col) {
  createForeignTable("s3_public_server", getExample2FileName());
  queryAndAssertExample2SingleColumn();
}

TEST_P(S3WithPublicCredentialsTest, SingleFileBasePath) {
  sql("DROP SERVER IF EXISTS s3_public_server;");
  createServer("s3_public_server", "omnisci-fsi-test-public", "FsiDataFiles");
  createForeignTable("s3_public_server", getExample2FileName(), {}, "");
  queryAndAssertExample2Result();
}

TEST_P(S3WithPublicCredentialsTest, BasePathWithLeadingSlash) {
  sql("DROP SERVER IF EXISTS s3_public_server;");
  createServer("s3_public_server", "omnisci-fsi-test-public", "/FsiDataFiles");
  createForeignTable("s3_public_server", getExample2FileName(), {}, "");
  queryAndAssertExample2Result();
}

TEST_P(S3WithPublicCredentialsTest, FilePathWithLeadingSlash) {
  sql("DROP SERVER IF EXISTS s3_public_server;");
  createServer("s3_public_server", "omnisci-fsi-test-public", "FsiDataFiles");
  createForeignTable("s3_public_server", "/" + getExample2FileName(), {}, "");
  queryAndAssertExample2Result();
}

TEST_P(S3WithPublicCredentialsTest, FilePathWithLeadingSlashNoBasePath) {
  createForeignTable("s3_public_server", "/" + getExample2FileName(), {});
  queryAndAssertExample2Result();
}

TEST_P(S3WithPublicCredentialsTest, Directory) {
  createForeignTable("s3_public_server", getExample2DirectoryName());
  queryAndAssertExample2Result();
}

TEST_P(S3WithPublicCredentialsTest, EmptyDirectory) {
  // TODO: Remove below skipping for Parquet when Arrow 4.0 is fully deployed
  if (wrapper_type_ == "parquet") {
    GTEST_SKIP();
  }
  createForeignTable("s3_public_server", "empty_dir");
  sqlAndCompareResult(default_select, {});
}

// TODO(Misiu): Enable this test (possibly with alterations) once we establish if
// file_path is a mandatory field for S3 tables.
TEST_P(S3QueryTest, DISABLED_DirectoryNoFilePath) {
  sql("DROP SERVER IF EXISTS s3_public_server;");
  createServer("s3_public_server",
               "omnisci-fsi-test-public/FsiDataFiles/" + getExample2DirectoryName());
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (t TEXT, i INTEGER, f DOUBLE) "
      "SERVER s3_public_server;");
  queryAndAssertExample2Result();
}

TEST_P(S3WithPublicCredentialsTest, DirectoryAppendNothing) {
  createForeignTable("s3_public_server",
                     getExample2DirectoryName(),
                     {{"REFRESH_UPDATE_TYPE", "APPEND"}});
  queryAndAssertExample2Result();
  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  queryAndAssertExample2Result();
}

TEST_P(S3WithPublicCredentialsTest, DirectoryRefreshAll) {
  createForeignTable(
      "s3_public_server", getExample2DirectoryName(), {{"REFRESH_UPDATE_TYPE", "ALL"}});
  queryAndAssertExample2Result();
  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  queryAndAssertExample2Result();
}

TEST_P(S3WithPublicCredentialsTest, FileMissing) {
  createForeignTable("s3_public_server", "missing_file");
  queryAndAssertFileNotFoundException(
      "omnisci-fsi-test-public/FsiDataFiles/missing_file");
}

TEST_P(S3WithPublicCredentialsTest, InvalidBucket) {
  createForeignTable("s3_invalid_server", getExample2FileName());
  queryAndAssertFileNotFoundException(
      "nieph9keegh9chio3Kierieyae7Hoh2chai5ohph8xa1luothohshin4aish2saeWoe1Ieta3zaevo5cah"
      "xi6raiphaes4aiS4ea1roh5si9ue5ieju6ioweexioH0ja/FsiDataFiles/" +
      getExample2FileName());
}

TEST_P(S3WithPrivateCredentialsTest, NoUserMapping) {
  createForeignTable("s3_private_server", getExample2FileName());
  if (wrapper_type_ == "csv_s3_select") {
    queryAndAssertException(default_select,
                            "S3_SELECT access requires a valid User Mapping.");
  } else {
    queryAndAssertFileAccessException("omnisci-fsi-test/FsiDataFiles/" +
                                      getExample2FileName());
  }
}

TEST_P(S3QueryTest, PrivateBucketWithUnauthorizedPublicUserMapping) {
  createUserMappingForS3("s3_private_server", "invalid", "invalid");
  createForeignTable("s3_private_server", getExample2FileName());
  queryAndAssertFileAccessException("omnisci-fsi-test/FsiDataFiles/" +
                                    getExample2FileName());
}

TEST_P(S3WithPrivateCredentialsTest, ReloadDataWrapperOnDropUserMapping) {
  createUserMappingForS3FromEnv();
  createForeignTable("s3_private_server", getExample2FileName());
  std::string data_wrapper_type = GetParam();
  queryAndAssertExample2Result();
  sql("DROP USER MAPPING FOR PUBLIC SERVER s3_private_server");
  if (GetParam() == "csv_s3_select") {
    queryAndAssertException(default_select,
                            "S3_SELECT access requires a valid User Mapping.");
  } else {
    queryAndAssertFileAccessException("omnisci-fsi-test/FsiDataFiles/" +
                                      getExample2FileName());
  }
}

TEST_P(S3WithPrivateCredentialsTest, AuthorizedPublicUserMapping_SingleFile) {
  createUserMappingForS3FromEnv();
  createForeignTable("s3_private_server", getExample2FileName());
  std::string data_wrapper_type = GetParam();
  queryAndAssertExample2Result();
}

TEST_P(S3WithPrivateCredentialsTest, AuthorizedPublicUserMapping_Directory) {
  createUserMappingForS3FromEnv();
  createForeignTable("s3_private_server", getExample2DirectoryName());
  queryAndAssertExample2Result();
}

TEST_P(S3WithPrivateCredentialsTest, AuthorizedSTSPublicUserMapping_SingleFile) {
  createUserMappingForS3FromSts();
  createForeignTable("s3_private_server", getExample2FileName());
  queryAndAssertExample2Result();
}

TEST_P(S3WithPrivateCredentialsTest, AuthorizedSTSPublicUserMapping_Directory) {
  createUserMappingForS3FromSts();
  createForeignTable("s3_private_server", getExample2DirectoryName());
  queryAndAssertExample2Result();
}

// Check that csv datawrapper metadata is generated and restored correctly for S3 bucket
TEST_P(S3WithPublicCredentialsTest, WrapperOnDisk) {
  if (GetParam() == "csv_s3_select") {
    GTEST_SKIP() << "S3 Select currently disabled for this test";
  }

  ASSERT_EQ(cache_->getNumCachedChunks(), 0U);
  ASSERT_EQ(cache_->getNumCachedMetadata(), 0U);
  createForeignTable("s3_public_server", getExample2DirectoryName());
  // Query for # of rows to populate metadata but not actual data
  TQueryResult result;
  sql(result, "SELECT COUNT(*) FROM " + default_table_name + ";");
  assertResultSetEqual({{i(6)}}, result);
  auto cat = &getCatalog();
  auto td = cat->getMetadataForTable(default_table_name, false);
  ChunkKey table_key{cat->getCurrentDB().dbId, td->tableId};

  ASSERT_TRUE(isTableDatawrapperDataOnDisk(default_table_name));
  ASSERT_TRUE(compareTableDatawrapperMetadataToFile(
      default_table_name,
      getWrapperMetadataPath("s3", is_regex(wrapper_type_) ? "csv" : wrapper_type_)));

  // Reset cache and clear memory representations.
  resetStorageManagerAndClearTableMemory(table_key);

  queryAndAssertExample2Result();

  ASSERT_TRUE(isTableDatawrapperRestored(default_table_name));
}

TEST_P(S3WithPublicCredentialsTest, RestoreCacheFromOldWrapperMetadata) {
  if (GetParam() == "csv_s3_select") {
    GTEST_SKIP() << "S3 Select currently disabled for this test";
  }

  createForeignTable("s3_public_server", getExample2DirectoryName());
  sqlAndCompareResult("SELECT COUNT(*) FROM " + default_table_name + ";", {{i(6)}});

  // Reset cache and clear memory representations.
  resetStorageManagerAndClearTableMemory(getTestTableKey());
  ASSERT_TRUE(isTableDatawrapperDataOnDisk(default_table_name));
  ASSERT_FALSE(isTableDatawrapperRestored(default_table_name));
  setOldDataWrapperMetadata(default_table_name, "s3");

  queryAndAssertExample2Result();

  ASSERT_TRUE(isTableDatawrapperRestored(default_table_name));
}

TEST_P(S3QueryTest, FsiS3Disabled) {
  createForeignTable("s3_public_server", getExample2FileName());

  g_enable_s3_fsi = false;
  queryAndAssertException(default_select,
                          "Query cannot be executed for S3 backed foreign "
                          "table because FSI S3 support is currently disabled.");
}

// Test record counting for S3 select wrapper, requires user mapping
TEST_P(S3WithPublicCredentialsTest, SelectCount) {
  createUserMappingForS3FromEnv();
  createForeignTable("s3_public_server", getExample2FileName());
  TQueryResult result;
  sql(result, "SELECT COUNT(*) from " + default_table_name + ";");
  assertResultSetEqual({{i(6)}}, result);
}

// Force multiple iterations of the row counting in S3 Select wrapper, requires user
// mapping
TEST_P(S3WithPublicCredentialsTest, SelectCount_Split) {
  if (wrapper_type_ == "parquet" || wrapper_type_ == "csv_s3_select") {
    // Fragment size is too small for row group size
    GTEST_SKIP();
  }
  createUserMappingForS3FromEnv();
  createForeignTable("s3_public_server", getExample2FileName(), {{"FRAGMENT_SIZE", "2"}});
  TQueryResult result;
  sql(result, "SELECT COUNT(*) from " + default_table_name + ";");
  assertResultSetEqual({{i(6)}}, result);
}

TEST_P(S3WithPublicCredentialsTest, ColumnsMismatch) {
  foreign_storage::OptionsMap options;
  // Use a line regex that matches only one column
  if (is_regex(wrapper_type_)) {
    options["LINE_REGEX"] = "(.+)";
  }
  createForeignTable("s3_public_server", "0." + getFileType(), options);

  queryAndAssertException(
      default_select,
      "Mismatched number of logical columns: (expected 3 columns, has 1): "
      "in file 'omnisci-fsi-test-public/FsiDataFiles/0." +
          getFileType() + "'");
}

TEST_P(S3WithPublicCredentialsTest, ColumnsMismatchAppendRepeat) {
  foreign_storage::OptionsMap options{{"REFRESH_UPDATE_TYPE", "APPEND"}};
  // Use a line regex that matches only one column
  if (is_regex(wrapper_type_)) {
    options["LINE_REGEX"] = "(.+)";
  }
  createForeignTable("s3_public_server", "0." + getFileType(), options);

  queryAndAssertException(
      default_select,
      "Mismatched number of logical columns: (expected 3 columns, has 1): "
      "in file 'omnisci-fsi-test-public/FsiDataFiles/0." +
          getFileType() + "'");
  queryAndAssertException(
      default_select,
      "Mismatched number of logical columns: (expected 3 columns, has 1): "
      "in file 'omnisci-fsi-test-public/FsiDataFiles/0." +
          getFileType() + "'");
}

TEST_P(S3CsvWithPublicCredentialsTest, ParseError) {
  // Force fragment to be parsed in multiple requests
  createForeignTable("s3_public_server",
                     "1badint.csv",
                     {{"buffer_size", "8"}},
                     "FsiDataFiles/",
                     "i INT");
  queryAndAssertException(
      default_select,
      "Parsing failure \""
      "Unable to parse -a to INTEGER"
      "\" in row \"-a\" in file \"omnisci-fsi-test-public/FsiDataFiles/1badint.csv\"");
}

TEST_P(S3WithPublicCredentialsTest, ScalarTypes) {
  createForeignTable("s3_public_server",
                     "scalar_types." + getFileType(),
                     {},
                     "FsiDataFiles/",
                     "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, "
                     "dc DECIMAL(10, 5), tm TIME, tp TIMESTAMP, d DATE, txt TEXT, "
                     "txt_2 TEXT ENCODING NONE");

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY s;");
  // clang-format off
  assertResultSetEqual({
    {
      True, i(100), i(30000), i(2000000000), i(9000000000000000000), 10.1f, 100.1234, "00:00:10",
      "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"
    },
    {
      False, i(110), i(30500), i(2000500000), i(9000000050000000000), 100.12f, 2.1234, "00:10:00",
      "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"
    },
    {
      True, i(120), i(31000), i(2100000000), i(9100000000000000000), 1000.123f, 100.1, "10:00:00",
      "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"
    }},
    result);
  // clang-format on
}

TEST_P(S3CsvWithPublicCredentialsTest, ScalarNulls1Col) {
  if (GetParam() == "csv_s3_select") {
    GTEST_SKIP() << "S3 Select currently disabled for this test";
  }
  createForeignTable("s3_public_server",
                     "scalar_types_w_nulls.csv",
                     {},
                     "FsiDataFiles/",
                     "b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, "
                     "dc DECIMAL(10, 5), tm TIME, tp TIMESTAMP, d DATE, txt TEXT, "
                     "txt_2 TEXT ENCODING NONE");

  TQueryResult result;
  sql(result, "SELECT f FROM " + default_table_name + " ORDER BY f;");

  assertResultSetEqual({{10.1f}, {1000.123f}, {NULL_FLOAT}}, result);
}

TEST_P(S3CsvWithPublicCredentialsTest, CompressedFiles) {
  std::string file = "example_1.csv.gz";
  createForeignTable("s3_public_server", file, {}, "FsiDataFiles/");
  if (GetParam() == "csv") {
    queryAndAssertException(
        "SELECT * FROM " + default_table_name + ";",
        "File \"omnisci-fsi-test-public/FsiDataFiles/" + file +
            "\" has mime type \"application/x-gzip\", compressed file "
            "formats are not supported by S3 Foreign Tables.");
  } else {
    CHECK(GetParam() == "csv_s3_select");
    queryAndAssertException("SELECT * FROM " + default_table_name + ";",
                            "File \"omnisci-fsi-test-public/FsiDataFiles/" + file +
                                "\" has extension type \".gz\", compressed file "
                                "formats are not supported by S3 Foreign Tables.");
  }
}

TEST_P(S3CsvWithPublicCredentialsTest, CompressedFilesMissingExtension) {
  if (GetParam() == "csv_s3_select") {
    GTEST_SKIP() << "S3 Select only uses extension check";
  }
  std::string file = "example_1_gz_no_ext";
  createForeignTable("s3_public_server", file, {}, "FsiDataFiles/");
  queryAndAssertException("SELECT * FROM " + default_table_name + ";",
                          "File \"omnisci-fsi-test-public/FsiDataFiles/" + file +
                              "\" has mime type \"application/x-gzip\", compressed file "
                              "formats are not supported by S3 Foreign Tables.");
}

TEST_P(S3CsvWithPublicCredentialsTest, CompressedFilesMimeTypeMismatch) {
  // fallback to extension check
  std::string file = "example_1_not_gz.csv.gz";
  createForeignTable("s3_public_server", file, {}, "FsiDataFiles/");
  queryAndAssertException("SELECT * FROM " + default_table_name + ";",
                          "File \"omnisci-fsi-test-public/FsiDataFiles/" + file +
                              "\" has extension type \".gz\", compressed file "
                              "formats are not supported by S3 Foreign Tables.");
}

TEST_P(S3WithPublicCredentialsTest, AggregateAndGroupByNull) {
  createForeignTable("s3_public_server",
                     "null_str." + getFileType(),
                     {},
                     "FsiDataFiles/",
                     "t TEXT, i INT");

  TQueryResult result;
  sql(result,
      "select t, count( * )  from " + default_table_name + " group by 1 order by 1 asc;");
  // clang-format off
  assertResultSetEqual({{"a", i(1)},
                        {"b", i(1)},
                        {"c", i(1)},
                        {Null, i(1)}},
                       result);
  // clang-format on
}

TEST_P(S3WithPublicCredentialsTest, NoMatchRegexPathFilter) {
  createForeignTable("s3_public_server",
                     "example_2_" + getFileType() + "_dir/",
                     {{"REGEX_PATH_FILTER", "very?obscure?pattern"}});
  queryAndAssertException("SELECT * FROM " + default_table_name + ";",
                          "No files matched the regex file path "
                          "\"very?obscure?pattern\".");
}

TEST_P(S3WithPublicCredentialsTest, RegexPathFilterOnFiles) {
  createForeignTable("s3_public_server",
                     "example_2_" + getFileType() + "_dir/",
                     {{"REGEX_PATH_FILTER", ".*_dir/file.*"}});
  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY t, i;");
  // clang-format off
  assertResultSetEqual({{"a", i(1), 1.1},
                        {"aa", i(1), 1.1},
                        {"aa", i(2), 2.2},
                        {"aaa", i(1), 1.1},
                        {"aaa", i(2), 2.2},
                        {"aaa", i(3), 3.3}},
                       result);
  // clang-format on
}

TEST_P(S3WithPublicCredentialsTest, SortedOnPathname) {
  createForeignTable("s3_public_server",
                     "sorted_dir/" + getFileType(),
                     {{"FILE_SORT_ORDER_BY", "pathNAME"}},
                     "FsiDataFiles/",
                     "i INT");
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(2)}, {i(1)}, {i(0)}, {i(9)}});
}

TEST_P(S3WithPublicCredentialsTest, SortedOnDateModified) {
  createForeignTable("s3_public_server",
                     "sorted_dir/" + getFileType(),
                     {{"FILE_SORT_ORDER_BY", "DATE_MODIFIED"}},
                     "FsiDataFiles/",
                     "i INT");
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(9)}, {i(2)}, {i(0)}, {i(1)}});
}

TEST_P(S3WithPublicCredentialsTest, SortedOnRegex) {
  createForeignTable(
      "s3_public_server",
      "sorted_dir/" + getFileType(),
      {{"FILE_SORT_ORDER_BY", "REGEX"}, {"FILE_SORT_REGEX", ".*[a-z]_[0-9]([0-9])_.*"}},
      "FsiDataFiles/",
      "i INT");
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(9)}, {i(0)}, {i(2)}, {i(1)}});
}

TEST_P(S3WithPublicCredentialsTest, SortedOnRegexDate) {
  createForeignTable("s3_public_server",
                     "sorted_dir/" + getFileType(),
                     {{"FILE_SORT_ORDER_BY", "REGEX_DATE"},
                      {"FILE_SORT_REGEX", ".*[a-z]_[0-9][0-9]_(.*)\\..*"}},
                     "FsiDataFiles/",
                     "i INT");
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(9)}, {i(2)}, {i(0)}, {i(1)}});
}

TEST_P(S3WithPublicCredentialsTest, SortedOnRegexNumberAndMultiCaptureGroup) {
  createForeignTable("s3_public_server",
                     "sorted_dir/" + getFileType(),
                     {{"FILE_SORT_ORDER_BY", "REGEX_NUMBER"},
                      {"FILE_SORT_REGEX", ".*[a-z]_(.*)_(.*)-(.*)-(.*)\\..*"}},
                     "FsiDataFiles/",
                     "i INT");
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(9)}, {i(0)}, {i(1)}, {i(2)}});
}

TEST_P(S3WithPublicCredentialsTest, SortedOnNonRegexWithSortRegex) {
  executeLambdaAndAssertException(
      [&]() {
        createForeignTable("s3_public_server",
                           "sorted_dir/" + getFileType() + "/zzz." + getFileType(),
                           {{"FILE_SORT_REGEX", "xxx"}},
                           "FsiDataFiles/",
                           "i INT");
      },
      "Option \"FILE_SORT_REGEX\" must not be set for selected option "
      "\"FILE_SORT_ORDER_BY='PATHNAME'\".");
}

TEST_P(S3WithPublicCredentialsTest, SortedOnRegexWithoutSortRegex) {
  try {
    createForeignTable("s3_public_server",
                       "sorted_dir/" + getFileType() + "/zzz." + getFileType(),
                       {{"FILE_SORT_ORDER_BY", "REGEX"}},
                       "FsiDataFiles/",
                       "i INT");
    FAIL() << "An exception should have been thrown";
  } catch (const TDBException& e) {
    assertExceptionMessage(e,
                           "Option \"FILE_SORT_REGEX\" must be set for selected option "
                           "\"FILE_SORT_ORDER_BY='REGEX'\".");
  }
}

// TODO(IAM): re-enable these three S3* instantiations once a CI IAM
// user with read on the public S3 fixtures (and the omnisci-import-test
// custom-endpoint bucket) is provisioned. The "PrivateCredentials"
// instantiation below is left enabled — it self-skips when no creds
// are detected and otherwise uses the working private bucket.
INSTANTIATE_TEST_SUITE_P(DISABLED_S3QueryTest,
                         S3QueryTest,
                         ::testing::ValuesIn(s3_wrappers),
                         [](const auto& param_info) { return param_info.param; });

INSTANTIATE_TEST_SUITE_P(DISABLED_S3QueryTest,
                         S3WithPublicCredentialsTest,
                         ::testing::ValuesIn(s3_wrappers),
                         [](const auto& param_info) { return param_info.param; });

INSTANTIATE_TEST_SUITE_P(DISABLED_S3QueryTest,
                         S3CsvWithPublicCredentialsTest,
                         ::testing::ValuesIn(csv_s3_wrappers),
                         [](const auto& param_info) { return param_info.param; });

INSTANTIATE_TEST_SUITE_P(S3QueryTest,
                         S3WithPrivateCredentialsTest,
                         ::testing::ValuesIn(s3_wrappers),
                         [](const auto& param_info) { return param_info.param; });

class VirtualAddressingTest : public S3WithPublicCredentialsTest {
 public:
  inline static const std::string minio_server_name{"minio_server"};

  // TODO(Misiu):  GTest adds support for GTEST_SKIP() in SetUpTestSuite in v.14 (we are
  // currently on v.10).  Once we bump the version we can simplify this and make the
  // output less noisy.
  static void SetUpTestSuite() {
    if (!g_run_minio) {
      return;
    }
    S3WithPublicCredentialsTest::SetUpTestSuite();
  }

  static void TearDownTestSuite() {
    if (!g_run_minio) {
      return;
    }
    S3WithPublicCredentialsTest::TearDownTestSuite();
  }

  void SetUp() override {
    if (!g_run_minio) {
      GTEST_SKIP() << "Minio tests disabled";
    }
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name);
    sql("DROP SERVER IF EXISTS " + minio_server_name);
    S3WithPublicCredentialsTest::SetUp();
  }

  void TearDown() override {
    if (!g_run_minio) {
      return;
    }
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name);
    sql("DROP SERVER IF EXISTS " + minio_server_name);
    S3WithPublicCredentialsTest::TearDown();
  }

  void createMinioServer(const std::string& use_virtual_addressing) {
    std::stringstream ss;
    ss << "CREATE SERVER " << minio_server_name << " FOREIGN DATA WRAPPER "
       << get_data_wrapper_name(wrapper_type_)
       << " WITH (storage_type = 'AWS_S3', s3_bucket = 'omnisci-fsi-test-public', "
          "AWS_REGION = 'us-east-1', S3_USE_VIRTUAL_ADDRESSING='"
       << use_virtual_addressing << "'"
       << ", S3_ENDPOINT = 'http://" + g_minio_hostname + ":9000');";
    sql(ss.str());
  }
};

TEST_P(VirtualAddressingTest, False) {
  if (GetParam() == "csv_s3_select") {
    GTEST_SKIP() << "S3_SELECT is not supported when using custom s3 endpoints.";
  }
  createMinioServer("false");
  createForeignTable(minio_server_name, getExample2FileName());
  queryAndAssertExample2Result();
}

TEST_P(VirtualAddressingTest, True) {
  if (GetParam() == "csv_s3_select") {
    GTEST_SKIP() << "S3_SELECT is not supported when using custom s3 endpoints.";
  }
  createMinioServer("true");
  createForeignTable(minio_server_name, getExample2FileName());
  queryAndAssertExample2Result();
}

INSTANTIATE_TEST_SUITE_P(VirtualAddressingTest,
                         VirtualAddressingTest,
                         ::testing::ValuesIn(s3_wrappers),
                         [](const auto& param_info) { return param_info.param; });

class S3QueryServerPrivilegeTest : public S3QueryTest {
 protected:
  inline const static std::string AWS_DUMMY_CREDENTIALS_DIR =
      to_string(BASE_PATH) + "/aws";
  inline static std::map<std::string, std::string> aws_environment_;

  static void SetUpTestSuite() {
    S3QueryTest::SetUpTestSuite();
    g_allow_s3_server_privileges = true;
    aws_environment_ = unset_aws_env();
    create_stub_aws_profile(AWS_DUMMY_CREDENTIALS_DIR);
  }

  static void TearDownTestSuite() {
    S3QueryTest::TearDownTestSuite();
    g_allow_s3_server_privileges = false;
    restore_aws_env(aws_environment_);
    boost::filesystem::remove_all(AWS_DUMMY_CREDENTIALS_DIR);
  }

  bool insufficientPrivateCredentials() const {
    return !is_valid_aws_key(aws_environment_);
  }

  bool insufficientPublicCredentials() const {
    return (GetParam() == "csv_s3_select") && insufficientPrivateCredentials();
  }

  // Have necessary role credentials to access private buckets
  bool instanceHasIAMRole() const { return is_valid_aws_role(); }
};

TEST_P(S3QueryServerPrivilegeTest,
       PublicBucketWithoutUserMappingAndWithoutDefaultCredentialsProvider) {
  if (insufficientPublicCredentials() || instanceHasIAMRole()) {
    GTEST_SKIP();
  }
  if (GetParam() == "csv_s3_select") {
    // keys required for csv s3 select
    restore_aws_keys(aws_environment_);
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);

  createForeignTable("s3_public_server", getExample2DirectoryName());
  queryAndAssertExample2Result();
  if (GetParam() == "csv_s3_select") {
    unset_aws_keys();
  }
}

TEST_P(S3QueryServerPrivilegeTest,
       PrivateBucketWithoutUserMappingAndWithoutDefaultCredentialsProvider) {
  if (instanceHasIAMRole()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);

  createForeignTable("s3_private_server", getExample2FileName());
  queryAndAssertFileAccessException("omnisci-fsi-test/FsiDataFiles/" +
                                    getExample2FileName());
}

TEST_P(S3QueryServerPrivilegeTest,
       PrivateBucketWithUserMappingAndWithoutDefaultCredentialsProvider) {
  if (insufficientPrivateCredentials() || instanceHasIAMRole()) {
    GTEST_SKIP();
  }
  std::string aws_access_key_id("");
  std::string aws_secret_access_key("");
  if (aws_environment_.find("AWS_ACCESS_KEY_ID") != aws_environment_.end()) {
    aws_access_key_id = aws_environment_.find("AWS_ACCESS_KEY_ID")->second;
  }
  if (aws_environment_.find("AWS_SECRET_ACCESS_KEY") != aws_environment_.end()) {
    aws_secret_access_key = aws_environment_.find("AWS_SECRET_ACCESS_KEY")->second;
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  createUserMappingForS3("s3_private_server", aws_access_key_id, aws_secret_access_key);
  createForeignTable("s3_private_server", getExample2DirectoryName());
  queryAndAssertExample2Result();
}

TEST_P(S3QueryServerPrivilegeTest,
       PrivateBucketWithoutUserMappingAndWithAuthorizedEnvironment) {
  // AWS credentials will be drawn from environment values
  if (insufficientPrivateCredentials()) {
    GTEST_SKIP();
  }
  restore_aws_keys(aws_environment_);
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);

  createForeignTable("s3_private_server", getExample2FileName());
  queryAndAssertExample2Result();

  unset_aws_keys();
}

TEST_P(S3QueryServerPrivilegeTest,
       PrivateBucketWithUnauthorizedPublicUserMappingAndWithAuthorizedEnvironment) {
  if (insufficientPrivateCredentials()) {
    GTEST_SKIP();
  }
  restore_aws_keys(aws_environment_);
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  createUserMappingForS3("s3_private_server", "invalid", "invalid");
  createForeignTable("s3_private_server", getExample2FileName());
  queryAndAssertFileAccessException("omnisci-fsi-test/FsiDataFiles/" +
                                    getExample2FileName());

  unset_aws_keys();
}

TEST_P(S3QueryServerPrivilegeTest,
       PrivateBucketWithoutUserMappingAndWithAuthorizedProfile) {
  // AWS credentials will be drawn from profile keys
  if (insufficientPrivateCredentials()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, true, aws_environment_);

  createForeignTable("s3_private_server", getExample2FileName());
  queryAndAssertExample2Result();
}

TEST_P(S3QueryServerPrivilegeTest,
       PrivateBucketWithUnauthorizedPublicUserMappingAndWithAuthorizedProfile) {
  if (insufficientPrivateCredentials()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, true, aws_environment_);
  createUserMappingForS3("s3_private_server", "invalid", "invalid");
  createForeignTable("s3_private_server", getExample2FileName());
  queryAndAssertFileAccessException("omnisci-fsi-test/FsiDataFiles/" +
                                    getExample2FileName());
}

TEST_P(S3QueryServerPrivilegeTest,
       PrivateBucketWithoutUserMappingAndWithAuthorizedInstanceRole) {
  // AWS credentials will be drawn from instance metadata
  if (!instanceHasIAMRole()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);

  createForeignTable("s3_private_server", getExample2FileName());
  queryAndAssertExample2Result();
}

TEST_P(S3QueryServerPrivilegeTest,
       PrivateBucketWithUnauthorizedPublicUserMappingAndWithAuthorizedInstanceRole) {
  if (instanceHasIAMRole()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  createUserMappingForS3("s3_private_server", "invalid", "invalid");
  createForeignTable("s3_private_server", getExample2FileName());
  queryAndAssertFileAccessException("omnisci-fsi-test/FsiDataFiles/" +
                                    getExample2FileName());
}

// TODO(IAM): re-enable once a CI IAM user with read on the public S3
// fixtures (omnisci-fsi-test-public/FsiDataFiles/example_2.*) is
// provisioned.
INSTANTIATE_TEST_SUITE_P(DISABLED_S3QueryServerPrivilegeTest,
                         S3QueryServerPrivilegeTest,
                         ::testing::ValuesIn(s3_wrappers),
                         [](const auto& param_info) { return param_info.param; });

class S3AppendQueryTest : public S3QueryTest {
 public:
  static void SetUpTestSuite() {
    S3QueryTest::SetUpTestSuite();
    auto uuid = boost::uuids::random_generator()();
    s3_append_dir_path_ = "AppendTest/" + boost::uuids::to_string(uuid);
  }

  static void TearDownTestSuite() { S3QueryTest::TearDownTestSuite(); }

  void SetUp() override {
    S3QueryTest::SetUp();
    if (insufficientPrivateCredentials()) {
      GTEST_SKIP() << "Insufficient private credentials to run test";
    }
  }

  void TearDown() override {
    if (insufficientPrivateCredentials()) {
      GTEST_SKIP() << "Insufficient private credentials to run test";
    }
    delete_object_keys_with_prefix(s3_bucket_name_, s3_append_dir_path_, aws_region_);
    S3QueryTest::TearDown();
  }

  void uploadFileToS3(const std::string& local_file_path,
                      const std::string& s3_object_key) {
    upload_file_to_s3(s3_bucket_name_, local_file_path, s3_object_key, aws_region_);
  }

  std::string getLocalFilePath(const std::string& file_name) {
    return getDataFilesPath() + file_name + "." + getFileType();
  }

  std::string getS3ObjectKey(const std::string& file_name) {
    return s3_append_dir_path_ + "/" + file_name + "." + getFileType();
  }

  inline static std::string s3_append_dir_path_;
  inline static const std::string s3_bucket_name_{"omnisci-fsi-test"};
};

TEST_P(S3AppendQueryTest, MultipleRefreshes) {
  createUserMappingForS3FromEnv();

  uploadFileToS3(getLocalFilePath("1"), getS3ObjectKey("1"));
  createForeignTable("s3_private_server",
                     "",
                     {{"REFRESH_UPDATE_TYPE", "APPEND"}},
                     s3_append_dir_path_,
                     "i INTEGER");

  const std::string select_query{"SELECT * FROM " + default_table_name + " ORDER BY i;"};
  sqlAndCompareResult(select_query, {{i(1)}});

  uploadFileToS3(getLocalFilePath("2"), getS3ObjectKey("2"));
  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});

  // Second refresh would previously cause a crash.
  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
}

INSTANTIATE_TEST_SUITE_P(S3AppendQueryTest,
                         S3AppendQueryTest,
                         ::testing::ValuesIn(s3_wrappers),
                         [](const auto& param_info) { return param_info.param; });

#endif  // defined(HAVE_AWS_S3)

class CacheChunkSizeDataWrapperControllingTest
    : public CacheControllingSelectQueryBaseTest,
      public testing::WithParamInterface<
          std::tuple<File_Namespace::DiskCacheLevel, ChunkSizeType, WrapperType>> {
 public:
  CacheChunkSizeDataWrapperControllingTest()
      : CacheControllingSelectQueryBaseTest(std::get<0>(GetParam())) {}

  ChunkSizeType chunk_size_;
  inline static std::string cache_path_ =
      to_string(BASE_PATH) + "/" + shared::kDefaultDiskCacheDirName;

  static std::string getTestName(
      const ::testing::TestParamInfo<
          std::tuple<File_Namespace::DiskCacheLevel, ChunkSizeType, WrapperType>>& info) {
    auto [cache_level, chunk_size, wrapper_type] = info.param;
    std::stringstream ss;
    ss << "CacheLevel_"
       << (cache_level == File_Namespace::DiskCacheLevel::none ? "none"
                                                               : "foreign_tables")
       << "_DataWrapper_" << wrapper_type << "_ChunkSize_" << chunk_size;
    return ss.str();
  }

  void SetUp() override {
    std::tie(cache_level_, chunk_size_, wrapper_type_) = GetParam();
    CacheControllingSelectQueryBaseTest::SetUp();
  }
};

INSTANTIATE_TEST_SUITE_P(
    ChunkSizeEnforcementTest,
    CacheChunkSizeDataWrapperControllingTest,
    ::testing::Combine(::testing::Values(File_Namespace::DiskCacheLevel::none,
                                         File_Namespace::DiskCacheLevel::fsi),
                       ::testing::Values(100),
                       ::testing::ValuesIn(local_wrappers)),
    CacheChunkSizeDataWrapperControllingTest::getTestName);

TEST_P(CacheChunkSizeDataWrapperControllingTest, ChunkSizeTooLarge) {
#ifndef EE_FSI_ODBC
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "ODBC disabled, skipping test.";
  }
#endif
  std::string file_extension = wrapper_type_;
  if (is_regex(wrapper_type_) || is_odbc(wrapper_type_)) {
    file_extension = "csv";
  }
  sql(createForeignTableQuery(
      {{"id", "INT"}, {"too_much", "TEXT ENCODING NONE"}},
      getDataFilesPath() + "chunk_size_too_large." + file_extension,
      wrapper_type_,
      {{"MAX_CHUNK_SIZE", std::to_string(chunk_size_)}}));
  std::string exception_message =
      "Chunk populated by data wrapper which is 1810 bytes exceeds maximum byte size "
      "limit of 100. Foreign table: " +
      default_table_name + ", column name : too_much";
  queryAndAssertException("SELECT * FROM " + default_table_name + " ORDER BY id;",
                          exception_message);
}

class DataTypeFragmentSizeAndDataWrapperTest
    : public SelectQueryTest,
      public testing::WithParamInterface<
          std::tuple<FragmentSizeType, WrapperType, FileExtType>> {
 public:
  FragmentSizeType fragment_size_;
  FileExtType extension_;

  static std::string getTestName(
      const ::testing::TestParamInfo<std::tuple<int32_t, std::string, std::string>>&
          info) {
    auto [fragment_size, wrapper_type, file_ext] = info.param;
    std::replace(file_ext.begin(), file_ext.end(), '.', '_');
    std::stringstream ss;
    ss << "FragmentSize_" << fragment_size << "_DataWrapper_" << wrapper_type
       << "_FileExt" << file_ext;
    return ss.str();
  }

  void SetUp() override {
    std::tie(fragment_size_, wrapper_type_, extension_) = GetParam();
    SelectQueryTest::SetUp();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    SelectQueryTest::TearDown();
  }

  std::map<std::pair<int, int>, std::unique_ptr<ChunkMetadata>>
  getExpectedScalarTypeMetadata(bool data_loaded) {
    std::map<std::pair<int, int>, std::unique_ptr<ChunkMetadata>> test_chunk_metadata_map;

    size_t num_elems = 4;

    test_chunk_metadata_map[{0, 1}] =
        createChunkMetadata<int8_t>(1, num_elems, num_elems, 0, 1, true);
    if (wrapper_type_ == "postgres") {
      // Postgres does not support tinyint
      test_chunk_metadata_map[{0, 2}] =
          createChunkMetadata<int16_t>(2, num_elems * 2, num_elems, 100, 120, true);
    } else {
      test_chunk_metadata_map[{0, 2}] =
          createChunkMetadata<int8_t>(2, num_elems, num_elems, 100, 120, true);
    }
    test_chunk_metadata_map[{0, 3}] =
        createChunkMetadata<int16_t>(3, num_elems * 2, num_elems, 30000, 31000, true);
    test_chunk_metadata_map[{0, 4}] = createChunkMetadata<int32_t>(
        4, num_elems * 4, num_elems, 2000000000, 2100000000, true);
    test_chunk_metadata_map[{0, 5}] = createChunkMetadata<int64_t>(
        5, num_elems * 8, num_elems, 9000000000000000000, 9100000000000000000, true);
    if (wrapper_type_ == "sqlite") {
      // sqlite does not support decimal or float
      test_chunk_metadata_map[{0, 6}] =
          createChunkMetadata<double>(6, num_elems * 8, num_elems, 10.1, 1000.123, true);
      test_chunk_metadata_map[{0, 7}] = createChunkMetadata<double>(
          7, num_elems * 8, num_elems, 2.1234, 100.1234, true);
    } else {
      float expected_max_value = 1000.123f;
      if (wrapper_type_ == "redshift") {
        expected_max_value = 1000.12f;  // The redshift ODBC driver appears to truncate
                                        // one significant digit off expected result,
                                        // issue reproduced independently using redshift
                                        // driver (Driver: 1.4.45.1000 (Amazon Redshift
                                        // ODBC Driver)) on ubuntu 20.04
      }
      test_chunk_metadata_map[{0, 6}] = createChunkMetadata<float>(
          6, num_elems * 4, num_elems, 10.1f, expected_max_value, true);
      test_chunk_metadata_map[{0, 7}] = createChunkMetadata<int64_t>(
          7, num_elems * 8, num_elems, 212340, 10012340, true);
    }
    if (wrapper_type_ == "hive") {
      if (data_loaded) {
        test_chunk_metadata_map[{0, 8}] = createChunkMetadata(8, 24, num_elems, true);
      } else {
        test_chunk_metadata_map[{0, 8}] = createChunkMetadata(8, 0, num_elems, true);
      }
    } else {
      test_chunk_metadata_map[{0, 8}] = createChunkMetadata<int64_t>(
          8, num_elems * 8, num_elems, 10, 10 * 60 * 60, true);
    }
    test_chunk_metadata_map[{0, 9}] = createChunkMetadata<int64_t>(
        9, num_elems * 8, num_elems, 946684859, 16756761599, true);
    test_chunk_metadata_map[{0, 10}] = createChunkMetadata<int64_t>(
        10, num_elems * 4, num_elems, 946684800, 16756675200, true);
    // encoded string
    if (data_loaded) {
      test_chunk_metadata_map[{0, 11}] =
          createChunkMetadata<int64_t>(11, num_elems * 4, num_elems, 0, 2, true);
    } else {
      test_chunk_metadata_map[{0, 11}] = createChunkMetadata<int64_t>(
          11, num_elems * 4, num_elems, 2147483647, -2147483648, false);
    }
    // unencoded string
    if (data_loaded || wrapper_type_ == "csv" || is_regex(wrapper_type_)) {
      test_chunk_metadata_map[{0, 12}] = createChunkMetadata(12, 37, num_elems, true);
    } else {
      test_chunk_metadata_map[{0, 12}] = createChunkMetadata(12, 0, num_elems, true);
    }
    return test_chunk_metadata_map;
  }

  std::string fragmentSizeStr() { return std::to_string(fragment_size_); }
};

class RowGroupAndFragmentSizeSelectQueryTest
    : public SelectQueryTest,
      public ::testing::WithParamInterface<
          std::pair<RowGroupSizeType, FragmentSizeType>> {
 public:
  RowGroupSizeType row_group_size_;
  FragmentSizeType fragment_size_;

  void SetUp() override {
    std::tie(row_group_size_, fragment_size_) = GetParam();
    SelectQueryTest::SetUp();
  }

  std::string rowGroupSizeStr() { return std::to_string(row_group_size_); }

  std::string fragmentSizeStr() { return std::to_string(fragment_size_); }
};

TEST_P(CacheControllingSelectQueryTest, CustomServer) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER delimited_file "s +
      "WITH (storage_type = 'LOCAL_FILE', base_path = '" + getDataFilesPath() + "');");
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (t TEXT, i INTEGER[]) "
      "SERVER test_server WITH (file_path = 'example_1.csv');");
  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{"a", array({i(1), i(1), i(1)})},
                        {"aa", array({Null_i, i(2), i(2)})},
                        {"aaa", array({i(3), Null_i, i(3)})}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, DefaultLocalCsvServer) {
  std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                      " (t TEXT, i INTEGER[]) "s +
                      "SERVER default_local_delimited WITH (file_path = '" +
                      getDataFilesPath() + "/example_1.csv');";
  sql(query);
  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{"a", array({i(1), i(1), i(1)})},
                        {"aa", array({Null_i, i(2), i(2)})},
                        {"aaa", array({i(3), Null_i, i(3)})}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, DefaultLocalParquetServer) {
  std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                      " (t TEXT, i BIGINT, f DOUBLE) "s +
                      "SERVER default_local_parquet WITH (file_path = '" +
                      getDataFilesPath() + "/example_2.parquet');";
  sql(query);
  queryAndAssertExample2Result();
}

// Create table with multiple fragments with file buffers less than size of a
// fragment Includes both fixed and variable length data
TEST_P(CacheControllingSelectQueryTest, MultipleDataBlocksPerFragment) {
  const auto query = getCreateForeignTableQuery(
      "(i INTEGER,  txt TEXT, txt_2 TEXT ENCODING NONE, txt_arr TEXT[])",
      {{"buffer_size", "25"}, {"fragment_size", "64"}},
      "0_255",
      "csv");
  sql(query);

  // Check that data is correct
  {
    std::vector<std::vector<NullableTargetValue>> expected_result_set;
    for (int number = 0; number < 256; number++) {
      expected_result_set.push_back({i(number),
                                     std::to_string(number),
                                     std::to_string(number),
                                     array({std::to_string(number)})});
    }
    TQueryResult result;
    sql(result, "SELECT * FROM " + default_table_name + " ORDER BY i;");
    assertResultSetEqual(expected_result_set, result);
  }

  // Check that WHERE statements filter numerical data correctly
  {
    std::vector<std::vector<NullableTargetValue>> expected_result_set;
    for (int number = 128; number < 256; number++) {
      expected_result_set.push_back({i(number),
                                     std::to_string(number),
                                     std::to_string(number),
                                     array({std::to_string(number)})});
    }
    TQueryResult result;
    sql(result, "SELECT * FROM " + default_table_name + "  WHERE i >= 128 ORDER BY i;");
    assertResultSetEqual(expected_result_set, result);
  }
  {
    std::vector<std::vector<NullableTargetValue>> expected_result_set;
    for (int number = 0; number < 128; number++) {
      expected_result_set.push_back({i(number),
                                     std::to_string(number),
                                     std::to_string(number),
                                     array({std::to_string(number)})});
    }
    TQueryResult result;
    sql(result, "SELECT * FROM " + default_table_name + "  WHERE i < 128 ORDER BY i;");
    assertResultSetEqual(expected_result_set, result);
  }
}

TEST_P(CacheControllingSelectQueryTest, ParquetNullRowgroups) {
  const auto query =
      getCreateForeignTableQuery("(a SMALLINT, b SMALLINT)", "null_columns", "parquet");
  sql(query);

  TQueryResult result;
  sql(result, default_select);
  // clang-format off
  assertResultSetEqual({{i(NULL_SMALLINT),i(1)},
                        {i(NULL_SMALLINT),i(2)},
                        {i(NULL_SMALLINT),i(NULL_SMALLINT)},
                        {i(NULL_SMALLINT),i(NULL_SMALLINT)}},
                       result);
  // clang-format on
}

TEST_P(CacheControllingSelectQueryTest, StringDictColumnWithNullValueInFirstRowGroup) {
  const auto query = getCreateForeignTableQuery(
      "(i INTEGER, t TEXT)", "first_row_group_null_str", "parquet");
  sql(query);

  sqlAndCompareResult(
      "SELECT avg(i) AS col, t FROM test_foreign_table GROUP BY t ORDER BY col;",
      {{1.0, "a"}, {2.0, Null}, {3.0, "c"}, {4.0, "d"}, {5.0, "e"}});
}

TEST_P(CacheControllingSelectQueryTest, CacheExists) {
  auto cache = getCatalog().getDataMgr().getPersistentStorageMgr()->getDiskCache();
  if (GetParam() == File_Namespace::DiskCacheLevel::none) {
    ASSERT_EQ(cache, nullptr);
  } else {
    ASSERT_NE(cache, nullptr);
  }
}

TEST_P(CacheControllingSelectQueryTest, RefreshDisabledCache) {
  std::string temp_file{getDataFilesPath() + "/.tmp.csv"};
#if 107400 <= BOOST_VERSION
  constexpr auto copy_options = bf::copy_options::overwrite_existing;
#else
  constexpr auto copy_options = bf::copy_option::overwrite_if_exists;
#endif
  bf::copy_file(getDataFilesPath() + "0.csv", temp_file, copy_options);
  std::string query = "CREATE FOREIGN TABLE " + default_table_name + " (i INTEGER) "s +
                      "SERVER default_local_delimited WITH (file_path = '" + temp_file +
                      "');";
  sql(query);
  TQueryResult pre_refresh_result;
  sql(pre_refresh_result, default_select);
  assertResultSetEqual({{i(0)}}, pre_refresh_result);
  bf::copy_file(getDataFilesPath() + "two_row_3_4.csv", temp_file, copy_options);

  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  TQueryResult post_refresh_result;
  sql(post_refresh_result, default_select);
  assertResultSetEqual({{i(3)}, {i(4)}}, post_refresh_result);
  bf::remove_all(temp_file);
}

class SqliteCacheControllingSelectQueryTest : public CacheControllingSelectQueryTest {
  void SetUp() override {
    wrapper_type_ = "sqlite";
    SKIP_SETUP_IF_ODBC_DISABLED();
    CacheControllingSelectQueryTest::SetUp();
  }
};

INSTANTIATE_TEST_SUITE_P(SqliteCacheOnOffSelectQueryTests,
                         SqliteCacheControllingSelectQueryTest,
                         ::testing::Values(File_Namespace::DiskCacheLevel::none,
                                           File_Namespace::DiskCacheLevel::fsi),
                         [](const auto& info) {
                           switch (info.param) {
                             case File_Namespace::DiskCacheLevel::none:
                               return "NoCache";
                             case File_Namespace::DiskCacheLevel::fsi:
                               return "FsiCache";
                             default:
                               return "UNKNOWN";
                           }
                         });

TEST_P(SqliteCacheControllingSelectQueryTest, NoDanglingChunkBuffersOnTableRecreate) {
  auto create_table = createForeignTableQuery({{"txt", "TEXT"}, {"quoted_txt", "TEXT"}},
                                              getDataFilesPath() + "non_quoted.csv",
                                              wrapper_type_);
  auto drop_table = "DROP FOREIGN TABLE IF EXISTS " + default_table_name + ";";
  auto select_table = "SELECT * FROM " + default_table_name + ";";

  for (int i = 0; i < 2; i++) {
    sql(drop_table);
    sql(create_table);
    TQueryResult result;
    sql(result, "SELECT * FROM " + default_table_name + " ORDER BY txt;");

    // clang-format off
    assertResultSetEqual({{"text_1","text_1"},
                          {"text_2","text_2"},
                          {"text_3","text_3"}},
                        result);
    // clang-format on
  }
  sql(drop_table);
}

using CacheAndDataWrapperParamType =
    std::tuple<File_Namespace::DiskCacheLevel, WrapperType>;
class CacheAndDataWrapperControllingSelectQueryTest
    : public CacheControllingSelectQueryBaseTest,
      public ::testing::WithParamInterface<CacheAndDataWrapperParamType> {
 public:
  CacheAndDataWrapperControllingSelectQueryTest()
      : CacheControllingSelectQueryBaseTest(std::get<0>(GetParam())) {}

  void SetUp() override {
    wrapper_type_ = std::get<1>(GetParam());
    CacheControllingSelectQueryBaseTest::SetUp();
  }

  static std::string getTestName(
      const ::testing::TestParamInfo<CacheAndDataWrapperParamType>& info) {
    const auto& [cache_level, wrapper_type] = info.param;
    std::stringstream ss;
    ss << "CacheLevel_" << cache_level << "_DataWrapper_" << wrapper_type;
    return ss.str();
  }
};

TEST_P(CacheAndDataWrapperControllingSelectQueryTest, RefreshGeoTypes) {
  createForeignTableForGeoTypes(wrapper_type_, wrapper_ext(wrapper_type_));
  queryAndAssertGeoTypesResult();

  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  queryAndAssertGeoTypesResult();
}

INSTANTIATE_TEST_SUITE_P(
    DifferentCacheLevelsAndDataWrappers,
    CacheAndDataWrapperControllingSelectQueryTest,
    ::testing::Combine(::testing::Values(File_Namespace::DiskCacheLevel::none,
                                         File_Namespace::DiskCacheLevel::fsi),
                       ::testing::ValuesIn(local_wrappers)),
    CacheAndDataWrapperControllingSelectQueryTest::getTestName);

class ParquetDetectColumnTest : public ThriftTest,
                                public testing::WithParamInterface<std::string> {
 protected:
  static void SetUpTestSuite() {
    ThriftTest::SetUpTestSuite();
    generateLocalTestData();
  }

  static void TearDownTestSuite() {
    removeLocalGeneratedTestData();
    ThriftTest::TearDownTestSuite();
  }

  void SetUp() override { ThriftTest::SetUp(); }

  void TearDown() override {
    g_detect_test_sample_size = std::nullopt;
    ThriftTest::TearDown();
  }

  TDetectResult detectParquet(const std::string& filename) {
    TCopyParams copy_params;
    copy_params.source_type = TSourceType::PARQUET_FILE;
    std::string filename_to_load;
    if (GetParam() == "s3_public") {
      const std::string public_test_bucket = "s3://omnisci-fsi-test-public/FsiDataFiles/";
      filename_to_load = public_test_bucket + filename;
      copy_params.s3_region = "us-west-1";
    } else {
      CHECK_EQ(GetParam(), "local");
      filename_to_load = getDataFilesPath() + "/" + filename;
    }
    return detect(filename_to_load, copy_params);
  }

  static std::string generateRandomString(const size_t len) {
    static const char alphanum[] =
        "0123456789"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz";
    std::string tmp_s;
    tmp_s.reserve(len);

    for (size_t i = 0; i < len; ++i) {
      tmp_s += alphanum[rand() % (sizeof(alphanum) - 1)];
    }

    return tmp_s;
  }

  static void generateSampleRowsForNoValidData() {
    const size_t num_rows = 10;
    const size_t string_length = std::numeric_limits<int16_t>::max() + 1UL;
    for (size_t i = 0; i < num_rows; ++i) {
      auto& row = no_valid_data_sample_rows_.emplace_back();
      row.emplace_back(std::to_string(i));
      row.emplace_back(generateRandomString(string_length));
    }
  }

  static void generateSampleRowsForUnevenBatchReadSizes() {
    const size_t num_rows = 2096;
    const size_t string_length = 551;
    for (size_t i = 0; i < num_rows; ++i) {
      auto& row = uneven_batch_read_sizes_sample_rows_.emplace_back();
      row.emplace_back(std::to_string(i));
      row.emplace_back(generateRandomString(string_length));
    }
  }

  static void generateLocalTestFileForTestCast(
      const std::string& filename,
      const foreign_storage::SampleRows& sample_rows) {
    parquet::WriterProperties::Builder builder;
    std::vector<std::shared_ptr<parquet::schema::Node>> fields{
        parquet::schema::PrimitiveNode::Make("index",
                                             parquet::Repetition::OPTIONAL,
                                             parquet::LogicalType::Int(64, true),
                                             parquet::Type::INT64),
        parquet::schema::PrimitiveNode::Make("string",
                                             parquet::Repetition::OPTIONAL,
                                             parquet::LogicalType::String(),
                                             parquet::Type::BYTE_ARRAY)};
    std::shared_ptr<parquet::schema::GroupNode> schema =
        std::static_pointer_cast<parquet::schema::GroupNode>(
            parquet::schema::GroupNode::Make(
                "schema", parquet::Repetition::REQUIRED, fields));

    std::shared_ptr<arrow::io::FileOutputStream> outfile;
    PARQUET_ASSIGN_OR_THROW(
        outfile, arrow::io::FileOutputStream::Open(getDataFilesPath() + "/" + filename));

    {
      parquet::StreamWriter os{
          parquet::ParquetFileWriter::Open(outfile, schema, builder.build())};
      for (const auto& row : sample_rows) {
        CHECK_EQ(row.size(), 2UL);
        os << std::stol(row.at(0)) << row.at(1) << parquet::EndRow;
      }
    }

    PARQUET_THROW_NOT_OK(outfile->Close());
  }

  static void generateLocalTestFileForUnevenBatchReadSizes() {
    generateLocalTestFileForTestCast("uneven_batch_read_sizes.parquet",
                                     uneven_batch_read_sizes_sample_rows_);
  }

  static void generateLocalTestFileForNoValidData() {
    generateLocalTestFileForTestCast("no_valid_data_for_detect.parquet",
                                     no_valid_data_sample_rows_);
  }

  static void generateLocalTestData() {
    generateSampleRowsForUnevenBatchReadSizes();
    generateLocalTestFileForUnevenBatchReadSizes();

    generateSampleRowsForNoValidData();
    generateLocalTestFileForNoValidData();
  }

  static void removeLocalGeneratedTestData() {
    if (std::filesystem::exists(getDataFilesPath() +
                                "/uneven_batch_read_sizes.parquet")) {
      std::filesystem::remove(getDataFilesPath() + "/uneven_batch_read_sizes.parquet");
    }
    if (std::filesystem::exists(getDataFilesPath() +
                                "/no_valid_data_for_detect.parquet")) {
      std::filesystem::remove(getDataFilesPath() + "/no_valid_data_for_detect.parquet");
    }
  }

  static foreign_storage::SampleRows uneven_batch_read_sizes_sample_rows_;
  static foreign_storage::SampleRows no_valid_data_sample_rows_;
};

foreign_storage::SampleRows
    ParquetDetectColumnTest::uneven_batch_read_sizes_sample_rows_ = {};
foreign_storage::SampleRows ParquetDetectColumnTest::no_valid_data_sample_rows_ = {};

TEST_P(ParquetDetectColumnTest, UnevenBatchReadSizes) {
  g_detect_test_sample_size = 5;

  auto result = detectParquet("uneven_batch_read_sizes.parquet");

  assertExpectedColumns(result,
                        {"index", "string"},
                        {{kBIGINT}, getSqlType(kTEXT, kENCODING_DICT, std::nullopt, 0)});

  // The S3 test case checks against a pre-existing file with known values,
  // while the local use case builds the test case and writes out a local
  // file.
  if (GetParam() == "s3_public") {
    // clang-format off
    assertExpectedSampleRows(
        result, {
                    {"0", "f6731ce3ce5d143bbf1b2b0140fab245437d82da5f741f0fca47eb0cbc141b6ee9bc81e6fc6a911bad390e95b4d3bc45"
                          "420a7809aed4f4a3716adc47f6e28644d3576cc3d7aebc397b3892aa6eaf87bca32e3e747665a254aeacf6336c58774f"
                          "0e282d71ff40014996305af4ab4cf617da91719be5d00927ffa4cde8d9e2353ff69275335f3727d4ade772cd372101df"
                          "3c5907866593ed6b5be242ebfd95408bd99f6381de7609f642d1d03d7aa0be5eb27557d31ab7c13d01e2cc24b329c59c"
                          "e224b73563d0d7f35fd0b2c4cf5d8bbad0c4ada569edf4000792c0c769abdf84ba563cf3f023f2c9bef0bc9790ac660b"
                          "4a40dd2587c0d413cdf48779dd2d2e64a19e66dc8d9c3255d7e61e394272608a06c38d"},
                    {"1", "400395127e5bb386865ab02822c6b36eb6a9d482eb59b28dbc03b80b2f291a7c7ed8dd55d40ee6eaa05666ee62d66c81"
                          "578bd3922c77da050c750523c12924d5496794062f2f2a555cbedc5af2d53c733532341bc12a2e12ff1fe270522decbe"
                          "ab1138dc80c673f39d2682fe90c20709854f218e578a26cd726cb9bc2f3f00e6883ecde569414284b51aa94ab4dc3a6f"
                          "3d73080bcaefaf21288b48ecbaa9f937343ac4193312d7289837179d370c91cbd74c5e41c18f8ad66135c7a8a712bd16"
                          "3f81be4caa11aac71ee94d0d3907dfd128a5c9ebfd3c9554cb0263d5eb5f7fe4b783cba0282bce4b0f373ec74edd90b0"
                          "c35b80d2306649c7ae5bc3bc0a503b7bafe2890206ebc87079633f50265e78515cd403"},
                    {"2", "46b768324c372110620a0d97742fc08b05cbcca5caf2cef90694488f33d225f728bf39c49d8df5aacf5c559acd3710c1"
                          "7521a597724e686f0a061bb3817f50baacebc9407399a87f164c01453dd171c7b959ea754583f9b6361943d3d28c0832"
                          "c121ccf250b27772747177960a784541310a9af935d348c01a15031747d921a96d7ec3332b2478c251afb23e68977fa9"
                          "d290a5ccb9586f017cb9fcbce7d033130eaba9ff291248a20dff5e36c512ed666c092e32ef3d558ddd182f8405369639"
                          "9c44920ff221bcb07d9f3bd1f675cf2299b539d24cac167a80615a18d2b651f6bcdff7f532db3ce257f571afc81956a4"
                          "f3a78f8b057bb025867f8ae4b405753b53c384c11159b7ee24c51fa3717473cb371ab1"},
                    {"3", "a74f44c1cb0938b1efc0b71844d6d49a36b54af81cf7c5b7a6c466a69a8ba1e88613b5c2ec541d57bee5c718321d7973"
                          "7a99b8b3dad612eba1bd8bb03030ba06392e8c146e7c37be9e5eeb4402d85ddc7707cc8221f935e3f63503a1d12a8003"
                          "c0aed86c82b5bd0067bf7490a06d794bcf09a9cef9510b95e4263bbdef049edaa4e4711b561fd97727f7a76100f2079b"
                          "67923e84ee1359643e9f889d39a40a6fd856106cbe0ace13d65a2e9ef43e46db20fd3210f76b1edcb296e079d2c7a7f2"
                          "cbbc8b02b5f6a2bbfc4e4a601a77d718798ad739471f6574fe0f12741bbfbd3b748c7cce6d526a9aba2186a570a153d1"
                          "85e66ddb842ae6f853b10b95bebd8d8bf0d63f07df253b97e57524f30c150c3b23539c"},
                    {"4", "c02c5a00973d8ec7a5b65b2bada8de3583d42f7e1d3cdf041256cf11c57882c489f025d9836dfb1b2c50f6a577434c9a"
                          "8ec178e6a928e9cea3a58b62dc161fbbf2512c6970ea770a4a6efab1142351317813cb9e978bd56f2ae5c51e83350eea"
                          "93b059fe4c2343dbe635069e93a08e7f028fb5b26b5eeb7b677d15f8c05aa41bfca7b9f555721f6345fd96af8b3e49a7"
                          "936984abd40e973989413ed04c161534855fc0d4781bdf121ead9d22ed708c77c102276c4a60ac82f706b008195afbaa"
                          "a3ff9519d173f29f62218be4750dbcfc61b9099661e3fbb2daf64eca452c898698f79fd24fe046a6f669abe1efa3c3ff"
                          "cb3ee13c49e60b183a008063c99a96fd60512df4eae437a7e104f0cc8cf75b63c4d35a"},
                });
    // clang-format on
  } else {
    foreign_storage::SampleRows sample_rows_to_check;
    sample_rows_to_check.insert(
        sample_rows_to_check.end(),
        uneven_batch_read_sizes_sample_rows_.begin(),
        uneven_batch_read_sizes_sample_rows_.begin() + g_detect_test_sample_size.value());
    assertExpectedSampleRows(result, sample_rows_to_check);
  }
}

TEST_P(ParquetDetectColumnTest, NoValidData) {
  auto result = detectParquet("no_valid_data_for_detect.parquet");

  assertExpectedColumns(result,
                        {"index", "string"},
                        {{kBIGINT}, getSqlType(kTEXT, kENCODING_DICT, std::nullopt, 0)});

  assertExpectedSampleRows(result, {});
}

TEST_P(ParquetDetectColumnTest, GeoTypes) {
  auto result = detectParquet(GetParam() == "local" ? "geo_types_valid.parquet"
                                                    : "geo_types_3.parquet");

  assertExpectedColumns(result,
                        {"index",
                         "point_",
                         "multipoint_",
                         "linestring_",
                         "multilinestring_",
                         "polygon_",
                         "multipolygon_"},
                        {{kBIGINT},
                         getGeoColumnType(kPOINT),
                         getGeoColumnType(kMULTIPOINT),
                         getGeoColumnType(kLINESTRING),
                         getGeoColumnType(kMULTILINESTRING),
                         getGeoColumnType(kPOLYGON),
                         getGeoColumnType(kMULTIPOLYGON)});
  // clang-format off
  assertExpectedSampleRows(result,
    {
      {"1", "POINT (0 0)", "MULTIPOINT (0 0,1 1)", "LINESTRING (0 0,1 1)", "MULTILINESTRING ((0 0,1 1),(5 5,2 2))", "POLYGON ((0 0,1 0,1 1,0 1,0 0))",
       "MULTIPOLYGON (((0 0,1 0,0 1,0 0)),((2 2,3 2,2 3,2 2)))"},
      {"2", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL"},
      {"3", "POINT (1 1)", "MULTIPOINT (0 0,1 2,3 2,0 4)", "LINESTRING (1 1,2 2,3 3)", "MULTILINESTRING ((1 1,2 2),(3 3,4 4))", "POLYGON ((5 4,7 4,6 5,5 4))",
       "MULTIPOLYGON (((0 0,1 0,0 1,0 0)),((2 2,3 2,2 3,2 2),(2.1 2.1,2.1 2.9,2.9 2.1,2.1 2.1)))"},
      {"4", "POINT (2 2)", "MULTIPOINT (5 5,2 2,1 0)", "LINESTRING (2 2,3 3)", "MULTILINESTRING ((2 2,3 3),(4 4,5 5))","POLYGON ((1 1,3 1,2 3,1 1))",
       "MULTIPOLYGON (((5 5,8 8,5 8,5 5)),((0 0,3 0,0 3,0 0)),((11 11,10 12,10 10,11 11)))"},
      {"5", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL"}
    }
    );
  // clang-format on
}

TEST_P(ParquetDetectColumnTest, ArrayTypesWithSmallNumSamples) {
  g_detect_test_sample_size = 5;

  auto result = detectParquet("detect_large_array.parquet");

  assertExpectedColumns(result, {"index", "i32_array"}, {{kINT}, getArrayType(kINT)});

  assertExpectedSampleRows(result,
                           {
                               {"0", "{1,2}"},
                               {"1", "{3,4,5}"},
                               {"2", "{0,1,2,3,4,5,6,7}"},
                               {"3", "{6}"},
                               {"4", "NULL"},
                           });
}

TEST_P(ParquetDetectColumnTest, NumSampleRowsLessThanRowGroup) {
  g_detect_test_sample_size = 1;

  auto result = detectParquet("example_2.parquet");

  assertExpectedColumns(
      result,
      {"text_", "int_", "double_"},
      {getSqlType(kTEXT, kENCODING_DICT, std::nullopt, 0), {kBIGINT}, {kDOUBLE}});
  // clang-format off
  assertExpectedSampleRows(result,
    {
      {"a","1","1.100000"},
    }
    );
  // clang-format on
}

TEST_P(ParquetDetectColumnTest, ArrayTypes) {
  auto result = detectParquet("array_types.parquet");

  assertExpectedColumns(
      result,
      {"index",
       "boolean_array",
       "tinyint_array",
       "smallint_array",
       "int_array",
       "bigint_array",
       "float_array",
       "time_array",
       "timestamp_array",
       "date_array",
       "text_array",
       "fixedpoint_array"},
      {{kINT},
       getArrayType(kBOOLEAN),
       getArrayType(kTINYINT),
       getArrayType(kSMALLINT),
       getArrayType(kINT),
       getArrayType(kBIGINT),
       getArrayType(kFLOAT),
       getArrayType(kTIME),
       getArrayType(kTIMESTAMP, kENCODING_NONE, std::pair<int, int>{3, 0}),
       getArrayType(kDATE),
       getArrayType(kTEXT, kENCODING_DICT, std::nullopt, 0),
       getArrayType(kDECIMAL, kENCODING_NONE, std::pair<int, int>{10, 5})});
  // clang-format off
  assertExpectedSampleRows(result,
      {{"1", "{t}", "{50,100}", "{30000,20000}", "{2000000000}", "{9000000000000000000}",
        "{10.100000,11.100000}", "{00:00:10}",
        "{2000-01-01 00:00:59.000,2010-01-01 00:00:59.000}", "{2000-01-01,2000-02-02}",
        "{text_1}", "{   1.23000,   2.34000}"},
       {"2", "{f,t}", "{110}", "{30500}", "{2000500000}", "{9000000050000000000}",
        "{100.120003}", "{00:10:00,00:20:00}", "{2020-06-15 00:59:59.000}",
        "{2020-06-15}", "{text_2,text_3}", "{   3.45600,   4.50000,   5.60000}"},
       {"3", "{t}", "{120}", "{31000}", "{2100000000,200000000}",
        "{9100000000000000000,9200000000000000000}", "{1000.122986}", "{10:00:00}",
        "{2500-12-31 23:59:59.000}", "{2500-12-31}", "{text_4}", "{   6.78000}"}});
  // clang-format on
}

TEST_P(ParquetDetectColumnTest, ScalarTypes) {
  auto result = detectParquet("scalar_types.parquet");

  std::vector<std::string> column_names;
  if (GetParam() == "s3_public") {
    column_names = {
        "boolean_",
        "tiny_int",
        "small_int",
        "int_",
        "big_int",
        "float_",
        "decimal_",
        "time_",
        "timestamp_",
        "date_",
        "text_",
        "quoted_text",
    };
  } else {
    CHECK_EQ(GetParam(), "local");
    column_names = {
        "boolean_",
        "tinyint_",
        "smallint_",
        "int_",
        "bigint_",
        "float_",
        "fixedpoint",
        "time_",
        "timestamp_",
        "date_",
        "string1",
        "string2",
    };
  }

  // clang-format off
  std::vector<std::vector<std::string>> sample_rows =
      {{"t", "100", "30000", "2000000000", "9000000000000000000", "10.100000",
       " 100.12340", "00:00:10", "2000-01-01 00:00:59.000", "2000-01-01", "text_1",
       "quoted text"},
      {"f", "110", "30500", "2000500000", "9000000050000000000", "100.120003", 
      "   2.12340", "00:10:00", "2020-06-15 00:59:59.000", "2020-06-15", "text_2",
      "quoted text 2"},
      {"t", "120", "31000", "2100000000", "9100000000000000000", "1000.122986",
       " 100.10000", "10:00:00", "2500-12-31 23:59:59.000", "2500-12-31", "text_3",
       "quoted text 3"}};
  // clang-format on

  if (GetParam() == "local") {
    sample_rows.push_back({"NULL",
                           "NULL",
                           "NULL",
                           "NULL",
                           "NULL",
                           "NULL",
                           "NULL",
                           "NULL",
                           "NULL",
                           "NULL",
                           "NULL",
                           "NULL"});
  }

  assertExpectedColumns(
      result,
      column_names,
      {{kBOOLEAN},
       {kTINYINT},
       {kSMALLINT},
       {kINT},
       {kBIGINT},
       {kFLOAT},
       getSqlType(kDECIMAL, kENCODING_NONE, std::pair<int, int>{10, 5}),
       {kTIME},
       getSqlType(kTIMESTAMP, kENCODING_NONE, std::pair<int, int>{3, 0}),
       getSqlType(kDATE),
       getSqlType(kTEXT, kENCODING_DICT, std::nullopt, 0),
       getSqlType(kTEXT, kENCODING_DICT, std::nullopt, 0)});

  // clang-format off
  assertExpectedSampleRows(result,
      sample_rows
      );
  // clang-format on
}

INSTANTIATE_TEST_SUITE_P(DifferentDataSources,
                         ParquetDetectColumnTest,
                         testing::Values("local"),
                         [](const auto& param_info) { return param_info.param; });
// TODO(IAM): re-enable once a CI IAM user with read on the s3_public
// fixtures is provisioned. The "local" instantiation above keeps
// running.
INSTANTIATE_TEST_SUITE_P(DISABLED_DifferentDataSources,
                         ParquetDetectColumnTest,
                         testing::Values("s3_public"),
                         [](const auto& param_info) { return param_info.param; });

TEST_F(SelectQueryTest, NativeStorageLookupRejectsForeignTable) {
  sql(getCreateForeignTableQuery("(i INTEGER)", "two_row_1_2", "parquet"));

  const auto saved_gpu_input_bypass = g_enable_gpu_input_cpu_buffer_bypass;
  ScopeGuard restore_gpu_input_bypass = [&] {
    g_enable_gpu_input_cpu_buffer_bypass = saved_gpu_input_bypass;
  };
  g_enable_gpu_input_cpu_buffer_bypass = true;

  auto& catalog = getCatalog();
  const auto chunk_key = getChunkKeyFromTable(catalog, default_table_name, {1, 0});
  auto* persistent_storage_mgr = catalog.getDataMgr().getPersistentStorageMgr();
  ASSERT_NE(persistent_storage_mgr, nullptr);
  EXPECT_EQ(persistent_storage_mgr->getBufferIfNativeStorage(chunk_key, 0), nullptr);

  sqlAndCompareResult("SELECT i FROM " + default_table_name + " ORDER BY i;",
                      {{i(1)}, {i(2)}});
}

TEST_F(SelectQueryTest, ParquetStringsAllNullPlacementPermutations) {
  const auto query = getCreateForeignTableQuery(
      "( id INT, txt1 TEXT ENCODING NONE, txt2 TEXT ENCODING DICT (32), txt3 TEXT "
      "ENCODING DICT (16), txt4 TEXT ENCODING DICT (8))",
      "strings_with_all_null_placement_permutations",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * from " + default_table_name + " ORDER BY id;");
  // clang-format off
  assertResultSetEqual(
      {
        { i(1), "txt1", "txt1", "txt1", "txt1"},
        { i(2), "txt2", "txt2", "txt2", "txt2"},
        { i(3), "txt3", "txt3", "txt3", "txt3"},
        { i(4), Null, Null, Null, Null },
        { i(5), "txt5", "txt5", "txt5", "txt5"},
        { i(6), "txt6", "txt6", "txt6", "txt6"},
        { i(7), "txt7", "txt7", "txt7", "txt7"},
        { i(8), Null, Null, Null, Null },
        { i(9), "txt9", "txt9", "txt9", "txt9"},
        { i(10), "txt10", "txt10", "txt10", "txt10"},
        { i(11), "txt11", "txt11", "txt11", "txt11"},
        { i(12), Null, Null, Null, Null },
        { i(13), Null, Null, Null, Null },
        { i(14), Null, Null, Null, Null },
        { i(15), "txt15", "txt15", "txt15", "txt15"},
        { i(16), Null, Null, Null, Null },
        { i(17), "txt17", "txt17", "txt17", "txt17"},
        { i(18), Null, Null, Null, Null },
        { i(19), "txt19", "txt19", "txt19", "txt19"},
        { i(20), Null, Null, Null, Null },
        { i(21), Null, Null, Null, Null },
        { i(22), Null, Null, Null, Null },
        { i(23), Null, Null, Null, Null },
        { i(24), Null, Null, Null, Null }
      },
      result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetStringDictionaryEncodedMetadataTest) {
  const auto query = getCreateForeignTableQuery("(txt TEXT ENCODING DICT (32) )",
                                                {{"fragment_size", "4"}},
                                                "strings_repeating",
                                                "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT count(txt) from " + default_table_name + " WHERE txt = 'a';");
  assertResultSetEqual({{i(5)}}, result);
}

TEST_F(SelectQueryTest, ParquetNumericAndBooleanTypesWithAllNullPlacementPermutations) {
  const auto query = getCreateForeignTableQuery(
      "( id INT, bool BOOLEAN, i8 TINYINT, u8 SMALLINT, i16 SMALLINT, "
      "u16 INT, i32 INT, u32 BIGINT, i64 BIGINT, f32 FLOAT, "
      "f64 DOUBLE, fixedpoint DECIMAL(10,5) )",
      "numeric_and_boolean_types_with_all_null_placement_permutations",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * from " + default_table_name + " order by id;");

  // clang-format off
  assertResultSetEqual({
   {i(1),i(True),i(100),i(100),i(23000),i(23000),i(2047483647),i(2047483647),i(9123372036854775807),(1e-4f),(1e-4),(1.123)},
   {i(2),i(False),i(-127),i(0),i(-32767),i(0),i(-2147483647),i(0),i(-9223372036854775807),(3.141592f),(3.141592653589793),(100.1)},
   {i(3),i(True),i(127),i(255),i(32767),i(65535),i(2147483647),i(4294967295),i(9223372036854775807),(1e9f),(1e19),(2.22)},
   {i(4),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(5),i(False),i(-127),i(0),i(-32767),i(0),i(-2147483647),i(0),i(-9223372036854775807),(3.141592f),(3.141592653589793),(100.1)},
   {i(6),i(True),i(127),i(255),i(32767),i(65535),i(2147483647),i(4294967295),i(9223372036854775807),(1e9f),(1e19),(2.22)},
   {i(7),i(True),i(100),i(100),i(23000),i(23000),i(2047483647),i(2047483647),i(9123372036854775807),(1e-4f),(1e-4),(1.123)},
   {i(8),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(9),i(True),i(127),i(255),i(32767),i(65535),i(2147483647),i(4294967295),i(9223372036854775807),(1e9f),(1e19),(2.22)},
   {i(10),i(True),i(100),i(100),i(23000),i(23000),i(2047483647),i(2047483647),i(9123372036854775807),(1e-4f),(1e-4),(1.123)},
   {i(11),i(False),i(-127),i(0),i(-32767),i(0),i(-2147483647),i(0),i(-9223372036854775807),(3.141592f),(3.141592653589793),(100.1)},
   {i(12),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(13),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(14),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(15),i(True),i(127),i(255),i(32767),i(65535),i(2147483647),i(4294967295),i(9223372036854775807),(1e9f),(1e19),(2.22)},
   {i(16),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(17),i(False),i(-127),i(0),i(-32767),i(0),i(-2147483647),i(0),i(-9223372036854775807),(3.141592f),(3.141592653589793),(100.1)},
   {i(18),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(19),i(True),i(100),i(100),i(23000),i(23000),i(2047483647),i(2047483647),i(9123372036854775807),(1e-4f),(1e-4),(1.123)},
   {i(20),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(21),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(22),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(23),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
   {i(24),i(NULL_TINYINT),i(NULL_TINYINT),i(NULL_SMALLINT),i(NULL_SMALLINT),i(NULL_INT),i(NULL_INT),i(NULL_BIGINT),i(NULL_BIGINT),(NULL_FLOAT),(NULL_DOUBLE),(NULL_DOUBLE)},
  },
  result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetNumericAndBooleanTypes) {
  const auto query = getCreateForeignTableQuery(
      "( bool BOOLEAN, i8 TINYINT, u8 SMALLINT, i16 SMALLINT, "
      "u16 INT, i32 INT, u32 BIGINT, i64 BIGINT, f32 FLOAT, "
      "f64 DOUBLE, fixedpoint DECIMAL(10,5) )",
      "numeric_and_boolean_types",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, default_select);

  // clang-format off
  assertResultSetEqual({
   {i(True),i(100),i(100),i(23000),i(23000),i(2047483647),i(2047483647),i(9123372036854775807),(1e-4f),(1e-4),(1.123)},
   {i(False),i(-127),i(0),i(-32767),i(0),i(-2147483647),i(0),i(-9223372036854775807),(3.141592f),(3.141592653589793),(100.1)},
   {i(True),i(127),i(255),i(32767),i(65535),i(2147483647),i(4294967295),i(9223372036854775807),(1e9f),(1e19),(2.22)},
  },
  result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetFixedEncodedTypes) {
  const auto query = getCreateForeignTableQuery(
      "( i8 BIGINT ENCODING FIXED(8), u8 BIGINT ENCODING FIXED(16),"
      " i16 BIGINT ENCODING FIXED(16), "
      "u16 BIGINT ENCODING FIXED (32), i32 BIGINT ENCODING FIXED (32),"
      "i8_2 INT ENCODING FIXED(8), u8_2 INT ENCODING FIXED(16),"
      " i16_2 INT ENCODING FIXED(16),"
      "i8_3 SMALLINT ENCODING FIXED(8) )",
      "fixed_encoded_types",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, default_select);

  // clang-format off
  assertResultSetEqual({
      {i(100),i(100),i(23000),i(23000),i(2047483647),i(100),i(100),i(23000),i(100)},
      {i(-127),i(0),i(-32767),i(0),i(-2147483647),i(-127),i(0),i(-32767),i(-127)},
      {i(127),i(255),i(32767),i(65535),i(2147483647),i(127),i(255),i(32767),i(127)}
  },
  result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetDecimalTypeMappings) {
  const auto query = getCreateForeignTableQuery(
      "( decimal_i32 DECIMAL(8,3), decimal_i64 DECIMAL(10,3), decimal_fbla DECIMAL(7,3), "
      "decimal_ba DECIMAL(9,3)  ) ",
      "decimal",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, default_select);

  // clang-format off
  assertResultSetEqual({
   {1.123,1.123,1.123,1.123},
   {100.100,100.100,100.100,100.100},
   {2.220,2.220,2.220,2.220},
  },
  result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetTimestampNoEncodingInSeconds) {
  const auto query = getCreateForeignTableQuery(
      "(ts_milli TIMESTAMP, ts_micro TIMESTAMP, ts_nano TIMESTAMP)",
      "timestamp",
      "parquet");
  sql(query);
  TQueryResult result;
  sql(result, default_select);

  assertResultSetEqual(
      {{NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
       {NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
       {NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
       {"1/1/1900 00:00:10", "1/1/1900 00:00:10", "1/1/1900 00:00:10"},
       {"1/1/2200 00:00:10", "1/1/2200 00:00:10", "1/1/2200 00:00:10"},
       {"8/25/2020 00:00:10", "8/25/2020 00:00:10", "8/25/2020 00:00:10"}},
      result);
}

TEST_F(SelectQueryTest, ParquetTimestampNoEncodingAllPrecisions) {
  const auto query = getCreateForeignTableQuery(
      "(ts_milli TIMESTAMP (3), ts_micro TIMESTAMP (6), ts_nano TIMESTAMP (9))",
      "timestamp",
      "parquet");
  sql(query);
  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
                        {NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
                        {NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
                        {"1/1/1900 00:00:10.123",
                         "1/1/1900 00:00:10.123456",
                         "1/1/1900 00:00:10.123456789"},
                        {"1/1/2200 00:00:10.123",
                         "1/1/2200 00:00:10.123456",
                         "1/1/2200 00:00:10.123456789"},
                        {"8/25/2020 00:00:10.123",
                         "8/25/2020 00:00:10.123456",
                         "8/25/2020 00:00:10.123456789"}},
                       result);
}

TEST_F(SelectQueryTest, ParquetTimeNoEncodingInSeconds) {
  const auto query = getCreateForeignTableQuery(
      "(time_milli TIME, time_micro TIME, time_nano TIME)", "time", "parquet");
  sql(query);
  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
                        {NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
                        {NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
                        {"00:00:01", "00:00:01", "00:00:01"},
                        {"00:00:00", "00:00:00", "00:00:00"},
                        {"23:59:59", "23:59:59", "23:59:59"}},
                       result);
}

TEST_F(SelectQueryTest, ParquetTimeFixedLength32EncodingInSeconds) {
  const auto query = getCreateForeignTableQuery(
      "(time_milli TIME ENCODING FIXED(32), time_micro TIME, time_nano TIME)",
      "time",
      "parquet");
  sql(query);
  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
                        {NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
                        {NULL_BIGINT, NULL_BIGINT, NULL_BIGINT},
                        {"00:00:01", "00:00:01", "00:00:01"},
                        {"00:00:00", "00:00:00", "00:00:00"},
                        {"23:59:59", "23:59:59", "23:59:59"}},
                       result);
}

TEST_F(SelectQueryTest, ParquetDateNoEncoding) {
  const auto query = getCreateForeignTableQuery("(days DATE)", "date", "parquet");
  sql(query);
  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{NULL_BIGINT},
                        {NULL_BIGINT},
                        {NULL_BIGINT},
                        {"1/1/1900"},
                        {"1/1/2200"},
                        {"8/25/2020"}},
                       result);
}

TEST_F(SelectQueryTest, ParquetDateDays32Encoding) {
  const auto query =
      getCreateForeignTableQuery("(days DATE ENCODING DAYS (32) )", "date", "parquet");
  sql(query);
  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{NULL_BIGINT},
                        {NULL_BIGINT},
                        {NULL_BIGINT},
                        {"1/1/1900"},
                        {"1/1/2200"},
                        {"8/25/2020"}},
                       result);
}

TEST_F(SelectQueryTest, DirectoryWithDifferentSchema_SameNumberOfColumns) {
  std::string query = "CREATE FOREIGN TABLE " + default_table_name + " (t TIMESTAMP) "s +
                      "SERVER default_local_parquet WITH (file_path = '" +
                      getDataFilesPath() + "/different_parquet_schemas_1');";
  sql(query);
  queryAndAssertException(default_select,
                          "Parquet file \"" + getDataFilesPath() +
                              "different_parquet_schemas_1/timestamp_millis.parquet\" "
                              "has a different schema. Please ensure that all Parquet "
                              "files use the same schema. Reference Parquet file: " +
                              getDataFilesPath() +
                              "different_parquet_schemas_1/timestamp_micros.parquet, "
                              "column name: timestamp_micros. New Parquet file: " +
                              getDataFilesPath() +
                              "different_parquet_schemas_1/timestamp_millis.parquet, "
                              "column name: timestamp_millis.");
}

TEST_F(SelectQueryTest, DirectoryWithDifferentSchema_DifferentNumberOfColumns) {
  std::string query = "CREATE FOREIGN TABLE " + default_table_name + " (i BIGINT) "s +
                      "SERVER default_local_parquet WITH (file_path = '" +
                      getDataFilesPath() + "/different_parquet_schemas_2');";
  sql(query);
  queryAndAssertException(
      default_select,
      "Mismatched number of logical columns: (expected 1 columns, has 2): in file '" +
          getDataFilesPath() + "different_parquet_schemas_2/two_col_1_2.parquet'");
}

TEST_F(SelectQueryTest, SchemaMismatch_CSV_Multithreaded) {
  const auto query = getCreateForeignTableQuery(
      "(i INTEGER,  txt TEXT, txt_2 TEXT ENCODING NONE, txt_arr TEXT[], txt_3 TEXT)",
      {{"buffer_size", "25"}},
      "0_255",
      "csv");
  sql(query);
  queryAndAssertException("SELECT * FROM " + default_table_name + " ORDER BY i;",
                          "Mismatched number of logical columns: (expected 5 "
                          "columns, has 4): in file '" +
                              getDataFilesPath() + "0_255.csv'");
}

TEST_F(SelectQueryTest, ParseError) {
  const auto query = getCreateForeignTableQuery(
      "(i INTEGER)", {{"buffer_size", "25"}}, "1badint", "csv");
  sql(query);
  queryAndAssertException(default_select,
                          "Parsing failure \""
                          "Unable to parse -a to INTEGER"
                          "\" in row \"-a\" in file \"" +
                              getDataFilesPath() + "1badint.csv\"");
}

TEST_F(SelectQueryTest, ParseNegativeNumeric) {
  const auto query =
      getCreateForeignTableQuery("(d DECIMAL(6,3))", {}, "negative_numerics", "csv");
  sql(query);
  sqlAndCompareResult(default_select, {{-123.41}, {-.770}, {-.999}, {-010.11}});
}

TEST_F(SelectQueryTest, ExistingTableWithFsiDisabled) {
  std::string query = "CREATE FOREIGN TABLE " + default_table_name + " (i INTEGER) "s +
                      "SERVER default_local_delimited WITH (file_path = '" +
                      getDataFilesPath() + "/1.csv');";
  sql(query);
  g_enable_fsi = false;
  queryAndAssertException(default_select,
                          "Query cannot be executed for foreign table because "
                          "FSI is currently disabled.");
}

INSTANTIATE_TEST_SUITE_P(CacheOnOffSelectQueryTests,
                         CacheControllingSelectQueryTest,
                         ::testing::Values(File_Namespace::DiskCacheLevel::none,
                                           File_Namespace::DiskCacheLevel::fsi),
                         [](const auto& info) {
                           switch (info.param) {
                             case File_Namespace::DiskCacheLevel::none:
                               return "NoCache";
                             case File_Namespace::DiskCacheLevel::fsi:
                               return "FsiCache";
                             default:
                               return "UNKNOWN";
                           }
                         });

class DataWrapperSelectQueryTest : public SelectQueryTest,
                                   public ::testing::WithParamInterface<WrapperType> {
 public:
  void SetUp() override {
    wrapper_type_ = GetParam();
    SelectQueryTest::SetUp();
  }
};

INSTANTIATE_TEST_SUITE_P(DataWrapperParameterizedTests,
                         DataWrapperSelectQueryTest,
                         ::testing::ValuesIn(local_wrappers),
                         [](const auto& info) { return info.param; });

TEST_P(DataWrapperSelectQueryTest, SelectCount) {
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "INT"}, {"d", "DOUBLE"}},
                              getDataFilesPath() + "example_2" + wrapper_ext(GetParam()),
                              GetParam()));
  queryAndAssertExample2Count();
}

TEST_P(DataWrapperSelectQueryTest, Int8EmptyAndNullArrayPermutations) {
  auto wrapper_type = GetParam();
  if (is_odbc(wrapper_type)) {
    GTEST_SKIP()
        << "Sqlite does not support array types; Postgres arrays currently unsupported";
  }
  // clang-format off
  sql(createForeignTableQuery(
      {{"index", "INT"},
       {"tinyint_arr_0", "TINYINT[]"}, {"tinyint_arr_1", "TINYINT[]"},
       {"tinyint_arr_2", "TINYINT[]"}, {"tinyint_arr_3", "TINYINT[]"},
       {"tinyint_arr_4", "TINYINT[]"}, {"tinyint_arr_5", "TINYINT[]"},
       {"tinyint_arr_6", "TINYINT[]"}, {"tinyint_arr_7", "TINYINT[]"},
       {"tinyint_arr_8", "TINYINT[]"}, {"tinyint_arr_9", "TINYINT[]"},
       {"tinyint_arr_10", "TINYINT[]"}, {"tinyint_arr_11", "TINYINT[]"},
       {"tinyint_arr_12", "TINYINT[]"}, {"tinyint_arr_13", "TINYINT[]"},
       {"tinyint_arr_14", "TINYINT[]"}, {"tinyint_arr_15", "TINYINT[]"},
       {"tinyint_arr_16", "TINYINT[]"}, {"tinyint_arr_17", "TINYINT[]"},
       {"tinyint_arr_18", "TINYINT[]"}, {"tinyint_arr_19", "TINYINT[]"},
       {"tinyint_arr_20", "TINYINT[]"}, {"tinyint_arr_21", "TINYINT[]"},
       {"tinyint_arr_22", "TINYINT[]"}, {"tinyint_arr_23", "TINYINT[]"}},
      getDataFilesPath() +
      "int8_empty_and_null_array_permutations" +
      wrapper_ext(wrapper_type),
      wrapper_type));
  // clang-format on

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");

  // clang-format off
  assertResultSetEqual(
    {
      {
        i(1),Null,Null,Null,Null,Null,Null,array({i(1)}),array({i(1)}),
        array({i(1)}), array({i(1)}),array({i(1)}),array({i(1)}),array({i(NULL_TINYINT)})
        ,array({i(NULL_TINYINT)}),array({i(NULL_TINYINT)}),array({i(NULL_TINYINT)}),
        array({i(NULL_TINYINT)}),array({i(NULL_TINYINT)}),array({}),array({}),array({}),
        array({}),array({}),array({})
      },
      {
        i(2),array({i(1)}),array({i(1)}),array({i(NULL_TINYINT)}),
        array({i(NULL_TINYINT)}),array({}),array({}),Null,Null,
        array({i(NULL_TINYINT)}),array({i(NULL_TINYINT)}),array({}),array({}),Null,
        Null,array({i(1)}),array({i(1)}),array({}),array({}),Null,Null,
        array({i(1)}),array({i(1)}),array({i(NULL_TINYINT)}),array({i(NULL_TINYINT)})
      },
      {
        i(3),array({i(NULL_TINYINT)}),array({}),array({i(1)}),array({}),array({i(1)}),
        array({i(NULL_TINYINT)}),array({i(NULL_TINYINT)}),array({}),Null,array({}),
        Null,array({i(NULL_TINYINT)}),array({i(1)}),array({}),Null,array({}),
        Null,array({i(1)}),array({i(1)}),array({i(NULL_TINYINT)}),Null,
        array({i(NULL_TINYINT)}),Null,array({i(1)})
      },
      {
        i(4),array({}),array({i(NULL_TINYINT)}),array({}),array({i(1)}),
        array({i(NULL_TINYINT)}),array({i(1)}),array({}),array({i(NULL_TINYINT)}),
        array({}),Null,array({i(NULL_TINYINT)}),Null,array({}),
        array({i(1)}),array({}),Null,array({i(1)}),Null,array({i(NULL_TINYINT)}),
        array({i(1)}),array({i(NULL_TINYINT)}),Null,array({i(1)}),Null
      },
    }, result);
  // clang-format on
}

TEST_P(DataWrapperSelectQueryTest, AggregateAndGroupBy) {
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "BIGINT"}, {"f", "DOUBLE"}},
                              getDataFilesPath() + "example_2" + wrapper_ext(GetParam()),
                              GetParam()));

  TQueryResult result;
  sql(result,
      "SELECT t, avg(i), sum(f) FROM " + default_table_name + " group by t order by t;");
  // clang-format off
  assertResultSetEqual({{"a", 1.0, 1.1},
                        {"aa", 1.5, 3.3},
                        {"aaa", 2.0, 6.6}},
                       result);
  // clang-format on
}

TEST_P(DataWrapperSelectQueryTest, FilterGreater) {
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "BIGINT"}, {"f", "DOUBLE"}},
                              getDataFilesPath() + "example_2" + wrapper_ext(GetParam()),
                              GetParam()));

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " WHERE i > 1;");
  // clang-format off
  assertResultSetEqual({{"aa", i(2), 2.2},
                        {"aaa", i(2), 2.2},
                        {"aaa", i(3), 3.3}},
                       result);
  // clang-format on
}

TEST_P(DataWrapperSelectQueryTest, FilterLesser) {
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "BIGINT"}, {"f", "DOUBLE"}},
                              getDataFilesPath() + "example_2" + wrapper_ext(GetParam()),
                              GetParam()));

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " WHERE i <= 2;");
  // clang-format off
  assertResultSetEqual({{"a", i(1), 1.1},
                        {"aa", i(1), 1.1},
                        {"aa", i(2), 2.2},
                        {"aaa", i(1), 1.1},
                        {"aaa", i(2), 2.2}},
                       result);
  // clang-format on
}

TEST_P(DataWrapperSelectQueryTest, Update) {
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "BIGINT"}, {"f", "DOUBLE"}},
                              getDataFilesPath() + "example_2" + wrapper_ext(GetParam()),
                              GetParam()));
  queryAndAssertException("UPDATE " + default_table_name + " SET t = 'abc';",
                          "DELETE, INSERT, TRUNCATE, OR UPDATE commands are not "
                          "supported for foreign tables.");
}

TEST_P(DataWrapperSelectQueryTest, Insert) {
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "BIGINT"}, {"f", "DOUBLE"}},
                              getDataFilesPath() + "example_2" + wrapper_ext(GetParam()),
                              GetParam()));
  queryAndAssertException(
      "INSERT INTO " + default_table_name + " VALUES('abc', null, null);",
      "DELETE, INSERT, TRUNCATE, OR UPDATE commands are not "
      "supported for foreign tables.");
}

TEST_P(DataWrapperSelectQueryTest, InsertIntoSelect) {
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "BIGINT"}, {"f", "DOUBLE"}},
                              getDataFilesPath() + "example_2" + wrapper_ext(GetParam()),
                              GetParam()));
  queryAndAssertException(
      "INSERT INTO " + default_table_name + " SELECT * FROM " + default_table_name + ";",
      "DELETE, INSERT, TRUNCATE, OR UPDATE commands are not supported for "
      "foreign "
      "tables.");
}

TEST_P(DataWrapperSelectQueryTest, Delete) {
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "BIGINT"}, {"f", "DOUBLE"}},
                              getDataFilesPath() + "example_2" + wrapper_ext(GetParam()),
                              GetParam()));
  queryAndAssertException("DELETE FROM " + default_table_name + " WHERE t = 'a';",
                          "DELETE, INSERT, TRUNCATE, OR UPDATE commands are not "
                          "supported for foreign tables.");
}

TEST_P(DataWrapperSelectQueryTest, AggregateAndGroupByNull) {
  sql(createForeignTableQuery({{"t", "TEXT"}, {"i", "INT"}},
                              getDataFilesPath() + "null_str" + wrapper_ext(GetParam()),
                              GetParam()));
  TQueryResult result;
  sql(result,
      "select t, count( * )  from " + default_table_name + " group by 1 order by 1 asc;");
  // clang-format off
  assertResultSetEqual({{"a", i(1)},
                        {"b", i(1)},
                        {"c", i(1)},
                        {Null, i(1)}},
                       result);
  // clang-format on
}

TEST_P(DataWrapperSelectQueryTest, null_values_for_non_encoded_types) {
  // This tests looks at the situation where all values in a chunk of a
  // unencoded column are null.  To facilitate this the fragment size
  // is set to 1.
  auto wrapper_type = GetParam();

  std::vector<NameTypePair> column_pairs{
      {"idx", "SMALLINT"},
      {"txt", "TEXT ENCODING NONE"},
      {"txt_encoded", "TEXT"},
      // the p columns is removed for the odbc dw test
      {"p", "GEOMETRY(POINT,4326) ENCODING NONE"},
  };

  std::string source_file_name =
      getDataFilesPath() + "null_values_for_none_encoded_fields";
  std::vector<std::vector<NullableTargetValue>> expected_results;
  if (wrapper_type == "postgres" || wrapper_type == "sqlite") {
    // remove the geo column from the source data
    // and column definitions.
    column_pairs.pop_back();
    source_file_name += ".odbc";
    expected_results = {{i(1), Null, "text_encoded"},
                        {i(2), "text_none", Null},
                        {i(3), "text_none", "text_encoded"},
                        {i(4), Null, Null}};
  } else {
    expected_results = {{i(1), Null, "text_encoded", "POINT (0 0)"},
                        {i(2), "text_none", Null, "POINT (0 0)"},
                        {i(3), "text_none", "text_encoded", Null},
                        {i(4), Null, Null, Null}};
  }

  source_file_name += wrapper_ext(wrapper_type);

  sql(createForeignTableQuery(column_pairs,
                              source_file_name,
                              wrapper_type,
                              {{"FRAGMENT_SIZE", std::to_string(1)}}));

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " order by idx;");
  assertResultSetEqual(expected_results, result);
}

TEST_P(DataWrapperSelectQueryTest, ArrayWithNullValues) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP()
        << "Sqlite does notsupport array types; Postgres arrays currently unsupported";
  }
  foreign_storage::OptionsMap options;
  if (is_regex(wrapper_type_)) {
    options["LINE_REGEX"] = "(\\d+),\\s*" + get_line_array_regex(3);
  }
  sql(createForeignTableQuery({{"index", "INTEGER"},
                               {"i1", "INTEGER[]"},
                               {"i2", "INTEGER[]"},
                               {"i3", "INTEGER[]"}},
                              getDataFilesPath() + "null_array" + wrapper_ext(GetParam()),
                              GetParam(),
                              options));
  // clang-format off
  sqlAndCompareResult("select * from " + default_table_name +
                      " order by index;",
                      {{i(1), Null, Null, array({Null_i})},
                       {i(2), Null, array({i(100)}), array({Null_i, Null_i})},
                       {i(3), array({i(100)}), array({i(200)}), array({Null_i, i(100)})}});
  // clang-format on
}

TEST_P(DataWrapperSelectQueryTest, MissingFileOnCreateTable) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  auto file_path = getDataFilesPath() + "missing_file" + wrapper_ext(GetParam());
  auto query = createForeignTableQuery({{"i", "INTEGER"}}, file_path, GetParam());
  queryAndAssertFileNotFoundException(file_path, query);
}

TEST_P(DataWrapperSelectQueryTest, MissingFileOnSelectQuery) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  auto file_path = boost::filesystem::absolute("missing_file");
  boost::filesystem::copy_file(getDataFilesPath() + "0" + wrapper_ext(GetParam()),
                               file_path,
#if 107400 <= BOOST_VERSION
                               boost::filesystem::copy_options::overwrite_existing
#else
                               boost::filesystem::copy_option::overwrite_if_exists
#endif
  );
  sql(createForeignTableQuery({{"i", "INTEGER"}}, file_path.string(), GetParam()));
  boost::filesystem::remove_all(file_path);
  queryAndAssertFileNotFoundException(file_path.string());
}

TEST_P(DataWrapperSelectQueryTest, EmptyDirectory) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  auto dir_path = boost::filesystem::absolute("empty_dir");
  boost::filesystem::create_directory(dir_path);
  sql(createForeignTableQuery({{"i", "INTEGER"}}, dir_path.string(), GetParam()));
  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + ";");
  assertResultSetEqual({}, result);
  boost::filesystem::remove_all(dir_path);
}

TEST_P(DataWrapperSelectQueryTest, EmptyDirectoryTxt) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  auto dir_path = boost::filesystem::absolute("empty_dir");
  auto regex_string = dir_path.string() + "/*.txt";
  boost::filesystem::create_directory(dir_path);
  queryAndAssertFileNotFoundException(
      regex_string,
      createForeignTableQuery({{"i", "INTEGER"}}, regex_string, GetParam()));
  boost::filesystem::remove_all(dir_path);
}

TEST_P(DataWrapperSelectQueryTest, RecursiveDirectory) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  sql(createForeignTableQuery(
      {{"t", "TEXT"}, {"i", "INT"}, {"d", "DOUBLE"}},
      getDataFilesPath() + "example_2_" + wrapper_file_type(GetParam()) + "_dir/",
      wrapper_type_));

  queryAndAssertExample2Result();
}

TEST_P(DataWrapperSelectQueryTest, FilePathWithLeadingSlash) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid test case for ODBC wrappers";
  }
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER " +
      get_data_wrapper_name(wrapper_type_) +
      " WITH (storage_type = 'LOCAL_FILE', base_path = '" + getDataFilesPath() + "');");
  std::string options{"file_path = '/1" + wrapper_ext(wrapper_type_) + "'"};
  if (wrapper_type_ == "regex_parser") {
    options += ", line_regex = '(\\d+)', header = 'true'";
  }
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (i INTEGER) SERVER test_server WITH (" + options + ");");
  sqlAndCompareResult(default_select, {{i(1)}});
}

TEST_P(DataWrapperSelectQueryTest, NoMatchWildcard) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  queryAndAssertException(
      createForeignTableQuery(
          {{"i", "INT"}}, getDataFilesPath() + "no_match_*", wrapper_type_),
      "File or directory \"" + getDataFilesPath() + "no_match_*" + "\" does not exist.");
}

TEST_P(DataWrapperSelectQueryTest, WildcardOnFiles) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  sql(createForeignTableQuery(
      {{"t", "TEXT"}, {"i", "INT"}, {"d", "DOUBLE"}},
      getDataFilesPath() + "example_2_" + wrapper_file_type(GetParam()) + "_dir/f*",
      wrapper_type_));
  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY t, i;");
  // clang-format off
  assertResultSetEqual({{"a", i(1), 1.1},
                        {"aa", i(1), 1.1},
                        {"aa", i(2), 2.2},
                        {"aaa", i(1), 1.1}},
                        result);
  // clang-format on
}

TEST_P(DataWrapperSelectQueryTest, WildcardOnDirectory) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  sql(createForeignTableQuery(
      {{"t", "TEXT"}, {"i", "INT"}, {"d", "DOUBLE"}},
      getDataFilesPath() + "example_2_" + wrapper_file_type(GetParam()) + "_d*",
      wrapper_type_));
  queryAndAssertExample2Result();
}

TEST_P(DataWrapperSelectQueryTest, NoMatchRegexPathFilter) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  sql(createForeignTableQuery({{"i1", "INT"}},
                              getDataFilesPath(),
                              wrapper_type_,
                              {{"REGEX_PATH_FILTER", "very?obscure?pattern"}}));
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + ";",
      "No files matched the regex file path \"very?obscure?pattern\".");
}

TEST_P(DataWrapperSelectQueryTest, RegexPathFilterOnFiles) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  sql(createForeignTableQuery(
      {{"t", "TEXT"}, {"i", "INT"}, {"d", "DOUBLE"}},
      getDataFilesPath() + "example_2_" + wrapper_file_type(GetParam()) + "_dir/",
      GetParam(),
      {{"REGEX_PATH_FILTER", ".*_dir/file.*"}}));
  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY t, i;");
  // clang-format off
  assertResultSetEqual({{"a", i(1), 1.1},
                        {"aa", i(1), 1.1},
                        {"aa", i(2), 2.2},
                        {"aaa", i(1), 1.1}},
                       result);
  // clang-format on
}

TEST_P(DataWrapperSelectQueryTest, SortedOnPathname) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  sql(createForeignTableQuery(
      {{"i", "INT"}},
      getDataFilesPath() + "sorted_dir/",
      wrapper_file_type(GetParam()),
      {{"REGEX_PATH_FILTER", ".*" + wrapper_file_type(GetParam())},
       {"FILE_SORT_ORDER_BY", "pathNAME"}}));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(2)}, {i(1)}, {i(0)}, {i(9)}});
}

TEST_P(DataWrapperSelectQueryTest, SortedOnDateModified) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  auto source_dir =
      bf::absolute(getDataFilesPath() + "sorted_dir/" + wrapper_file_type(GetParam()));
  auto temp_dir = bf::absolute("temp_sorted_on_date_modified");
  bf::remove_all(temp_dir);
  bf::copy(source_dir, temp_dir);

  // some platforms won't copy directory contents on a directory copy
  for (auto& file : boost::filesystem::recursive_directory_iterator(source_dir)) {
    auto source_file = file.path();
    auto dest_file = temp_dir / file.path().filename();
    if (!boost::filesystem::exists(dest_file)) {
      boost::filesystem::copy(file.path(), temp_dir / file.path().filename());
    }
  }
  auto reference_time = bf::last_write_time(temp_dir);
  bf::last_write_time(temp_dir / ("zzz." + wrapper_file_type(GetParam())),
                      reference_time - 2);
  bf::last_write_time(temp_dir / ("a_21_2021-01-01." + wrapper_file_type(GetParam())),
                      reference_time - 1);
  bf::last_write_time(temp_dir / ("c_00_2021-02-15." + wrapper_file_type(GetParam())),
                      reference_time);
  bf::last_write_time(temp_dir / ("b_15_2021-12-31." + wrapper_file_type(GetParam())),
                      reference_time + 1);

  sql(createForeignTableQuery({{"i", "INT"}},
                              temp_dir.string(),
                              wrapper_file_type(GetParam()),
                              {{"FILE_SORT_ORDER_BY", "DATE_MODIFIED"}}));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(9)}, {i(2)}, {i(0)}, {i(1)}});

  bf::remove_all(temp_dir);
}

TEST_P(DataWrapperSelectQueryTest, SortedOnRegex) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  sql(createForeignTableQuery(
      {{"i", "INT"}},
      getDataFilesPath() + "sorted_dir/" + wrapper_file_type(GetParam()),
      wrapper_file_type(GetParam()),
      {{"FILE_SORT_ORDER_BY", "REGEX"}, {"FILE_SORT_REGEX", ".*[a-z]_[0-9]([0-9])_.*"}}));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(9)}, {i(0)}, {i(2)}, {i(1)}});
}

TEST_P(DataWrapperSelectQueryTest, SortedOnRegexDate) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  sql(createForeignTableQuery(
      {{"i", "INT"}},
      getDataFilesPath() + "sorted_dir/" + wrapper_file_type(GetParam()),
      wrapper_file_type(GetParam()),
      {{"FILE_SORT_ORDER_BY", "REGEX_DATE"},
       {"FILE_SORT_REGEX", ".*[a-z]_[0-9][0-9]_(.*)\\..*"}}));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(9)}, {i(2)}, {i(0)}, {i(1)}});
}

TEST_P(DataWrapperSelectQueryTest, SortedOnRegexNumberAndMultiCaptureGroup) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  sql(createForeignTableQuery(
      {{"i", "INT"}},
      getDataFilesPath() + "sorted_dir/" + wrapper_file_type(GetParam()),
      wrapper_file_type(GetParam()),
      {{"FILE_SORT_ORDER_BY", "REGEX_NUMBER"},
       {"FILE_SORT_REGEX", ".*[a-z]_(.*)_(.*)-(.*)-(.*)\\..*"}}));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{i(9)}, {i(0)}, {i(1)}, {i(2)}});
}

TEST_P(DataWrapperSelectQueryTest, SortedOnNonRegexWithSortRegex) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  queryAndAssertException(
      createForeignTableQuery(
          {{"i", "INT"}},
          getDataFilesPath() + "sorted_dir/" + wrapper_file_type(GetParam()),
          wrapper_file_type(GetParam()),
          {{"FILE_SORT_ORDER_BY", "DATE_MODIFIED"}, {"FILE_SORT_REGEX", "xxx"}}),
      "Option \"FILE_SORT_REGEX\" must not be set for selected option "
      "\"FILE_SORT_ORDER_BY='DATE_MODIFIED'\".");
}

TEST_P(DataWrapperSelectQueryTest, SortedOnRegexWithoutSortRegex) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP() << "Not a valid testcase for ODBC wrappers";
  }
  queryAndAssertException(createForeignTableQuery({{"i", "INT"}},
                                                  getDataFilesPath() + "sorted_dir/" +
                                                      wrapper_file_type(GetParam()),
                                                  wrapper_file_type(GetParam()),
                                                  {{"FILE_SORT_ORDER_BY", "REGEX"}}),
                          "Option \"FILE_SORT_REGEX\" must be set for selected option "
                          "\"FILE_SORT_ORDER_BY='REGEX'\".");
}

TEST_P(DataWrapperSelectQueryTest, OutOfRange) {
  sql(createForeignTableQuery(
      {{"i", "INTEGER"}, {"i2", "INTEGER"}},
      getDataFilesPath() + "out_of_range_int" + wrapper_ext(GetParam()),
      GetParam()));

  if (GetParam() == "csv" || GetParam() == "regex_parser") {
    queryAndAssertException(
        "SELECT * FROM "s + default_table_name,
        "Parsing failure \"Integer -2147483648 exceeds minimum value for "
        "nullable INTEGER(32)\" in row \"0,-2147483648\" in file \"" +
            getDataFilesPath() + "out_of_range_int.csv\"");
  } else if (GetParam() == "parquet") {
    queryAndAssertException(
        "SELECT * FROM "s + default_table_name,
        "Parquet column contains values that are outside the range of the "
        "HeavyDB column type. Consider using a wider column type. Min allowed value: "
        "-2147483647. Max allowed value: 2147483647. Encountered value: -2147483648. "
        "Error validating statistics of Parquet column 'numeric' in row group 0 of "
        "Parquet file '" +
            getDataFilesPath() + "out_of_range_int.parquet'.");
  } else {
    // Assuming ODBC for now
    queryAndAssertException(
        "SELECT * FROM "s + default_table_name,
        "ODBC column contains values that are outside the range of the "
        "database "
        "column type INTEGER. Min allowed value: -2147483647. Max allowed value: "
        "2147483647. Encountered value: -2147483648. Foreign table: test_foreign_table");
  }
}

TEST_P(DataWrapperSelectQueryTest, InvalidPolygon) {
  if (GetParam() == "sqlite") {
    GTEST_SKIP() << "sqlite does not support geometry types";
  }
  foreign_storage::OptionsMap options{{"GEO_VALIDATE_GEOMETRY", "TRUE"}};
  if (GetParam() == "csv" || GetParam() == "regex_parser" || GetParam() == "parquet") {
    if (GetParam() == "regex_parser") {
      options["LINE_REGEX"] = "(\\d+),\\s*" + get_line_geo_regex(1);
    }
    sql(createForeignTableQuery(
        {{"index", "INT"}, {"p", "GEOMETRY(POLYGON, 4326)"}},
        getDataFilesPath() + "invalid_polygon" + wrapper_ext(GetParam()),
        GetParam(),
        options));
    if (GetParam() == "csv" || GetParam() == "regex_parser") {
      queryAndAssertException(
          "SELECT p FROM "s + default_table_name,
          "Parsing failure \"Failed to extract valid geometry from row 2 "
          "for column p\" in row \"2,\"POLYGON((0 0, 3 0, 3 3, 0 3, 0 0), "
          "(0 1, 0 2, 1 2, 1 1, 0 1))\"\" in file \"" +
              getDataFilesPath() + "invalid_polygon.csv\"");
    } else if (GetParam() == "parquet") {
      queryAndAssertException(
          "SELECT p FROM "s + default_table_name,
          "Failed to extract valid geometry in HeavyDB column 'p'. Row "
          "group: 1, Parquet column(s): '{polygon}', Parquet file: '" +
              getDataFilesPath() + "invalid_polygon.parquet'");
    }
  } else {
    // all other ODBC, or just postgres?
    options["sql_select"] = "SELECT index, ST_AsText(p) AS p FROM "s +
                            getOdbcTableName(default_table_name, wrapper_type_);
    sql(createForeignTableQuery(
        {{"index", "INT"}, {"p", "GEOMETRY(POLYGON, 4326)"}},
        getDataFilesPath() + "invalid_polygon" + wrapper_ext(GetParam()),
        GetParam(),
        options,
        default_table_name,
        {{"index", "INT"}, {"p", "TEXT"}},
        0));
    queryAndAssertException("SELECT * FROM "s + default_table_name,
                            "Failed to extract valid geometry in HeavyDB column 'p'.");
  }
}

TEST_P(DataWrapperSelectQueryTest, InvalidMultiPolygon) {
  if (GetParam() == "sqlite") {
    GTEST_SKIP() << "sqlite does not support geometry types";
  }
  foreign_storage::OptionsMap options{{"GEO_VALIDATE_GEOMETRY", "TRUE"}};
  if (GetParam() == "csv" || GetParam() == "regex_parser" || GetParam() == "parquet") {
    if (GetParam() == "regex_parser") {
      options["LINE_REGEX"] = "(\\d+),\\s*" + get_line_geo_regex(1);
    }
    sql(createForeignTableQuery(
        {{"index", "INT"}, {"mp", "GEOMETRY(MULTIPOLYGON, 4326)"}},
        getDataFilesPath() + "invalid_multipolygon" + wrapper_ext(GetParam()),
        GetParam(),
        options));
    if (GetParam() == "csv" || GetParam() == "regex_parser") {
      queryAndAssertException(
          "SELECT mp FROM "s + default_table_name,
          "Parsing failure \"Failed to extract valid geometry from row 2 "
          "for column mp\" in row \"2,\"MULTIPOLYGON(((0 0, 3 0, 3 3, 0 3, "
          "0 0), (0 1, 0 2, 1 2, 1 1, 0 1)))\"\" in file \"" +
              getDataFilesPath() + "invalid_multipolygon.csv\"");
    } else if (GetParam() == "parquet") {
      queryAndAssertException(
          "SELECT mp FROM "s + default_table_name,
          "Failed to extract valid geometry in HeavyDB column 'mp'. Row "
          "group: 1, Parquet column(s): '{multipolygon}', Parquet file: '" +
              getDataFilesPath() + "invalid_multipolygon.parquet'");
    }
  } else {
    // all other ODBC, or just postgres?
    options["sql_select"] = "SELECT index, ST_AsText(mp) AS mp FROM "s +
                            getOdbcTableName(default_table_name, wrapper_type_);
    sql(createForeignTableQuery(
        {{"index", "INT"}, {"mp", "GEOMETRY(MULTIPOLYGON, 4326)"}},
        getDataFilesPath() + "invalid_multipolygon" + wrapper_ext(GetParam()),
        GetParam(),
        options,
        default_table_name,
        {{"index", "INT"}, {"mp", "TEXT"}},
        0));
    queryAndAssertException("SELECT * FROM "s + default_table_name,
                            "Failed to extract valid geometry in HeavyDB column 'mp'.");
  }
}

TEST_P(DataWrapperSelectQueryTest, NullTextArray) {
  if (is_odbc(GetParam())) {
    GTEST_SKIP()
        << "Sqlite does not support array types; Postgres arrays currently unsupported";
  }
  foreign_storage::OptionsMap options;
  if (is_regex(wrapper_type_)) {
    options["LINE_REGEX"] = "(\\d+),\\s*" + get_line_array_regex(3);
  }
  sql(createForeignTableQuery(
      {{"index", "INTEGER"}, {"txt1", "TEXT[]"}, {"txt2", "TEXT[]"}, {"txt3", "TEXT[2]"}},
      getDataFilesPath() + "null_text_arrays" + wrapper_ext(GetParam()),
      GetParam(),
      options));
  // clang-format off
  sqlAndCompareResult("SELECT * FROM " + default_table_name +
                      " ORDER BY index;",
                      {{i(1), array({Null, Null}), array({Null}), Null},
                       {i(2), array({Null}), array({Null, Null}), Null},
                       {i(3), Null, array({Null, Null}), array({Null, Null})},
                       {i(4), array({Null, Null}), Null, Null}});
  // clang-format on
}

TEST_P(DataWrapperSelectQueryTest, EmptyTable) {
  sql(createForeignTableQuery({{"t", "TEXT"}},
                              getDataFilesPath() + "empty" + wrapper_ext(GetParam()),
                              GetParam()));
  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";", {});
}

class MetadataStatsTest : public DataWrapperSelectQueryTest {
 protected:
  ChunkMetadataVector getMetadataForColumn(const std::string& table_name,
                                           const std::string& col_name) {
    auto& cat = getCatalog();

    auto id_opt = cat.getTableId(table_name);
    CHECK(id_opt.has_value());
    auto tid = id_opt.value();

    auto cd = cat.getMetadataForColumn(tid, col_name);
    CHECK(cd);

    ChunkMetadataVector column_metadata;
    cat.getDataMgr().getChunkMetadataVecForKeyPrefix(
        column_metadata, {cat.getDatabaseId(), tid, cd->columnId});

    return column_metadata;
  }

  ChunkStats getSingleFragmentStats(const std::string& table_name,
                                    const std::string& col_name) {
    auto column_metadata = getMetadataForColumn(default_table_name, "txt");
    EXPECT_EQ(column_metadata.size(), 1UL);
    const auto& [key, metadata] = column_metadata[0];
    return metadata->chunkStats;
  }
};

INSTANTIATE_TEST_SUITE_P(DataWrapperParameterizedTests,
                         MetadataStatsTest,
                         ::testing::ValuesIn(local_wrappers),
                         [](const auto& info) { return info.param; });

TEST_P(MetadataStatsTest, ParquetWithEmptyStringDictionaryNullable) {
  sql(createForeignTableQuery(
      {
          {"txt", "TEXT ENCODING DICT(32)"},
      },
      getDataFilesPath() + "strings_w_empty" + wrapper_ext(GetParam()),
      GetParam()));

  TQueryResult result;
  sqlAndCompareResult("SELECT txt, count(*) as CNT from " + default_table_name +
                          " GROUP BY txt ORDER BY txt;",
                      {
                          {"a", 1L},
                          {"b", 1L},
                          {"c", 1L},
                          {Null, 1L},
                      });

  // Validate metadata matches expectations
  auto stats = getSingleFragmentStats(default_table_name, "txt");
  EXPECT_TRUE(stats.has_nulls);
  EXPECT_EQ(stats.min.intval, 0);
}

TEST_P(MetadataStatsTest, ParquetWithEmptyStringDictionaryNotNullable) {
  sql(createForeignTableQuery(
      {
          {"txt", "TEXT NOT NULL ENCODING DICT(32)"},
      },
      getDataFilesPath() + "strings_w_empty" + wrapper_ext(GetParam()),
      GetParam()));

  sqlAndCompareResult("SELECT txt, count(*) as CNT from " + default_table_name +
                          " GROUP BY txt ORDER BY txt;",
                      {
                          {"", 1L},
                          {"a", 1L},
                          {"b", 1L},
                          {"c", 1L},
                      });

  // Validate metadata matches expectations
  auto stats = getSingleFragmentStats(default_table_name, "txt");
  EXPECT_TRUE(stats.has_nulls);  // NOTE: this is inline with other code-paths
                                 // such as INSERT or DELIMITED import, although
                                 // this is counter-intuitive.
  EXPECT_EQ(stats.min.intval, 0);
}

TEST_F(SelectQueryTest, ParquetNotNullEmptySurvivesNullableDictionaryUnion) {
  sql(createForeignTableQuery({{"txt", "TEXT NOT NULL ENCODING DICT(32)"}},
                              getDataFilesPath() + "strings_w_empty.parquet",
                              "parquet"));
  sql("DROP TABLE IF EXISTS union_nullable_text;");
  sql("CREATE TABLE union_nullable_text(tag INT NOT NULL, txt TEXT ENCODING DICT(32));");
  ScopeGuard cleanup = [&] { sql("DROP TABLE IF EXISTS union_nullable_text;"); };
  sql("INSERT INTO union_nullable_text VALUES (2,NULL),(3,'a');");

  // The four foreign values are 'a', '', 'b', 'c'. Tag 'a' so its translated
  // key can be compared with the native 'a' without assuming dictionary order.
  const auto foreign_arm =
      "SELECT CASE WHEN txt='a' THEN 1 ELSE 0 END AS tag, txt FROM " + default_table_name;
  const std::string native_arm = "SELECT tag, txt FROM union_nullable_text";
  for (const bool foreign_first : {false, true}) {
    SCOPED_TRACE(foreign_first);
    const auto arms = foreign_first ? foreign_arm + " UNION ALL " + native_arm
                                    : native_arm + " UNION ALL " + foreign_arm;
    TQueryResult result;
    sql(result,
        "SELECT tag, txt IS NULL, KEY_FOR_STRING(txt) FROM (SELECT tag,txt FROM (" +
            arms + ") u ORDER BY tag LIMIT 6) t ORDER BY tag;");
    const auto& cols = result.row_set.columns;
    ASSERT_EQ(cols.size(), 3U);
    EXPECT_EQ(cols[0].data.int_col, (std::vector<int64_t>{0, 0, 0, 1, 2, 3}));
    EXPECT_EQ(cols[1].data.int_col, (std::vector<int64_t>{0, 0, 0, 0, 1, 0}));
    EXPECT_EQ(cols[2].nulls,
              (std::vector<bool>{false, false, false, false, true, false}));
    const auto& keys = cols[2].data.int_col;
    ASSERT_EQ(keys.size(), 6U);
    EXPECT_EQ(std::set<int64_t>(keys.begin(), keys.begin() + 4).size(), 4U);
    EXPECT_EQ(keys[3], keys[5]);
  }
}

TEST_P(MetadataStatsTest, ParquetWithEmptyStringNoneEncodedNullable) {
  sql(createForeignTableQuery(
      {
          {"txt", "TEXT ENCODING NONE"},
      },
      getDataFilesPath() + "strings_w_empty" + wrapper_ext(GetParam()),
      GetParam()));

  sqlAndCompareResult("SELECT txt from " + default_table_name + " ORDER BY txt;",
                      {
                          {"a"},
                          {"b"},
                          {"c"},
                          {Null},
                      });

  // Validate metadata matches expectations
  auto stats = getSingleFragmentStats(default_table_name, "txt");
  EXPECT_TRUE(stats.has_nulls);
}

TEST_P(MetadataStatsTest, ParquetWithEmptyStringNoneEncodedNotNullable) {
  sql(createForeignTableQuery(
      {
          {"txt", "TEXT NOT NULL ENCODING NONE"},
      },
      getDataFilesPath() + "strings_w_empty" + wrapper_ext(GetParam()),
      GetParam()));

  if (!is_odbc(GetParam())) {
    sqlAndCompareResult("SELECT txt from " + default_table_name + ";",
                        {
                            {"a"},
                            {""},
                            {"b"},
                            {"c"},
                        });  // TODO: There should be
                             // an ORDER BY to ensure
                             // correctness here, but
                             // there is a bug in QE
                             // preventing this at
                             // this time, update when
                             // bug is fixed.

  } else {
    // ODBC wrappers return a different order of results
    sqlAndCompareResult("SELECT txt from " + default_table_name + ";",
                        {
                            {""},
                            {"a"},
                            {"b"},
                            {"c"},
                        });
  }

  // Validate metadata matches expectations
  auto stats = getSingleFragmentStats(default_table_name, "txt");
  EXPECT_TRUE(stats.has_nulls);  // NOTE: this is inline with other code-paths
                                 // such as INSERT or DELIMITED import, although
                                 // this is counter-intuitive.
}

class CSVFileTypeTests
    : public SelectQueryTest,
      public ::testing::WithParamInterface<std::pair<FileNameType, FileExtType>> {};

INSTANTIATE_TEST_SUITE_P(
    CSVFileTypeParameterizedTests,
    CSVFileTypeTests,
    ::testing::Values(std::make_pair("example_1.csv", "uncompressed"),
                      std::make_pair("example_1.zip", "zip"),
                      std::make_pair("example_1_newline.zip", "zip_newline"),
                      std::make_pair("example_1_multi.zip", "multi_zip"),
                      std::make_pair("example_1_multilevel.zip", "multilevel_zip"),
                      std::make_pair("example_1.tar.gz", "tar_gz"),
                      std::make_pair("example_1_multi.tar.gz", "multi_tar_gz"),
                      std::make_pair("example_1.7z", "7z"),
                      std::make_pair("example_1.rar", "rar"),
                      std::make_pair("example_1.bz2", "bz2"),
                      std::make_pair("example_1_multi.7z", "7z_multi"),
                      std::make_pair("example_1.csv.gz", "gz"),
                      std::make_pair("example_1_dir", "dir"),
                      std::make_pair("example_1_dir_newline", "dir_newline"),
                      std::make_pair("example_1_dir_archives", "dir_archives"),
                      std::make_pair("example_1_dir_multilevel", "multilevel_dir")),
    [](const auto& info) { return "File_Type_" + info.param.second; });

TEST_P(CSVFileTypeTests, SelectCSV) {
  std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                      " (t TEXT, i INTEGER[]) "s +
                      "SERVER default_local_delimited WITH (file_path = '" +
                      getDataFilesPath() + "/" + GetParam().first + "');";
  sql(query);
  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + "  ORDER BY t;");
  assertResultSetEqual({{"a", array({i(1), i(1), i(1)})},
                        {"aa", array({Null_i, i(2), i(2)})},
                        {"aaa", array({i(3), Null_i, i(3)})}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, Sort) {
  const auto query =
      getCreateForeignTableQuery("(t TEXT, i INTEGER[])", "example_1", "csv");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY t DESC;");
  assertResultSetEqual({{"aaa", array({i(3), Null_i, i(3)})},
                        {"aa", array({Null_i, i(2), i(2)})},
                        {"a", array({i(1), i(1), i(1)})}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, Join) {
  auto query = getCreateForeignTableQuery("(t TEXT, i INTEGER[])", "example_1", "csv");
  sql(query);

  query =
      getCreateForeignTableQuery("(t TEXT, i INTEGER, d DOUBLE)", "example_2", "csv", 2);
  sql(query);

  TQueryResult result;
  sql(result,
      "SELECT t1.t, t1.i, t2.i, t2.d FROM " + default_table_name +
          " AS t1 JOIN "
          "" +
          default_table_name + "_2 AS t2 ON t1.t = t2.t;");
  assertResultSetEqual({{"a", array({i(1), i(1), i(1)}), i(1), 1.1},
                        {"aa", array({Null_i, i(2), i(2)}), i(1), 1.1},
                        {"aa", array({Null_i, i(2), i(2)}), i(2), 2.2},
                        {"aaa", array({i(3), Null_i, i(3)}), i(1), 1.1},
                        {"aaa", array({i(3), Null_i, i(3)}), i(2), 2.2},
                        {"aaa", array({i(3), Null_i, i(3)}), i(3), 3.3}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, CSV_CustomDelimiters) {
  const auto query = getCreateForeignTableQuery(
      "(b BOOLEAN, i INTEGER, f FLOAT, t TIME, tp TIMESTAMP, d DATE, "
      "txt TEXT, txt_2 TEXT, i_arr INTEGER[], txt_arr TEXT[])",
      {{"delimiter", "|"}, {"array_delimiter", "_"}},
      "custom_delimiters",
      "csv");
  sql(query);

  TQueryResult result;
  sql(result, default_select);
  // clang-format off
  assertResultSetEqual({
    {
      True, i(30000), 10.1f, "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1",
      "quoted text", array({i(1)}), array({"quoted text"})
    },
    {
      False, i(30500), 100.12f, "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2",
      "quoted text 2", array({i(1), i(2), i(3)}), array({"quoted text 2", "quoted text 3"})
    },
    {
      True, i(31000), 1000.123f, "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3",
      "quoted text 3", array({i(10), i(20), i(30)}), array({"quoted_text_4", "quoted_text_5"})
    }},
    result);
  // clang-format on
}

TEST_P(CacheControllingSelectQueryTest, CsvEmptyArchive) {
  std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                      " (t TEXT, i INTEGER[]) "s +
                      "SERVER default_local_delimited WITH (file_path = '" +
                      getDataFilesPath() + "/" + "example_1_empty.zip" + "');";
  sql(query);
  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + "  ORDER BY t;");
  assertResultSetEqual({}, result);
}

TEST_P(CacheControllingSelectQueryTest, CsvArchiveInvalidFile) {
  std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                      " (t TEXT, i INTEGER[]) "s +
                      "SERVER default_local_delimited WITH (file_path = '" +
                      getDataFilesPath() + "/" + "example_1_invalid_file.zip" + "');";
  sql(query);
  queryAndAssertException("SELECT * FROM " + default_table_name + "  ORDER BY t;",
                          "Mismatched number of logical columns: (expected 2 "
                          "columns, has 1): in file '" +
                              getDataFilesPath() + "example_1_invalid_file.zip'");
}

TEST_P(CacheControllingSelectQueryTest, CSV_CustomMarkers) {
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, t2 TEXT, i INTEGER[])",
      {{"array_marker", "[]"}, {"escape", "\\"}, {"nulls", "NIL"}, {"quote", "|"}},
      "custom_markers",
      "csv");
  sql(query);

  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{Null, "quoted |text|", array({i(1)})},
                        {"text_1", "quoted text", array({i(1), i(2)})},
                        {Null, "\"quoted\" \"text\"", array({i(3), i(4), i(5)})}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, CSV_NoHeader) {
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, i INTEGER[])", {{"header", "false"}}, "no_header", "csv");
  sql(query);

  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{"a", array({i(1), i(1), i(1)})},
                        {"aa", array({i(2), i(2), i(2)})},
                        {"aaa", array({i(3), i(3), i(3)})}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, CSV_QuotedHeader) {
  const auto query =
      getCreateForeignTableQuery("(t TEXT, i INTEGER[])", "quoted_headers", "csv");
  sql(query);

  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{"a", array({i(1), i(1), i(1)})},
                        {"aa", array({i(2), i(2), i(2)})},
                        {"aaa", array({i(3), i(3), i(3)})}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, CSV_NonQuotedFields) {
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, t2 TEXT)", {{"quoted", "false"}}, "non_quoted", "csv");
  sql(query);

  TQueryResult result;
  sql(result, default_select);
  // clang-format off
  assertResultSetEqual({{"text_1", "\"text_1\""},
                        {"text_2", "\"text_2\""},
                        {"text_3", "\"text_3\""}},
                       result);
  // clang-format on
}

TEST_P(CacheControllingSelectQueryTest, WithBufferSizeOption) {
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, i INTEGER[])", {{"buffer_size", "25"}}, "example_1", "csv");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY t;");
  assertResultSetEqual({{"a", array({i(1), i(1), i(1)})},
                        {"aa", array({Null_i, i(2), i(2)})},
                        {"aaa", array({i(3), Null_i, i(3)})}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, WithBufferSizeLessThanRowSize) {
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, i INTEGER[])", {{"buffer_size", "10"}}, "example_1", "csv");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY t;");
  assertResultSetEqual({{"a", array({i(1), i(1), i(1)})},
                        {"aa", array({Null_i, i(2), i(2)})},
                        {"aaa", array({i(3), Null_i, i(3)})}},
                       result);
}

TEST_P(CacheControllingSelectQueryTest, WithMaxBufferResizeLessThanRowSize) {
  import_export::delimited_parser::set_max_buffer_resize(15);
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, i INTEGER[])", {{"buffer_size", "10"}}, "example_1", "csv");
  sql(query);

  queryAndAssertException(
      "SELECT * FROM " + default_table_name + " ORDER BY t;",
      "Unable to find an end of line character after reading 14 characters. "
      "Please ensure that the correct \"line_delimiter\" option is specified or update "
      "the \"buffer_size\" option appropriately. Row number: 2. "
      "First few characters in row: aa,{'NA', 2, 2");
}

TEST_P(CacheControllingSelectQueryTest, ReverseLongitudeAndLatitude) {
  const auto query = getCreateForeignTableQuery(
      "(p POINT)", {{"lonlat", "false"}}, "reversed_long_lat", "csv");
  sql(query);

  TQueryResult result;
  sql(result, default_select);
  // clang-format off
  assertResultSetEqual({{"POINT (1 0)"},
                        {"POINT (2 1)"},
                        {"POINT (3 2)"}},
                       result);
  // clang-format on
}

TEST_F(SelectQueryTest, UnsupportedColumnMapping) {
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, i BIGINT, f INTEGER)", {}, "example_2", "parquet");
  sql(query);
  queryAndAssertException(default_select,
                          "Conversion from Parquet type "
                          "\"DOUBLE\" to HeavyDB type \"INTEGER\" is "
                          "not allowed. Please use an appropriate column type. Parquet "
                          "column: double, HeavyDB column: f, Parquet file: " +
                              getDataFilesPath() + +"example_2.parquet.");
}

TEST_F(SelectQueryTest, NoStatistics) {
  const auto query = getCreateForeignTableQuery(
      "(a BIGINT, b BIGINT, c TEXT, d DOUBLE)", {}, "no_stats", "parquet");
  sql(query);
  queryAndAssertException(
      default_select,
      "Statistics metadata is required for all row groups. Metadata is "
      "missing for row group index: 0, column index: 0, file path: " +
          getDataFilesPath() + "no_stats.parquet");
}

TEST_F(SelectQueryTest, EmptyNoStatistics) {
  const auto query = getCreateForeignTableQuery(
      "(a BIGINT, b BIGINT, c TEXT, d DOUBLE)", {}, "empty_no_stats", "parquet");
  sql(query);
  sqlAndCompareResult(default_select, {});
}

TEST_F(SelectQueryTest, EmptyRowGroup) {
  const auto query = getCreateForeignTableQuery(
      "(a BIGINT, b BIGINT, c TEXT, d DOUBLE)", {}, "empty_rowgroup", "parquet");
  sql(query);
  sqlAndCompareResult(default_select, {{1L, 3L, "5", 7.1}});
}

TEST_F(SelectQueryTest, RowGroupSizeLargerThanFragmentSize) {
  const auto query = getCreateForeignTableQuery("(a BIGINT, b BIGINT, c TEXT, d DOUBLE)",
                                                {{"fragment_size", "1"}},
                                                "row_group_size_2",
                                                "parquet");
  sql(query);
  queryAndAssertException(
      default_select,
      "Parquet file has a row group size that is larger than the fragment "
      "size. Please set the table fragment size to a number that is larger than the row "
      "group size. Row group index: 0, row group size: 2, fragment size: 1, file path: " +
          getDataFilesPath() + "row_group_size_2.parquet");
}

TEST_F(SelectQueryTest, DecimalIntEncoding) {
  const auto query = getCreateForeignTableQuery(
      "(decimal_int_32 DECIMAL(9, 5), decimal_int_64 DECIMAL(15, 10))",
      {},
      "decimal_int_encoding",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual({{100.1234, 100.1234}, {2.1234, 2.1234}, {100.1, 100.1}}, result);
}

TEST_F(SelectQueryTest, ByteArrayDecimalFilterAndSort) {
  const auto query = getCreateForeignTableQuery(
      "(dc DECIMAL(4, 2))", {{"fragment_size", "3"}}, "byte_array_decimal", "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " where dc > 25 ORDER BY dc;");
  assertResultSetEqual({{25.55}, {50.11}}, result);
}

/**
 * Test for both FSI and Import tables
 */
class FsiImportSelectTest : public SelectQueryTest {
 protected:
  void SetUp() override {
    wrapper_type_ = "csv";
    SelectQueryTest::SetUp();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sql("DROP TABLE IF EXISTS " + default_table_name + ";");
    SelectQueryTest::TearDown();
  }

  /* Create option string from key/value pairs */
  static std::string createOptionsString(
      const foreign_storage::OptionsMap& options = {}) {
    std::stringstream opt_ss;
    for (auto& [key, value] : options) {
      if (opt_ss.str().size() > 0) {
        opt_ss << ", ";
      }
      if (atoi(value.c_str())) {
        opt_ss << key << " = " << value << "";
      } else {
        opt_ss << key << " = '" << value << "'";
      }
    }
    return opt_ss.str();
  }

  /**
   * Returns a query to create an import table.
   */
  static std::string createImportTableQuery(
      const std::string& columns,
      const foreign_storage::OptionsMap& options = {},
      const std::string& table_name = default_table_name) {
    std::stringstream ss;
    ss << "CREATE TABLE " << table_name << " ";
    ss << columns;
    if (options.size() > 0) {
      ss << " WITH (" << createOptionsString(options) << ")";
    }
    ss << ";";
    return ss.str();
  }

  /**
   * Returns a query to copy into an import table.
   */
  static std::string sqlCopyFromQuery(
      const std::string& src_path,
      const foreign_storage::OptionsMap options = {},
      const std::string& table_name = default_table_name) {
    std::stringstream ss;
    ss << "COPY " << table_name << " ";
    ss << " FROM '" << src_path << "'";
    if (options.size() > 0) {
      ss << " WITH (" << createOptionsString(options) << ")";
    }
    ss << ";";
    return ss.str();
  }

  /**
   * Create FSI/Import table and import data from files
   */
  static void sqlCreateTable(const ImportFlag import,
                             const std::string& columns,
                             const std::string& file_name,
                             const std::string& data_wrapper_type,
                             const foreign_storage::OptionsMap& table_options = {},
                             const foreign_storage::OptionsMap& copy_options = {}) {
    if (import) {
      sql(createImportTableQuery(columns, table_options));
      std::string filename = getDataFilesPath() + file_name + "." + data_wrapper_type;
      sql(sqlCopyFromQuery(getDataFilesPath() + file_name + "." + data_wrapper_type,
                           copy_options));
    } else {
      sqlCreateForeignTable(columns, file_name, data_wrapper_type, table_options);
    }
  }

  // Return last row of data file
  std::string getLastRow(const std::string& filename) {
    std::ifstream source_file(getDataFilesPath() + filename + "." + wrapper_type_);
    std::string value;
    // Return last line
    while (source_file) {
      std::getline(source_file, value);
    }
    return value;
  }
};

class FsiImportDecimalTest : public FsiImportSelectTest,
                             public ::testing::WithParamInterface<ImportFlag> {
  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    std::string table_type = GetParam() ? "TABLE" : "FOREIGN TABLE";
    sql("DROP " + table_type + " IF EXISTS " + default_table_name + ";");
    SelectQueryTest::TearDown();
  }
};

TEST_P(FsiImportDecimalTest, LongStrTruncate) {
  sqlCreateTable(GetParam(), "(d DECIMAL(18,2))", "decimal_longstr", wrapper_type_, {});
  TQueryResult result;
  sql(result, default_select);
  assertResultSetEqual(
      {
          {float(0)},
          {-0.01},
          {-10.01},
          {10.01},
          {9999999999999999.99},   // Max supported value
          {-9999999999999999.99},  // Min supported value
          {9999999999999999.99},   // Max supported value with trailing digit rounded down
          {-9999999999999999.99}   // Min supported value with trailing digit rounded down
      },
      result);
}

TEST_P(FsiImportDecimalTest, OutOfRangeBeforeDot) {
  auto import_flag = GetParam();
  std::string file_name = "decimal_out_of_range";
  sqlCreateTable(import_flag, "(d DECIMAL(18,2))", file_name, wrapper_type_, {});
  if (import_flag) {
    TQueryResult result;
    sql(result, default_select);
    // Failure will result in empty table
    assertResultSetEqual({}, result);
  } else {
    queryAndAssertException(default_select,
                            "Parsing failure \""
                            "Got out of range error during conversion from string to "
                            "DECIMAL(18,2)\" in row \"" +
                                getLastRow(file_name) + "\" in file \"" +
                                getDataFilesPath() + file_name + ".csv\"");
  }
}

TEST_P(FsiImportDecimalTest, OutOfRangeMax) {
  auto import_flag = GetParam();
  std::string file_name = "decimal_out_of_range_max";
  sqlCreateTable(import_flag, "(d DECIMAL(18,2))", file_name, wrapper_type_, {});
  if (import_flag) {
    TQueryResult result;
    sql(result, default_select);
    // Failure will result in empty table
    assertResultSetEqual({}, result);
  } else {
    queryAndAssertException(
        default_select,
        "Parsing failure \"Decimal overflow: value is greater than 10^16 max "
        "1000000000000000000 value 1000000000000000000\" in row \"" +
            getLastRow(file_name) + "\" in file \"" + getDataFilesPath() + file_name +
            ".csv\"");
  }
}

TEST_P(FsiImportDecimalTest, OutOfRangeMaxRound) {
  auto import_flag = GetParam();
  std::string file_name = "decimal_out_of_range_max_round";
  sqlCreateTable(import_flag, "(d DECIMAL(18,2))", file_name, wrapper_type_, {});
  if (import_flag) {
    TQueryResult result;
    sql(result, default_select);
    // Failure will result in empty table
    assertResultSetEqual({}, result);
  } else {
    queryAndAssertException(
        default_select,
        "Parsing failure \"Decimal overflow: value is greater than 10^16 max "
        "1000000000000000000 value 1000000000000000000\" in row \"" +
            getLastRow(file_name) + "\" in file \"" + getDataFilesPath() + file_name +
            ".csv\"");
  }
}

TEST_P(FsiImportDecimalTest, OutOfRangeMin) {
  auto import_flag = GetParam();
  std::string file_name = "decimal_out_of_range_min";
  sqlCreateTable(import_flag, "(d DECIMAL(18,2))", file_name, wrapper_type_, {});
  if (import_flag) {
    TQueryResult result;
    sql(result, default_select);
    // Failure will result in empty table
    assertResultSetEqual({}, result);
  } else {
    queryAndAssertException(
        default_select,
        "Parsing failure \"Decimal overflow: value is less than -10^16 min "
        "-1000000000000000000 value -1000000000000000000\" in row \"" +
            getLastRow(file_name) + "\" in file \"" + getDataFilesPath() + file_name +
            ".csv\"");
  }
}

TEST_P(FsiImportDecimalTest, OutOfRangeMinRound) {
  auto import_flag = GetParam();
  std::string file_name = "decimal_out_of_range_min_round";
  sqlCreateTable(import_flag, "(d DECIMAL(18,2))", file_name, wrapper_type_, {});
  if (import_flag) {
    TQueryResult result;
    sql(result, default_select);
    // Failure will result in empty table
    assertResultSetEqual({}, result);
  } else {
    queryAndAssertException(
        default_select,
        "Parsing failure \"Decimal overflow: value is less than -10^16 min "
        "-1000000000000000000 value -1000000000000000000\" in row \"" +
            getLastRow(file_name) + "\" in file \"" + getDataFilesPath() + file_name +
            ".csv\"");
  }
}

TEST_P(FsiImportDecimalTest, ImportAcceptableRejectThreshold) {
  auto import_flag = GetParam();
  if (!import_flag) {
    GTEST_SKIP() << "FSI does not support max_reject";
  }
  std::string file_name = "decimal_survival";
  sqlCreateTable(import_flag, "(d DECIMAL(18,2))", file_name, wrapper_type_, {});
  TQueryResult result;
  sql(result, default_select);
  // Only rows within bounds end up being imported
  assertResultSetEqual({{100.00}, {0.00}, {-100.00}}, result);
}

TEST_P(FsiImportDecimalTest, ImportExceedRejectThreshold) {
  auto import_flag = GetParam();
  if (!import_flag) {
    GTEST_SKIP() << "FSI does not support max_reject";
  }
  std::string file_name = "decimal_survival";
  sqlCreateTable(import_flag,
                 "(d DECIMAL(18,2))",
                 file_name,
                 wrapper_type_,
                 {},
                 {{"max_reject", "3"}});
  TQueryResult result;
  sql(result, default_select);
  // max_reject exceed, import halted
  assertResultSetEqual({}, result);
}

INSTANTIATE_TEST_SUITE_P(FsiImportDecimalParamaterizedTest,
                         FsiImportDecimalTest,
                         ::testing::Values(True, False),
                         [](const auto& info) {
                           return ((info.param) ? "Import" : "FSI");
                         });

class CsvDelimiterTest : public SelectQueryTest {};

TEST_F(CsvDelimiterTest, CSVLineDelimNewline) {
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, i BIGINT, f DOUBLE)", {{"line_delimiter", "\\n"}}, "example_2", "csv");
  sql(query);
  queryAndAssertExample2Result();
}

TEST_F(CsvDelimiterTest, CSVDelimTab) {
  const auto query = getCreateForeignTableQuery("(t TEXT, i BIGINT, f DOUBLE)",
                                                {{"delimiter", "\\t"}},
                                                "example_2",
                                                "csv",
                                                0,
                                                "" + default_table_name + "",
                                                "tsv");
  sql(query);
  queryAndAssertExample2Result();
}

TEST_F(CsvDelimiterTest, CSVFieldDelim) {
  const auto query = getCreateForeignTableQuery("(t TEXT, i BIGINT, f DOUBLE)",
                                                {{"delimiter", "|"}},
                                                "example_2_field_delim",
                                                "csv");
  sql(query);
  queryAndAssertExample2Result();
}

TEST_F(CsvDelimiterTest, CSVLineDelim) {
  const auto query = getCreateForeignTableQuery("(t TEXT, i BIGINT, f DOUBLE)",
                                                {{"line_delimiter", "*"}},
                                                "example_2_line_delim",
                                                "csv");
  sql(query);
  queryAndAssertExample2Result();
}

TEST_F(CsvDelimiterTest, CSVQuote) {
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, i BIGINT, f DOUBLE)", {{"quote", "~"}}, "example_2_quote", "csv");
  sql(query);
  queryAndAssertExample2Result();
}

TEST_F(CsvDelimiterTest, CSVCarriageReturn) {
  const auto query = getCreateForeignTableQuery(
      "(t TEXT, i BIGINT, f DOUBLE)", {}, "example_2_crlf", "csv");
  sql(query);
  queryAndAssertExample2Result();
}

TEST_F(CsvDelimiterTest, CSVQuoteEscape) {
  const auto query = getCreateForeignTableQuery("(t TEXT, i BIGINT, f DOUBLE)",
                                                {{"quote", "a"}, {"escape", "$"}},
                                                "example_2_quote_escape",
                                                "csv");
  // 'a' used as quote, so "a" is a$aa in csv file
  sql(query);
  queryAndAssertExample2Result();
}

class RefreshForeignTableTest : public ForeignTableTest {
 protected:
  std::string table_1_filename = "refresh_tmp_1";
  std::string table_2_filename = "refresh_tmp_2";
  std::string table_1_name = default_table_name;
  std::string table_2_name = default_table_name + "_1";
  Catalog_Namespace::Catalog* cat;
  foreign_storage::ForeignStorageCache* cache;
  ChunkKey key_1, key_2;

  void SetUp() override {
    ForeignTableTest::SetUp();
    cat = &getCatalog();
    cache = cat->getDataMgr().getPersistentStorageMgr()->getDiskCache();
    cache->clear();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    bf::remove(getDataFilesPath() + table_1_filename + ".csv");
    bf::remove(getDataFilesPath() + table_2_filename + ".csv");
    sqlDropForeignTable(0, table_1_name);
    sqlDropForeignTable(0, table_2_name);
    ForeignTableTest::TearDown();
  }

  bool isChunkAndMetadataCached(const ChunkKey& chunk_key) {
    if (auto* cached = cache->getCachedChunkIfExists(chunk_key)) {
      cached->unPin();
      return cache->isMetadataCached(chunk_key);
    }
    return false;
  }
};

class RefreshTests : public ForeignTableTest, public TempDirManager {
 protected:
  FileExtType file_ext_;
  std::vector<std::string> tmp_file_names_;
  std::vector<std::string> table_names_;
  Catalog_Namespace::Catalog* cat_;
  foreign_storage::ForeignStorageCache* cache_ = nullptr;

  void SetUp() override {
    ForeignTableTest::SetUp();
    file_ext_ = wrapper_ext(wrapper_type_);
    cat_ = &getCatalog();
    cache_ = cat_->getDataMgr().getPersistentStorageMgr()->getDiskCache();
    cache_->clear();
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name + ";");
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    for (auto table_name : table_names_) {
      sqlDropForeignTable(0, table_name);
    }
    sqlDropForeignTable(0, default_table_name);
    ForeignTableTest::TearDown();
  }

  bool isChunkAndMetadataCached(const ChunkKey& chunk_key) {
    if (auto* cached = cache_->getCachedChunkIfExists(chunk_key)) {
      cached->unPin();
      return cache_->isMetadataCached(chunk_key);
    }
    return false;
  }

  void createFilesAndTables(const std::vector<std::string>& file_names,
                            const std::vector<NameTypePair>& column_pairs = {{"i",
                                                                              "BIGINT"}},
                            const foreign_storage::OptionsMap& table_options = {}) {
    for (size_t i = 0; i < file_names.size(); ++i) {
      tmp_file_names_.emplace_back(test_temp_dir + default_table_name +
                                   std::to_string(i) + file_ext_);
      table_names_.emplace_back(default_table_name + std::to_string(i));
      bf::copy_file(getDataFilesPath() + file_names[i] + file_ext_,
                    tmp_file_names_[i],
#if 107400 <= BOOST_VERSION
                    bf::copy_options::overwrite_existing
#else
                    bf::copy_option::overwrite_if_exists
#endif
      );
      sql("DROP FOREIGN TABLE IF EXISTS " + table_names_[i] + ";");
      sql(createForeignTableQuery(column_pairs,
                                  tmp_file_names_[i],
                                  wrapper_type_,
                                  table_options,
                                  table_names_[i]));
    }
  }

  void updateForeignSource(const std::vector<std::string>& file_names,
                           const std::vector<NameTypePair>& column_pairs = {{"i",
                                                                             "BIGINT"}},
                           const foreign_storage::OptionsMap& table_options = {}) {
    for (size_t i = 0; i < file_names.size(); ++i) {
      bf::copy_file(getDataFilesPath() + file_names[i] + file_ext_,
                    tmp_file_names_[i],
#if 107400 <= BOOST_VERSION
                    bf::copy_options::overwrite_existing
#else
                    bf::copy_option::overwrite_if_exists
#endif
      );
      if (is_odbc(wrapper_type_)) {
        // If we are in ODBC we need to recreate the ODBC table as well.
        createODBCSourceTable(
            table_names_[i], column_pairs, tmp_file_names_[i], wrapper_type_);
      }
    }
  }

  int64_t getCurrentTime() const {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
  }

  std::pair<int64_t, int64_t> getLastAndNextRefreshTimes(
      const std::string& table_name = "" + default_table_name + "") {
    auto table = getCatalog().getMetadataForTable(table_name, false);
    CHECK(table);
    const auto foreign_table = dynamic_cast<const foreign_storage::ForeignTable*>(table);
    CHECK(foreign_table);
    return {foreign_table->last_refresh_time, foreign_table->next_refresh_time};
  }

  void assertNullRefreshTime(int64_t refresh_time) {
    ASSERT_EQ(-1, refresh_time);
  }

  void assertRefreshTimeBetween(int64_t refresh_time,
                                int64_t start_time,
                                int64_t end_time) {
    ASSERT_GE(refresh_time, start_time);
    ASSERT_LE(refresh_time, end_time);
  }
};

TEST_F(RefreshTests, InvalidRefreshMode) {
  std::string filename = "archive_delete_file.zip";
  std::string query = "CREATE FOREIGN TABLE " + default_table_name + " (i INTEGER) "s +
                      "SERVER default_local_delimited WITH (file_path = '" +
                      getDataFilesPath() + "append_before/" + filename +
                      "', fragment_size = '1' " + ", REFRESH_UPDATE_TYPE = 'INVALID');";
  queryAndAssertException(query,
                          "Invalid value \"INVALID\" for REFRESH_UPDATE_TYPE option. "
                          "Value must be \"APPEND\" or \"ALL\".");
}

class AlteredSourceTest : public RefreshTests,
                          public ::testing::WithParamInterface<WrapperType> {
 public:
  static std::string getTestName(const ::testing::TestParamInfo<WrapperType>& info) {
    auto wrapper_type = info.param;
    std::stringstream ss;
    ss << "DataWrapper_" << wrapper_type;
    return ss.str();
  }

  void SetUp() override {
    wrapper_type_ = GetParam();
    if (wrapper_type_ == "csv" || wrapper_type_ == "parquet") {
      file_ext_ = wrapper_type_;
    } else {
      CHECK(wrapper_type_ == "regex_parser" || is_odbc(wrapper_type_));
      file_ext_ = "csv";
    }
    auto cat = &getCatalog();
    // store previous cache config
    stored_cache_config_ =
        cat->getDataMgr().getPersistentStorageMgr()->getDiskCacheConfig();
    // turn on cache for setup as required
    cat->getDataMgr().resetBufferMgrs(
        {cache_path_, File_Namespace::DiskCacheLevel::fsi}, 0, getSystemParameters());
    RefreshTests::SetUp();
    // turn off cache for test
    cat->getDataMgr().resetBufferMgrs(
        {cache_path_, File_Namespace::DiskCacheLevel::none}, 0, getSystemParameters());
  }

  void TearDown() override {
    RefreshTests::TearDown();
    auto cat = &getCatalog();
    cat->getDataMgr().resetBufferMgrs(stored_cache_config_, 0, getSystemParameters());
  }

 protected:
  inline static std::string cache_path_ =
      to_string(BASE_PATH) + "/" + shared::kDefaultDiskCacheDirName;

  File_Namespace::DiskCacheConfig stored_cache_config_;
};

TEST_P(AlteredSourceTest, FragmentRemoved) {
  createFilesAndTables({"1"});
  sqlAndCompareResult("SELECT COUNT(i) FROM " + default_table_name + "0", {{i(1)}});
  sql("ALTER SYSTEM CLEAR CPU MEMORY");
  sql("ALTER SYSTEM CLEAR GPU MEMORY");
  updateForeignSource({"empty"});

  std::string expected_exception;

  if (wrapper_type_ == "csv" || wrapper_type_ == "regex_parser") {
    expected_exception =
        "Unexpected number of bytes while loading from foreign data source: expected "
        "2 , obtained 1 bytes. Please use the \"REFRESH FOREIGN TABLES\" command on "
        "the foreign table if data source has been updated. Foreign table: "
        "test_foreign_table0";
  } else if (wrapper_type_ == "parquet") {
    expected_exception =
        "Unable to read from foreign data source, possible cause is an unexpected "
        "change of source. Please use the \"REFRESH FOREIGN TABLES\" command on the "
        "foreign table if data source has been updated. Foreign table: "
        "test_foreign_table0";
  } else if (is_odbc(wrapper_type_)) {
    expected_exception =
        "Unexpected number of records while loading from foreign data source: "
        "expected 1 , obtained 0 records. Please use the \"REFRESH FOREIGN TABLES\" "
        "command on the foreign table if data source has been updated. Foreign table: "
        "test_foreign_table0";
  } else {
    UNREACHABLE() << "unexpected case in test";
  }
  queryAndAssertException("SELECT COUNT(i) FROM " + default_table_name + "0",
                          expected_exception);
}

INSTANTIATE_TEST_SUITE_P(FragmentRemovedForDataWrapper,
                         AlteredSourceTest,
                         testing::Values("csv", "regex_parser", "parquet", "postgres"),
                         AlteredSourceTest::getTestName);

class CorruptedRefreshTest : public RefreshTests {};

TEST_F(CorruptedRefreshTest, Parquet) {
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (f32 FLOAT, f64 FLOAT) server default_local_parquet WITH "
      "(REFRESH_TIMING_TYPE='MANUAL', REFRESH_UPDATE_TYPE= 'APPEND', FILE_PATH='" +
      test_temp_dir + "', REGEX_PATH_FILTER='.*.parquet', FRAGMENT_SIZE=1);");

  make_parquet_file(test_temp_dir + "/temp1.parquet",
                    {parquet::Type::DOUBLE, parquet::Type::DOUBLE},
                    {{"1", "2"}});

  // Multiple files need to be read before refresh so that the append refresh assumes it
  // should not re-read old files.
  std::filesystem::copy(test_temp_dir + "/temp1.parquet",
                        test_temp_dir + "/temp2.parquet");

  sql("select * from " + default_table_name);

  // New file has a schema mismatch.
  make_parquet_file(test_temp_dir + "/temp3.parquet",
                    {parquet::Type::DOUBLE, parquet::Type::FLOAT},
                    {{"1", "2"}});

  queryAndAssertException("REFRESH FOREIGN TABLES " + default_table_name,
                          parquet_schema_mismatch_error(test_temp_dir + "temp3.parquet",
                                                        test_temp_dir + "temp1.parquet"));
  queryAndAssertException("select * from " + default_table_name,
                          parquet_schema_mismatch_error(test_temp_dir + "temp3.parquet",
                                                        test_temp_dir + "temp1.parquet"));
}

TEST_F(CorruptedRefreshTest, ParquetRecover) {
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (f32 FLOAT, f64 FLOAT) server default_local_parquet WITH "
      "(REFRESH_TIMING_TYPE='MANUAL', REFRESH_UPDATE_TYPE='APPEND', FILE_PATH='" +
      test_temp_dir + "', REGEX_PATH_FILTER='.*.parquet', FRAGMENT_SIZE=1);");

  make_parquet_file(test_temp_dir + "/temp1.parquet",
                    {parquet::Type::DOUBLE, parquet::Type::DOUBLE},
                    {{"1", "2"}});

  // Multiple files need to be read before refresh so that the append refresh assumes it
  // should not re-read old files.
  std::filesystem::copy(test_temp_dir + "/temp1.parquet",
                        test_temp_dir + "/temp2.parquet");

  sql("select * from " + default_table_name);

  // New file has a schema mismatch.
  make_parquet_file(test_temp_dir + "/temp3.parquet",
                    {parquet::Type::DOUBLE, parquet::Type::FLOAT},
                    {{"1", "2"}});

  auto cat = &getCatalog();
  const auto td = cat->getMetadataForTable(default_table_name, false);
  cat->removeFragmenterForTable(td->tableId);
  cat->getDataMgr().resetBufferMgrs(
      {to_string(BASE_PATH) + "/" + shared::kDefaultDiskCacheDirName,
       File_Namespace::DiskCacheLevel::fsi},
      0,
      getSystemParameters());
  ChunkKey table_key{cat->getDatabaseId(), td->tableId, 1, 1};
  cat->getDataMgr().deleteChunksWithPrefix(table_key, MemoryLevel::CPU_LEVEL);
  cat->getDataMgr().deleteChunksWithPrefix(table_key, MemoryLevel::GPU_LEVEL);

  queryAndAssertException("REFRESH FOREIGN TABLES " + default_table_name,
                          parquet_schema_mismatch_error(test_temp_dir + "temp3.parquet",
                                                        test_temp_dir + "temp2.parquet"));
  queryAndAssertException("select * from " + default_table_name,
                          parquet_schema_mismatch_error(test_temp_dir + "temp3.parquet",
                                                        test_temp_dir + "temp1.parquet"));
}

class RefreshMetadataTypeTest : public SelectQueryTest {};
TEST_F(RefreshMetadataTypeTest, ScalarTypes) {
  const auto query = getCreateForeignTableQuery(
      "(b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, "
      "dc DECIMAL(10, 5), tm TIME, tp TIMESTAMP, d DATE, txt TEXT, "
      "txt_2 TEXT ENCODING NONE)",
      {},
      "scalar_types",
      "csv",
      0,
      default_table_name,
      "csv");
  sql(query);
  sql(default_select);
  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  sql(default_select);
}

TEST_F(RefreshMetadataTypeTest, ArrayTypes) {
  const auto query = getCreateForeignTableQuery(
      "(index int, b BOOLEAN[], t TINYINT[], s SMALLINT[], i INTEGER[], bi BIGINT[], f "
      "FLOAT[], "
      "tm "
      "TIME[], tp TIMESTAMP[], "
      "d DATE[], txt TEXT[], fixedpoint DECIMAL(10,5)[])",
      {},
      "array_types",
      "csv",
      0,
      default_table_name,
      "csv");
  sql(query);
  sql(default_select);
  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  sql(default_select);
}

TEST_F(RefreshMetadataTypeTest, GeoTypes) {
  const auto query = getCreateForeignTableQuery(
      "(index int, p POINT, mp MULTIPOINT, l LINESTRING, ml MULTILINESTRING, "
      "poly POLYGON, multipoly MULTIPOLYGON)",
      {},
      "geo_types_valid",
      "csv",
      0,
      default_table_name,
      "csv");
  sql(query);
  sql(default_select);
  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  sql(default_select);
}

class RefreshParamTests : public RefreshTests,
                          public ::testing::WithParamInterface<WrapperType> {
 protected:
  void SetUp() override {
    wrapper_type_ = GetParam();
    RefreshTests::SetUp();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    RefreshTests::TearDown();
  }

  void assertExpectedCacheStatePostScan(ChunkKey& chunk_key) {
    bool cache_on_scan = (wrapper_type_ == "csv" || is_regex(wrapper_type_));
    if (cache_on_scan) {
      auto* cached = cache_->getCachedChunkIfExists(chunk_key);
      ASSERT_NE(cached, nullptr);
      cached->unPin();
    } else {
      ASSERT_EQ(cache_->getCachedChunkIfExists(chunk_key), nullptr);
    }
  }

  std::string getSelect(const std::string& table_name,
                        const std::string& col_name) const {
    return "SELECT * FROM " + table_name + " ORDER BY " + col_name + ";";
  }
};

INSTANTIATE_TEST_SUITE_P(RefreshParamTestsParameterizedTests,
                         RefreshParamTests,
                         ::testing::ValuesIn(local_wrappers),
                         [](const auto& info) { return info.param; });

TEST_P(RefreshParamTests, SingleTable) {
  // Create initial files and tables
  createFilesAndTables({"0"});

  // Read from table to populate cache.
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(0)}});
  ChunkKey orig_key = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  updateForeignSource({"1"});

  // Confirm changing file hasn't changed cached results
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(0)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");

  // Compare new results
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1)}});
}

TEST_P(RefreshParamTests, FragmentSkip) {
#ifdef EE_FSI_ODBC
  if (wrapper_type_ == "postgres") {
    GTEST_SKIP() << "Metadata scan queries on postgres dsn don't work when using an "
                    "order by clause.";
  }

  g_enable_odbc_stats_scan = true;
  ScopeGuard restore = [&]() { g_enable_odbc_stats_scan = false; };
#endif
  // Create initial files and tables
  createFilesAndTables({"0", "1"});

  // Read from table to populate cache.
  sqlAndCompareResult("SELECT * FROM " + table_names_[0] + " WHERE i >= 3;", {});
  ChunkKey orig_key0 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  assertExpectedCacheStatePostScan(orig_key0);
  ASSERT_TRUE(cache_->isMetadataCached(orig_key0));

  sqlAndCompareResult("SELECT * FROM " + table_names_[1] + " WHERE i >= 3;", {});
  ChunkKey orig_key1 = getChunkKeyFromTable(*cat_, table_names_[1], {1, 0});
  assertExpectedCacheStatePostScan(orig_key1);
  ASSERT_TRUE(cache_->isMetadataCached(orig_key1));

  updateForeignSource({"2", "3"});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult("SELECT * FROM " + table_names_[0] + " WHERE i >= 3;", {});
  assertExpectedCacheStatePostScan(orig_key0);
  ASSERT_TRUE(cache_->isMetadataCached(orig_key0));

  sqlAndCompareResult("SELECT * FROM " + table_names_[1] + " WHERE i >= 3;", {});
  assertExpectedCacheStatePostScan(orig_key1);
  ASSERT_TRUE(cache_->isMetadataCached(orig_key1));

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ", " + table_names_[1] + ";");

  // Compare new results
  assertExpectedCacheStatePostScan(orig_key0);
  ASSERT_TRUE(cache_->isMetadataCached(orig_key0));
  assertExpectedCacheStatePostScan(orig_key1);
  ASSERT_TRUE(cache_->isMetadataCached(orig_key1));
  sqlAndCompareResult("SELECT * FROM " + table_names_[0] + " WHERE i >= 3;", {});
  sqlAndCompareResult("SELECT * FROM " + table_names_[1] + " WHERE i >= 3;", {{i(3)}});
  assertExpectedCacheStatePostScan(orig_key0);
  ASSERT_TRUE(cache_->isMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));
}

TEST_P(RefreshParamTests, TwoTable) {
  // Create initial files and tables
  createFilesAndTables({"0", "1"});

  // Read from table to populate cache.
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(0)}});
  ChunkKey orig_key0 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));

  sqlAndCompareResult(getSelect(table_names_[1], "i"), {{i(1)}});
  ChunkKey orig_key1 = getChunkKeyFromTable(*cat_, table_names_[1], {1, 0});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));

  updateForeignSource({"2", "3"});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(0)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));

  sqlAndCompareResult(getSelect(table_names_[1], "i"), {{i(1)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ", " + table_names_[1] + ";");

  // Compare new results
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(2)}});
  sqlAndCompareResult(getSelect(table_names_[1], "i"), {{i(3)}});
}

TEST_P(RefreshParamTests, EvictTrue) {
  // Create initial files and tables
  createFilesAndTables({"0"});

  // Read from table to populate cache.
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(0)}});
  ChunkKey orig_key = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  updateForeignSource({"1"});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(0)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  // Refresh command
  auto start_time = getCurrentTime();
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + " WITH (evict = true);");
  auto end_time = getCurrentTime();

  // Compare new results
  ASSERT_EQ(cache_->getCachedChunkIfExists(orig_key), nullptr);
  ASSERT_FALSE(cache_->isMetadataCached(orig_key));
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1)}});

  auto [last_refresh_time, next_refresh_time] =
      getLastAndNextRefreshTimes(table_names_[0]);
  assertRefreshTimeBetween(last_refresh_time, start_time, end_time);
  assertNullRefreshTime(next_refresh_time);
}

TEST_P(RefreshParamTests, TwoColumn) {
  // Create initial files and tables
  createFilesAndTables({"two_col_1_2"}, {{"i", "BIGINT"}, {"i2", "BIGINT"}});

  // Read from table to populate cache.
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1), i(2)}});
  ChunkKey orig_key0 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ChunkKey orig_key1 = getChunkKeyFromTable(*cat_, table_names_[0], {2, 0});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));

  updateForeignSource({"two_col_3_4"}, {{"i", "BIGINT"}, {"i2", "BIGINT"}});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1), i(2)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");

  // Compare new results
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(3), i(4)}});
}

TEST_P(RefreshParamTests, ChangeSchema) {
  // Create initial files and tables
  createFilesAndTables({"1"});

  // Read from table to populate cache.
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1)}});
  ChunkKey orig_key = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  updateForeignSource({"two_col_3_4"}, {{"i", "BIGINT"}, {"i2", "BIGINT"}});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  // Refresh command
  if (is_odbc(wrapper_type_)) {
    // ODBC can handle this case fine, since it can select individual columns.
    sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");
  } else if (is_regex(wrapper_type_)) {
    // When the file changes in a way that results in a regex mismatch, the regex parser
    // wrapper should return rows with all null values.
    sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");
    sqlAndCompareResult("SELECT * FROM " + table_names_[0] + ";", {{NULL_BIGINT}});
  } else {
    try {
      sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");
      FAIL() << "An exception should have been thrown";
    } catch (const std::exception& e) {
      ASSERT_NE(strstr(e.what(), "Mismatched number of logical columns"), nullptr);
    }
  }
}

TEST_P(RefreshParamTests, AddFrags) {
  // Create initial files and tables
  createFilesAndTables({"two_row_1_2"}, {{"i", "BIGINT"}}, {{"fragment_size", "1"}});

  // Read from table to populate cache.
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1)}, {i(2)}});
  ChunkKey orig_key0 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ChunkKey orig_key1 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 1});
  ChunkKey orig_key2 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 2});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));

  updateForeignSource({"three_row_3_4_5"}, {{"i", "BIGINT"}}, {{"fragment_size", "1"}});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1)}, {i(2)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");

  // Compare new results
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));
  assertExpectedCacheStatePostScan(orig_key2);
  ASSERT_TRUE(cache_->isMetadataCached(orig_key2));
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(3)}, {i(4)}, {i(5)}});
}

TEST_P(RefreshParamTests, SubFrags) {
  // Create initial files and tables
  createFilesAndTables({"three_row_3_4_5"}, {{"i", "BIGINT"}}, {{"fragment_size", "1"}});

  // Read from table to populate cache.
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(3)}, {i(4)}, {i(5)}});
  ChunkKey orig_key0 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ChunkKey orig_key1 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 1});
  ChunkKey orig_key2 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 2});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key2));

  updateForeignSource({"two_row_1_2"}, {{"i", "BIGINT"}}, {{"fragment_size", "1"}});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(3)}, {i(4)}, {i(5)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key2));

  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");

  // Compare new results
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));
  ASSERT_EQ(cache_->getCachedChunkIfExists(orig_key2), nullptr);
  ASSERT_FALSE(cache_->isMetadataCached(orig_key2));
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1)}, {i(2)}});
}

TEST_P(RefreshParamTests, TwoFrags) {
  // Create initial files and tables
  createFilesAndTables({"two_row_1_2"}, {{"i", "BIGINT"}}, {{"fragment_size", "1"}});

  // Read from table to populate cache.
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1)}, {i(2)}});
  ChunkKey orig_key0 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ChunkKey orig_key1 = getChunkKeyFromTable(*cat_, table_names_[0], {1, 1});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));

  updateForeignSource({"two_row_3_4"}, {{"i", "BIGINT"}}, {{"fragment_size", "1"}});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(1)}, {i(2)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");

  // Compare new results
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key0));
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key1));
  sqlAndCompareResult(getSelect(table_names_[0], "i"), {{i(3)}, {i(4)}});
}

TEST_P(RefreshParamTests, String) {
  createFilesAndTables({"a"}, {{"t", "TEXT"}});

  // Read from table to populate cache.
  sqlAndCompareResult(getSelect(table_names_[0], "t"), {{"a"}});
  ChunkKey orig_key = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  updateForeignSource({"b"}, {{"t", "TEXT"}});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult(getSelect(table_names_[0], "t"), {{"a"}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");

  // Compare new results
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));
  sqlAndCompareResult(getSelect(table_names_[0], "t"), {{"b"}});
}

TEST_P(RefreshParamTests, BulkMissingRows) {
  createFilesAndTables({"three_row_3_4_5"}, {{"i", "BIGINT"}});

  sqlAndCompareResult("SELECT * FROM "s + table_names_[0] + " ORDER BY i;",
                      {{i(3)}, {i(4)}, {i(5)}});
  updateForeignSource({"two_row_1_2"}, {{"i", "BIGINT"}});
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");
  sqlAndCompareResult("SELECT * FROM "s + table_names_[0] + " ORDER BY i;",
                      {{i(1)}, {i(2)}});
}

class RefreshDeviceTests : public RefreshTests,
                           public ::testing::WithParamInterface<TExecuteMode::type> {};

INSTANTIATE_TEST_SUITE_P(RefreshDeviceTestsParameterizedTests,
                         RefreshDeviceTests,
                         ::testing::Values(TExecuteMode::CPU, TExecuteMode::GPU),
                         [](const auto& info) {
                           return ((info.param == TExecuteMode::GPU) ? "GPU" : "CPU");
                         });

TEST_P(RefreshDeviceTests, Device) {
  if (!setExecuteMode(GetParam())) {
    return;
  }
  // Create initial files and tables
  createFilesAndTables({"0"});

  // Read from table to populate cache.
  sqlAndCompareResult("SELECT * FROM " + table_names_[0] + ";", {{i(0)}});
  ChunkKey orig_key = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  // Change underlying file
  updateForeignSource({"1"});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult("SELECT * FROM " + table_names_[0] + ";", {{i(0)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + ";");

  // Compare new results
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));
  sqlAndCompareResult("SELECT * FROM " + table_names_[0] + ";", {{i(1)}});
}

class RefreshSyntaxTests : public RefreshTests,
                           public ::testing::WithParamInterface<EvictCacheString> {};

INSTANTIATE_TEST_SUITE_P(RefreshSyntaxTestsParameterizedTests,
                         RefreshSyntaxTests,
                         ::testing::Values(" WITH (evict = false)",
                                           " WITH (EVICT = FALSE)"));

TEST_P(RefreshSyntaxTests, EvictFalse) {
  // Create initial files and tables
  createFilesAndTables({"0"});

  // Read from table to populate cache.
  sqlAndCompareResult("SELECT * FROM " + table_names_[0] + ";", {{i(0)}});
  ChunkKey orig_key = getChunkKeyFromTable(*cat_, table_names_[0], {1, 0});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  // Change underlying file
  updateForeignSource({"1"});

  // Confirm chaning file hasn't changed cached results
  sqlAndCompareResult("SELECT * FROM " + table_names_[0] + ";", {{i(0)}});
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));

  // Refresh command
  auto start_time = getCurrentTime();
  sql("REFRESH FOREIGN TABLES " + table_names_[0] + GetParam() + ";");
  auto end_time = getCurrentTime();

  // Compare new results
  ASSERT_TRUE(isChunkAndMetadataCached(orig_key));
  sqlAndCompareResult("SELECT * FROM " + table_names_[0] + ";", {{i(1)}});

  auto [last_refresh_time, next_refresh_time] =
      getLastAndNextRefreshTimes(table_names_[0]);
  assertRefreshTimeBetween(last_refresh_time, start_time, end_time);
  assertNullRefreshTime(next_refresh_time);
}

class RefreshSyntaxErrorTests : public RefreshTests {};

TEST_F(RefreshSyntaxErrorTests, InvalidEvictValue) {
  createFilesAndTables({"0"});
  std::string query{"REFRESH FOREIGN TABLES " + table_names_[0] +
                    " WITH (evict = 'invalid');"};
  queryAndAssertException(query,
                          "Invalid value \"invalid\" provided for EVICT "
                          "option. Value must be either \"true\" or \"false\".");
}

TEST_F(RefreshSyntaxErrorTests, InvalidOption) {
  createFilesAndTables({"0"});
  std::string query{"REFRESH FOREIGN TABLES " + table_names_[0] +
                    " WITH (invalid_key = false);"};
  queryAndAssertException(query,
                          "Invalid option \"INVALID_KEY\" provided for "
                          "refresh command. Only \"EVICT\" option is supported.");
}

class AppendRefreshTestCSV : public RecoverCacheQueryTest, public TempDirManager {
 protected:
  void SetUp() override {
    RecoverCacheQueryTest::SetUp();
    sqlDropForeignTable(0, default_table_name);
    recursive_copy(getDataFilesPath() + "append_before", test_temp_dir);
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sqlDropForeignTable(0, default_table_name);
    RecoverCacheQueryTest::TearDown();
  }
};

TEST_F(AppendRefreshTestCSV, MissingFileArchive) {
  int fragment_size = 1;
  std::string filename = "archive_delete_file.zip";

  std::string query = "CREATE FOREIGN TABLE " + default_table_name + " (i INTEGER) "s +
                      "SERVER default_local_delimited WITH (file_path = '" +
                      test_temp_dir + filename + "', fragment_size = '" +
                      std::to_string(fragment_size) +
                      "', REFRESH_UPDATE_TYPE = 'APPEND');";
  sql(query);

  std::string select = "SELECT * FROM "s + default_table_name + " ORDER BY i;";
  // Read from table
  sqlAndCompareResult(select, {{i(1)}, {i(2)}});

  // Modify files
  bf::remove_all(test_temp_dir);
  recursive_copy(getDataFilesPath() + "append_after", test_temp_dir);

  // Refresh command
  queryAndAssertException(
      "REFRESH FOREIGN TABLES " + default_table_name + ";",
      "Foreign table refreshed with APPEND mode missing archive entry "
      "\"single_file_delete_rows.csv\" from file \"archive_delete_file.zip\".");
}

class AppendRefreshBase : public RecoverCacheQueryTest, public TempDirManager {
 protected:
  const std::string table_name_ = "refresh_tmp";

  std::string file_name_;
  int32_t fragment_size_{1};
  bool recover_cache_{false};
  bool is_evict_{false};

  void SetUp() override {
    RecoverCacheQueryTest::SetUp();
    sqlDropForeignTable(0, table_name_);
    recursive_copy(getDataFilesPath() + "append_before", test_temp_dir);
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sqlDropForeignTable(0, table_name_);
    RecoverCacheQueryTest::TearDown();
  }

  std::string evictString() {
    return (is_evict_) ? " WITH (evict = true)" : " WITH (evict = false)";
  }

  void overwriteSourceDir(const std::vector<ColumnPair>& column_pairs) {
    overwriteTempDir(getDataFilesPath() + "append_after");
    if (is_odbc(wrapper_type_)) {
      createODBCSourceTable(
          table_name_, column_pairs, test_temp_dir + file_name_, wrapper_type_);
    }
  }

  void renameSourceDir(const std::string& new_dir_name) {
    auto current_dir_path = boost::filesystem::path(test_temp_dir) / file_name_;
    if (boost::filesystem::exists(current_dir_path)) {
      boost::filesystem::remove_all(current_dir_path);
    }
    auto new_dir_path = boost::filesystem::path(test_temp_dir) / new_dir_name;
    ASSERT_TRUE(boost::filesystem::exists(new_dir_path));
    boost::filesystem::rename(new_dir_path, current_dir_path);
  }

  void renameToEmptyDir() {
    auto current_dir_path = boost::filesystem::path(test_temp_dir) / file_name_;
    if (boost::filesystem::exists(current_dir_path)) {
      boost::filesystem::remove_all(current_dir_path);
    }
    auto empty_dir_path = boost::filesystem::path(test_temp_dir) / "empty_dir";
    boost::filesystem::create_directory(empty_dir_path);
    boost::filesystem::rename(empty_dir_path, current_dir_path);
  }

  void recoverCacheIfSpecified() {
    if (recover_cache_) {
      resetPersistentStorageMgr({cache_path_, File_Namespace::DiskCacheLevel::fsi});
    }
  }

  static std::vector<std::vector<int32_t>> createSubKeys(size_t num_chunks) {
    std::vector<std::vector<int32_t>> chunk_subkeys;
    for (int32_t i = 0; i < static_cast<int>(num_chunks); ++i) {
      chunk_subkeys.push_back({1, i});
    }
    return chunk_subkeys;
  }
};

class FragmentSizesAppendRefreshTest
    : public AppendRefreshBase,
      public ::testing::WithParamInterface<
          std::tuple<FragmentSizeType, WrapperType, FileNameType, RecoverCacheFlag>> {
 public:
  static std::string getTestName(
      const ::testing::TestParamInfo<
          std::tuple<FragmentSizeType, WrapperType, FileNameType, RecoverCacheFlag>>&
          info) {
    auto [fragment_size, wrapper_type, file_name, recover_cache] = info.param;
    std::replace(file_name.begin(), file_name.end(), '.', '_');
    std::stringstream ss;
    ss << "FragmentSize_" << fragment_size << "_DataWrapper_" << wrapper_type
       << "_FileName" << file_name << (recover_cache ? "_RecoverCache" : "");
    return ss.str();
  }

 protected:
  void SetUp() override {
    std::tie(fragment_size_, wrapper_type_, file_name_, recover_cache_) = GetParam();
    AppendRefreshBase::SetUp();
  }

  void sqlCreateTestTable() {
    sql(createForeignTableQuery({{"i", "BIGINT"}},
                                test_temp_dir + file_name_,
                                wrapper_type_,
                                {{"FRAGMENT_SIZE", std::to_string(fragment_size_)},
                                 {"REFRESH_UPDATE_TYPE", "APPEND"}},
                                table_name_,
                                {},
                                0));
  }
};

/*
 * It would be too runtime intensive to run all combinations of frag sizes and refresh
 * options without much additional coverage, so we only re-test the recovery with single
 * row fragments.
 */
INSTANTIATE_TEST_SUITE_P(AppendParamaterizedTestsCsv,
                         FragmentSizesAppendRefreshTest,
                         testing::Combine(testing::Values(1, 4, 3200000),
                                          testing::Values("csv"),
                                          testing::Values("single_file.csv",
                                                          "single_file.zip",
                                                          "csv_dir_file",
                                                          "csv_dir_file_multi",
                                                          "dir_file_multi.zip"),
                                          testing::Values(false)),
                         FragmentSizesAppendRefreshTest::getTestName);
INSTANTIATE_TEST_SUITE_P(AppendParamaterizedTestsCsvRecover,
                         FragmentSizesAppendRefreshTest,
                         testing::Combine(testing::Values(1),
                                          testing::Values("csv"),
                                          testing::Values("single_file.csv",
                                                          "single_file.zip",
                                                          "csv_dir_file",
                                                          "csv_dir_file_multi",
                                                          "dir_file_multi.zip"),
                                          testing::Values(true)),
                         FragmentSizesAppendRefreshTest::getTestName);

INSTANTIATE_TEST_SUITE_P(AppendParamaterizedTestsParquet,
                         FragmentSizesAppendRefreshTest,
                         testing::Combine(testing::Values(1, 4, 3200000),
                                          testing::Values("parquet"),
                                          testing::Values("single_file.parquet",
                                                          "parquet_dir_file",
                                                          "parquet_dir_file_multi"),
                                          testing::Values(false)),
                         FragmentSizesAppendRefreshTest::getTestName);
INSTANTIATE_TEST_SUITE_P(AppendParamaterizedTestsParquetRecover,
                         FragmentSizesAppendRefreshTest,
                         testing::Combine(testing::Values(1),
                                          testing::Values("parquet"),
                                          testing::Values("single_file.parquet",
                                                          "parquet_dir_file",
                                                          "parquet_dir_file_multi"),
                                          testing::Values(true)),
                         FragmentSizesAppendRefreshTest::getTestName);

INSTANTIATE_TEST_SUITE_P(AppendParamaterizedTestsRegexParser,
                         FragmentSizesAppendRefreshTest,
                         testing::Combine(testing::Values(1, 4, 3200000),
                                          testing::Values("regex_parser"),
                                          testing::Values("single_file.csv",
                                                          "single_file.zip",
                                                          "csv_dir_file",
                                                          "csv_dir_file_multi",
                                                          "dir_file_multi.zip"),
                                          testing::Values(false)),
                         FragmentSizesAppendRefreshTest::getTestName);
INSTANTIATE_TEST_SUITE_P(AppendParamaterizedTestsRegexParserRecover,
                         FragmentSizesAppendRefreshTest,
                         testing::Combine(testing::Values(1),
                                          testing::Values("regex_parser"),
                                          testing::Values("single_file.csv",
                                                          "single_file.zip",
                                                          "csv_dir_file",
                                                          "csv_dir_file_multi",
                                                          "dir_file_multi.zip"),
                                          testing::Values(true)),
                         FragmentSizesAppendRefreshTest::getTestName);

INSTANTIATE_TEST_SUITE_P(AppendParamaterizedTestsOdbc,
                         FragmentSizesAppendRefreshTest,
                         testing::Combine(testing::Values(1, 4, 3200000),
                                          testing::Values("postgres", "sqlite"),
                                          testing::Values("single_file.csv"),
                                          testing::Values(false)),
                         FragmentSizesAppendRefreshTest::getTestName);
INSTANTIATE_TEST_SUITE_P(AppendParamaterizedTestsOdbcRecover,
                         FragmentSizesAppendRefreshTest,
                         testing::Combine(testing::Values(1),
                                          testing::Values("postgres", "sqlite"),
                                          testing::Values("single_file.csv"),
                                          testing::Values(true)),
                         FragmentSizesAppendRefreshTest::getTestName);

TEST_P(FragmentSizesAppendRefreshTest, AppendFrags) {
  std::string count_query = "SELECT COUNT(*) FROM "s + table_name_ + ";";
  std::string select_query = "SELECT * FROM "s + table_name_ + " ORDER BY i;";

  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});

  // Overwrite source dir with append_after data and update odbc source table (if
  // necessary).
  overwriteSourceDir({{"i", "BIGINT"}});

  recoverCacheIfSpecified();

  size_t original_chunks = std::ceil(double(2) / fragment_size_);
  size_t final_chunks = std::ceil(double(5) / fragment_size_);
  auto cat = &getCatalog();

  // cache contains all original chunks
  ASSERT_TRUE(
      does_cache_contain_chunks(cat, table_name_, createSubKeys(original_chunks)));
  sqlAndCompareResult(count_query, {{i(2)}});
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");

  // Check count to ensure metadata is updated
  sqlAndCompareResult(count_query, {{i(5)}});
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}, {i(5)}});

  ASSERT_EQ(recover_cache_, isTableDatawrapperRestored(table_name_));

  // cache contains all original+new chunks
  ASSERT_TRUE(does_cache_contain_chunks(cat, table_name_, createSubKeys(final_chunks)));
}

// Test that string dictionaries are populated correctly after an append
class StringDictAppendTest
    : public AppendRefreshBase,
      public ::testing::WithParamInterface<std::tuple<FragmentSizeType,
                                                      WrapperType,
                                                      FileNameType,
                                                      RecoverCacheFlag,
                                                      EvictCacheFlag>> {
 public:
  static std::string getTestName(
      const ::testing::TestParamInfo<std::tuple<FragmentSizeType,
                                                WrapperType,
                                                FileNameType,
                                                RecoverCacheFlag,
                                                EvictCacheFlag>>& info) {
    auto [fragment_size, wrapper_type, file_name, recover_cache, is_evict] = info.param;
    std::stringstream ss;
    ss << "Fragment_Size_" << fragment_size << "_Data_Wrapper_" << wrapper_type
       << ((is_evict) ? "_evict" : "");
    return ss.str();
  }

 protected:
  const std::string table_name2_ = "refresh_tmp2";

  void SetUp() override {
    std::tie(fragment_size_, wrapper_type_, file_name_, recover_cache_, is_evict_) =
        GetParam();
    AppendRefreshBase::SetUp();
    sqlDropForeignTable(0, table_name2_);
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sqlDropForeignTable(0, table_name2_);
    AppendRefreshBase::TearDown();
  }

  void sqlCreateTestTable(const std::string& custom_table_name) {
    sql(createForeignTableQuery({{"txt", "TEXT"}},
                                test_temp_dir + file_name_,
                                wrapper_type_,
                                {{"FRAGMENT_SIZE", std::to_string(fragment_size_)},
                                 {"REFRESH_UPDATE_TYPE", "APPEND"}},
                                custom_table_name,
                                {},
                                0));
  }
};

INSTANTIATE_TEST_SUITE_P(StringDictAppendParamaterizedTestsCsv,
                         StringDictAppendTest,
                         testing::Combine(testing::Values(2, 5, 3200000),
                                          testing::Values("csv"),
                                          testing::Values("csv_string_dir"),
                                          testing::Values(false),
                                          testing::Values(true, false)),
                         StringDictAppendTest::getTestName);

INSTANTIATE_TEST_SUITE_P(StringDictAppendParamaterizedTestsParquet,
                         StringDictAppendTest,
                         testing::Combine(testing::Values(2, 5, 3200000),
                                          testing::Values("parquet"),
                                          testing::Values("parquet_string_dir"),
                                          testing::Values(false),
                                          testing::Values(true, false)),
                         StringDictAppendTest::getTestName);

INSTANTIATE_TEST_SUITE_P(StringDictAppendParamaterizedTestsRegexParser,
                         StringDictAppendTest,
                         testing::Combine(testing::Values(2, 5, 3200000),
                                          testing::Values("regex_parser"),
                                          testing::Values("csv_string_dir"),
                                          testing::Values(false),
                                          testing::Values(true, false)),
                         StringDictAppendTest::getTestName);

// Single fragment size parameterization for recovering from disk
INSTANTIATE_TEST_SUITE_P(StringDictAppendParamaterizedTestsCsvFromDisk,
                         StringDictAppendTest,
                         testing::Combine(testing::Values(2),
                                          testing::Values("csv"),
                                          testing::Values("csv_string_dir"),
                                          testing::Values(true),
                                          testing::Values(true, false)),
                         StringDictAppendTest::getTestName);

INSTANTIATE_TEST_SUITE_P(StringDictAppendParamaterizedTestsParquetFromDisk,
                         StringDictAppendTest,
                         testing::Combine(testing::Values(2),
                                          testing::Values("parquet"),
                                          testing::Values("parquet_string_dir"),
                                          testing::Values(true),
                                          testing::Values(true, false)),
                         StringDictAppendTest::getTestName);

INSTANTIATE_TEST_SUITE_P(StringDictAppendParamaterizedTestsRegexParserFromDisk,
                         StringDictAppendTest,
                         testing::Combine(testing::Values(2),
                                          testing::Values("regex_parser"),
                                          testing::Values("csv_string_dir"),
                                          testing::Values(true),
                                          testing::Values(true, false)),
                         StringDictAppendTest::getTestName);

INSTANTIATE_TEST_SUITE_P(
    StringDictAppendParamaterizedTestsOdbcFromDisk,
    StringDictAppendTest,
    testing::Combine(testing::Values(2),
                     testing::Values("postgres", "sqlite"),
                     testing::Values("csv_string_dir/single_file.csv"),
                     testing::Values(true),
                     testing::Values(true, false)),
    StringDictAppendTest::getTestName);

TEST_P(StringDictAppendTest, AppendStringDictFilter) {
  sqlCreateTestTable(table_name_);
  sqlAndCompareResult("SELECT count(txt) from " + table_name_ + " WHERE txt = 'a';",
                      {{i(1)}});
  recoverCacheIfSpecified();
  overwriteSourceDir({{"txt", "TEXT"}});
  sql("REFRESH FOREIGN TABLES " + table_name_ + evictString() + ";");
  sqlAndCompareResult("SELECT count(txt) from " + table_name_ + " WHERE txt = 'aaaa';",
                      {{i(1)}});
}

TEST_P(StringDictAppendTest, AppendStringDictJoin) {
  foreign_storage::OptionsMap options{{"FRAGMENT_SIZE", std::to_string(fragment_size_)},
                                      {"REFRESH_UPDATE_TYPE", "APPEND"}};

  std::string name_1 = table_name_;
  std::string name_2 = table_name2_;
  for (auto const& name : {name_1, name_2}) {
    sql(createForeignTableQuery({{"txt", "TEXT"}},
                                test_temp_dir + file_name_,
                                wrapper_type_,
                                options,
                                name,
                                {},
                                0));
  }

  std::string join = "SELECT t1.txt, t2.txt FROM " + name_1 + " AS t1 JOIN " + name_2 +
                     " AS t2 ON t1.txt = t2.txt ORDER BY t1.txt;";

  sqlAndCompareResult(join, {{"a", "a"}, {"aa", "aa"}, {"aaa", "aaa"}});
  recoverCacheIfSpecified();
  std::vector<ColumnPair> table_schema = {{"txt", "TEXT"}};
  overwriteSourceDir(table_schema);
  // Need an extra createODBCSourceTable() call as only the first table is handled by
  // overwriteSourceDir()
  if (is_odbc(wrapper_type_)) {
    createODBCSourceTable(
        name_2, table_schema, test_temp_dir + file_name_, wrapper_type_);
  }

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + name_1 + evictString() + ";");
  sql("REFRESH FOREIGN TABLES " + name_2 + evictString() + ";");

  sqlAndCompareResult(join,
                      {{"a", "a"},
                       {"aa", "aa"},
                       {"aaa", "aaa"},
                       {"aaaa", "aaaa"},
                       {"aaaaa", "aaaaa"},
                       {"aaaaaa", "aaaaaa"}});
}

class DataWrapperAppendRefreshTest
    : public AppendRefreshBase,
      public ::testing::WithParamInterface<std::tuple<WrapperType, RecoverCacheFlag>> {
 public:
  static std::string testParamsToString(
      const std::tuple<WrapperType, RecoverCacheFlag>& params) {
    std::stringstream ss;
    ss << "DataWrapper_" << std::get<0>(params)
       << (std::get<1>(params) ? "_RecoverCache" : "");
    return ss.str();
  }

 protected:
  void SetUp() override {
    std::tie(wrapper_type_, recover_cache_) = GetParam();
    AppendRefreshBase::SetUp();
  }

  void sqlCreateTestTable(const foreign_storage::OptionsMap& additional_options = {},
                          const std::vector<NameTypePair>& column_pairs = {{"i",
                                                                            "BIGINT"}},
                          const std::vector<NameTypePair>& odbc_columns = {}) {
    foreign_storage::OptionsMap options{{"FRAGMENT_SIZE", std::to_string(fragment_size_)},
                                        {"REFRESH_UPDATE_TYPE", "APPEND"}};
    options.insert(additional_options.begin(), additional_options.end());
    sql(createForeignTableQuery(column_pairs,
                                test_temp_dir + file_name_,
                                wrapper_type_,
                                options,
                                table_name_,
                                odbc_columns,
                                0));
  }

  void sqlCreateTestTableWithRollOffOption() {
    sqlCreateTestTable({{"ALLOW_FILE_ROLL_OFF", "TRUE"}});
  }

  std::string getRemovedFileErrorMessage(const std::string& missing_file_name) {
    return "Refresh of foreign table created with \"APPEND\" update type failed as "
           "file \"" +
           test_temp_dir + file_name_ + "/" + missing_file_name +
           wrapper_ext(wrapper_type_) + "\" was removed.";
  }

  const std::string select_query = "SELECT * FROM "s + table_name_ + " ORDER BY i;";
};

INSTANTIATE_TEST_SUITE_P(AppendParamaterizedTests,
                         DataWrapperAppendRefreshTest,
                         ::testing::Combine(::testing::ValuesIn(local_wrappers),
                                            ::testing::Values(true, false)),
                         [](const auto& info) {
                           return DataWrapperAppendRefreshTest::testParamsToString(
                               info.param);
                         });

TEST_P(DataWrapperAppendRefreshTest, AppendNothingGeo) {
  file_name_ = "geo_types_valid"s + wrapper_ext(wrapper_type_);
  std::vector<NameTypePair> odbc_columns{};
  if (is_odbc(wrapper_type_)) {
    odbc_columns = {{"id", "INT"},
                    {"p", "TEXT"},
                    {"mp", "TEXT"},
                    {"l", "TEXT"},
                    {"mlinestring", "TEXT"},
                    {"poly", "TEXT"},
                    {"multipoly", "TEXT"}};
  }
  foreign_storage::OptionsMap additional_options;
  if (wrapper_type_ == "regex_parser") {
    additional_options["LINE_REGEX"] = "(\\d+),\\s*" + get_line_geo_regex(6);
  }
  sqlCreateTestTable(additional_options,
                     {{"i", "INT"},
                      {"p", "POINT"},
                      {"mp", "MULTIPOINT"},
                      {"l", "LINESTRING"},
                      {"mlinestring", "MULTILINESTRING"},
                      {"poly", "POLYGON"},
                      {"mpoly", "MULTIPOLYGON"}},
                     odbc_columns);
  sqlAndCompareResult(select_query, getExpectedGeoTypesResult());

  recoverCacheIfSpecified();
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, getExpectedGeoTypesResult());

  ASSERT_EQ(recover_cache_, isTableDatawrapperRestored(table_name_));
}

TEST_P(DataWrapperAppendRefreshTest, AppendNothing) {
  file_name_ = "single_file"s + wrapper_ext(wrapper_type_);
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  recoverCacheIfSpecified();
  ASSERT_EQ(cache_->getNumCachedChunks(), 2U);
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  ASSERT_EQ(cache_->getNumCachedChunks(), 2U);
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  ASSERT_EQ(recover_cache_, isTableDatawrapperRestored(table_name_));
}

TEST_P(DataWrapperAppendRefreshTest, MissingRows) {
  file_name_ = "single_file_delete_rows"s + wrapper_ext(wrapper_type_);
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});

  overwriteSourceDir({{"i", "BIGINT"}});

  // Refresh command
  if (is_odbc(wrapper_type_)) {
    auto schema_name_table_name = getOdbcTableName(table_name_, wrapper_type_);
    queryAndAssertException("REFRESH FOREIGN TABLES " + table_name_ + ";",
                            "Refresh of foreign table created with \"APPEND\" update "
                            "type failed as result set of select statement reduced in "
                            "size: \"select i from " +
                                schema_name_table_name + "\"");
  } else {
    queryAndAssertException(
        "REFRESH FOREIGN TABLES " + table_name_ + ";",
        "Refresh of foreign table created with \"APPEND\" update type failed as "
        "file reduced in size: \"" +
            test_temp_dir + file_name_ + "\"");
  }
}

TEST_P(DataWrapperAppendRefreshTest, MissingRowsEvict) {
  file_name_ = "single_file_delete_rows"s + wrapper_ext(wrapper_type_);
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  sql("REFRESH FOREIGN TABLES " + table_name_ + " WITH (evict=true); ");
  sqlAndCompareResult(select_query, {{i(1)}});
}

TEST_P(DataWrapperAppendRefreshTest, MissingFile) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_missing_file";
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  queryAndAssertException("REFRESH FOREIGN TABLES " + table_name_ + ";",
                          getRemovedFileErrorMessage("one_row_2"));
}

TEST_P(DataWrapperAppendRefreshTest, MissingFileAlterFromAppendToAll) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_missing_file";
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  sql("ALTER FOREIGN TABLE " + table_name_ + " SET (REFRESH_UPDATE_TYPE = 'ALL');");
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(1)}});
}

// This tests the use case where there are multiple files in a
// directory but an update is made to only one of the files.
TEST_P(DataWrapperAppendRefreshTest, MultifileAppendtoFile) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_multi_bad_append";
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
}

TEST_P(DataWrapperAppendRefreshTest, SortedFiles) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This test case is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file";
  sqlCreateTestTable({{"FILE_SORT_ORDER_BY", "REGEX_NUMBER"},
                      {"FILE_SORT_REGEX", "[^-]+_[^-]+_(\\d+)_.*"}});
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}, {i(5)}});
}

TEST_P(DataWrapperAppendRefreshTest, FilteredFiles) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This test case is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file";
  sqlCreateTestTable({{"REGEX_PATH_FILTER", ".*two.*"}});
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(4)}, {i(5)}});
}

TEST_P(DataWrapperAppendRefreshTest, FileRollOffOnly) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_roll_off";
  fragment_size_ = DEFAULT_FRAGMENT_ROWS;
  sqlCreateTestTableWithRollOffOption();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameSourceDir(wrapper_file_type(wrapper_type_) + "_dir_file_roll_off_only");
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(3)}, {i(4)}});
}

TEST_P(DataWrapperAppendRefreshTest, FileRollOffAppend) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_roll_off";
  fragment_size_ = DEFAULT_FRAGMENT_ROWS;
  sqlCreateTestTableWithRollOffOption();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameSourceDir(wrapper_file_type(wrapper_type_) + "_dir_file_roll_off_append");
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(3)}, {i(4)}, {i(5)}});
}

TEST_P(DataWrapperAppendRefreshTest, AllFilesRolledOff) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_roll_off";
  fragment_size_ = DEFAULT_FRAGMENT_ROWS;
  sqlCreateTestTableWithRollOffOption();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameToEmptyDir();
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {});
}

TEST_P(DataWrapperAppendRefreshTest, AllFilesRolledOffAndNewFiles) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_roll_off";
  fragment_size_ = DEFAULT_FRAGMENT_ROWS;
  sqlCreateTestTableWithRollOffOption();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameSourceDir(wrapper_file_type(wrapper_type_) + "_dir_file_roll_off_new_files");
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(7)}, {i(8)}});
}

TEST_P(DataWrapperAppendRefreshTest, FileRollOffMultipleFragments) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_roll_off";
  fragment_size_ = 2;
  sqlCreateTestTableWithRollOffOption();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameSourceDir(wrapper_file_type(wrapper_type_) + "_dir_file_roll_off_append");
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(3)}, {i(4)}, {i(5)}});
}

TEST_P(DataWrapperAppendRefreshTest, FileRollOffOptionSetAndRegularAppend) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_multi";
  fragment_size_ = DEFAULT_FRAGMENT_ROWS;
  sqlCreateTestTableWithRollOffOption();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}, {i(5)}});
}

TEST_P(DataWrapperAppendRefreshTest, FileRollOffOptionSetAndOldestFileNotRemoved) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_roll_off";
  sqlCreateTestTableWithRollOffOption();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameSourceDir(wrapper_file_type(wrapper_type_) + "_dir_middle_file_roll_off");
  queryAndAssertException("REFRESH FOREIGN TABLES " + table_name_ + ";",
                          getRemovedFileErrorMessage("2"));
}

TEST_P(DataWrapperAppendRefreshTest, AlterAddFileRollOff) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_roll_off";
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameSourceDir(wrapper_file_type(wrapper_type_) + "_dir_file_roll_off_only");
  queryAndAssertException("REFRESH FOREIGN TABLES " + table_name_ + ";",
                          getRemovedFileErrorMessage("1"));
  sql("ALTER FOREIGN TABLE " + table_name_ + " SET (allow_file_roll_off = 'true');");
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(3)}, {i(4)}});
}

TEST_P(DataWrapperAppendRefreshTest, AlterRemoveFileRollOff) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_file_roll_off";
  sqlCreateTestTableWithRollOffOption();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameSourceDir(wrapper_file_type(wrapper_type_) + "_dir_file_roll_off_only");
  sql("ALTER FOREIGN TABLE " + table_name_ + " SET (allow_file_roll_off = 'false');");
  queryAndAssertException("REFRESH FOREIGN TABLES " + table_name_ + ";",
                          getRemovedFileErrorMessage("1"));
}

TEST_P(DataWrapperAppendRefreshTest, AppendToLastFile) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_last_file_append";
  fragment_size_ = 2;
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}});
}

TEST_P(DataWrapperAppendRefreshTest, AppendToLastFileThatSpansMultipleFragments) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_last_file_append_multi_fragment";
  fragment_size_ = 2;
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}, {i(5)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}, {i(5)}, {i(6)}});
}

TEST_P(DataWrapperAppendRefreshTest, AppendToLastFileAndNewFileAdded) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_last_file_append";
  fragment_size_ = 2;
  sqlCreateTestTable();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameSourceDir(wrapper_file_type(wrapper_type_) + "_dir_last_file_append_new_file");
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}, {i(3)}, {i(4)}});
}

TEST_P(DataWrapperAppendRefreshTest, AppendToLastFileAndRollOff) {
  if (is_odbc(wrapper_type_)) {
    GTEST_SKIP() << "This testcase is not relevant to ODBC";
  }
  file_name_ = wrapper_file_type(wrapper_type_) + "_dir_last_file_append";
  fragment_size_ = 2;
  sqlCreateTestTableWithRollOffOption();
  sqlAndCompareResult(select_query, {{i(1)}, {i(2)}});
  overwriteSourceDir({{"i", "BIGINT"}});
  renameSourceDir(wrapper_file_type(wrapper_type_) + "_dir_last_file_append_roll_off");
  sql("REFRESH FOREIGN TABLES " + table_name_ + ";");
  sqlAndCompareResult(select_query, {{i(2)}, {i(3)}, {i(4)}});
}

INSTANTIATE_TEST_SUITE_P(
    DataTypeFragmentSizeAndDataWrapperCsvTests,
    DataTypeFragmentSizeAndDataWrapperTest,
    ::testing::Combine(::testing::Values(1, 2, 32'000'000),
                       ::testing::Values("csv"),
                       ::testing::Values(".csv", "_csv_dir", ".zip")),
    DataTypeFragmentSizeAndDataWrapperTest::getTestName);
INSTANTIATE_TEST_SUITE_P(DataTypeFragmentSizeAndDataWrapperParquetTests,
                         DataTypeFragmentSizeAndDataWrapperTest,
                         ::testing::Combine(::testing::Values(1, 2, 32'000'000),
                                            ::testing::Values("parquet"),
                                            ::testing::Values(".parquet",
                                                              "_parquet_dir")),
                         DataTypeFragmentSizeAndDataWrapperTest::getTestName);
INSTANTIATE_TEST_SUITE_P(DataTypeFragmentSizeAndDataWrapperOdbcTests,
                         DataTypeFragmentSizeAndDataWrapperTest,
                         ::testing::Combine(::testing::Values(1, 2, 32'000'000),
                                            ::testing::ValuesIn(odbc_wrappers),
                                            ::testing::Values(".csv")),
                         DataTypeFragmentSizeAndDataWrapperTest::getTestName);
INSTANTIATE_TEST_SUITE_P(
    DataTypeFragmentSizeAndDataWrapperRegexParserTests,
    DataTypeFragmentSizeAndDataWrapperTest,
    ::testing::Combine(::testing::Values(1, 2, 32'000'000),
                       ::testing::Values("regex_parser"),
                       ::testing::Values(".csv", "_csv_dir", ".zip")),
    DataTypeFragmentSizeAndDataWrapperTest::getTestName);

TEST_P(DataTypeFragmentSizeAndDataWrapperTest, ScalarTypes) {
#ifdef EE_FSI_ODBC
  g_enable_odbc_stats_scan = true;
  ScopeGuard restore = [&]() { g_enable_odbc_stats_scan = false; };
#endif

  // Data type changes to handle unimplemented types in ODBC
  // Note: This requires the following option to be added to the postgres entry of
  // .odbc.ini:
  //    BoolsAsChar=false
  sql(createForeignTableQuery(
      {{"b", "BOOLEAN"},
       {"t", wrapper_type_ == "postgres" ? "SMALLINT" : "TINYINT"},
       {"s", "SMALLINT"},
       {"i", "INTEGER"},
       {"bi", "BIGINT"},
       {"f", wrapper_type_ == "sqlite" ? "DOUBLE" : "FLOAT"},
       {"dc", wrapper_type_ == "sqlite" ? "DOUBLE" : "DECIMAL(10, 5)"},
       {"tm", wrapper_type_ == "hive" ? "TEXT ENCODING NONE" : "TIME"},
       {"tp", "TIMESTAMP"},
       {"d", "DATE"},
       {"txt", "TEXT"},
       {"txt_2", "TEXT ENCODING NONE"}},
      getDataFilesPath() + "scalar_types" + extension_,
      wrapper_type_,
      {{"FRAGMENT_SIZE", fragmentSizeStr()}},
      default_table_name,
      {},
      1  // The `SQL_ORDER_BY` *must* be set to a column that sorts values with
         // no ties, otherwise results are non-deterministic
      ));

  // Initial select count(*) for metadata scan prior to loading
  {
    TQueryResult result;
    sql(result, "SELECT COUNT(*) FROM " + default_table_name + ";");
  }

  std::map<std::pair<int, int>, std::unique_ptr<ChunkMetadata>> test_chunk_metadata_map;

  // Compare expected metadata if we are loading all values into a single fragment
  if (fragment_size_ >= 4) {
    assertExpectedChunkMetadata(getExpectedScalarTypeMetadata(false), default_table_name);
  }

  queryAndAssertScalarTypesResult();

  if (fragment_size_ >= 4) {
    assertExpectedChunkMetadata(getExpectedScalarTypeMetadata(true), default_table_name);
  }
}

TEST_F(SelectQueryTest, CsvArrayQuotedText) {
  const auto query = getCreateForeignTableQuery(
      "(index INT, quoted_text TEXT[])", "array_quoted_text", "csv");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");
  // clang-format off
  assertResultSetEqual({
    { i(1),array({"quoted text"}) },
    { i(2),array({"quoted text 2"}) },
    { i(3),array({"quoted text 3", "quoted text 4"}) }},
    result);
  // clang-format on
}

TEST_F(SelectQueryTest, CsvArrayEmptyText) {
  const auto query = getCreateForeignTableQuery("(index INT, txt1 TEXT[], txt2 TEXT[])",
                                                {{"header", "false"}},
                                                "empty_text_arrays",
                                                "csv");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");
  // clang-format off
  assertResultSetEqual({
                          {(int64_t)1, array({}), array({"string 1", "string 2"})},
                          {(int64_t)2, array({"string 1", "string 2"}), array({})},
                      },
    result);
  // clang-format on
}

TEST_F(SelectQueryTest, CsvMultipleFilesWithExpectedAndMismatchedColumns) {
  auto dir_path = getDataFilesPath() + "different_cols";
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (t TEXT, i1 BIGINT) SERVER default_local_delimited WITH ("
      "file_path = '" +
      dir_path + "');");

  auto file_path = dir_path + "/3_col_a_1_2.csv";
  queryAndAssertException("SELECT * FROM " + default_table_name + ";",
                          "Mismatched number of logical columns: (expected 2 "
                          "columns, has 3): in file '" +
                              file_path + "'");

  // Second query would previously result in a crash
  queryAndAssertException("SELECT * FROM " + default_table_name + ";",
                          "Mismatched number of logical columns: (expected 2 "
                          "columns, has 3): in file '" +
                              file_path + "'");
}

TEST_F(SelectQueryTest, CsvTrimSpaces) {
  const auto query =
      getCreateForeignTableQuery("(index INT, txt1 TEXT, txt2 TEXT[], b BOOLEAN)",
                                 {{"header", "false"}, {"trim_spaces", "true"}},
                                 "with_spaces",
                                 "csv");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");
  // clang-format off
  assertResultSetEqual({
                          {i(1), "text1", array({"t1", "t2", "t3"}), False},
                          {i(2), "text2", array({"t10", "t20", "t30"}), True},
                      },
    result);
  // clang-format on
}

TEST_F(SelectQueryTest, CsvNoTrimSpaces) {
  const auto query =
      getCreateForeignTableQuery("(index INT, txt1 TEXT, txt2 TEXT[], b BOOLEAN)",
                                 {{"header", "false"}, {"trim_spaces", "false"}},
                                 "with_spaces",
                                 "csv");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");
  // clang-format off
  assertResultSetEqual({
                          {i(1), "  text1 ", array({"t1","  t2"," t3 "}), False},
                          {i(2), " text2 ", array({" t10"," t20 ","  t30 "}), True},
                      },
    result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetSparkCreatedEmptyFile) {
  const auto query = getCreateForeignTableQuery(
      "(i INT, txt TEXT)", "spark-empty-file.snappy", "parquet");
  sql(query);

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY i;", {});
}

TEST_F(SelectQueryTest, ParquetNullLogicalTypeUnsupported) {
  const auto query =
      getCreateForeignTableQuery("(i INT)", "null_logical_type", "parquet");
  sql(query);

  queryAndAssertPartialException(
      "SELECT * FROM " + default_table_name + " ORDER BY i;",
      "Conversion from Parquet type \"Null\" to HeavyDB type \"INTEGER\" is not allowed. "
      "Please use an appropriate column type. Parquet column: i, HeavyDB column: i, "
      "Parquet file: ");
}

TEST_F(SelectQueryTest, ParquetRequiredColumnScalars) {
  const auto query = getCreateForeignTableQuery(
      "(b BOOLEAN, t TINYINT, s SMALLINT, i INTEGER, bi BIGINT, f FLOAT, "
      "dc DECIMAL(10,5), tm TIME, tp TIMESTAMP, d DATE, txt TEXT, "
      "txt_2 TEXT ENCODING NONE)",
      "scalar_types_max_def_level_zero",
      "parquet");
  sql(query);

  // clang-format off
  auto expected_values = std::vector<std::vector<NullableTargetValue>>{
      {True, 100L, 30000L, 2000000000L, 9000000000000000000L, 10.1f, 100.1234,
        "00:00:10", "1/1/2000 00:00:59", "1/1/2000", "text_1", "quoted text"},
      {False, 110L, 30500L, 2000500000L, 9000000050000000000L, 100.12f, 2.1234,
        "00:10:00", "6/15/2020 00:59:59", "6/15/2020", "text_2", "quoted text 2"},
      {True, 120L, 31000L, 2100000000L, 9100000000000000000L, 1000.123f, 100.1,
        "10:00:00", "12/31/2500 23:59:59", "12/31/2500", "text_3", "quoted text 3"},
  };
  // clang-format on

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY s;",
                      expected_values);
}

TEST_F(SelectQueryTest, ParquetArrayInt8EmptyWithFixedLengthArray) {
  const auto query = getCreateForeignTableQuery(
      "(tinyint_arr_empty TINYINT[1])", "int8_empty_array", "parquet");
  sql(query);

  queryAndAssertException(
      default_select,
      "Detected an empty array being loaded into HeavyDB column "
      "'tinyint_arr_empty' which has a fixed length array type, expecting 1 elements. "
      "Row group: 0, Parquet column(s): '{tinyint_arr_empty.list.item}', Parquet file: "
      "'" +
          getDataFilesPath() + "int8_empty_array.parquet'");
}

TEST_F(SelectQueryTest, ParquetArrayDateTimeTypes) {
  const auto query = getCreateForeignTableQuery(
      "(index INT, time_milli_array TIME[], time_micro_array TIME[],"
      " time_nano_array TIME[], timestamp_milli1_array TIMESTAMP[],"
      " timestamp_micro1_array TIMESTAMP[], timestamp_milli2_array TIMESTAMP(3)[],"
      " timestamp_micro2_array TIMESTAMP(6)[], date_array DATE[])",
      "array_datetime_types",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");

  // clang-format off
  assertResultSetEqual(
      {
          {
            i(1),Null, Null, Null, Null, Null, Null,
            Null, Null
          },
          {
            i(2),array({"23:59:59", "00:59:59", "12:00:00"}),
            array({"23:59:59", "00:59:59", "12:00:00"}),
            array({"23:59:59", "00:59:59", "12:00:00"}),
            array({"1871-07-06 23:59:59", "1931-03-01 00:59:59", "1900-12-29 12:00:00"}),
            array({"1871-07-06 23:59:59", "1931-03-01 00:59:59", "1900-12-29 12:00:00"}),
            array({"1871-07-06 23:59:59.123", "1931-03-01 00:59:59.123",
                   "1900-12-29 12:00:00.123"}), array({"1871-07-06 23:59:59.123456",
                   "1931-03-01 00:59:59.123456", "1900-12-29 12:00:00.123456"}),
            array({"1871-07-06", "1931-03-01", "1900-12-29"})
          },
          {
            i(3),array({"10:10:10", i(NULL_BIGINT)}), array({"10:10:10", i(NULL_BIGINT)}),
            array({"10:10:10", i(NULL_BIGINT)}),
            array({"2020-11-10 10:10:10", i(NULL_BIGINT)}),
            array({"2020-11-10 10:10:10", i(NULL_BIGINT)}),
            array({"2020-11-10 10:10:10.123", i(NULL_BIGINT)}),
            array({"2020-11-10 10:10:10.123456", i(NULL_BIGINT)}),
            array({"2020-11-10", i(NULL_BIGINT)})
          },
          {
            i(4),Null, Null, Null,
            Null, Null, Null, Null, Null
          },
          {
            i(5),array({"00:00:01"}),
            array({"00:00:01"}), array({"00:00:01"}), array({"2200-01-01 00:00:01"}),
            array({"2200-01-01 00:00:01"}), array({"2200-01-01 00:00:01.123"}),
            array({"2200-01-01 00:00:01.123456"}), array({"2200-01-01"})
          },
      }, result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetFixedLengthArrayMalformed) {
  const auto query = getCreateForeignTableQuery(
      "(bigint_array BIGINT[3])", "array_fixed_len_malformed", "parquet");
  sql(query);
  TQueryResult result;
  queryAndAssertException(
      default_select,
      "Detected a row with 2 elements being loaded into HeavyDB column "
      "'bigint_array' which has a fixed length array type, expecting 3 elements. Row "
      "group: 2, Parquet column(s): '{i64.list.item}', Parquet file: '" +
          getDataFilesPath() + "array_fixed_len_malformed.parquet'");
}

TEST_F(SelectQueryTest, ParquetFixedLengthArrayDateTimeTypes) {
  const auto query = getCreateForeignTableQuery(
      "(index INT, time_milli_array TIME[2], time_micro_array TIME[2],"
      " time_nano_array TIME[2], timestamp_milli1_array TIMESTAMP[2],"
      " timestamp_micro1_array TIMESTAMP[2], timestamp_milli2_array TIMESTAMP(3)[2],"
      " timestamp_micro2_array TIMESTAMP(6)[2], date_array DATE[2])",
      "array_fixed_len_datetime_types",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");

  // clang-format off
  assertResultSetEqual(
      {
          {
            i(1),Null, Null, Null, Null, Null, Null,
            Null, Null
          },
          {
            i(2),array({"23:59:59", "00:59:59"}),
            array({"23:59:59", "00:59:59"}),
            array({"23:59:59", "00:59:59"}),
            array({"1871-07-06 23:59:59", "1931-03-01 00:59:59"}),
            array({"1871-07-06 23:59:59", "1931-03-01 00:59:59"}),
            array({"1871-07-06 23:59:59.123", "1931-03-01 00:59:59.123"}),
            array({"1871-07-06 23:59:59.123456", "1931-03-01 00:59:59.123456"}),
            array({"1871-07-06", "1931-03-01"})
          },
          {
            i(3),array({"10:10:10", i(NULL_BIGINT)}), array({"10:10:10", i(NULL_BIGINT)}),
            array({"10:10:10", i(NULL_BIGINT)}),
            array({"2020-11-10 10:10:10", i(NULL_BIGINT)}),
            array({"2020-11-10 10:10:10", i(NULL_BIGINT)}),
            array({"2020-11-10 10:10:10.123", i(NULL_BIGINT)}),
            array({"2020-11-10 10:10:10.123456", i(NULL_BIGINT)}),
            array({"2020-11-10", i(NULL_BIGINT)})
          },
          {
            i(4),Null, Null, Null,
            Null, Null, Null, Null, Null
          },
          {
            i(5),array({"00:00:01", "12:00:00"}),
            array({"00:00:01", "12:00:00"}), array({"00:00:01", "12:00:00"}),
            array({"2200-01-01 00:00:01", "1900-12-29 12:00:00"}),
            array({"2200-01-01 00:00:01", "1900-12-29 12:00:00"}),
            array({"2200-01-01 00:00:01.123", "1900-12-29 12:00:00.123"}),
            array({"2200-01-01 00:00:01.123456", "1900-12-29 12:00:00.123456"}),
            array({"2200-01-01", "1900-12-29"})
          },
      }, result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetNullCompressedGeoTypes) {
  const auto query = getCreateForeignTableQuery(
      "( index INT, p GEOMETRY(POINT,4326) ENCODING COMPRESSED(32), mp "
      "GEOMETRY(MULTIPOINT,4326) ENCODING COMPRESSED(32), "
      "l GEOMETRY(LINESTRING,4326) ENCODING COMPRESSED(32), "
      "ml GEOMETRY(MULTILINESTRING,4326) ENCODING COMPRESSED(32), "
      "poly GEOMETRY(POLYGON,4326) ENCODING COMPRESSED(32), "
      "mpoly GEOMETRY(MULTIPOLYGON,4326) ENCODING COMPRESSED(32) )",
      "geo_types_valid",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");

  // clang-format off
  assertResultSetEqual(
  {
      {
        i(1),
        "POINT (0 0)",
        "MULTIPOINT (0 0,0.999999940861017 0.999999982770532)",
        "LINESTRING (0 0,0.999999940861017 0.999999982770532)",
        "MULTILINESTRING ((0 0,0.999999940861017 0.999999982770532),(4.99999995576218 4.99999999767169,1.99999996554106 1.99999996554106))",
        "POLYGON ((0 0,0.999999940861017 0.0,0.999999940861017 0.999999982770532,0.0 0.999999982770532,0 0))",
        "MULTIPOLYGON (((0 0,0.999999940861017 0.0,0.0 0.999999982770532,0 0)),((1.99999996554106 1.99999996554106,2.99999999022111 1.99999996554106,1.99999996554106 2.99999999022111,1.99999996554106 1.99999996554106)))"},
      {
        i(2), Null, Null, Null, Null, Null, Null
      },
      {
        i(3),
        "POINT (0.999999940861017 0.999999982770532)",
        "MULTIPOINT (0 0,0.999999940861017 1.99999996554106,2.99999999022111 1.99999996554106,0.0 3.99999997299165)",
        "LINESTRING (0.999999940861017 0.999999982770532,1.99999996554106 "
        "1.99999996554106,2.99999999022111 2.99999999022111)",
        "MULTILINESTRING ((0.999999940861017 0.999999982770532,1.99999996554106 1.99999996554106),(2.99999999022111 2.99999999022111,3.99999993108213 3.99999997299165))",
        "POLYGON ((4.99999995576218 3.99999997299165,6.99999992130324 "
        "3.99999997299165,5.99999998044223 4.99999999767169,4.99999995576218 "
        "3.99999997299165))",
        "MULTIPOLYGON (((0 0,0.999999940861017 0.0,0.0 0.999999982770532,0 0)),((1.99999996554106 1.99999996554106,2.99999999022111 1.99999996554106,1.99999996554106 2.99999999022111,1.99999996554106 1.99999996554106),(2.09999992609955 2.09999996800907,2.09999992609955 2.89999998775311,2.89999994584359 2.09999996800907,2.09999992609955 2.09999996800907)))",
      },
      {
        i(4),
        "POINT (1.99999996554106 1.99999996554106)",
        "MULTIPOINT (4.99999995576218 4.99999999767169,1.99999996554106 1.99999996554106,0.999999940861017 0.0)",
        "LINESTRING (1.99999996554106 1.99999996554106,2.99999999022111 "
        "2.99999999022111)",
        "MULTILINESTRING ((1.99999996554106 1.99999996554106,2.99999999022111 2.99999999022111),(3.99999993108213 3.99999997299165,4.99999995576218 4.99999999767169))",
        "POLYGON ((0.999999940861017 0.999999982770532,2.99999999022111 "
        "0.999999982770532,1.99999996554106 2.99999999022111,0.999999940861017 "
        "0.999999982770532))",
        "MULTIPOLYGON (((4.99999995576218 4.99999999767169,7.99999994598329 7.99999998789281,4.99999995576218 7.99999998789281,4.99999995576218 4.99999999767169)),((0 0,2.99999999022111 0.0,0.0 2.99999999022111,0 0)),((10.9999999362044 10.9999999781139,9.99999999534339 11.9999999608845,9.99999999534339 9.99999999534339,10.9999999362044 10.9999999781139)))",
      },
      {
        i(5), Null, Null, Null, Null, Null, Null
      },
  },
  result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetNullGeoTypes) {
  const auto query = getCreateForeignTableQuery(
      "( index INT, p POINT, mp MULTIPOINT, l LINESTRING, ml MULTILINESTRING, "
      "poly POLYGON, mpoly MULTIPOLYGON )",
      "geo_types_valid",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");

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
      i(4), "POINT (2 2)", "MULTIPOINT (5 5,2 2,1 0)", "LINESTRING (2 2,3 3)", "MULTILINESTRING ((2 2,3 3),(4 4,5 5))", "POLYGON ((1 1,3 1,2 3,1 1))",
      "MULTIPOLYGON (((5 5,8 8,5 8,5 5)),((0 0,3 0,0 3,0 0)),((11 11,10 12,10 10,11 11)))"
    },
    {
      i(5), Null, Null, Null, Null, Null, Null
    }},
    result);
  // clang-format on
}

// TODO(Misiu): The has_nulls metadata stas are not consistent between data wrappers for
// geo-types.  This test should be re-written to make sure we are consistent (or at least
// igore that parts that don't matter).
TEST_F(SelectQueryTest, ParquetGeoTypesMetadata) {
  const auto query = getCreateForeignTableQuery(
      "( index INT, p POINT, mp MULTIPOINT, l LINESTRING, ml MULTILINESTRING, poly "
      "POLYGON, mpoly "
      "MULTIPOLYGON )",
      "geo_types_valid",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");

  std::map<std::pair<int, int>, std::unique_ptr<ChunkMetadata>> test_chunk_metadata_map;
  test_chunk_metadata_map[{0, 1}] = createChunkMetadata<int32_t>(1, 20, 5, 1, 5, false);

  test_chunk_metadata_map[{0, 2}] = createChunkMetadata(2, 0, 5, true);
  test_chunk_metadata_map[{0, 3}] = createChunkMetadata<int8_t>(3, 80, 5, -16, 64, false);

  test_chunk_metadata_map[{0, 4}] = createChunkMetadata(4, 0, 5, true);
  test_chunk_metadata_map[{0, 5}] = createChunkMetadata<int8_t>(5, 144, 5, -16, 64, true);
  test_chunk_metadata_map[{0, 6}] =
      createChunkMetadata<double>(6, 160, 5, 0.000000, 5.000000, true);

  test_chunk_metadata_map[{0, 7}] = createChunkMetadata(7, 0, 5, true);
  test_chunk_metadata_map[{0, 8}] = createChunkMetadata<int8_t>(8, 112, 5, -16, 64, true);
  test_chunk_metadata_map[{0, 9}] =
      createChunkMetadata<double>(9, 160, 5, 0.000000, 3.000000, true);

  test_chunk_metadata_map[{0, 10}] = createChunkMetadata(10, 0, 5, true);
  test_chunk_metadata_map[{0, 11}] =
      createChunkMetadata<int8_t>(11, 192, 5, -16, 64, true);
  test_chunk_metadata_map[{0, 12}] = createChunkMetadata<int32_t>(12, 24, 5, 2, 2, true);
  test_chunk_metadata_map[{0, 13}] =
      createChunkMetadata<double>(13, 160, 5, 0.000000, 5.000000, true);

  test_chunk_metadata_map[{0, 14}] = createChunkMetadata(14, 0, 5, true);
  test_chunk_metadata_map[{0, 15}] =
      createChunkMetadata<int8_t>(15, 160, 5, -16, 64, true);
  test_chunk_metadata_map[{0, 16}] = createChunkMetadata<int32_t>(16, 12, 5, 3, 4, true);
  test_chunk_metadata_map[{0, 17}] =
      createChunkMetadata<double>(17, 160, 5, 0.000000, 7.000000, true);
  test_chunk_metadata_map[{0, 18}] = createChunkMetadata(18, 0, 5, true);
  test_chunk_metadata_map[{0, 19}] =
      createChunkMetadata<int8_t>(19, 384, 5, -52, 64, true);
  test_chunk_metadata_map[{0, 20}] = createChunkMetadata<int32_t>(20, 32, 5, 3, 3, true);
  test_chunk_metadata_map[{0, 21}] = createChunkMetadata<int32_t>(21, 28, 5, 1, 2, true);
  test_chunk_metadata_map[{0, 22}] =
      createChunkMetadata<double>(22, 160, 5, 0.000000, 12.000000, true);
  assertExpectedChunkMetadata(test_chunk_metadata_map);
}

TEST_F(SelectQueryTest, ParquetMalformedGeoPoint) {
  const auto query =
      getCreateForeignTableQuery("( p POINT )", "geo_point_malformed", "parquet");
  sql(query);

  TQueryResult result;
  queryAndAssertException(default_select,
                          "Failed to extract valid geometry in HeavyDB column 'p'. Row "
                          "group: 0, Parquet column(s): '{point}', Parquet file: '" +
                              getDataFilesPath() + "geo_point_malformed.parquet'");
}

TEST_F(SelectQueryTest, ParquetWrongGeoType) {
  const auto query =
      getCreateForeignTableQuery("( p LINESTRING )", "geo_point", "parquet");
  sql(query);

  TQueryResult result;
  queryAndAssertException(
      default_select,
      "Imported geometry doesn't match the geospatial type of HeavyDB column "
      "'p'. Row group: 0, Parquet column(s): '{point}', Parquet file: '" +
          getDataFilesPath() + "geo_point.parquet'");
}

TEST_F(SelectQueryTest, ParquetArrayUnsignedIntegerTypes) {
  const auto query = getCreateForeignTableQuery(
      "( index INT, utinyint_array SMALLINT[], usmallint_array INT[],"
      " uint_array BIGINT[] )",
      "array_unsigned_types",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");

  // clang-format off
  assertResultSetEqual( {
        {
          i(1),array({i(1),i(2)}),array({i(1),i(2)}),array({i(1),i(2)})
        },
        {
          i(2),array({i(3),i(4),i(5)}),array({i(3),i(4),i(5)}),array({i(3),i(4),i(5)})
        },
        {
          i(3),array({i(6),i(NULL_SMALLINT)}),
          array({i(6),i(NULL_INT)}),array({i(6),i(NULL_BIGINT)})
        },
        {
          i(4),Null,Null,Null,Null
        },
        {
          i(5),array({i(7)}),array({i(7)}),array({i(7)})
        }
      }, result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetFixedLengthArrayUnsignedIntegerTypes) {
  const auto query = getCreateForeignTableQuery(
      "( index INT, utinyint_array SMALLINT[2], usmallint_array INT[2],"
      " uint_array BIGINT[2] )",
      "array_fixed_len_unsigned_types",
      "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");

  // clang-format off
  assertResultSetEqual( {
        {
          i(1),array({i(1),i(2)}),array({i(1),i(2)}),array({i(1),i(2)})
        },
        {
          i(2),array({i(3),i(4)}),array({i(3),i(4)}),array({i(3),i(4)})
        },
        {
          i(3),array({i(6),i(NULL_SMALLINT)}),
          array({i(6),i(NULL_INT)}),array({i(6),i(NULL_BIGINT)})
        },
        {
          i(4),Null,Null,Null,Null
        },
        {
          i(5),array({i(7),i(8)}),array({i(7),i(8)}),array({i(7),i(8)})
        }
      }, result);
  // clang-format on
}

TEST_F(SelectQueryTest, ParquetIncorrectArrayMapping) {
  const auto query = getCreateForeignTableQuery(
      "( index INT, b BOOLEAN[], t TINYINT[], s SMALLINT[], i INTEGER, bi BIGINT[], f "
      "FLOAT[], tm TIME[], tp TIMESTAMP[], d DATE[], txt TEXT[], fixedpoint "
      "DECIMAL(10,5)[] )",
      "array_types",
      "parquet");
  sql(query);
  queryAndAssertPartialException(
      "SELECT COUNT(*) FROM " + default_table_name,
      "Unsupported mapping detected. Column 'int.list.item' detected to be a parquet "
      "list but HeavyDB mapped column 'i' is not an array. Parquet column: "
      "int.list.item, HeavyDB column: i");
}

TEST_P(DataTypeFragmentSizeAndDataWrapperTest, ArrayTypes) {
  auto [fragment_size, data_wrapper_type, extension] = GetParam();
  if (is_odbc(data_wrapper_type)) {
    GTEST_SKIP()
        << "Sqlite does notsupport array types; Postgres arrays currently unsupported";
  }
  foreign_storage::OptionsMap options{{"FRAGMENT_SIZE", std::to_string(fragment_size)}};
  if (data_wrapper_type == "regex_parser") {
    options["LINE_REGEX"] = "(\\d+),\\s*" + get_line_array_regex(11);
  }
  sql(createForeignTableQuery({{"index", "INT"},
                               {"b", "BOOLEAN[]"},
                               {"t", "TINYINT[]"},
                               {"s", "SMALLINT[]"},
                               {"i", "INTEGER[]"},
                               {"bi", "BIGINT[]"},
                               {"f", "FLOAT[]"},
                               {"tm", "TIME[]"},
                               {"tp", "TIMESTAMP[]"},
                               {"d", "DATE[]"},
                               {"txt", "TEXT[]"},
                               {"fixedpoint", "DECIMAL(10,5)[]"}},
                              getDataFilesPath() + "array_types" + extension,
                              data_wrapper_type,
                              options));

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");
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
      array({i(9100000000000000000), i(9200000000000000000)}), array({1000.123f}), array({"10:00:00"}),
      array({"12/31/2500 23:59:59"}), array({"12/31/2500"}),
      array({"text_4"}),array({6.78})
    }},
    result);
  // clang-format on
}

TEST_P(DataTypeFragmentSizeAndDataWrapperTest, FixedLengthArrayTypes) {
  auto [fragment_size, data_wrapper_type, extension] = GetParam();
  if (is_odbc(data_wrapper_type)) {
    GTEST_SKIP()
        << "Sqlite does notsupport array types; Postgres arrays currently unsupported";
  }
  foreign_storage::OptionsMap options{{"FRAGMENT_SIZE", std::to_string(fragment_size)}};
  if (data_wrapper_type == "regex_parser") {
    options["LINE_REGEX"] = "(\\d+),\\s*" + get_line_array_regex(11);
  }
  sql(createForeignTableQuery({{"index", "INT"},
                               {"b", "BOOLEAN[2]"},
                               {"t", "TINYINT[2]"},
                               {"s", "SMALLINT[2]"},
                               {"i", "INTEGER[2]"},
                               {"bi", "BIGINT[2]"},
                               {"f", "FLOAT[2]"},
                               {"tm", "TIME[2]"},
                               {"tp", "TIMESTAMP[2]"},
                               {"d", "DATE[2]"},
                               {"txt", "TEXT[2]"},
                               {"fixedpoint", "DECIMAL(10,5)[2]"}},
                              getDataFilesPath() + "array_fixed_len_types" + extension,
                              data_wrapper_type,
                              options));

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY index;");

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
      array({i(9100000000000000000), i(9200000000000000000)}), array({1000.123f,1392.22f}), array({"10:00:00","20:00:00"}),
      array({"12/31/2500 23:59:59","1/1/2500 23:59:59"}), array({"12/31/2500","1/1/2500"}),
      array({"text_5","text_6"}),array({6.78,5.6})
    }},
    result);
}

TEST_P(DataTypeFragmentSizeAndDataWrapperTest, GeoTypes) {
  createForeignTableForGeoTypes(wrapper_type_, extension_, fragment_size_);
  queryAndAssertGeoTypesResult();
}

TEST_P(DataTypeFragmentSizeAndDataWrapperTest, GeoTypesEvictPhysicalColumn) {
  
  createForeignTableForGeoTypes(wrapper_type_, extension_, fragment_size_);
  queryAndAssertGeoTypesResult();

  const auto& catalog = getCatalog();
  auto& data_mgr = catalog.getDataMgr();
  auto storage_mgr = data_mgr.getPersistentStorageMgr();
  CHECK(storage_mgr);
  auto disk_cache = storage_mgr->getDiskCache();
  CHECK(disk_cache);

  auto db_id = catalog.getDatabaseId();
  auto td = catalog.getMetadataForTable(default_table_name, false);
  CHECK(td);
  auto table_id = td->tableId;
  bool physical_column_evicted{false};
  for (auto cd : catalog.getAllColumnMetadataForTable(table_id, false, false, true)) {
    if (cd->isGeoPhyCol) {
      ChunkMetadataVector metadata_vector;
      disk_cache->getCachedMetadataVecForKeyPrefix(metadata_vector, {db_id, table_id, cd->columnId});
      for (const auto& [chunk_key, metadata] : metadata_vector) {
        disk_cache->eraseChunk(chunk_key);
        physical_column_evicted = true;
      }
      break;
    }
  }
  ASSERT_TRUE(physical_column_evicted);

  const ChunkKey table_key{db_id, table_id};
  data_mgr.deleteChunksWithPrefix(table_key, MemoryLevel::CPU_LEVEL);
  data_mgr.deleteChunksWithPrefix(table_key, MemoryLevel::GPU_LEVEL);

  queryAndAssertGeoTypesResult();
}

class PostGisSelectQueryTest : public SelectQueryTest {
  // These test is intended to run from a POSTGIS enabled database, assumes the database
  // in use has POSTGIS enabled.
 public:
  void SetUp() override {
    wrapper_type_ = "postgres";
    SKIP_SETUP_IF_ODBC_DISABLED();
    SelectQueryTest::SetUp();
  }
};

TEST_F(PostGisSelectQueryTest, GeometryFromPostGisAsText) {
  sql(createForeignTableQuery(
      {{"id", "INT"},
       {"p", "POINT"},
       {"mp", "MULTIPOINT"},
       {"l", "LINESTRING"},
       {"ml", "MULTILINESTRING"},
       {"poly", "POLYGON"},
       {"multipoly", "MULTIPOLYGON"}},
      getDataFilesPath() + "geo_types_valid.csv",
      "postgres",
      {{"sql_select",
        "select id, ST_AsText(p) as p, ST_AsText(mp) as mp, ST_AsText(l) as l, ST_AsText(ml) as ml, "
        "ST_AsText(poly) as poly, ST_AsText(multipoly) as multipoly from "s +
            getOdbcTableName(default_table_name, wrapper_type_)}},
      default_table_name,
      {{"id", "INT"},
       {"p", "TEXT"},
       {"mp", "TEXT"},
       {"l", "TEXT"},
       {"ml", "TEXT"},
       {"poly", "TEXT"},
       {"multipoly", "TEXT"}},
      true));

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " ORDER BY id;");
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
      i(4), "POINT (2 2)", "MULTIPOINT (5 5,2 2,1 0)", "LINESTRING (2 2,3 3)", "MULTILINESTRING ((2 2,3 3),(4 4,5 5))", "POLYGON ((1 1,3 1,2 3,1 1))",
      "MULTIPOLYGON (((5 5,8 8,5 8,5 5)),((0 0,3 0,0 3,0 0)),((11 11,10 12,10 10,11 11)))"
    },
    {
      i(5), Null, Null, Null, Null, Null, Null
    }},
    result);
  // clang-format on
}

INSTANTIATE_TEST_SUITE_P(RowGroupAndFragmentSizeParameterizedTests,
                         RowGroupAndFragmentSizeSelectQueryTest,
                         ::testing::Values(std::make_pair(1, 1),
                                           std::make_pair(1, 2),
                                           std::make_pair(2, 2)),
                         [](const auto& info) {
                           std::stringstream ss;
                           ss << "Rowgroup_size_" << info.param.first << "_Fragment_size_"
                              << info.param.second;
                           return ss.str();
                         });

TEST_P(RowGroupAndFragmentSizeSelectQueryTest, MetadataOnlyCount) {
  auto param = GetParam();
  int64_t row_group_size = param.first;
  int64_t fragment_size = param.second;
  std::stringstream filename_stream;
  filename_stream << "example_row_group_size." << row_group_size;
  const auto query =
      getCreateForeignTableQuery("(a BIGINT, b BIGINT, c BIGINT, d DOUBLE)",
                                 {{"fragment_size", std::to_string(fragment_size)}},
                                 filename_stream.str(),
                                 "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT COUNT(*) FROM " + default_table_name + ";");
  assertResultSetEqual({{i(6)}}, result);
}

TEST_P(RowGroupAndFragmentSizeSelectQueryTest, MetadataOnlyFilter) {
  auto param = GetParam();
  int64_t row_group_size = param.first;
  int64_t fragment_size = param.second;
  std::stringstream filename_stream;
  filename_stream << "example_row_group_size." << row_group_size;
  const auto query =
      getCreateForeignTableQuery("(a BIGINT, b BIGINT, c BIGINT, d DOUBLE)",
                                 {{"fragment_size", std::to_string(fragment_size)}},
                                 filename_stream.str(),
                                 "parquet");
  sql(query);

  {
    TQueryResult result;
    sql(result, "SELECT COUNT(*) FROM " + default_table_name + " WHERE a > 2;");
    assertResultSetEqual({{i(4)}}, result);
  }

  {
    TQueryResult result;
    sql(result, "SELECT COUNT(*) FROM " + default_table_name + " WHERE d < 0;");
    assertResultSetEqual({{i(2)}}, result);
  }
}

TEST_P(RowGroupAndFragmentSizeSelectQueryTest, Join) {
  auto param = GetParam();
  int64_t row_group_size = param.first;
  int64_t fragment_size = param.second;
  std::stringstream filename_stream;
  filename_stream << "example_1_row_group_size." << row_group_size;
  foreign_storage::OptionsMap options{{"fragment_size", std::to_string(fragment_size)}};
  foreign_storage::OptionsMap options2;

  auto query = getCreateForeignTableQuery(
      "(t TEXT, i INTEGER)", options, filename_stream.str(), "parquet");
  sql(query);
  query = getCreateForeignTableQuery(
      "(t TEXT, i BIGINT, d DOUBLE, idx INTEGER)", options2, "example_2_index", "csv", 2);
  sql(query);

  TQueryResult result;
  sql(result,
      "SELECT t1.t, t1.i, t2.i, t2.d FROM " + default_table_name +
          " AS t1 JOIN "
          "" +
          default_table_name + "_2 AS t2 ON t1.t = t2.t order by t2.idx;");
  assertResultSetEqual({{"a", i(1), i(1), 1.1},
                        {"aa", Null_i, i(1), 1.1},
                        {"aa", Null_i, i(2), 2.2},
                        {"aaa", i(1), i(1), 1.1},
                        {"aaa", i(1), i(2), 2.2},
                        {"aaa", i(1), i(3), 3.3}},
                       result);
}

TEST_P(RowGroupAndFragmentSizeSelectQueryTest, Select) {
  auto param = GetParam();
  int64_t row_group_size = param.first;
  int64_t fragment_size = param.second;
  std::stringstream filename_stream;
  filename_stream << "example_row_group_size." << row_group_size;
  const auto query =
      getCreateForeignTableQuery("(a BIGINT, b BIGINT, c BIGINT, d DOUBLE)",
                                 {{"fragment_size", std::to_string(fragment_size)}},
                                 filename_stream.str(),
                                 "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "select * from " + default_table_name + " order by a;");
  assertResultSetEqual({{i(1), i(3), i(6), 7.1},
                        {i(2), i(4), i(7), 0.000591},
                        {i(3), i(5), i(8), 1.1},
                        {i(4), i(6), i(9), 0.022123},
                        {i(5), i(7), i(10), -1.},
                        {i(6), i(8), i(1), -100.}},
                       result);
}

TEST_P(RowGroupAndFragmentSizeSelectQueryTest, Filter) {
  auto param = GetParam();
  int64_t row_group_size = param.first;
  int64_t fragment_size = param.second;
  std::stringstream filename_stream;
  filename_stream << "example_row_group_size." << row_group_size;
  const auto query =
      getCreateForeignTableQuery("(a BIGINT, b BIGINT, c BIGINT, d DOUBLE)",
                                 {{"fragment_size", std::to_string(fragment_size)}},
                                 filename_stream.str(),
                                 "parquet");
  sql(query);

  TQueryResult result;
  sql(result, "SELECT * FROM " + default_table_name + " WHERE d < 0 ;");
  assertResultSetEqual({{i(5), i(7), i(10), -1.}, {i(6), i(8), i(1), -100.}}, result);
}

using namespace foreign_storage;
class ForeignStorageCacheQueryTest : public ForeignTableTest {
 protected:
  inline static const std::string table_2_filename = "example_2";
  inline static const std::string col_name1 = "col1";
  inline static const std::string col_name2 = "col2";
  inline static const std::string col_name3 = "col3";
  inline static Catalog_Namespace::Catalog* cat;
  inline static ForeignStorageCache* cache;
  inline static const TableDescriptor* td;
  inline static const ColumnDescriptor *cd1, *cd2, *cd3;
  inline static ChunkKey query_chunk_key1, query_chunk_key2, query_chunk_key3,
      query_table_prefix;

  static void SetUpTestSuite() {
    DBHandlerTestFixture::SetUpTestSuite();
    cat = &getCatalog();
    cache = cat->getDataMgr().getPersistentStorageMgr()->getDiskCache();
    sqlDropForeignTable();
  }

  static void TearDownTestSuite() { DBHandlerTestFixture::TearDownTestSuite(); }

  static void createTestTable() {
    sqlCreateForeignTable(
        "(" + col_name1 + " TEXT, " + col_name2 + " INTEGER, " + col_name3 + " DOUBLE)",
        table_2_filename,
        "csv");
    td = cat->getMetadataForTable(default_table_name, false);
    cd1 = cat->getMetadataForColumn(td->tableId, col_name1);
    cd2 = cat->getMetadataForColumn(td->tableId, col_name2);
    cd3 = cat->getMetadataForColumn(td->tableId, col_name3);
    query_chunk_key1 = {cat->getCurrentDB().dbId, td->tableId, cd1->columnId, 0};
    query_chunk_key2 = {cat->getCurrentDB().dbId, td->tableId, cd2->columnId, 0};
    query_chunk_key3 = {cat->getCurrentDB().dbId, td->tableId, cd3->columnId, 0};
    query_table_prefix = {cat->getCurrentDB().dbId, td->tableId};
  }

  static void sqlSelect(const std::string& columns = "*",
                        const std::string& table_name = "" + default_table_name + "") {
    sql("SELECT " + columns + " FROM " + table_name + ";");
  }

  void SetUp() override {
    ForeignTableTest::SetUp();
    cache->clear();
    createTestTable();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sqlDropForeignTable();
    ForeignTableTest::TearDown();
  }

  static std::shared_ptr<ChunkMetadata> createMetadata(const SQLTypeInfo type,
                                                       const size_t num_bytes,
                                                       const size_t num_elements,
                                                       const std::string& s_min,
                                                       const std::string& s_max,
                                                       const bool has_nulls) {
    auto elem_type = type.is_array() ? type.get_elem_type() : type;
    Datum min, max;
    if (elem_type.is_string()) {
      CHECK(elem_type.get_compression() == kENCODING_DICT);
      min.intval = std::stoi(s_min);
      max.intval = std::stoi(s_max);
    } else {
      min = StringToDatum(s_min, elem_type);
      max = StringToDatum(s_max, elem_type);
    }
    return std::make_shared<ChunkMetadata>(
        type, num_bytes, num_elements, ChunkStats{min, max, has_nulls}, RasterTileInfo{});
  }

  static void assertMetadataEqual(const std::shared_ptr<ChunkMetadata> left_metadata,
                                  const std::shared_ptr<ChunkMetadata> right_metadata) {
    ASSERT_EQ(*left_metadata, *right_metadata) << *left_metadata << "\n"
                                               << *right_metadata << "\n";
  }
};

TEST_F(ForeignStorageCacheQueryTest, CreateDoesNotPopulateMetadata) {
  sqlDropForeignTable();
  ASSERT_FALSE(cache->isMetadataCached(query_chunk_key1));
  ASSERT_FALSE(cache->isMetadataCached(query_chunk_key2));
  ASSERT_FALSE(cache->isMetadataCached(query_chunk_key3));
  ASSERT_FALSE(cache->hasCachedMetadataForKeyPrefix(query_chunk_key1));
  ASSERT_FALSE(cache->hasCachedMetadataForKeyPrefix(query_table_prefix));
  createTestTable();
  ASSERT_FALSE(cache->isMetadataCached(query_chunk_key1));
  ASSERT_FALSE(cache->isMetadataCached(query_chunk_key2));
  ASSERT_FALSE(cache->isMetadataCached(query_chunk_key3));
  ASSERT_FALSE(cache->hasCachedMetadataForKeyPrefix(query_chunk_key1));
  ASSERT_FALSE(cache->hasCachedMetadataForKeyPrefix(query_table_prefix));
}

TEST_F(ForeignStorageCacheQueryTest, CacheEvictAfterDrop) {
  sqlSelect();
  ASSERT_EQ(cache->getNumCachedChunks(), 3U);
  ASSERT_EQ(cache->getNumCachedMetadata(), 3U);
  sqlDropForeignTable();
  ASSERT_EQ(cache->getNumCachedChunks(), 0U);
  ASSERT_EQ(cache->getNumCachedMetadata(), 0U);
}

TEST_F(ForeignStorageCacheQueryTest, WideLogicalColumns) {
  cache->clear();
  ASSERT_EQ(cache->getNumCachedChunks(), 0U);
  ASSERT_EQ(cache->getNumCachedMetadata(), 0U);
  sqlDropForeignTable();
  sqlCreateForeignTable("(t TEXT, i INTEGER[])", "example_1", "csv");
  sqlSelect();
  // Metadata and chunk size differ because the INTEGER[] logical col expands into two
  // physical columns.
  ASSERT_EQ(cache->getNumCachedChunks(), 3U);
  ASSERT_EQ(cache->getNumCachedMetadata(), 2U);
  sqlDropForeignTable();
}

TEST_F(ForeignStorageCacheQueryTest, CacheWithLimitCachesWholeChunks) {
  sqlDropForeignTable();
  sqlCreateForeignTable(
      "(i INTEGER,  txt TEXT, txt_2 TEXT ENCODING NONE, txt_arr TEXT[])", "0_255", "csv");
  sqlAndCompareResult("SELECT SUM(i) FROM (SELECT i FROM " + default_table_name +
                          " ORDER BY i LIMIT 10);",
                      {{i(45)}});
  sqlAndCompareResult("SELECT SUM(i) FROM " + default_table_name + ";", {{i(32640)}});
}

TEST_F(ForeignStorageCacheQueryTest, ArrayTypes) {
  sqlDropForeignTable();
  const auto query = getCreateForeignTableQuery(
      "(index int, b BOOLEAN[], t TINYINT[], s SMALLINT[], i INTEGER[], bi BIGINT[], f "
      "FLOAT[], "
      "tm "
      "TIME[], tp TIMESTAMP[], "
      "d DATE[], txt TEXT[], fixedpoint DECIMAL(10,5)[])",
      {},
      "array_types",
      "csv",
      0,
      default_table_name,
      "csv");
  sql(query);
  sql("SELECT COUNT(*) FROM " + default_table_name + ";");

  auto td = cat->getMetadataForTable(default_table_name, false);
  ChunkMetadataVector metadata_vec{};
  cache->getCachedMetadataVecForKeyPrefix(metadata_vec,
                                          {cat->getCurrentDB().dbId, td->tableId});

  // clang-format off
  assertMetadataEqual(metadata_vec[0].second,
                      createMetadata(kINT, 12, 3, "1", "3", false));
  // we add 8-byte padding when 1-byte type (boolean[] and tinyint[]) varlen array col
  // inserts the first row and its array value is one of the following cases:
  // 1) is null,
  // 2) has a single elem, (i.e., {true} and {1}) or
  // 3) an empty array (i.e., {})
  // and in this test dataset, only boolean[] col matches the second case
  // --> see file_1.csv where the second column has an array having a single elem: '{true}'
  // so we need to consider the additional 8-byte adding, so 'numBytes' should become 12 (=4+8) bytes instead of 4
  assertMetadataEqual(
      metadata_vec[1].second,
      createMetadata(SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kBOOLEAN),
                     12, 3, "false", "true", false));
  assertMetadataEqual(
      metadata_vec[2].second,
      createMetadata(SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kTINYINT),
                     4, 3, "50", "120", false));
  assertMetadataEqual(
      metadata_vec[3].second,
      createMetadata(SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kSMALLINT),
                     8, 3, "20000", "31000", false));
  assertMetadataEqual(
      metadata_vec[4].second,
      createMetadata(SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kINT),
                     16, 3, "200000000", "2100000000", false));
  assertMetadataEqual(
      metadata_vec[5].second,
      createMetadata(SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kBIGINT),
                     32, 3, "9000000000000000000", "9200000000000000000", false));
  assertMetadataEqual(
      metadata_vec[6].second,
      createMetadata(SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kFLOAT),
                     16, 3, "10.100000", "1000.122986", false));
  assertMetadataEqual(
      metadata_vec[7].second,
      createMetadata(SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kTIME),
                     32, 3, "00:00:10", "10:00:00", false));
  assertMetadataEqual(
      metadata_vec[8].second,
      createMetadata(SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kTIMESTAMP),
                     32, 3, "2000-01-01 00:00:59", "2500-12-31 23:59:59", false));
  assertMetadataEqual(
      metadata_vec[9].second,
      createMetadata(SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kDATE),
                     32, 3, "2000-01-01", "2500-12-31", false));
  // Correct metadata for string dict is not yet generated 
  assertMetadataEqual(
      metadata_vec[11].second,
      createMetadata(SQLTypeInfo(kARRAY, 10, 5, false, kENCODING_NONE, 0, kDECIMAL),
                     48, 3, "1.23000", "6.78000", false));
  // clang-format on
}

class CacheDefaultTest : public DBHandlerTestFixture {};
TEST_F(CacheDefaultTest, Path) {
  auto cat = &getCatalog();
  auto cache = cat->getDataMgr().getPersistentStorageMgr()->getDiskCache();
  ASSERT_EQ(cache->getCacheDirectory(),
            to_string(BASE_PATH) + "/" + shared::kDefaultDiskCacheDirName);
}

class RecoverCacheTest : public RecoverCacheQueryTest,
                         public ::testing::WithParamInterface<WrapperType> {
 protected:
  std::string file_ext_;

  void SetUp() override {
    wrapper_type_ = GetParam();
    file_ext_ = wrapper_ext(wrapper_type_);
    RecoverCacheQueryTest::SetUp();
  }
};

TEST_P(RecoverCacheTest, RestoreCache) {
  sql(createForeignTableQuery(
      {{"t", "TEXT"}}, getDataFilesPath() + "a" + file_ext_, wrapper_type_));

  ASSERT_EQ(cache_->getNumCachedChunks(), 0U);
  ASSERT_EQ(cache_->getNumCachedMetadata(), 0U);

  auto td = cat_->getMetadataForTable(default_table_name, false);
  ChunkKey table_key{cat_->getCurrentDB().dbId, td->tableId};
  sqlAndCompareResult("SELECT COUNT(*) FROM " + default_table_name + ";", {{i(1)}});
  ASSERT_FALSE(isTableDatawrapperRestored(default_table_name));

  // Reset cache and clear memory representations (disk data persists).
  resetStorageManagerAndClearTableMemory(table_key);
  ASSERT_TRUE(isTableDatawrapperDataOnDisk(default_table_name));
  ASSERT_FALSE(isTableDatawrapperRestored(default_table_name));

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t;", {{"a"}});

  ASSERT_EQ(cache_->getNumCachedChunks(), 1U);
  ASSERT_EQ(cache_->getNumCachedMetadata(), 1U);
  ASSERT_TRUE(isTableDatawrapperRestored(default_table_name));
}

TEST_P(RecoverCacheTest, RestoreCacheFromOldWrapperMetadata) {
  sql(createForeignTableQuery(
      {{"col1", "BIGINT"}}, getDataFilesPath() + "1" + file_ext_, wrapper_type_));
  sqlAndCompareResult("SELECT COUNT(*) FROM " + default_table_name + ";", {{i(1)}});

  // Reset cache and clear memory representations (disk data persists).
  resetStorageManagerAndClearTableMemory(getTestTableKey());
  ASSERT_TRUE(isTableDatawrapperDataOnDisk(default_table_name));
  ASSERT_FALSE(isTableDatawrapperRestored(default_table_name));
  setOldDataWrapperMetadata(default_table_name, "1");

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY col1;",
                      {{i(1)}});

  ASSERT_EQ(cache_->getNumCachedChunks(), size_t(1));
  ASSERT_EQ(cache_->getNumCachedMetadata(), size_t(1));
  ASSERT_TRUE(isTableDatawrapperRestored(default_table_name));
}

INSTANTIATE_TEST_SUITE_P(RecoverCacheParameterizedTests,
                         RecoverCacheTest,
                         ::testing::ValuesIn(local_wrappers),
                         [](const auto& param_info) { return param_info.param; });

class DataWrapperRecoverCacheQueryTest
    : public RecoverCacheQueryTest,
      public ::testing::WithParamInterface<WrapperType> {
 protected:
  std::string file_ext_;

  void SetUp() override {
    wrapper_type_ = GetParam();
    file_ext_ = wrapper_ext(wrapper_type_);
    RecoverCacheQueryTest::SetUp();
  }

  std::string getWrapperFileExt() const {
    return is_regex(wrapper_type_) ? "csv" : wrapper_type_;
  }
};

TEST_P(DataWrapperRecoverCacheQueryTest, RecoverThenPopulateDataWrappersOnDemand) {
  bool cache_during_scan = (wrapper_type_ == "csv" || wrapper_type_ == "regex_parser");

  sql(createForeignTableQuery(
      {{"col1", "BIGINT"}}, getDataFilesPath() + "1" + file_ext_, wrapper_type_));

  auto td = cat_->getMetadataForTable(default_table_name, false);
  ChunkKey key{cat_->getCurrentDB().dbId, td->tableId, 1, 0};
  ChunkKey table_key{cat_->getCurrentDB().dbId, td->tableId};

  sqlAndCompareResult("SELECT COUNT(*) FROM " + default_table_name + ";", {{i(1)}});
  // Cache now has metadata only.
  ASSERT_EQ(cache_->getNumCachedMetadata(), 1U);
  ASSERT_EQ(cache_->getNumCachedChunks(), cache_during_scan ? 1U : 0U);
  ASSERT_TRUE(psm_->getForeignStorageMgr()->hasDataWrapperForChunk(key));

  // Reset cache and clear memory representations.
  resetStorageManagerAndClearTableMemory(table_key);

  ASSERT_TRUE(isTableDatawrapperDataOnDisk(default_table_name));
  if (wrapper_type_ != "csv") {
    ASSERT_TRUE(compareTableDatawrapperMetadataToFile(
        default_table_name, getWrapperMetadataPath("1", getWrapperFileExt())));
  }

  // This query should hit recovered disk data and not need to create datawrappers.
  sqlAndCompareResult("SELECT COUNT(*) FROM " + default_table_name + ";", {{i(1)}});

  ASSERT_EQ(cache_->getNumCachedMetadata(), 1U);
  ASSERT_EQ(cache_->getNumCachedChunks(), cache_during_scan ? 1U : 0U);
  ASSERT_TRUE(psm_->getForeignStorageMgr()->hasDataWrapperForChunk(key));

  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";", {{i(1)}});
  ASSERT_EQ(cache_->getNumCachedChunks(), 1U);
  sqlDropForeignTable();
}

// Check that datawrapper metadata is generated and restored correctly when appending
// data
TEST_P(DataWrapperRecoverCacheQueryTest, AppendData) {
  int fragment_size = 2;
  // Create initial files and tables
  bf::remove_all(getDataFilesPath() + "append_tmp");

  recursive_copy(getDataFilesPath() + "append_before", getDataFilesPath() + "append_tmp");
  auto file_path = getDataFilesPath() + "append_tmp/single_file" + file_ext_;

  sql(createForeignTableQuery({{"i", "BIGINT"}},
                              file_path,
                              wrapper_type_,
                              {{"FRAGMENT_SIZE", std::to_string(fragment_size)},
                               {"REFRESH_UPDATE_TYPE", "APPEND"}},
                              default_table_name,
                              {},
                              0));

  auto td = cat_->getMetadataForTable(default_table_name, false);
  ChunkKey key{cat_->getCurrentDB().dbId, td->tableId, 1, 0};
  ChunkKey table_key{cat_->getCurrentDB().dbId, td->tableId};

  std::string select = "SELECT * FROM "s + default_table_name + " ORDER BY i;";
  // Read from table
  sqlAndCompareResult(select, {{i(1)}, {i(2)}});

  ASSERT_TRUE(isTableDatawrapperDataOnDisk(default_table_name));
  ASSERT_TRUE(compareTableDatawrapperMetadataToFile(
      default_table_name, getWrapperMetadataPath("append_before", getWrapperFileExt())));

  // Reset cache and clear memory representations.
  resetStorageManagerAndClearTableMemory(table_key);

  // Modify tables on disk
  bf::remove_all(getDataFilesPath() + "append_tmp");
  recursive_copy(getDataFilesPath() + "append_after", getDataFilesPath() + "append_tmp");
  // Recreate table for ODBC data wrappers
  if (is_odbc(wrapper_type_)) {
    createODBCSourceTable(
        default_table_name, {{"i", "BIGINT"}}, file_path, wrapper_type_);
  }

  // Refresh command
  sql("REFRESH FOREIGN TABLES " + default_table_name + ";");
  // Read new data
  sqlAndCompareResult(select, {{i(1)}, {i(2)}, {i(3)}, {i(4)}, {i(5)}});

  // Metadata file should be updated
  ASSERT_TRUE(isTableDatawrapperDataOnDisk(default_table_name));
  ASSERT_TRUE(compareTableDatawrapperMetadataToFile(
      default_table_name, getWrapperMetadataPath("append_after", getWrapperFileExt())));

  bf::remove_all(getDataFilesPath() + "append_tmp");
  sqlDropForeignTable();
}

INSTANTIATE_TEST_SUITE_P(DataWrapperRecoverCacheQueryTest,
                         DataWrapperRecoverCacheQueryTest,
                         ::testing::ValuesIn(local_wrappers),
                         [](const auto& param_info) { return param_info.param; });

class MockDataWrapper : public foreign_storage::MockForeignDataWrapper {
 public:
  MockDataWrapper() : throw_on_metadata_scan_(false), throw_on_chunk_fetch_(false) {}

  void populateChunkMetadata(ChunkMetadataVector& chunk_metadata_vector) override {
    if (throw_on_metadata_scan_) {
      throw std::runtime_error{"populateChunkMetadata mock exception"};
    } else {
      parent_data_wrapper_->populateChunkMetadata(chunk_metadata_vector);
    }
  }

  void populateChunkBuffers(const ChunkToBufferMap& required_buffers,
                            const ChunkToBufferMap& optional_buffers,
                            AbstractBuffer* delete_buffer) override {
    if (throw_on_chunk_fetch_) {
      throw std::runtime_error{"populateChunkBuffers mock exception"};
    } else {
      parent_data_wrapper_->populateChunkBuffers(required_buffers, optional_buffers);
    }
  }

  void setParentWrapper(
      std::shared_ptr<ForeignDataWrapper> parent_data_wrapper) override {
    parent_data_wrapper_ = parent_data_wrapper;
  }

  void unsetParentWrapper() override { parent_data_wrapper_ = nullptr; }

  void throwOnMetadataScan(bool throw_on_metadata_scan) {
    throw_on_metadata_scan_ = throw_on_metadata_scan;
  }

  void throwOnChunkFetch(bool throw_on_chunk_fetch) {
    throw_on_chunk_fetch_ = throw_on_chunk_fetch;
  }

  std::string getSerializedDataWrapper() const override {
    return parent_data_wrapper_->getSerializedDataWrapper();
  }

  void restoreDataWrapperInternals(const std::string& file_path,
                                   const ChunkMetadataVector& chunk_metadata) override {
    parent_data_wrapper_->restoreDataWrapperInternals(file_path, chunk_metadata);
  }

  bool isRestored() const override { return parent_data_wrapper_->isRestored(); }

  void validateServerOptions(const ForeignServer* foreign_server) const override {
    parent_data_wrapper_->validateServerOptions(foreign_server);
  }

  void validateTableOptions(const ForeignTable* foreign_table) const override {
    parent_data_wrapper_->validateTableOptions(foreign_table);
  }

  const std::set<std::string_view>& getSupportedTableOptions() const override {
    return supported_table_options_;
  }

  void validateUserMappingOptions(const UserMapping* user_mapping,
                                  const ForeignServer* foreign_server) const override {
    parent_data_wrapper_->validateUserMappingOptions(user_mapping, foreign_server);
  }

  void validateSchema(const std::list<ColumnDescriptor>& columns,
                      const ForeignTable* foreign_table) const override {
    parent_data_wrapper_->validateSchema(columns, foreign_table);
  };

  ParallelismLevel getCachedParallelismLevel() const override {
    return parent_data_wrapper_->getCachedParallelismLevel();
  }

  ParallelismLevel getNonCachedParallelismLevel() const override {
    return parent_data_wrapper_->getNonCachedParallelismLevel();
  }

  const std::set<std::string_view>& getSupportedUserMappingOptions() const override {
    return supported_user_mapping_options_;
  }

 protected:
  std::shared_ptr<foreign_storage::ForeignDataWrapper> parent_data_wrapper_;
  std::atomic<bool> throw_on_metadata_scan_;
  std::atomic<bool> throw_on_chunk_fetch_;
  std::set<std::string_view> supported_table_options_;
  std::set<std::string_view> supported_user_mapping_options_;
};

class ScheduledRefreshTest : public RefreshTests {
 protected:
  static void SetUpTestSuite() {
    createDBHandler();
    foreign_storage::ForeignTableRefreshScheduler::setWaitDuration(1);
  }

  static void TearDownTestSuite() { stopScheduler(); }

  static void startScheduler() {
    is_program_running_ = true;
    foreign_storage::ForeignTableRefreshScheduler::start(is_program_running_);
    ASSERT_TRUE(foreign_storage::ForeignTableRefreshScheduler::isRunning());
  }

  static void stopScheduler() {
    is_program_running_ = false;
    foreign_storage::ForeignTableRefreshScheduler::stop();
    ASSERT_FALSE(foreign_storage::ForeignTableRefreshScheduler::isRunning());
    foreign_storage::ForeignTableRefreshScheduler::resetHasRefreshedTable();
  }

  void SetUp() override {
    // Set current time to a fixed value for the tests
    foreign_storage::RefreshTimeCalculator::setMockCurrentTime(getFixedCurrentTime());

    g_enable_seconds_refresh = true;
    ForeignTableTest::SetUp();
    boost::filesystem::create_directory(REFRESH_TEST_DIR);
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name + ";");
    foreign_storage::ForeignTableRefreshScheduler::resetHasRefreshedTable();
    startScheduler();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    foreign_storage::RefreshTimeCalculator::resetMockCurrentTime();

    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name + ";");
    boost::filesystem::remove_all(REFRESH_TEST_DIR);
    ForeignTableTest::TearDown();
  }

  void setTestFile(const std::string& file_name) {
    bf::copy_file(getDataFilesPath() + "/" + file_name,
                  REFRESH_TEST_DIR + "/test.csv",
#if 107400 <= BOOST_VERSION
                  bf::copy_options::overwrite_existing
#else
                  bf::copy_option::overwrite_if_exists
#endif
    );
  }

  std::string getCurrentTimeString(int32_t delay) {
    std::time_t timestamp = getFixedCurrentTime() + delay;
    std::tm* gmt_time = std::gmtime(&timestamp);
    constexpr int buffer_size = 256;
    char buffer[buffer_size];
    std::strftime(buffer, buffer_size, "%Y-%m-%d %H:%M:%S", gmt_time);
    return std::string{buffer};
  }

  std::string getCreateScheduledRefreshTableQuery(
      const std::string& refresh_interval,
      const std::string& update_type = "all",
      int32_t sec_from_now = 1,
      const std::string& timing_type = "scheduled") {
    auto start_date_time = getCurrentTimeString(sec_from_now);
    auto test_file_path = boost::filesystem::canonical(REFRESH_TEST_DIR) / "test.csv";
    std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                        " (i INTEGER) server "
                        "default_local_delimited with (file_path = '" +
                        test_file_path.string() + "', refresh_update_type = '" +
                        update_type + "', refresh_timing_type = '" + timing_type +
                        "', refresh_start_date_time = '" + start_date_time + "'";
    if (!refresh_interval.empty()) {
      query += ", refresh_interval = '" + refresh_interval + "'";
    }
    query += ");";
    return query;
  }

  void waitForSchedulerRefresh(bool reset_refreshed_table_flag = true) {
    if (foreign_storage::ForeignTableRefreshScheduler::isRunning()) {
      constexpr size_t max_check_count = 10;
      size_t count = 0;
      if (reset_refreshed_table_flag) {
        foreign_storage::ForeignTableRefreshScheduler::resetHasRefreshedTable();
      }
      while (!foreign_storage::ForeignTableRefreshScheduler::hasRefreshedTable() &&
             count < max_check_count) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        count++;
      }
      if (!foreign_storage::ForeignTableRefreshScheduler::hasRefreshedTable()) {
        throw std::runtime_error{
            "Max wait time for scheduled table refresh has been exceeded."};
      }
    }
  }

  /**
   * For some test cases, a wait is done for two refresh cycles in order to ensure
   * that a refresh is done, at least once, using new file content. For instance,
   * if a test case executes the following sequence of operations:
   * 1. Update foreign table file content
   * 2. Wait for scheduled refresh to complete
   * 3. Query foreign table and assert new content
   *
   * Step 3 may return old content if the last scheduled refresh began before
   * and ended after step 1. Running step 2 twice ensures that, in this case,
   * a second refresh that picks up new file content occurs before running the
   * query in step 3.
   */
  void waitTwoRefreshCycles() {
    waitForSchedulerRefresh();
    waitForSchedulerRefresh();
  }

  int64_t getFixedCurrentTime() {
    return foreign_storage::RefreshTimeCalculator::getCurrentTime();
  }

  void forwardTime(int64_t seconds_count) {
    foreign_storage::RefreshTimeCalculator::setMockCurrentTime(getFixedCurrentTime() +
                                                               seconds_count);
  }

  inline static const std::string REFRESH_TEST_DIR{"./fsi_scheduled_refresh_test"};
  inline static std::atomic<bool> is_program_running_;
};

TEST_F(ScheduledRefreshTest, BatchMode) {
  setTestFile("0.csv");
  auto query = getCreateScheduledRefreshTableQuery("1S");
  sql(query);
  sqlAndCompareResult(default_select, {{i(0)}});

  forwardTime(5);
  setTestFile("1.csv");
  waitTwoRefreshCycles();

  sqlAndCompareResult(default_select, {{i(1)}});
}

TEST_F(ScheduledRefreshTest, AppendMode) {
  setTestFile("1.csv");
  auto query = getCreateScheduledRefreshTableQuery("1S", "append");
  sql(query);
  sqlAndCompareResult(default_select, {{i(1)}});

  forwardTime(5);
  setTestFile("two_row_1_2.csv");
  waitTwoRefreshCycles();

  sqlAndCompareResult(default_select, {{i(1)}, {i(2)}});
}

TEST_F(ScheduledRefreshTest, OnlyStartDateTime) {
  stopScheduler();
  setTestFile("0.csv");
  auto query = getCreateScheduledRefreshTableQuery("", "all");
  sql(query);
  sqlAndCompareResult(default_select, {{i(0)}});

  forwardTime(5);
  setTestFile("1.csv");
  startScheduler();
  waitForSchedulerRefresh(false);
  sqlAndCompareResult(default_select, {{i(1)}});
}

TEST_F(ScheduledRefreshTest, StartDateTimeInThePast) {
  setTestFile("0.csv");
  auto query = getCreateScheduledRefreshTableQuery("1S", "all", -60);
  queryAndAssertException(query, "REFRESH_START_DATE_TIME cannot be a past date time.");
}

TEST_F(ScheduledRefreshTest, InvalidInterval) {
  setTestFile("0.csv");
  auto query = getCreateScheduledRefreshTableQuery("10A");
  queryAndAssertException(query,
                          "Invalid value provided for the REFRESH_INTERVAL option.");
}

TEST_F(ScheduledRefreshTest, InvalidRefreshTimingType) {
  setTestFile("0.csv");
  auto query = getCreateScheduledRefreshTableQuery("1S", "all", 1, "invalid");
  queryAndAssertException(query,
                          "Invalid value provided for the REFRESH_TIMING_TYPE "
                          "option. Value must be \"MANUAL\" or \"SCHEDULED\".");
}

TEST_F(ScheduledRefreshTest, MissingStartDateTime) {
  setTestFile("0.csv");
  auto test_file_path = boost::filesystem::canonical(REFRESH_TEST_DIR) / "test.csv";
  std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                      " (i INTEGER) "
                      "server default_local_delimited with (file_path = '" +
                      test_file_path.string() +
                      "', "
                      "refresh_timing_type = 'scheduled');";
  queryAndAssertException(query,
                          "REFRESH_START_DATE_TIME option must be provided "
                          "for scheduled refreshes.");
}

TEST_F(ScheduledRefreshTest, InvalidStartDateTime) {
  setTestFile("0.csv");
  auto test_file_path = boost::filesystem::canonical(REFRESH_TEST_DIR) / "test.csv";
  std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                      " (i INTEGER) "
                      "server default_local_delimited with (file_path = '" +
                      test_file_path.string() +
                      "', "
                      "refresh_timing_type = 'scheduled', refresh_start_date_time = "
                      "'invalid_date_time');";
  queryAndAssertException(query, "Invalid TIMESTAMP string (INVALID_DATE_TIME)");
}

TEST_F(ScheduledRefreshTest, SchedulerStop) {
  setTestFile("0.csv");
  auto query = getCreateScheduledRefreshTableQuery("1S");
  sql(query);
  sqlAndCompareResult(default_select, {{i(0)}});

  stopScheduler();
  forwardTime(5);
  setTestFile("1.csv");
  waitForSchedulerRefresh(false);
  sqlAndCompareResult(default_select, {{i(0)}});

  startScheduler();
  waitForSchedulerRefresh(false);
  sqlAndCompareResult(default_select, {{i(1)}});
}

TEST_F(ScheduledRefreshTest, PostEvictionError) {
  setTestFile("0.csv");
  auto query = getCreateScheduledRefreshTableQuery("1S");
  sql(query);
  sqlAndCompareResult(default_select, {{i(0)}});

  auto& catalog = getCatalog();
  auto foreign_storage_mgr =
      catalog.getDataMgr().getPersistentStorageMgr()->getForeignStorageMgr();
  auto table = catalog.getMetadataForTable(default_table_name, false);

  auto mock_data_wrapper = std::make_shared<MockDataWrapper>();
  mock_data_wrapper->throwOnChunkFetch(true);
  foreign_storage_mgr->setDataWrapper({catalog.getDatabaseId(), table->tableId},
                                      mock_data_wrapper);

  forwardTime(5);
  setTestFile("1.csv");
  waitTwoRefreshCycles();
  mock_data_wrapper->throwOnChunkFetch(false);

  // Assert that new data is fetched
  sqlAndCompareResult(default_select, {{i(1)}});
}

TEST_F(ScheduledRefreshTest, SecondsIntervalDisabled) {
  g_enable_seconds_refresh = false;
  setTestFile("0.csv");
  auto query = getCreateScheduledRefreshTableQuery("10S");
  queryAndAssertException(query,
                          "Invalid value provided for the REFRESH_INTERVAL option.");
}

class ScheduledRefreshIntervalTest : public ScheduledRefreshTest,
                                     public ::testing::WithParamInterface<std::string> {
 protected:
  int64_t getIntervalSecondsDuration() {
    const auto& interval_str = GetParam();
    int64_t interval_seconds_duration{0};
    if (interval_str == "10S") {
      interval_seconds_duration = 10;
    } else if (interval_str == "10H") {
      interval_seconds_duration = 10 * 60 * 60;
    } else if (interval_str == "10D") {
      interval_seconds_duration = 10 * 60 * 60 * 24;
    } else {
      UNREACHABLE() << "Unexpected interval: " << interval_str;
    }
    return interval_seconds_duration;
  }
};

TEST_P(ScheduledRefreshIntervalTest, DifferentIntervalTypes) {
  stopScheduler();
  constexpr int32_t seconds_delay{1};
  setTestFile("0.csv");
  auto query = getCreateScheduledRefreshTableQuery(GetParam(), "all", seconds_delay);
  sql(query);
  auto start_time = getFixedCurrentTime() + seconds_delay;

  forwardTime(5);
  startScheduler();
  waitForSchedulerRefresh(false);
  auto refresh_end_time = getFixedCurrentTime();

  auto [last_refresh_time, next_refresh_time] = getLastAndNextRefreshTimes();
  ASSERT_EQ(refresh_end_time, last_refresh_time);

  // Next refresh time should be set based on interval
  ASSERT_EQ(start_time + getIntervalSecondsDuration(), next_refresh_time);
}

INSTANTIATE_TEST_SUITE_P(DifferentIntervalTypes,
                         ScheduledRefreshIntervalTest,
                         ::testing::Values("10S", "10H", "10D"),
                         [](const auto& param_info) { return param_info.param; });

class QueryEngineCacheInvalidationTest
    : public ScheduledRefreshTest,
      public ::testing::WithParamInterface<ScheduledRefreshFlag> {
 protected:
  void SetUp() override {
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name + "_1;");
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name + "_2;");
    ScheduledRefreshTest::SetUp();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name + "_1;");
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name + "_2;");
    ScheduledRefreshTest::TearDown();
  }

  void setTestDir(const std::string& src_dir_name) {
    bf::remove_all(REFRESH_TEST_DIR);
    recursive_copy(getDataFilesPath() + src_dir_name, REFRESH_TEST_DIR);
  }

  std::string getCreateScheduledRefreshTableQuery(const std::string& table_name) {
    auto start_date_time = getCurrentTimeString(1);
    auto test_file_path = boost::filesystem::canonical(REFRESH_TEST_DIR);
    std::string query = "CREATE FOREIGN TABLE " + table_name +
                        " (txt TEXT) server "
                        "default_local_parquet with (file_path = '" +
                        test_file_path.string() +
                        "', refresh_update_type = 'append', refresh_timing_type = "
                        "'scheduled', refresh_start_date_time = '" +
                        start_date_time +
                        "', refresh_interval = '1S', fragment_size = 2);";
    return query;
  }

  std::string getCreateTableQuery(const std::string& table_name) {
    auto test_file_path = boost::filesystem::canonical(REFRESH_TEST_DIR);
    std::string query = "CREATE FOREIGN TABLE " + table_name +
                        " (txt TEXT) server "
                        "default_local_parquet with (file_path = '" +
                        test_file_path.string() + "', refresh_update_type = 'append'," +
                        "fragment_size = 2);";
    return query;
  }

  void createForeignTestTable(const std::string& table_name) {
    const auto& use_scheduled_refresh = GetParam();
    if (use_scheduled_refresh) {
      sql(getCreateScheduledRefreshTableQuery(table_name));
    } else {
      sql(getCreateTableQuery(table_name));
    }
  }

  void refreshForeignTables(const std::vector<std::string>& table_names) {
    const auto& use_scheduled_refresh = GetParam();
    if (use_scheduled_refresh) {
      waitTwoRefreshCycles();
    } else {
      for (const auto& table_name : table_names) {
        sql("REFRESH FOREIGN TABLES " + table_name + "  WITH (evict = true) ;");
      }
    }
  }
};

INSTANTIATE_TEST_SUITE_P(ScheduledAndNonScheduledRefreshTest,
                         QueryEngineCacheInvalidationTest,
                         ::testing::Values(true, false),
                         [](const auto& param_info) {
                           return (param_info.param) ? "ScheduledRefresh"
                                                     : "ManualRefresh";
                         });

TEST_P(QueryEngineCacheInvalidationTest, StringDictAppendRefreshWithJoinQuery) {
  const auto& use_scheduled_refresh = GetParam();
  // TODO: Remove the skipping of the test once outstanding issues with
  // ScheduledRefreshTest are resolved.
  if (use_scheduled_refresh) {
    GTEST_SKIP();
  }
  setTestDir("append_before/parquet_string_dir/");
  createForeignTestTable("" + default_table_name + "_1");
  createForeignTestTable("" + default_table_name + "_2");
  std::string join_query = "SELECT t1.txt, t2.txt FROM " + default_table_name +
                           "_1 AS t1 JOIN " + default_table_name +
                           "_2 "
                           "AS t2 ON t1.txt = t2.txt ORDER BY t1.txt;";
  {
    TQueryResult result;
    sql(result, join_query);
    assertResultSetEqual({{"a", "a"}, {"aa", "aa"}, {"aaa", "aaa"}}, result);
  }
  setTestDir("append_after/parquet_string_dir/");
  refreshForeignTables({"" + default_table_name + "_1", "" + default_table_name + "_2"});
  {
    TQueryResult result;
    sql(result, join_query);
    assertResultSetEqual({{"a", "a"},
                          {"aa", "aa"},
                          {"aaa", "aaa"},
                          {"aaaa", "aaaa"},
                          {"aaaaa", "aaaaa"},
                          {"aaaaaa", "aaaaaa"}},
                         result);
  }
}

class SchemaMismatchTest : public ForeignTableTest,
                           public TempDirManager,
                           public ::testing::WithParamInterface<WrapperType> {
 protected:
  FileExtType ext_;

  virtual void setTestFile(const std::string& file_name,
                           const std::string& ext,
                           const std::vector<ColumnPair>& table_schema) {
    bf::copy_file(getDataFilesPath() + file_name + ext,
                  test_temp_dir + TEMP_FILE + ext,
#if 107400 <= BOOST_VERSION
                  bf::copy_options::overwrite_existing
#else
                  bf::copy_option::overwrite_if_exists
#endif
    );
  }

  void SetUp() override {
    wrapper_type_ = GetParam();
    ext_ = wrapper_ext(wrapper_type_);
    ForeignTableTest::SetUp();
    sqlDropForeignTable();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sqlDropForeignTable();
    ForeignTableTest::TearDown();
  }

  inline static const std::string TEMP_FILE{default_file_name};
};

INSTANTIATE_TEST_SUITE_P(DataWrapperParameterization,
                         SchemaMismatchTest,
                         ::testing::ValuesIn(file_wrappers),
                         [](const auto& info) { return info.param; });

TEST_P(SchemaMismatchTest, FileHasTooManyColumns_Create) {
  foreign_storage::OptionsMap options;
  // Use a line regex that matches two columns
  if (is_regex(wrapper_type_)) {
    options["LINE_REGEX"] = get_line_regex(2);
  }
  sql(createForeignTableQuery({{"i", "BIGINT"}},
                              getDataFilesPath() + "two_col_1_2" + ext_,
                              wrapper_type_,
                              options));
  queryAndAssertException("SELECT COUNT(*) FROM " + default_table_name + ";",
                          "Mismatched number of logical columns: (expected 1 "
                          "columns, has 2): in file '" +
                              getDataFilesPath() + "two_col_1_2" + ext_ + "'");
}

TEST_P(SchemaMismatchTest, FileHasTooFewColumns_Create) {
  foreign_storage::OptionsMap options;
  // Use a line regex that matches only one column
  if (is_regex(wrapper_type_)) {
    options["LINE_REGEX"] = get_line_regex(1);
  }
  sql(createForeignTableQuery({{"i", "BIGINT"}, {"i2", "BIGINT"}},
                              getDataFilesPath() + "0" + ext_,
                              wrapper_type_,
                              options));
  queryAndAssertException("SELECT COUNT(*) FROM " + default_table_name + ";",
                          "Mismatched number of logical columns: (expected 2 "
                          "columns, has 1): in file '" +
                              getDataFilesPath() + "0" + ext_ + "'");
}

TEST_P(SchemaMismatchTest, FileHasTooFewColumns_Repeat) {
  foreign_storage::OptionsMap options{{"REFRESH_UPDATE_TYPE", "APPEND"}};
  // Use a line regex that matches only one column
  if (is_regex(wrapper_type_)) {
    options["LINE_REGEX"] = get_line_regex(1);
  }
  sql(createForeignTableQuery({{"i", "BIGINT"}, {"i2", "BIGINT"}},
                              getDataFilesPath() + "0" + ext_,
                              wrapper_type_,
                              options));
  queryAndAssertException("SELECT COUNT(*) FROM " + default_table_name + ";",
                          "Mismatched number of logical columns: (expected 2 "
                          "columns, has 1): in file '" +
                              getDataFilesPath() + "0" + ext_ + "'");
  queryAndAssertException("SELECT COUNT(*) FROM " + default_table_name + ";",
                          "Mismatched number of logical columns: (expected 2 "
                          "columns, has 1): in file '" +
                              getDataFilesPath() + "0" + ext_ + "'");
}

TEST_P(SchemaMismatchTest, FileHasTooManyColumns_Refresh) {
  foreign_storage::OptionsMap options;
  // Use a line regex that matches two columns
  if (is_regex(wrapper_type_)) {
    options["LINE_REGEX"] = get_line_regex(2);
  }
  setTestFile("0", ext_, {{"i", "BIGINT"}});
  sql(createForeignTableQuery(
      {{"i", "BIGINT"}}, test_temp_dir + TEMP_FILE + ext_, wrapper_type_, options));
  sql("SELECT COUNT(*) FROM " + default_table_name + ";");
  if (is_regex(wrapper_type_)) {
    // Mismatch between file content and regex should result in rows with all null values
    sqlAndCompareResult("SELECT * FROM " + default_table_name + ";", {{NULL_BIGINT}});
  }
  setTestFile("two_col_1_2", ext_, {{"i", "BIGINT"}});
  queryAndAssertException("REFRESH FOREIGN TABLES " + default_table_name + ";",
                          "Mismatched number of logical columns: (expected 1 "
                          "columns, has 2): in file '" +
                              test_temp_dir + TEMP_FILE + ext_ + "'");
}

TEST_P(SchemaMismatchTest, FileHasTooFewColumns_Refresh) {
  foreign_storage::OptionsMap options;
  // Use a line regex that matches only one column
  if (is_regex(wrapper_type_)) {
    options["LINE_REGEX"] = get_line_regex(1);
  }
  setTestFile("two_col_1_2", ext_, {{"i", "BIGINT"}, {"i2", "BIGINT"}});
  sql(createForeignTableQuery({{"i", "BIGINT"}, {"i2", "BIGINT"}},
                              test_temp_dir + TEMP_FILE + ext_,
                              wrapper_type_,
                              options));
  sql("SELECT COUNT(*) FROM " + default_table_name + ";");
  if (is_regex(wrapper_type_)) {
    // Mismatch between file content and regex should result in rows with all null values
    sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                        {{NULL_BIGINT, NULL_BIGINT}});
  }
  setTestFile("0", ext_, {{"i", "BIGINT"}, {"i2", "BIGINT"}});
  queryAndAssertException("REFRESH FOREIGN TABLES " + default_table_name + ";",
                          "Mismatched number of logical columns: (expected 2 "
                          "columns, has 1): in file '" +
                              test_temp_dir + TEMP_FILE + ext_ + "'");
}

#ifdef EE_FSI_ODBC
class DifferentTableSchemaOdbcTest : public SchemaMismatchTest {
 protected:
  void setTestFile(const std::string& file_name,
                   const std::string& ext,
                   const std::vector<ColumnPair>& table_schema) override {
    SchemaMismatchTest::setTestFile(file_name, ext, table_schema);
    if (is_odbc(GetParam())) {
      createODBCSourceTable(
          default_table_name, table_schema, test_temp_dir + TEMP_FILE + ext, GetParam());
    }
  }
};

INSTANTIATE_TEST_SUITE_P(DataWrapperParameterization,
                         DifferentTableSchemaOdbcTest,
                         ::testing::ValuesIn(odbc_wrappers),
                         [](const auto& info) { return info.param; });

TEST_P(DifferentTableSchemaOdbcTest, FileHasMoreColumns_Create) {
  // This case is legal in odbc and illegal (currently) for csv/parquet.
  createODBCSourceTable(default_table_name,
                        {{"i", "BIGINT"}, {"i2", "BIGINT"}},
                        getDataFilesPath() + "two_col_1_2" + ext_,
                        wrapper_type_);
  sql("CREATE FOREIGN TABLE "s + default_table_name +
      "(i BIGINT) SERVER temp_odbc WITH (sql_select = 'select i from " +
      getOdbcTableName(default_table_name, wrapper_type_) + "', sql_order_by = 'i');");
  sqlAndCompareResult("SELECT * FROM "s + default_table_name, {{i(1)}});
}

TEST_P(DifferentTableSchemaOdbcTest, FileHasTooFewColumns_Create) {
  if (GetParam() == "snowflake") {
    GTEST_SKIP() << "Test snowflake err required";
  }

  createODBCSourceTable(default_table_name,
                        {{"i", "BIGINT"}},
                        getDataFilesPath() + "0" + ext_,
                        wrapper_type_);
  sql("CREATE FOREIGN TABLE "s + default_table_name +
      "(i BIGINT, i2 BIGINT) SERVER temp_odbc WITH (sql_select "
      "= 'select i, i2 from " +
      getOdbcTableName(default_table_name, wrapper_type_) +
      "', sql_order_by = 'i, i2');");
  queryAndAssertExceptionWithParam(
      "SELECT * FROM "s + default_table_name,
      wrapper_type_,
      {{"sqlite",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] "
        "[Odbc error SQLSTATE = [HY000]. Native Error Code = [1]. Details:\"no such "
        "column: i2 (1)\"] .Extra details [select i, i2 from " +
            default_table_name + "]"},
       {"postgres",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] "
        "[Odbc error SQLSTATE = [42703]. Native Error Code = [1]. Details:\"ERROR: "
        "column \"i2\" does not exist;\nNo query has been executed with that "
        "handle\"]"},
       {"redshift",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] [Odbc error "
        "SQLSTATE = [42703]. Native Error Code = [30]. Details:\"[Amazon][Amazon "
        "Redshift] (30) Error occurred while trying to execute a query: [SQLState 42703] "
        "ERROR:  column \"i2\" does not exist in " +
            default_table_name +
            "\n\"] .Extra details "
            "[select i, i2 from " +
            getOdbcTableName(default_table_name, "redshift") + "]"},
       {"bigquery",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] [Odbc error "
        "SQLSTATE = [42000]. Native Error Code = [70]. Details:\"[Simba][BigQuery] (70) "
        "Invalid query: Unrecognized name: i2 at [1:11]\"] .Extra details [select i, i2 "
        "from " +
            getOdbcTableName(default_table_name, "bigquery") + "]"},
       {"hive",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] [Odbc error "
        "SQLSTATE = [42000]. Native Error Code = [80]. Details:\"[Cloudera][Hardy] (80) "
        "Syntax or semantic analysis error thrown in server while executing query. Error "
        "message from server: Error while compiling statement: FAILED: SemanticException "
        "[Error 10004]: Line 1:10 Invalid table alias or column reference 'i2': "
        "(possible column names are: i)\"] .Extra details [select i, i2 from " +
            getOdbcTableName(default_table_name, "hive") + "]"}});
}

TEST_P(DifferentTableSchemaOdbcTest, FileHasMoreColumns_Refresh) {
  setTestFile("two_col_1_2", ext_, {{"i", "BIGINT"}, {"i2", "BIGINT"}});
  createODBCSourceTable(default_table_name,
                        {{"i", "BIGINT"}, {"i2", "BIGINT"}},
                        test_temp_dir + TEMP_FILE + ext_,
                        wrapper_type_);
  sql("CREATE FOREIGN TABLE "s + default_table_name +
      "(i BIGINT) SERVER temp_odbc WITH (sql_select = 'select i from " +
      getOdbcTableName(default_table_name, GetParam()) + "', sql_order_by = 'i');");
  sqlAndCompareResult("SELECT * FROM "s + default_table_name, {{i(1)}});
}

TEST_P(DifferentTableSchemaOdbcTest, FileHasTooFewColumns_Refresh) {
  if (GetParam() == "snowflake") {
    GTEST_SKIP() << "Test snowflake err required";
  }
  setTestFile("0", ext_, {{"i", "BIGINT"}});
  createODBCSourceTable(default_table_name,
                        {{"i", "BIGINT"}},
                        test_temp_dir + TEMP_FILE + ext_,
                        wrapper_type_);

  sql("CREATE FOREIGN TABLE "s + default_table_name +
      "(i BIGINT, i2 BIGINT) SERVER temp_odbc WITH (sql_select "
      "= 'select i, i2 from " +
      getOdbcTableName(default_table_name, wrapper_type_) +
      "', sql_order_by = 'i, i2');");

  queryAndAssertExceptionWithParam(
      "SELECT * FROM "s + default_table_name,
      wrapper_type_,
      {{"sqlite",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] "
        "[Odbc error SQLSTATE = [HY000]. Native Error Code = [1]. Details:\"no such "
        "column: i2 (1)\"] .Extra details [select i, i2 from " +
            default_table_name + "]"},
       {"postgres",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] "
        "[Odbc error SQLSTATE = [42703]. Native Error Code = [1]. Details:\"ERROR: "
        "column \"i2\" does not exist;\nNo query has been executed with that "
        "handle\"]"},
       {"redshift",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] [Odbc error "
        "SQLSTATE = [42703]. Native Error Code = [30]. Details:\"[Amazon][Amazon "
        "Redshift] (30) Error occurred while trying to execute a query: [SQLState 42703] "
        "ERROR:  column \"i2\" does not exist in " +
            default_table_name +
            "\n\"] .Extra details "
            "[select i, i2 from " +
            getOdbcTableName(default_table_name, "redshift") + "]"},
       {"bigquery",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] [Odbc error "
        "SQLSTATE = [42000]. Native Error Code = [70]. Details:\"[Simba][BigQuery] (70) "
        "Invalid query: Unrecognized name: i2 at [1:11]\"] .Extra details [select i, i2 "
        "from " +
            getOdbcTableName(default_table_name, "bigquery") + "]"},
       {"hive",
        "Error: recieved code [-1]. Expected [0] or [1]\n:Type[SQL_ERROR] [Odbc error "
        "SQLSTATE = [42000]. Native Error Code = [80]. Details:\"[Cloudera][Hardy] (80) "
        "Syntax or semantic analysis error thrown in server while executing query. Error "
        "message from server: Error while compiling statement: FAILED: SemanticException "
        "[Error 10004]: Line 1:10 Invalid table alias or column reference 'i2': "
        "(possible column names are: i)\"] .Extra details [select i, i2 from " +
            getOdbcTableName(default_table_name, "hive") + "]"}});
}
#endif

class AlterForeignTableTest : public ScheduledRefreshTest {
 protected:
  void createScheduledTable(const std::string& timing_type = "",
                            const std::string& refresh_interval = "",
                            const std::string& update_type = "",
                            int32_t sec_from_now = 0,
                            const std::string& allow_file_roll_off = "") {
    setTestFile("1.csv");
    auto start_date_time = getCurrentTimeString(sec_from_now);
    auto test_file_path = boost::filesystem::canonical(REFRESH_TEST_DIR) / "test.csv";
    std::string query = "CREATE FOREIGN TABLE " + default_table_name +
                        " (i INTEGER) server "
                        "default_local_delimited with (file_path = '" +
                        test_file_path.string() + "'";
    if (!update_type.empty()) {
      query += ", refresh_update_type = '" + update_type + "'";
    }
    if (!timing_type.empty()) {
      query += ", refresh_timing_type = '" + timing_type + "'";
    }
    if (sec_from_now != 0) {
      query += ", refresh_start_date_time = '" + start_date_time + "'";
    }
    if (!refresh_interval.empty()) {
      query += ", refresh_interval = '" + refresh_interval + "'";
    }
    if (!allow_file_roll_off.empty()) {
      query += ", allow_file_roll_off = '" + allow_file_roll_off + "'";
    }
    query += ");";
    sql(query);
    populateForeignTable();
  }

  void populateForeignTable() {
    cat_ = &getCatalog();
    auto table = getCatalog().getMetadataForTable("" + default_table_name + "", false);
    CHECK(table);
    foreign_table_ = dynamic_cast<const foreign_storage::ForeignTable*>(table);
  }

  void sqlAlterForeignTable(const std::string& option_name,
                            const std::string& option_value) {
    sql("ALTER FOREIGN TABLE " + default_table_name + " SET (" + option_name + " = '" +
        option_value + "');");
  }

  void queryAndAssertExceptionSubstr(const std::string& query,
                                     const std::string_view error_substr) {
    try {
      sql(query);
      FAIL() << "Expected exception starting with " << error_substr << "\n";
    } catch (std::exception& e) {
      ASSERT_NE(std::string(e.what()).find(error_substr), std::string::npos);
    }
  }

  void assertOptionEquals(const ForeignTable* table,
                          const std::string& key,
                          const std::string& value) {
    if (const auto& opt_it = table->options.find(key); opt_it != table->options.end()) {
      ASSERT_EQ(opt_it->second, value);
    } else {
      FAIL() << "Expected value for option " << key;
    }
  }

  void assertOptionNotEquals(const ForeignTable* table,
                             const std::string& key,
                             const std::string& value) {
    if (const auto& opt_it = table->options.find(key); opt_it != table->options.end()) {
      ASSERT_NE(opt_it->second, value);
    } else {
      FAIL() << "Expected value for option " << key;
    }
  }

  // Asserts option is as expected for in-memory table then again in catalog storage.
  void assertOptionEquals(const std::string& key, const std::string& value) {
    assertOptionEquals(foreign_table_, key, value);
    assertOptionEquals(
        getCatalog().getForeignTableFromStorage(foreign_table_->tableId).get(),
        key,
        value);
  }

  void assertOptionNotEquals(const std::string& key, const std::string& value) {
    assertOptionNotEquals(foreign_table_, key, value);
    assertOptionNotEquals(
        getCatalog().getForeignTableFromStorage(foreign_table_->tableId).get(),
        key,
        value);
  }

  void SetUp() override {
    g_enable_seconds_refresh = true;
    ScheduledRefreshTest::SetUp();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sql("DROP FOREIGN TABLE IF EXISTS renamed_table;");
    ScheduledRefreshTest::TearDown();
    sql("DROP SERVER IF EXISTS test_server;");
  }

  inline static const Catalog_Namespace::Catalog* cat_;
  inline static const ForeignTable* foreign_table_;
};

TEST_F(AlterForeignTableTest, RefreshUpdateTypeAllToAppend) {
  createScheduledTable("manual", "", "all");
  assertOptionEquals("REFRESH_UPDATE_TYPE", "ALL");
  sqlAlterForeignTable("refresh_update_type", "append");
  assertOptionEquals("REFRESH_UPDATE_TYPE", "APPEND");
}
TEST_F(AlterForeignTableTest, RefreshUpdateTypeAppendToAll) {
  createScheduledTable("manual", "", "append");
  assertOptionEquals("REFRESH_UPDATE_TYPE", "APPEND");
  sqlAlterForeignTable("REFRESH_UPDATE_TYPE", "all");
  assertOptionEquals("REFRESH_UPDATE_TYPE", "ALL");
}

TEST_F(AlterForeignTableTest, RefreshIntervalDaysToSeconds) {
  createScheduledTable("scheduled", "1D", "all", 60);
  assertOptionEquals("REFRESH_INTERVAL", "1D");
  sqlAlterForeignTable("REFRESH_INTERVAL", "1S");
  assertOptionEquals("REFRESH_INTERVAL", "1S");
}

TEST_F(AlterForeignTableTest, RefreshIntervalDaysToSecondsWithIntervalDisabled) {
  g_enable_seconds_refresh = false;
  createScheduledTable("scheduled", "1D", "all", 60);
  assertOptionEquals("REFRESH_INTERVAL", "1D");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " SET (REFRESH_INTERVAL = '1S');",
      "Invalid value provided for the REFRESH_INTERVAL option.");
}

TEST_F(AlterForeignTableTest, RefreshIntervalSecondsToDaysLowerCase) {
  createScheduledTable("scheduled", "1S", "all", 60);
  assertOptionEquals("REFRESH_INTERVAL", "1S");
  sqlAlterForeignTable("REFRESH_INTERVAL", "2d");
  assertOptionEquals("REFRESH_INTERVAL", "2D");
}
TEST_F(AlterForeignTableTest, RefreshIntervalSecondsToInvalid) {
  createScheduledTable("scheduled", "1S", "all", 60);
  assertOptionEquals("REFRESH_INTERVAL", "1S");
  queryAndAssertException("ALTER FOREIGN TABLE " + default_table_name +
                              " SET (REFRESH_INTERVAL = 'SCHEDULED');",
                          "Invalid value provided for the REFRESH_INTERVAL option.");
  assertOptionEquals("REFRESH_INTERVAL", "1S");
}

TEST_F(AlterForeignTableTest, RefreshTimingTypeManualToScheduledNoStartDateError) {
  createScheduledTable("manual");
  assertOptionEquals("REFRESH_TIMING_TYPE", "MANUAL");
  queryAndAssertException("ALTER FOREIGN TABLE " + default_table_name +
                              " SET (REFRESH_TIMING_TYPE = 'SCHEDULED')",
                          "REFRESH_START_DATE_TIME option must be provided "
                          "for scheduled refreshes.");
  assertOptionEquals("REFRESH_TIMING_TYPE", "MANUAL");
}
TEST_F(AlterForeignTableTest, RefreshTimingType_ManualToScheduled_StartDate) {
  createScheduledTable("manual");
  assertOptionEquals("REFRESH_TIMING_TYPE", "MANUAL");
  auto start_time = getCurrentTimeString(1);
  sql("ALTER FOREIGN TABLE " + default_table_name +
      " SET (REFRESH_TIMING_TYPE = 'SCHEDULED', "
      "REFRESH_START_DATE_TIME = '" +
      start_time + "')");
  assertOptionEquals("REFRESH_TIMING_TYPE", "SCHEDULED");
  assertOptionEquals("REFRESH_START_DATE_TIME", start_time);
}
TEST_F(AlterForeignTableTest, RefreshTimingTypeScheduledToManual) {
  createScheduledTable("scheduled", "1S", "all", 60);
  sqlAndCompareResult(default_select, {{i(1)}});
  assertOptionEquals("REFRESH_TIMING_TYPE", "SCHEDULED");
  sqlAlterForeignTable("REFRESH_TIMING_TYPE", "MANUAL");
  assertOptionEquals("REFRESH_TIMING_TYPE", "MANUAL");
}
TEST_F(AlterForeignTableTest, RefreshTimingTypeScheduledToManualLowerCase) {
  createScheduledTable("scheduled", "1S", "all", 60);
  assertOptionEquals("REFRESH_TIMING_TYPE", "SCHEDULED");
  sqlAlterForeignTable("REFRESH_TIMING_TYPE", "manual");
  assertOptionEquals("REFRESH_TIMING_TYPE", "MANUAL");
}
TEST_F(AlterForeignTableTest, RefreshTimingTypeScheduledToInvalid) {
  createScheduledTable("scheduled", "1S", "all", 60);
  assertOptionEquals("REFRESH_TIMING_TYPE", "SCHEDULED");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " SET (REFRESH_TIMING_TYPE = '2D');",
      "Invalid value provided for the REFRESH_TIMING_TYPE "
      "option. Value must be \"MANUAL\" or \"SCHEDULED\".");
  assertOptionEquals("REFRESH_TIMING_TYPE", "SCHEDULED");
}

TEST_F(AlterForeignTableTest, RefreshStartDateTime) {
  createScheduledTable("scheduled", "1S", "all", 120);
  auto start_time = getCurrentTimeString(60);
  sqlAlterForeignTable("REFRESH_START_DATE_TIME", start_time);
  assertOptionEquals("REFRESH_START_DATE_TIME", start_time);
}
TEST_F(AlterForeignTableTest, RefreshStartDateTimeLowerCase) {
  createScheduledTable("scheduled", "1S", "all", 120);
  auto start_time = getCurrentTimeString(60);
  boost::algorithm::to_lower(start_time);
  sqlAlterForeignTable("REFRESH_START_DATE_TIME", start_time);
  assertOptionEquals("REFRESH_START_DATE_TIME", start_time);
}
TEST_F(AlterForeignTableTest, RefreshStartDateTimeScheduledInPastError) {
  createScheduledTable("scheduled", "1S", "all", 60);
  auto start_time = getCurrentTimeString(-10);
  queryAndAssertException("ALTER FOREIGN TABLE " + default_table_name +
                              " SET (REFRESH_START_DATE_TIME = '" + start_time + "');",
                          "REFRESH_START_DATE_TIME cannot be a past date time.");
  assertOptionNotEquals("REFRESH_START_DATE_TIME", start_time);
}

TEST_F(AlterForeignTableTest, CsvBufferSizeOption) {
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (i INTEGER) SERVER default_local_delimited WITH "
      "(file_path='" +
      getDataFilesPath() + "/1.csv');");
  populateForeignTable();
  sql("ALTER FOREIGN TABLE " + default_table_name + " SET (BUFFER_SIZE = '4');");
  assertOptionEquals("BUFFER_SIZE", "4");
}

TEST_F(AlterForeignTableTest, RefreshUpdateTypeAppendToAllWithFileRollOffSet) {
  createScheduledTable("MANUAL", "", "APPEND", 0, "TRUE");
  assertOptionEquals("REFRESH_UPDATE_TYPE", "APPEND");
  assertOptionEquals("ALLOW_FILE_ROLL_OFF", "TRUE");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " SET (REFRESH_UPDATE_TYPE = 'ALL');",
      "The \"ALLOW_FILE_ROLL_OFF\" option can only be set to 'true' for foreign tables "
      "with append refresh updates.");
  assertOptionEquals("REFRESH_UPDATE_TYPE", "APPEND");
}

TEST_F(AlterForeignTableTest, FileRollOffFalseToTrueNonAppend) {
  createScheduledTable("MANUAL", "", "ALL", 0, "FALSE");
  assertOptionEquals("REFRESH_UPDATE_TYPE", "ALL");
  assertOptionEquals("ALLOW_FILE_ROLL_OFF", "FALSE");
  queryAndAssertException("ALTER FOREIGN TABLE " + default_table_name +
                              " SET (ALLOW_FILE_ROLL_OFF = 'TRUE');",
                          "The \"ALLOW_FILE_ROLL_OFF\" option can only be set to 'true' "
                          "for foreign tables with append refresh updates.");
  assertOptionEquals("ALLOW_FILE_ROLL_OFF", "FALSE");
}

#ifdef EE_FSI_ODBC
class OdbcAlterForeignTableTest : public AlterForeignTableTest {
  void SetUp() override {
    wrapper_type_ = "odbc";
    AlterForeignTableTest::SetUp();
  }
};

TEST_F(OdbcAlterForeignTableTest, Append) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER odbc "
      "WITH (DATA_SOURCE_NAME = 'dsn_name');");
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (i INTEGER) SERVER test_server WITH "
      "(sql_select = 'SELECT * from bar', sql_order_by = 'col;');");
  sql("ALTER FOREIGN TABLE " + default_table_name +
      " SET (REFRESH_UPDATE_TYPE = 'APPEND');");
}

TEST_F(OdbcAlterForeignTableTest, BufferSizeOption) {
  sql("DROP SERVER IF EXISTS test_server");
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER odbc "
      "WITH (DATA_SOURCE_NAME = 'dsn_name');");
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (i INTEGER) SERVER test_server WITH "
      "(sql_select = 'SELECT * from bar;', sql_order_by = 'i');");
  populateForeignTable();
  sql("ALTER FOREIGN TABLE " + default_table_name + " SET (BUFFER_SIZE = '4');");
  assertOptionEquals("BUFFER_SIZE", "4");
}

TEST_F(OdbcAlterForeignTableTest, InvalidBufferSizeOption) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER odbc "
      "WITH (DATA_SOURCE_NAME = 'dsn_name');");
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (i INTEGER) SERVER test_server WITH "
      "(sql_select = 'SELECT * from bar;', sql_order_by = 'bar');");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " SET (BUFFER_SIZE = '-1');",
      "Can not parse string '-1' into a positive integer while validating "
      "option 'BUFFER_SIZE'");
}

TEST_F(OdbcAlterForeignTableTest, SqlSelect) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER odbc "
      "WITH (DATA_SOURCE_NAME = 'dsn_name');");
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (i INTEGER) SERVER test_server WITH "
      "(sql_select = 'SELECT * from bar;', sql_order_by = 'i');");
  populateForeignTable();
  assertOptionEquals("SQL_SELECT", "SELECT * from bar;");
  sqlAlterForeignTable("SQL_SELECT", "SELECT a FROM bar;");
  assertOptionEquals("SQL_SELECT", "SELECT a FROM bar;");
}

TEST_F(OdbcAlterForeignTableTest, SqlOrderBy) {
  sql("CREATE SERVER test_server FOREIGN DATA WRAPPER odbc "
      "WITH (DATA_SOURCE_NAME = 'dsn_name');");
  sql("CREATE FOREIGN TABLE " + default_table_name +
      " (i INTEGER) SERVER test_server WITH "
      "(sql_select = 'SELECT * from bar;', sql_order_by = 'i');");
  populateForeignTable();
  assertOptionEquals("SQL_ORDER_BY", "i");
  sqlAlterForeignTable("SQL_ORDER_BY", "a");
  assertOptionEquals("SQL_ORDER_BY", "a");
}

#endif

// TODO(Misiu): Implement these skeleton tests for full alter foreign table support.
TEST_F(AlterForeignTableTest, FilePath) {
  createScheduledTable("manual");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " SET (file_path = '/');",
      "Altering foreign table option \"FILE_PATH\" is not currently "
      "supported.");
}

TEST_F(AlterForeignTableTest, FragmentSize) {
  createScheduledTable("manual");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " SET (fragment_size = 10);",
      "Altering foreign table option \"FRAGMENT_SIZE\" is not currently "
      "supported.");
}

TEST_F(AlterForeignTableTest, DataWrapperOption) {
  createScheduledTable("manual");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " SET (base_path = '/');",
      "Invalid foreign table option \"BASE_PATH\".");
}

TEST_F(AlterForeignTableTest, NonExistantOption) {
  createScheduledTable("manual");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " SET (foo = '/');",
      "Invalid foreign table option \"FOO\".");
}

TEST_F(AlterForeignTableTest, TableDoesNotExist) {
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " RENAME TO renamed_table;",
      "Table/View " + default_table_name + " for catalog " + shared::kDefaultDbName +
          " does not exist.");
}

TEST_F(AlterForeignTableTest, Table) {
  createScheduledTable("manual");
  sql("ALTER FOREIGN TABLE " + default_table_name + " RENAME TO renamed_table;");
  sqlAndCompareResult("SELECT * FROM renamed_table;", {{i(1)}});
  queryAndAssertExceptionSubstr(default_select,
                                "Object '" + default_table_name + "' not found");
}

TEST_F(AlterForeignTableTest, TableAlreadyExists) {
  createScheduledTable("manual");
  sqlCreateForeignTable("(i INTEGER)", "0", "csv", {}, 0, "renamed_table");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " RENAME TO renamed_table;",
      "Foreign table with name \"" + default_table_name +
          "\" can not be renamed to "
          "\"renamed_table\". A different table with name \"renamed_table\" already "
          "exists.");
}

TEST_F(AlterForeignTableTest, Owner) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr(
      "ALTER FOREIGN TABLE " + default_table_name + " OWNER TO test_user;",
      "Encountered \"OWNER\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, ColumnDoesNotExist) {
  createScheduledTable("manual");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " RENAME COLUMN b TO renamed_column;",
      "Column with name \"b\" can not be renamed to \"renamed_column\". "
      "Column with name \"b\" does not exist.");
}

TEST_F(AlterForeignTableTest, Column) {
  createScheduledTable("manual");
  sql("ALTER FOREIGN TABLE " + default_table_name +
      " RENAME COLUMN i TO renamed_column;");
  sqlAndCompareResult("SELECT renamed_column FROM " + default_table_name + ";", {{i(1)}});
  queryAndAssertExceptionSubstr("SELECT i FROM " + default_table_name + ";",
                                "Column 'i' not found in any table");
}

TEST_F(AlterForeignTableTest, ColumnAlreadyExists) {
  sqlCreateForeignTable(
      "(t TEXT, i INTEGER[])", "example_1", "csv", {}, 0, "" + default_table_name + "");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name + " RENAME COLUMN i TO t;",
      "Column with name \"i\" can not be renamed to \"t\". "
      "A column with name \"t\" already exists.");
}

TEST_F(AlterForeignTableTest, Add) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr("ALTER FOREIGN TABLE " + default_table_name + " ADD a;",
                                "Encountered \"ADD\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, AddColumn) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr(
      "ALTER FOREIGN TABLE " + default_table_name + " ADD COLUMN a;",
      "Encountered \"ADD\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, Drop) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr("ALTER FOREIGN TABLE " + default_table_name + " DROP i;",
                                "Encountered \"DROP\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, DropColumn) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr(
      "ALTER FOREIGN TABLE " + default_table_name + " DROP COLUMN i;",
      "Encountered \"DROP\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, DropIfExists) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr(
      "ALTER FOREIGN TABLE " + default_table_name + " DROP IF EXISTS i;",
      "Encountered \"DROP\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, AlterType) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr(
      "ALTER FOREIGN TABLE " + default_table_name + " ALTER i TYPE float;",
      "Encountered \"ALTER\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, AlterColumnType) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr(
      "ALTER FOREIGN TABLE " + default_table_name + " ALTER COLUMN i TYPE float;",
      "Encountered \"ALTER\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, AlterSetDataType) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr(
      "ALTER FOREIGN TABLE " + default_table_name + " ALTER i SET DATA TYPE float;",
      "Encountered \"ALTER\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, AlterTypeSetNotNull) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr(
      "ALTER FOREIGN TABLE " + default_table_name + " ALTER i TYPE float SET NOT NULL;",
      "Encountered \"ALTER\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, AlterTypeDropNotNull) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr(
      "ALTER FOREIGN TABLE " + default_table_name + " ALTER i TYPE float DROP NOT NULL;",
      "Encountered \"ALTER\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, AlterTypeSetEncoding) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr("ALTER FOREIGN TABLE " + default_table_name +
                                    " ALTER i TYPE text SET ENCODING DICT(32);",
                                "Encountered \"ALTER\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, AlterTypeDropEncoding) {
  createScheduledTable("manual");
  queryAndAssertExceptionSubstr("ALTER FOREIGN TABLE " + default_table_name +
                                    " ALTER i TYPE text DROP ENCODING DICT(32);",
                                "Encountered \"ALTER\" at line 1, column 40");
}

TEST_F(AlterForeignTableTest, RenameRegularTable) {
  createScheduledTable("manual");
  queryAndAssertException(
      "ALTER TABLE " + default_table_name + " RENAME to renamed_table;",
      default_table_name +
          " is a foreign table. Use "
          "ALTER FOREIGN TABLE.");
}

TEST_F(AlterForeignTableTest, RenameRegularTableColumn) {
  createScheduledTable("manual");
  queryAndAssertException("ALTER TABLE " + default_table_name + " RENAME COLUMN i to a;",
                          default_table_name +
                              " is a foreign table. Use "
                              "ALTER FOREIGN TABLE.");
}

TEST_F(AlterForeignTableTest, AddColumnRegularTable) {
  createScheduledTable("manual");
  queryAndAssertException("ALTER TABLE " + default_table_name + " ADD COLUMN t TEXT;",
                          default_table_name +
                              " is a foreign table. Use "
                              "ALTER FOREIGN TABLE.");
}

TEST_F(AlterForeignTableTest, DropColumnRegularTable) {
  createScheduledTable("manual");
  queryAndAssertException("ALTER TABLE " + default_table_name + " DROP COLUMN t;",
                          default_table_name +
                              " is a foreign table. Use "
                              "ALTER FOREIGN TABLE.");
}

class AlterForeignTableRegularTableTest : public DBHandlerTestFixture {
 protected:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    sql("DROP TABLE IF EXISTS test_table");
    sql("DROP TABLE IF EXISTS renamed_table");
  }
  void TearDown() override {
    sql("DROP TABLE IF EXISTS test_table");
    sql("DROP TABLE IF EXISTS renamed_table");
    DBHandlerTestFixture::TearDown();
  }
};

TEST_F(AlterForeignTableRegularTableTest, RenameRegularTable) {
  sql("CREATE TABLE test_table (i INTEGER);");
  queryAndAssertException("ALTER FOREIGN TABLE test_table RENAME to renamed_table;",
                          "test_table is a table. Use ALTER TABLE.");
}

class AlterForeignTablePermissionTest : public AlterForeignTableTest {
  void SetUp() override {
    switchToAdmin();
    AlterForeignTableTest::SetUp();
    dropTestUserIfExists();
  }
  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    const auto session_to_close = getDbHandlerAndSessionId().second;
    const auto close_non_admin_session = !getCurrentUser().isSuper;
    switchToAdmin();
    if (close_non_admin_session) {
      logout(session_to_close);
    }
    dropTestUserIfExists();
    AlterForeignTableTest::TearDown();
  }
  void dropTestUserIfExists() { sql("DROP USER IF EXISTS test_user;"); }
};

TEST_F(AlterForeignTablePermissionTest, NoPermission) {
  createScheduledTable("manual", "", "all");
  sql("CREATE USER test_user (password = 'test_pass');");
  sql("GRANT ACCESS ON DATABASE " + shared::kDefaultDbName + " TO test_user;");
  login("test_user", "test_pass");
  queryAndAssertException(
      "ALTER FOREIGN TABLE " + default_table_name +
          " SET (REFRESH_TIMING_TYPE = "
          "'SCHEDULED')",
      "Current user does not have the privilege to alter foreign table: "
      "" + default_table_name +
          "");
}

class ParquetCoercionTest : public SelectQueryTest {
 protected:
  void createForeignTableWithCoercion(const std::string& coerced_type,
                                      const std::string& base_file_name) {
    const auto query = getCreateForeignTableQuery(
        "( coerced " + coerced_type + " )", base_file_name, "parquet");
    sql(query);
  }

  std::string getCoercionException(const std::string& min_allowed_value,
                                   const std::string& max_allowed_value,
                                   const std::string& encountered_value,
                                   const std::string& base_file_name) {
    const std::string file_name = getDataFilesPath() + base_file_name + ".parquet";
    return "Parquet column contains values that are outside the range of the "
           "HeavyDB "
           "column type. Consider using a wider column type. Min allowed value: " +
           min_allowed_value +
           ". Max allowed "
           "value: " +
           max_allowed_value + ". Encountered value: " + encountered_value +
           ". Error validating statistics of Parquet column "
           "'value' in row group 0 of Parquet file "
           "'" +
           file_name + "'.";
  }
};

class ParquetCoercionTestOptionalAnnotation
    : public ParquetCoercionTest,
      public ::testing::WithParamInterface<AnnotationType> {};

INSTANTIATE_TEST_SUITE_P(OptionalAnnotationParameterizedTests,
                         ParquetCoercionTestOptionalAnnotation,
                         ::testing::Values("", "_no_annotation"));

TEST_P(ParquetCoercionTestOptionalAnnotation, Int64ToInt) {
  createForeignTableWithCoercion("INT",
                                 "ParquetCoercionTypes/coercible_int64" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int64ToIntInformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int64" + GetParam();
  createForeignTableWithCoercion("INT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException(
          "-2147483647", "2147483647", "9223372036854775807", base_file_name));
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int64ToSmallInt) {
  createForeignTableWithCoercion("SMALLINT",
                                 "ParquetCoercionTypes/coercible_int64" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int64ToSmallIntInformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int64" + GetParam();
  createForeignTableWithCoercion("SMALLINT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-32767", "32767", "9223372036854775807", base_file_name));
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int64ToTinyInt) {
  createForeignTableWithCoercion("TINYINT",
                                 "ParquetCoercionTypes/coercible_int64" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int64ToTinyIntInformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int64" + GetParam();
  createForeignTableWithCoercion("TINYINT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-127", "127", "9223372036854775807", base_file_name));
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int64ToBigIntFixedLengthEncoded32) {
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_int64" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation,
       Int64ToBigIntFixedLengthEncoded32InformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int64" + GetParam();
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (32)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException(
          "-2147483647", "2147483647", "9223372036854775807", base_file_name));
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int64ToBigIntFixedLengthEncoded16) {
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (16)",
                                 "ParquetCoercionTypes/coercible_int64" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation,
       Int64ToBigIntFixedLengthEncoded16InformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int64" + GetParam();
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (16)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-32767", "32767", "9223372036854775807", base_file_name));
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int64ToBigIntFixedLengthEncoded8) {
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (8)",
                                 "ParquetCoercionTypes/coercible_int64" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation,
       Int64ToBigIntFixedLengthEncoded8InformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int64" + GetParam();
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (8)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-127", "127", "9223372036854775807", base_file_name));
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int32ToSmallInt) {
  createForeignTableWithCoercion("SMALLINT",
                                 "ParquetCoercionTypes/coercible_int32" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int32ToSmallIntInformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int32" + GetParam();
  createForeignTableWithCoercion("SMALLINT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-32767", "32767", "2147483647", base_file_name));
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int32ToTinyInt) {
  createForeignTableWithCoercion("TINYINT",
                                 "ParquetCoercionTypes/coercible_int32" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int32ToTinyIntInformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int32" + GetParam();
  createForeignTableWithCoercion("TINYINT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-127", "127", "2147483647", base_file_name));
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int32ToIntFixedLengthEncoded16) {
  createForeignTableWithCoercion("INT ENCODING FIXED (16)",
                                 "ParquetCoercionTypes/coercible_int32" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation,
       Int32ToIntFixedLengthEncoded16InformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int32" + GetParam();
  createForeignTableWithCoercion("INT ENCODING FIXED (16)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-32767", "32767", "2147483647", base_file_name));
}

TEST_P(ParquetCoercionTestOptionalAnnotation, Int32ToIntFixedLengthEncoded8) {
  createForeignTableWithCoercion("INT ENCODING FIXED (8)",
                                 "ParquetCoercionTypes/coercible_int32" + GetParam());
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_P(ParquetCoercionTestOptionalAnnotation,
       Int32ToIntFixedLengthEncoded8InformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int32" + GetParam();
  createForeignTableWithCoercion("INT ENCODING FIXED (8)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-127", "127", "2147483647", base_file_name));
}

TEST_F(ParquetCoercionTest, Int16ToTinyInt) {
  createForeignTableWithCoercion("TINYINT", "ParquetCoercionTypes/coercible_int16");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, Int16ToTinyIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_int16";
  createForeignTableWithCoercion("TINYINT", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("-127", "127", "32767", base_file_name));
}

TEST_F(ParquetCoercionTest, Int16ToSmallIntFixedLengthEncoded8) {
  createForeignTableWithCoercion("SMALLINT ENCODING FIXED (8)",
                                 "ParquetCoercionTypes/coercible_int16");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, Int16ToSmallIntFixedLengthEncoded8InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_int16";
  createForeignTableWithCoercion("SMALLINT ENCODING FIXED (8)", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("-127", "127", "32767", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToBigInt) {
  createForeignTableWithCoercion("BIGINT", "ParquetCoercionTypes/coercible_uint64");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToBigIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint64";
  createForeignTableWithCoercion("BIGINT", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("-9223372036854775807",
                                               "9223372036854775807",
                                               "18446744073709551615",
                                               base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToInt) {
  createForeignTableWithCoercion("INT", "ParquetCoercionTypes/coercible_uint64");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint64";
  createForeignTableWithCoercion("INT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException(
          "-2147483647", "2147483647", "18446744073709551615", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToSmallInt) {
  createForeignTableWithCoercion("SMALLINT", "ParquetCoercionTypes/coercible_uint64");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToSmallIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint64";
  createForeignTableWithCoercion("SMALLINT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-32767", "32767", "18446744073709551615", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToTinyInt) {
  createForeignTableWithCoercion("TINYINT", "ParquetCoercionTypes/coercible_uint64");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToTinyIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint64";
  createForeignTableWithCoercion("TINYINT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-127", "127", "18446744073709551615", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToBigIntFixedLengthEncoded32) {
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_uint64");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToBigIntFixedLengthEncoded32InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint64";
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (32)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException(
          "-2147483647", "2147483647", "18446744073709551615", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToBigIntFixedLengthEncoded16) {
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (16)",
                                 "ParquetCoercionTypes/coercible_uint64");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToBigIntFixedLengthEncoded16InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint64";
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (16)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-32767", "32767", "18446744073709551615", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToBigIntFixedLengthEncoded8) {
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (8)",
                                 "ParquetCoercionTypes/coercible_uint64");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt64ToBigIntFixedLengthEncoded8InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint64";
  createForeignTableWithCoercion("BIGINT ENCODING FIXED (8)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-127", "127", "18446744073709551615", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToInt) {
  createForeignTableWithCoercion("INT", "ParquetCoercionTypes/coercible_uint32");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint32";
  createForeignTableWithCoercion("INT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-2147483647", "2147483647", "4294967295", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToSmallInt) {
  createForeignTableWithCoercion("SMALLINT", "ParquetCoercionTypes/coercible_uint32");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToSmallIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint32";
  createForeignTableWithCoercion("SMALLINT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-32767", "32767", "4294967295", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToTinyInt) {
  createForeignTableWithCoercion("TINYINT", "ParquetCoercionTypes/coercible_uint32");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToTinyIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint32";
  createForeignTableWithCoercion("TINYINT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-127", "127", "4294967295", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToIntFixedLengthEncoded16) {
  createForeignTableWithCoercion("INT ENCODING FIXED (16)",
                                 "ParquetCoercionTypes/coercible_uint32");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToIntFixedLengthEncoded16InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint32";
  createForeignTableWithCoercion("INT ENCODING FIXED (16)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-32767", "32767", "4294967295", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToIntFixedLengthEncoded8) {
  createForeignTableWithCoercion("INT ENCODING FIXED (8)",
                                 "ParquetCoercionTypes/coercible_uint32");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt32ToIntFixedLengthEncoded8InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint32";
  createForeignTableWithCoercion("INT ENCODING FIXED (8)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-127", "127", "4294967295", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt16ToSmallInt) {
  createForeignTableWithCoercion("SMALLINT", "ParquetCoercionTypes/coercible_uint16");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt16ToSmallIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint16";
  createForeignTableWithCoercion("SMALLINT", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + "",
      getCoercionException("-32767", "32767", "65535", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt16ToTinyInt) {
  createForeignTableWithCoercion("TINYINT", "ParquetCoercionTypes/coercible_uint16");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt16ToTinyIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint16";
  createForeignTableWithCoercion("TINYINT", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("-127", "127", "65535", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt16ToSmallIntFixedLengthEncoded8) {
  createForeignTableWithCoercion("SMALLINT ENCODING FIXED (8)",
                                 "ParquetCoercionTypes/coercible_uint16");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, UnsignedInt16ToSmallIntFixedLengthEncoded8InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint16";
  createForeignTableWithCoercion("SMALLINT ENCODING FIXED (8)", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("-127", "127", "65535", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt8ToTinyIntInformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_uint8";
  createForeignTableWithCoercion("TINYINT", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("-127", "127", "255", base_file_name));
}

TEST_F(ParquetCoercionTest, UnsignedInt8ToTinyInt) {
  createForeignTableWithCoercion("TINYINT", "ParquetCoercionTypes/coercible_uint8");
  sqlAndCompareResult(default_select, {{i(127)}});
}

TEST_F(ParquetCoercionTest, TimestampMilliToTimestampFixedLengthEncoded32) {
  createForeignTableWithCoercion("TIMESTAMP (0) ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_timestamp_milli");
  sqlAndCompareResult(default_select, {{"2020-03-02 09:59:58"}});
}

TEST_F(ParquetCoercionTest,
       TimestampMilliToTimestampFixedLengthEncoded32InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_timestamp_milli";
  createForeignTableWithCoercion("TIMESTAMP (0) ENCODING FIXED (32)", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("1901-12-13 20:45:53",
                                               "2038-01-19 03:14:07",
                                               "2038-01-19 03:14:08",
                                               base_file_name));
}

TEST_F(ParquetCoercionTest, TimestampMicroToTimestampFixedLengthEncoded32) {
  createForeignTableWithCoercion("TIMESTAMP (0) ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_timestamp_micro");
  sqlAndCompareResult(default_select, {{"2020-03-02 09:59:58"}});
}

TEST_F(ParquetCoercionTest,
       TimestampMicroToTimestampFixedLengthEncoded32InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_timestamp_micro";
  createForeignTableWithCoercion("TIMESTAMP (0) ENCODING FIXED (32)", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("1901-12-13 20:45:53",
                                               "2038-01-19 03:14:07",
                                               "2038-01-19 03:14:08",
                                               base_file_name));
}

TEST_F(ParquetCoercionTest, TimestampNanoToTimestampFixedLengthEncoded32) {
  createForeignTableWithCoercion("TIMESTAMP (0) ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_timestamp_nano");
  sqlAndCompareResult(default_select, {{"2020-03-02 09:59:58"}});
}

TEST_F(ParquetCoercionTest, TimestampNanoToTimestampFixedLengthEncoded32InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_timestamp_nano";
  createForeignTableWithCoercion("TIMESTAMP (0) ENCODING FIXED (32)", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("1901-12-13 20:45:53",
                                               "2038-01-19 03:14:07",
                                               "2038-01-19 03:14:08",
                                               base_file_name));
}

TEST_F(ParquetCoercionTest, Int64NoAnnotationToTimestampSeconds) {
  const std::string base_file_name = "ParquetCoercionTypes/coercible_int64_no_annotation";
  createForeignTableWithCoercion("TIMESTAMP (0)", base_file_name);
  sqlAndCompareResult(default_select, {{"01/01/1970 00:02:07"}});
}

TEST_F(ParquetCoercionTest, Int64NoAnnotationToTimestampMilliseconds) {
  const std::string base_file_name = "ParquetCoercionTypes/coercible_int64_no_annotation";
  createForeignTableWithCoercion("TIMESTAMP (3)", base_file_name);
  sqlAndCompareResult(default_select, {{"01/01/1970 00:00:00.127"}});
}

TEST_F(ParquetCoercionTest, Int64NoAnnotationToTimestampMicroseconds) {
  const std::string base_file_name = "ParquetCoercionTypes/coercible_int64_no_annotation";
  createForeignTableWithCoercion("TIMESTAMP (6)", base_file_name);
  sqlAndCompareResult(default_select, {{"01/01/1970 00:00:00.000127"}});
}

TEST_F(ParquetCoercionTest, Int64NoAnnotationToTimestampNanoseconds) {
  const std::string base_file_name = "ParquetCoercionTypes/coercible_int64_no_annotation";
  createForeignTableWithCoercion("TIMESTAMP (9)", base_file_name);
  sqlAndCompareResult(default_select, {{"01/01/1970 00:00:00.000000127"}});
}

TEST_F(ParquetCoercionTest, Int64NoAnnotationToTimestampFixedLengthEncoded32) {
  createForeignTableWithCoercion("TIMESTAMP (0) ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_int64_no_annotation");
  sqlAndCompareResult(default_select, {{"01/01/1970 00:02:07"}});
}

TEST_F(ParquetCoercionTest,
       Int64NoAnnotationToTimestampFixedLengthEncoded32InformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_int64_no_annotation";
  createForeignTableWithCoercion("TIMESTAMP (0) ENCODING FIXED (32)", base_file_name);
  queryAndAssertException("SELECT * FROM " + default_table_name + "",
                          getCoercionException("1901-12-13 20:45:53",
                                               "2038-01-19 03:14:07",
                                               "219250468-12-04 15:30:07",
                                               base_file_name));
}

TEST_F(ParquetCoercionTest, Int32NoAnnotationToTimestampFixedLengthEncoded32) {
  createForeignTableWithCoercion("TIMESTAMP (0) ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_int32_no_annotation");
  sqlAndCompareResult(default_select, {{"01/01/1970 00:02:07"}});
}

TEST_F(ParquetCoercionTest, TimeMilliToTimeFixedLengthEncoded32) {
  createForeignTableWithCoercion("TIME ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_time_milli");
  sqlAndCompareResult(default_select, {{"23:59:59"}});
}

TEST_F(ParquetCoercionTest, TimeMicroToTimeFixedLengthEncoded32) {
  createForeignTableWithCoercion("TIME ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_time_micro");
  sqlAndCompareResult(default_select, {{"23:59:59"}});
}

TEST_F(ParquetCoercionTest, TimeNanoToTimeFixedLengthEncoded32) {
  createForeignTableWithCoercion("TIME ENCODING FIXED (32)",
                                 "ParquetCoercionTypes/coercible_time_nano");
  sqlAndCompareResult(default_select, {{"23:59:59"}});
}

TEST_F(ParquetCoercionTest, DateToDateFixedLengthEncoded16) {
  createForeignTableWithCoercion("DATE ENCODING DAYS (16)",
                                 "ParquetCoercionTypes/coercible_date");
  sqlAndCompareResult(default_select, {{"05/08/1970"}});
}

TEST_F(ParquetCoercionTest, DateToDateFixedLengthEncoded16InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_date";
  createForeignTableWithCoercion("DATE ENCODING DAYS (16)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name,
      getCoercionException("1880-04-15", "2059-09-18", "2149-06-06", base_file_name));
}

TEST_F(ParquetCoercionTest, TimestampMilliToDateFixedLengthEncoded16) {
  createForeignTableWithCoercion("DATE ENCODING DAYS (16)",
                                 "ParquetCoercionTypes/coercible_timestamp_milli");
  sqlAndCompareResult(default_select, {{"03/02/2020"}});
}

TEST_F(ParquetCoercionTest, TimestampMicroToDateFixedLengthEncoded16) {
  createForeignTableWithCoercion("DATE ENCODING DAYS (16)",
                                 "ParquetCoercionTypes/coercible_timestamp_micro");
  sqlAndCompareResult(default_select, {{"03/02/2020"}});
}

TEST_F(ParquetCoercionTest, TimestampNanoToDateFixedLengthEncoded16) {
  createForeignTableWithCoercion("DATE ENCODING DAYS (16)",
                                 "ParquetCoercionTypes/coercible_timestamp_nano");
  sqlAndCompareResult(default_select, {{"03/02/2020"}});
}

TEST_F(ParquetCoercionTest, TimestampMilliToDateFixedLengthEncoded32) {
  createForeignTableWithCoercion("DATE ENCODING DAYS (32)",
                                 "ParquetCoercionTypes/coercible_timestamp_milli");
  sqlAndCompareResult(default_select, {{"03/02/2020"}});
}

TEST_F(ParquetCoercionTest, TimestampMicroToDateFixedLengthEncoded32) {
  createForeignTableWithCoercion("DATE ENCODING DAYS (32)",
                                 "ParquetCoercionTypes/coercible_timestamp_micro");
  sqlAndCompareResult(default_select, {{"03/02/2020"}});
}

TEST_F(ParquetCoercionTest, TimestampNanoToDateFixedLengthEncoded32) {
  createForeignTableWithCoercion("DATE ENCODING DAYS (32)",
                                 "ParquetCoercionTypes/coercible_timestamp_nano");
  sqlAndCompareResult(default_select, {{"03/02/2020"}});
}

TEST_F(ParquetCoercionTest, TimestampMilliToDateFixedLengthEncoded16InformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_date16_as_timestamp_milli";
  createForeignTableWithCoercion("DATE ENCODING DAYS (16)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name,
      getCoercionException("1880-04-15", "2059-09-18", "2149-06-06", base_file_name));
}

TEST_F(ParquetCoercionTest, TimestampMicroToDateFixedLengthEncoded16InformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_date16_as_timestamp_micro";
  createForeignTableWithCoercion("DATE ENCODING DAYS (16)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name,
      getCoercionException("1880-04-15", "2059-09-18", "2149-06-06", base_file_name));
}

TEST_F(ParquetCoercionTest, TimestampNanoToDateFixedLengthEncoded16InformationLoss) {
  const std::string base_file_name =
      "ParquetCoercionTypes/non_coercible_date16_as_timestamp_nano";
  createForeignTableWithCoercion("DATE ENCODING DAYS (16)", base_file_name);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name,
      getCoercionException("1880-04-15", "2059-09-18", "2149-06-06", base_file_name));
}

TEST_F(SelectQueryTest, ParquetNotNullWithoutNullOutOfRange) {
  const auto query = getCreateForeignTableQuery(
      "( int8 TINYINT NOT NULL )", "tinyint_without_null_out_of_range", "parquet");
  sql(query);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name,
      "Parquet column contains values that are outside the range of the "
      "HeavyDB "
      "column type. Consider using a wider column type. Min allowed value: -127"
      ". Max allowed "
      "value: 127. Encountered value: -128"
      ". Error validating statistics of Parquet column "
      "'tinyint' in row group 1 of Parquet file "
      "'" +
          getDataFilesPath() + "tinyint_without_null_out_of_range.parquet'.");
}

TEST_F(SelectQueryTest, ParquetNotNullWithoutNull) {
  const auto query = getCreateForeignTableQuery(
      "( int8 TINYINT NOT NULL )", "tinyint_without_null", "parquet");
  sql(query);
  sqlAndCompareResult(default_select, {{i(127)}, {i(-127)}});
}

TEST_F(SelectQueryTest, ParquetNotNullWithNull) {
  const std::string base_file_name = "tinyint_with_null";
  const std::string file_name = getDataFilesPath() + base_file_name + ".parquet";
  const auto query =
      getCreateForeignTableQuery("( int8 TINYINT NOT NULL )", base_file_name, "parquet");
  sql(query);
  queryAndAssertException(
      default_select,
      "A null value was detected in Parquet column 'tinyint' but HeavyDB "
      "column is set to not null in row group 1 of Parquet file '" +
          file_name + "'.");
}

TEST_F(ParquetCoercionTest, Float64ToFloat32) {
  createForeignTableWithCoercion("FLOAT", "ParquetCoercionTypes/coercible_float64");
  sqlAndCompareResult(default_select, {{1e-3f}});
}

TEST_F(ParquetCoercionTest, Float64ToFloat32InformationLoss) {
  const std::string base_file_name = "ParquetCoercionTypes/non_coercible_float64";
  createForeignTableWithCoercion("FLOAT", base_file_name);
  queryAndAssertException(
      default_select,
      getCoercionException(
          "-340282346638528859811704183484516925440.000000",
          "340282346638528859811704183484516925440.000000",
          "179769000000000006323030492138942643493033036433685336215410983289126434148906"
          "289940615299632196609445533816320312774433484859900046491141051651091672734470"
          "972759941382582304802812882753059262973637182942535982636884444611376868582636"
          "745405553206881859340916340092953230149901406738427651121855107737424232448."
          "000000",
          base_file_name));
}

class RegexParserSelectQueryTest : public SelectQueryTest,
                                   public ::testing::WithParamInterface<size_t> {
 protected:
  void SetUp() override { SelectQueryTest::SetUp(); }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    foreign_storage::RegexFileBufferParser::setMaxBufferResize(
        import_export::max_import_buffer_resize_byte_size);
    SelectQueryTest::TearDown();
  }

  void createForeignTable(const std::string& file_name,
                          size_t buffer_size,
                          bool use_line_start_regex = false,
                          const std::string& regex_path_filter = {},
                          const std::string& line_regex = {}) {
    std::string query{"CREATE FOREIGN TABLE " + default_table_name +
                      " (t TIMESTAMP, txt TEXT)"
                      " SERVER default_local_regex_parsed"
                      " WITH (file_path = '" +
                      getFilePath(file_name) + "', buffer_size = " +
                      std::to_string(buffer_size) + ", HEADER = false"};
    if (line_regex.empty()) {
      query += ", line_regex = '^([^\\s]+)\\s+((?:\\w|\\n)+)$'";
    } else {
      query += ", line_regex = '" + line_regex + "'";
    }
    if (use_line_start_regex) {
      query += ", line_start_regex = '" + getLineStartRegex() + "'";
    }
    if (!regex_path_filter.empty()) {
      query += ", regex_path_filter = '" + regex_path_filter + "'";
    }
    query += ");";
    sql(query);
  }

  std::string getLineStartRegex() {
    return "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}\\.\\d{6}";
  }

  std::string getFilePath(const std::string& file_name) {
    return boost::filesystem::canonical(getDataFilesPath() + "regex_parser/" + file_name)
        .string();
  }

  std::string getLongRunningRegex() {
    const std::string base_regex{"([^,]*)"};
    const size_t repeat_count{50};
    std::string regex;
    regex.reserve(base_regex.length() * repeat_count);
    for (size_t i = 0; i < repeat_count; i++) {
      regex += base_regex;
    }
    return regex;
  }
};

TEST_P(RegexParserSelectQueryTest, SingleLines) {
  createForeignTable("single_lines.log", GetParam());
  sqlAndCompareResult(
      "SELECT * FROM " + default_table_name + " ORDER BY t;",
      {{"2/08/2021 18:11:36", "message1"}, {"3/08/2021 18:11:36", "message2"}});
}

TEST_P(RegexParserSelectQueryTest, SingleLinesWithNewLines) {
  createForeignTable("single_lines_with_new_lines.log", GetParam());
  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t;",
                      {{"2/08/2021 18:11:36", "message1"},
                       {"3/08/2021 18:11:36", "message2"},
                       {Null, Null},
                       {Null, Null}});
}

TEST_P(RegexParserSelectQueryTest, MultipleLines) {
  createForeignTable("multi_lines.log", GetParam(), true);
  sqlAndCompareResult(
      "SELECT * FROM " + default_table_name + " ORDER BY t;",
      {{"2/08/2021 18:11:36", "message\n1"}, {"4/08/2021 18:11:36", "message\n\n2"}});
}

TEST_P(RegexParserSelectQueryTest, MultipleLinesCompressed) {
  createForeignTable("multi_lines.log.gz", GetParam(), true);
  sqlAndCompareResult(
      "SELECT * FROM " + default_table_name + " ORDER BY t;",
      {{"2/08/2021 18:11:36", "message\n1"}, {"4/08/2021 18:11:36", "message\n\n2"}});
}

TEST_P(RegexParserSelectQueryTest, MultipleLinesWithSomeMismatches) {
  createForeignTable("multi_lines_with_mismatch.log", GetParam(), true);
  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t;",
                      {{"1/08/2021 18:11:36", "message\n1"},
                       {"3/08/2021 18:11:36", "message2"},
                       {Null, Null},
                       {Null, Null}});
}

TEST_P(RegexParserSelectQueryTest, MultipleLinesWithFirstLineMismatch) {
  createForeignTable("first_line_mismatch.log", GetParam(), true);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + " ORDER BY t;",
      "First line in file \"" + getFilePath("first_line_mismatch.log") +
          "\" does not match line start regex \"" + getLineStartRegex() + "\"");
}

TEST_P(RegexParserSelectQueryTest, MultipleMultiLineFiles) {
  createForeignTable("", GetParam(), true, ".*multi_lines.*");
  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY t;",
                      {{"1/08/2021 18:11:36", "message\n1"},
                       {"2/08/2021 18:11:36", "message\n1"},
                       {"2/08/2021 18:11:36", "message\n1"},
                       {"3/08/2021 18:11:36", "message2"},
                       {"4/08/2021 18:11:36", "message\n\n2"},
                       {"4/08/2021 18:11:36", "message\n\n2"},
                       {Null, Null},
                       {Null, Null}});
}

TEST_F(RegexParserSelectQueryTest, MaxBufferResizeLessThanRowSize) {
  foreign_storage::RegexFileBufferParser::setMaxBufferResize(8);
  createForeignTable("single_lines.log", 4);
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + " ORDER BY t;",
      "Unable to find an end of line character after reading 7 characters.");
}

TEST_F(RegexParserSelectQueryTest, LongRunningRegex) {
  createForeignTable("../scalar_types.csv",
                     import_export::kImportFileBufferSize,
                     false,
                     {},
                     getLongRunningRegex());
  queryAndAssertException(
      "SELECT * FROM " + default_table_name + " ORDER BY t;",
      "Parsing failure \"The complexity of matching the regular expression exceeded "
      "predefined bounds.  Try refactoring the regular expression to make each choice "
      "made by the state machine unambiguous.  This exception is thrown to prevent "
      "\"eternal\" matches that take an indefinite period time to locate.\" in row "
      "\"boolean,tiny_int,small_int,int,big_int,float,decimal,time,timestamp,date,text,"
      "quoted_text\" in file \"" +
          getDataFilesPath() + "scalar_types.csv\"");
}

INSTANTIATE_TEST_SUITE_P(DifferentBufferSizes,
                         RegexParserSelectQueryTest,
                         testing::Values(4, import_export::kImportFileBufferSize),
                         testing::PrintToStringParamName());

namespace fn = File_Namespace;
class TrackBuffersMockWrapper : public MockDataWrapper {
 public:
  TrackBuffersMockWrapper() : is_first_call_(true) {}

  void populateChunkBuffers(const ChunkToBufferMap& required_buffers,
                            const ChunkToBufferMap& optional_buffers,
                            AbstractBuffer* delete_buffer) override {
    parent_data_wrapper_->populateChunkBuffers(required_buffers, optional_buffers);
  }

 protected:
  // When the cache is invlolved, we will prune already cached buffers out of
  // optional_buffers, so to get accurate results for some checks we only want to compare
  // against the first call when the cache is empty.
  bool is_first_call_;
};

class KeySetMockWrapper : public TrackBuffersMockWrapper {
 public:
  KeySetMockWrapper(const std::set<ChunkKey>& data_keys) : data_keys_(data_keys) {}

  void populateChunkBuffers(const ChunkToBufferMap& required_buffers,
                            const ChunkToBufferMap& optional_buffers,
                            AbstractBuffer* delete_buffer) override {
    TrackBuffersMockWrapper::populateChunkBuffers(
        required_buffers, optional_buffers, delete_buffer);
    if (is_first_call_) {
      compareExpected(required_buffers, optional_buffers);
      is_first_call_ = true;
    }
  }

  void populateChunkMetadata(ChunkMetadataVector& chunk_metadata_vector) override {
    TrackBuffersMockWrapper::populateChunkMetadata(chunk_metadata_vector);
  }

  virtual void compareExpected(const ChunkToBufferMap& required_buffers,
                               const ChunkToBufferMap& optional_buffers) {
    std::set<ChunkKey> keys;
    for (auto [key, buf] : optional_buffers) {
      keys.emplace(key);
    }
    for (auto [key, buf] : required_buffers) {
      keys.emplace(key);
    }
    ASSERT_EQ(keys, data_keys_);
  }

 protected:
  std::set<ChunkKey> data_keys_;
};

class CountChunksMockWrapper : public TrackBuffersMockWrapper {
 public:
  CountChunksMockWrapper(size_t num_chunks) : expected_num_chunks_(num_chunks) {}

  void populateChunkBuffers(const ChunkToBufferMap& required_buffers,
                            const ChunkToBufferMap& optional_buffers,
                            AbstractBuffer* delete_buffer) override {
    TrackBuffersMockWrapper::populateChunkBuffers(
        required_buffers, optional_buffers, delete_buffer);
    if (is_first_call_) {
      // optional_buffers has any cached buffers removed, so only the first call (the
      // one that populates the cache) will contain any optional buffers.
      compareExpectedNumChunks(required_buffers, optional_buffers);
      is_first_call_ = false;
    }
  }

  void compareExpectedNumChunks(const ChunkToBufferMap& required_buffers,
                                const ChunkToBufferMap& optional_buffers) const {
    std::set<ChunkKey> keys;
    for (auto [key, buf] : optional_buffers) {
      keys.emplace(key);
    }
    for (auto [key, buf] : required_buffers) {
      keys.emplace(key);
    }
    ASSERT_EQ(keys.size(), expected_num_chunks_);
  }

 private:
  size_t expected_num_chunks_ = 0;
};

class SizeLimitMockWrapper : public CountChunksMockWrapper {
 public:
  SizeLimitMockWrapper(size_t size, size_t num_chunks)
      : CountChunksMockWrapper(num_chunks), expected_size_(size) {}

  void populateChunkBuffers(const ChunkToBufferMap& required_buffers,
                            const ChunkToBufferMap& optional_buffers,
                            AbstractBuffer* delete_buffer) override {
    TrackBuffersMockWrapper::populateChunkBuffers(
        required_buffers, optional_buffers, delete_buffer);
    if (is_first_call_) {
      // optional_buffers has any cached buffers removed, so only the first call (the
      // one that populates the cache) will contain any optional buffers.
      compareExpectedNumChunks(required_buffers, optional_buffers);
      compareExpectedBufferSizes(required_buffers, optional_buffers);
      is_first_call_ = false;
    }
  }

  void compareExpectedBufferSizes(const ChunkToBufferMap& required_buffers,
                                  const ChunkToBufferMap& optional_buffers) const {
    size_t calculated_size = 0;
    for (auto& buffer_maps : {required_buffers, optional_buffers}) {
      for (auto& [key, buffer] : buffer_maps) {
        calculated_size += buffer->size();
      }
    }
    ASSERT_EQ(calculated_size, expected_size_);
  }

 private:
  size_t expected_size_ = 0;
};

class SameFragmentMockWrapper : public SizeLimitMockWrapper {
 public:
  SameFragmentMockWrapper(size_t size, size_t num_chunks)
      : SizeLimitMockWrapper(size, num_chunks) {}
  void populateChunkBuffers(const ChunkToBufferMap& required_buffers,
                            const ChunkToBufferMap& optional_buffers,
                            AbstractBuffer* delete_buffer) override {
    assertSameFragment(required_buffers, optional_buffers);
    SizeLimitMockWrapper::populateChunkBuffers(
        required_buffers, optional_buffers, delete_buffer);
  }

 private:
  // We want to prioritize any optional chunks that share the same fragment as the
  // required buffer, so check that chunks share the same fragment id.
  void assertSameFragment(const ChunkToBufferMap& required_buffers,
                          const ChunkToBufferMap& optional_buffers) {
    auto required_fragment = required_buffers.begin()->first[CHUNK_KEY_FRAGMENT_IDX];
    for (const auto& [key, buf] : optional_buffers) {
      ASSERT_EQ(key[CHUNK_KEY_FRAGMENT_IDX], required_fragment);
    }
  }
};

class PrefetchLimitTest : public RecoverCacheQueryTest {
 protected:
  static constexpr size_t max_buffer_size_ = 1ULL << 31;  // 2GB
  static constexpr size_t char_buffer_size_ = 1U;         // Num elements.
  static constexpr size_t int_buffer_size_ = 4U;          // Num elements.
  static constexpr size_t index_buffer_size_ = 8U;        // Num elements + 1 for 0 index.
  static constexpr size_t cache_size_ = 1ULL << 34;       // 16GB

  void SetUp() override {
    // TODO(Misiu): Right now we only test parquet since it prefetches multi-fragment and
    // does not prefetch for metdata scan.
    wrapper_type_ = "parquet";
    RecoverCacheQueryTest::SetUp();
    resetPersistentStorageMgr({cache_path_, fn::DiskCacheLevel::fsi, 0, cache_size_});
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    resetPersistentStorageMgr({cache_path_, fn::DiskCacheLevel::fsi});
    RecoverCacheQueryTest::TearDown();
  }

  void setMockWrapper(std::shared_ptr<MockDataWrapper> mock_wrapper,
                      const std::string& table_name) {
    auto db_id = cat_->getCurrentDB().dbId;
    auto tb_id = cat_->getMetadataForTable(table_name, false)->tableId;
    auto fsm = psm_->getForeignStorageMgr();
    auto parent_wrapper = fsm->hasDataWrapperForChunk({db_id, tb_id})
                              ? fsm->getDataWrapper({db_id, tb_id})
                              : nullptr;
    mock_wrapper->setParentWrapper(parent_wrapper);
    fsm->setDataWrapper({db_id, tb_id}, mock_wrapper);
  }

  void createTextTable() {
    sql(createForeignTableQuery({{"i", "INTEGER"},
                                 {"text_encoded", "TEXT"},
                                 {"text_unencoded", "TEXT ENCODING NONE"},
                                 {"text_array", "TEXT[]"}},
                                getDataFilesPath() + "0_9.parquet",
                                wrapper_type_,
                                {{"fragment_size", "1"}}));
    sql("SELECT COUNT(*) FROM " + default_table_name);
  }

  std::vector<std::vector<NullableTargetValue>> textTableResults() {
    std::vector<std::vector<NullableTargetValue>> expected;
    for (int number = 0; number < 10; number++) {
      expected.push_back({i(number),
                          std::to_string(number),
                          std::to_string(number),
                          array({std::to_string(number)})});
    }
    return expected;
  }

  void runPartialFragmentLimitMultiLinestring() {
    // 2 fragments (3 varlen data + 3 varlen index + 1 empty) + 1 varlen data.
    size_t size_limit =
        (max_buffer_size_ * 3U + index_buffer_size_ * 3U) * 2U + max_buffer_size_;
    cache_->setDataSizeLimit(size_limit);

    sql(createForeignTableQuery({{"mlinestring", "MULTILINESTRING"}},
                                getDataFilesPath() + "GeoTypes/multilinestring.parquet",
                                wrapper_type_,
                                {{"fragment_size", "1"}}));
    sql("SELECT COUNT(*) FROM " + default_table_name + ";");

    // Despite having room for part of a third fragment we should only store 2, because
    // caching a geo-column should be atomic.
    auto mock_data_wrapper = std::make_shared<CountChunksMockWrapper>(14);
    setMockWrapper(mock_data_wrapper, default_table_name);

    sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                        {{"MULTILINESTRING ((0 0,0 0))"},
                         {"MULTILINESTRING ((0 0,1 1),(1 1,2 2))"},
                         {"MULTILINESTRING ((3 3,4 4))"}});
  }
};

// If the cache is too small to prefetch all the chunks we want for the query, then we
// should only fetch the amount that can fit.
TEST_F(PrefetchLimitTest, MultiFragmentLimit) {
  // 3 full fragments (2 varlen data + 2 varlen index + 2 int chunks) + 2 int chunks from
  // fourth fragment.
  size_t size_limit =
      ((max_buffer_size_ + index_buffer_size_ + int_buffer_size_) * 2U) * 3U +
      int_buffer_size_ * 2U;
  size_t actual_size = (int_buffer_size_ + char_buffer_size_ +
                        (index_buffer_size_ + int_buffer_size_) * 2U) *
                           3U +
                       int_buffer_size_ * 2U;
  cache_->setDataSizeLimit(size_limit);
  createTextTable();

  auto mock_data_wrapper = std::make_shared<SizeLimitMockWrapper>(actual_size, 20);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY i;",
                      textTableResults());
}

// If we extend past one fragment, then we should fill the first fragment and then start
// populating the second.
TEST_F(PrefetchLimitTest, OneAndHalfFragmentLimit) {
  // 1 varlen data chunk + 1 varlen index chunk + 2 int chunks
  size_t size_limit = max_buffer_size_ + index_buffer_size_ + int_buffer_size_ * 2U;
  size_t actual_size = char_buffer_size_ + index_buffer_size_ + int_buffer_size_ * 2U;
  cache_->setDataSizeLimit(size_limit);
  createTextTable();

  auto mock_data_wrapper = std::make_shared<SizeLimitMockWrapper>(actual_size, 4);
  setMockWrapper(mock_data_wrapper, default_table_name);

  std::vector<std::vector<NullableTargetValue>> expected;
  for (int number = 0; number < 10; number++) {
    expected.push_back({i(number), std::to_string(number)});
  }

  sqlAndCompareResult(
      "SELECT i, text_unencoded FROM " + default_table_name + " ORDER BY i;", expected);
}

// If the cache is too small to contain one full fragment, then we should partially
// populate it with chunks from that one fragment.
TEST_F(PrefetchLimitTest, PartialFragmentLimit) {
  // TODO(Misiu): This test is currently inconsistent.  Depending which column we try to
  // fetch first (which is arbitrarily determined by the QueryEngine) we will store a
  // different set of chunks (which can have different sizes).  We can fix this by calling
  // fetchBuffer() directly from the ForeignStorageMgr after setting the parallelism
  // hints. This will simulate the call that we would get from the QE but guarantee the
  // consistency for which chunk is requested first.  This format should be used to
  // rewrite all of the PrefetchLimitTests.
  GTEST_SKIP() << "Test currently disabled";

  // 1 varlen data + 1 varlen index + 2 int chunk.
  size_t size_limit = max_buffer_size_ + index_buffer_size_ + int_buffer_size_ * 2U;
  size_t actual_size = int_buffer_size_ + index_buffer_size_ + int_buffer_size_ * 2U;
  cache_->setDataSizeLimit(size_limit);
  createTextTable();

  auto mock_data_wrapper = std::make_shared<SameFragmentMockWrapper>(actual_size, 4);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY i;",
                      textTableResults());
}

// If we don't have space for both varlen keys then we store neither.
TEST_F(PrefetchLimitTest, PartialFragmentLimitVarlen) {
  // 1 varlen data + 1 varlen index + 1 int chunk
  size_t size_limit = max_buffer_size_ + index_buffer_size_ + int_buffer_size_;
  size_t actual_size = char_buffer_size_ + index_buffer_size_;
  cache_->setDataSizeLimit(size_limit);
  createTextTable();

  // Despite having room to store a third chunk, we should only have two because we won't
  // store a varlen index chunk without it's corresponding data chunk (which we don't have
  // space for).
  auto mock_data_wrapper = std::make_shared<SameFragmentMockWrapper>(actual_size, 2);
  setMockWrapper(mock_data_wrapper, default_table_name);

  std::vector<std::vector<NullableTargetValue>> expected;
  for (int number = 0; number < 10; number++) {
    expected.push_back({std::to_string(number)});
  }

  sqlAndCompareResult(
      "SELECT text_unencoded FROM " + default_table_name + " ORDER BY text_unencoded;",
      expected);
}

// This point chunk is made up of 3 physical chunks.
// Currently tries to add more than two fragments.  1 is required, the other two are
// optional. Should return one required and one optional.
TEST_F(PrefetchLimitTest, PartialFragmentLimitPoint) {
  // 2 fragments (1 varlen data + 1 varlen index + 1 empty chunk) + 1 varlen data.
  size_t size_limit = (max_buffer_size_ + index_buffer_size_) * 2U + max_buffer_size_;
  cache_->setDataSizeLimit(size_limit);

  sql(createForeignTableQuery({{"p", "POINT"}},
                              getDataFilesPath() + "GeoTypes/point.parquet",
                              wrapper_type_,
                              {{"fragment_size", "1"}}));
  sql("SELECT COUNT(*) FROM " + default_table_name);

  // Despite having room for part of a third fragment we should only store 2, because
  // caching a geo-column should be atomic.
  auto mock_data_wrapper = std::make_shared<CountChunksMockWrapper>(6);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{"POINT (0 0)"}, {"POINT (1 1)"}, {"POINT (2 2)"}});
}

// This multipoint is compsoed of 5 physical chunks
TEST_F(PrefetchLimitTest, PartialFragmentLimitMultipoint) {
  // 2 fragments (2 varlen data + 2 varlen index + 1 empty) + 1 varlen data.
  size_t size_limit =
      (max_buffer_size_ * 2U + index_buffer_size_ * 2U) * 2U + max_buffer_size_;
  cache_->setDataSizeLimit(size_limit);

  sql(createForeignTableQuery({{"mp", "MULTIPOINT"}},
                              getDataFilesPath() + "GeoTypes/multipoint.parquet",
                              wrapper_type_,
                              {{"fragment_size", "1"}}));
  sql("SELECT COUNT(*) FROM " + default_table_name);

  // Despite having room for part of a third fragment we should only store 2, because
  // caching a geo-column should be atomic.
  auto mock_data_wrapper = std::make_shared<CountChunksMockWrapper>(10);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{"MULTIPOINT (0 0,1 1)"},
                       {"MULTIPOINT (0 0,1 2,3 2,0 4)"},
                       {"MULTIPOINT (5 5,2 2,1 0)"}});
}

// This linestring is composed of 5 physical chunks
TEST_F(PrefetchLimitTest, PartialFragmentLimitLinestring) {
  // 2 fragments (2 varlen data + 2 varlen index + 1 empty) + 1 varlen data.
  size_t size_limit =
      (max_buffer_size_ * 2U + index_buffer_size_ * 2U) * 2U + max_buffer_size_;
  cache_->setDataSizeLimit(size_limit);

  sql(createForeignTableQuery({{"l", "LINESTRING"}},
                              getDataFilesPath() + "GeoTypes/linestring.parquet",
                              wrapper_type_,
                              {{"fragment_size", "1"}}));
  sql("SELECT COUNT(*) FROM " + default_table_name);

  // Despite having room for part of a third fragment we should only store 2, because
  // caching a geo-column should be atomic.
  auto mock_data_wrapper = std::make_shared<CountChunksMockWrapper>(10);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sqlAndCompareResult(
      "SELECT * FROM " + default_table_name + ";",
      {{"LINESTRING (0 0,0 0)"}, {"LINESTRING (1 1,2 2,3 3)"}, {"LINESTRING (2 2,3 3)"}});
}

// This multilinestring is composed of 7 physical chunks
TEST_F(PrefetchLimitTest, PartialFragmentLimitMultiLinestring) {
  runPartialFragmentLimitMultiLinestring();
};

TEST_F(PrefetchLimitTest, PartialFragmentLimitMultiLinestringGpuLazyFetch) {
  const auto original_mode = getExecuteMode();
  ScopeGuard restore_mode = [&] { setExecuteMode(original_mode); };
  if (!setExecuteMode(TExecuteMode::GPU)) {
    GTEST_SKIP() << "GPU not available";
  }
  runPartialFragmentLimitMultiLinestring();
}

// This polygon is composed of 8 physical chunks
TEST_F(PrefetchLimitTest, PartialFragmentLimitPolygon) {
  // 2 fragments (3 varlen data + 3 varlen index + 2 empty) + 1 varlen data.
  size_t size_limit =
      (max_buffer_size_ * 3U + index_buffer_size_ * 3U) * 2U + max_buffer_size_;
  cache_->setDataSizeLimit(size_limit);

  sql(createForeignTableQuery({{"p", "POLYGON"}},
                              getDataFilesPath() + "GeoTypes/polygon.parquet",
                              wrapper_type_,
                              {{"fragment_size", "1"}}));
  sql("SELECT COUNT(*) FROM " + default_table_name);

  // Despite having room for part of a third fragment we should only store 2, because
  // caching a geo-column should be atomic.
  auto mock_data_wrapper = std::make_shared<CountChunksMockWrapper>(14);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sqlAndCompareResult("SELECT * FROM " + default_table_name + ";",
                      {{"POLYGON ((0 0,1 0,0 1,1 1,0 0))"},
                       {"POLYGON ((5 4,7 4,6 5,5 4))"},
                       {"POLYGON ((1 1,3 1,2 3,1 1))"}});
}

// This multipolygon is composed of 10 physical chunks.
TEST_F(PrefetchLimitTest, PartialFragmentLimitMultiPolygon) {
  // 2 fragments (4 varlen data + 4 varlen index + 2 empty) + 1 varlen data.
  size_t size_limit =
      (max_buffer_size_ * 4U + index_buffer_size_ * 4U) * 2U + max_buffer_size_;
  cache_->setDataSizeLimit(size_limit);

  sql(createForeignTableQuery({{"m", "MULTIPOLYGON"}},
                              getDataFilesPath() + "GeoTypes/multipolygon.parquet",
                              wrapper_type_,
                              {{"fragment_size", "1"}}));
  sql("SELECT COUNT(*) FROM " + default_table_name);

  // Despite having room for part of a third fragment we should only store 2, because
  // caching a geo-column should be atomic
  auto mock_data_wrapper = std::make_shared<CountChunksMockWrapper>(18);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sqlAndCompareResult(
      "SELECT * FROM " + default_table_name + ";",
      {{"MULTIPOLYGON (((0 0,1 0,0 1,0 0)))"},
       {"MULTIPOLYGON (((0 0,1 0,0 1,0 0)),((0 0,2 0,0 2,0 0)))"},
       {"MULTIPOLYGON (((0 0,3 0,0 3,0 0)),((0 0,1 0,0 1,0 0)),((0 0,2 0,0 2,0 0)))"}});
}

// Required buffers don't fit in cache.
TEST_F(PrefetchLimitTest, RequiredBuffersDontFit) {
  cache_->setDataSizeLimit(1);
  createTextTable();

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY i;",
                      textTableResults());
}

// If the cache is disabled, then we should only be prefetching one fragment's worth of
// chunks at a time, since that is the amount that needs to fit in memory for a query to
// process anyways.
TEST_F(PrefetchLimitTest, NoCacheFragmentOnly) {
  size_t actual_size = (char_buffer_size_ + index_buffer_size_ * 2U + int_buffer_size_ +
                        int_buffer_size_ * 2U);
  resetPersistentStorageMgr({cache_path_, fn::DiskCacheLevel::none, 0});
  createTextTable();

  // The non-cached parallelism level for parquet is only intra-fragment.
  auto mock_data_wrapper = std::make_shared<SameFragmentMockWrapper>(actual_size, 6);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sqlAndCompareResult("SELECT * FROM " + default_table_name + " ORDER BY i;",
                      textTableResults());
}

class TableInteractionTest : public ForeignTableTest {
 protected:
  inline static const std::string table_name{"table_1"};

  void SetUp() override {
    ForeignTableTest::SetUp();
    sql("drop table if exists " + table_name + ";");
    sql("drop foreign table if exists " + default_table_name + ";");
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    sql("drop table if exists " + table_name + ";");
    sql("drop foreign table if exists " + default_table_name + ";");
    ForeignTableTest::TearDown();
  }
};

TEST_F(TableInteractionTest, SharedDictionaryDisabled) {
  sqlCreateForeignTable("(t TEXT, i INTEGER[])", "example_1", "csv");
  queryAndAssertException(
      "create table " + table_name + " (t text, shared dictionary (t) references " +
          default_table_name + "(t));",
      "Attempting to share dictionary with foreign table " + default_table_name +
          ".  Foreign table dictionaries cannot currently be shared.");
}

TEST_F(TableInteractionTest, NativeStorageCompressionRejectsForeignTable) {
  auto& enabled = File_Namespace::g_enable_native_storage_compression;
  ScopeGuard restore = [&enabled, saved = enabled] { enabled = saved; };
  enabled = true;
  const std::string columns{"(t TEXT, i INTEGER, d DOUBLE)"};
  executeLambdaAndAssertPartialException(
      [&] {
        sql(getCreateForeignTableQuery(
            columns, {{"STORAGE_COMPRESSION", "SNAPPY"}}, "example_2", "csv"));
      },
      "STORAGE_COMPRESSION");
  executeLambdaAndAssertPartialException(
      [&] {
        sql(getCreateForeignTableQuery(
            columns, {{"STORAGE_METADATA", "PAGES"}}, "example_2", "csv"));
      },
      "STORAGE_METADATA");
  // Do not drop/recreate on CREATE failure: the same name must still be free.
  sql(getCreateForeignTableQuery(columns, "example_2", "csv"));
  executeLambdaAndAssertPartialException(
      [&] {
        sql("ALTER TABLE " + default_table_name + " SET (STORAGE_COMPRESSION='SNAPPY');");
      },
      "unsharded persistent native");
  executeLambdaAndAssertPartialException(
      [&] {
        sql("OPTIMIZE TABLE " + default_table_name +
            " WITH (STORAGE_COMPRESSION='CURRENT');");
      },
      "unsharded persistent native");
  executeLambdaAndAssertPartialException(
      [&] {
        sql("ALTER TABLE " + default_table_name + " SET (STORAGE_METADATA='PAGES');");
      },
      "unsharded persistent native");
  executeLambdaAndAssertPartialException(
      [&] {
        sql("OPTIMIZE TABLE " + default_table_name +
            " WITH (STORAGE_METADATA='CURRENT');");
      },
      "unsharded persistent native");
  queryAndAssertExample2Result();
}

class AlterOdbcClearCacheTest : public RefreshTests {
 protected:
  void SetUp() override {
    wrapper_type_ = "sqlite";
    SKIP_SETUP_IF_ODBC_DISABLED();
    RefreshTests::SetUp();
  }

  void TearDown() override {
    if (skip_teardown_) {
      return;
    }
    RefreshTests::TearDown();
  }
};

TEST_F(AlterOdbcClearCacheTest, AlterOdbcClearCache) {
  sql(createForeignTableQuery(
      {{"t", "TEXT"}, {"i", "INTEGER"}, {"d", "DOUBLE"}},
      getDataFilesPath() + "/example_2.csv",
      wrapper_type_,
      {{"SQL_SELECT", "select t, i, d from " + default_table_name},
       {"SQL_ORDER_BY", "i"}}));
  ASSERT_EQ(cache_->getNumCachedChunks(), 0U);
  sql("SELECT * FROM " + default_table_name + ";");
  ASSERT_GT(cache_->getNumCachedChunks(), 0U);
  sql("ALTER FOREIGN TABLE " + default_table_name + " SET (SQL_ORDER_BY = 'i');");
  ASSERT_EQ(cache_->getNumCachedChunks(), 0U);
}

class OdbcSkipMetadataTest : public ForeignTableTest, public TempDirManager {
  void SetUp() override {
    wrapper_type_ = "sqlite";
    ForeignTableTest::SetUp();
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name);
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name + "_1");
  }

  void TearDown() override {
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name);
    sql("DROP FOREIGN TABLE IF EXISTS " + default_table_name + "_1");
    ForeignTableTest::TearDown();
  }
};

TEST_F(OdbcSkipMetadataTest, JoinOnNonDictColumn) {
  std::string t1{default_table_name};
  std::string t2{default_table_name + "_1"};
  sql(createForeignTableQuery(
      {{"t", "TEXT"}, {"i", "INTEGER"}, {"d", "DOUBLE"}},
      getDataFilesPath() + "/example_2.csv",
      wrapper_type_,
      {{"SQL_SELECT", "select t, i, d from " + t1}, {"SQL_ORDER_BY", "i"}}));
  sql(createForeignTableQuery(
      {{"t", "TEXT"}, {"i", "INTEGER"}, {"d", "DOUBLE"}},
      getDataFilesPath() + "/example_2.csv",
      wrapper_type_,
      {{"SQL_SELECT", "select t, i, d from " + t2}, {"SQL_ORDER_BY", "i"}},
      t2));
  sqlAndCompareResult("SELECT " + t1 + ".i, " + t2 + ".i from " + t1 + ", " + t2 +
                          " WHERE " + t1 + ".i = " + t2 + ".i ORDER BY " + t1 + ".i",
                      {{i(1), i(1)},
                       {i(1), i(1)},
                       {i(1), i(1)},
                       {i(1), i(1)},
                       {i(1), i(1)},
                       {i(1), i(1)},
                       {i(1), i(1)},
                       {i(1), i(1)},
                       {i(1), i(1)},
                       {i(2), i(2)},
                       {i(2), i(2)},
                       {i(2), i(2)},
                       {i(2), i(2)},
                       {i(3), i(3)}});
}

// Added to make sure we cross the ExpressionRange generaetion path for empty fsi tables.
TEST_F(OdbcSkipMetadataTest, JoinOnNonDictColumnEmptyRefresh) {
  std::string t1{default_table_name};
  std::string t2{default_table_name + "_1"};
  bf::copy_file(getDataFilesPath() + "example_2.csv", test_temp_dir + "/example_2.csv");
  sql(createForeignTableQuery(
      {{"t", "TEXT"}, {"i", "INTEGER"}, {"d", "DOUBLE"}},
      test_temp_dir + "/example_2.csv",
      wrapper_type_,
      {{"SQL_SELECT", "select t, i, d from " + t1}, {"SQL_ORDER_BY", "i"}}));
  sql(createForeignTableQuery(
      {{"t", "TEXT"}, {"i", "INTEGER"}, {"d", "DOUBLE"}},
      getDataFilesPath() + "/example_2.csv",
      wrapper_type_,
      {{"SQL_SELECT", "select t, i, d from " + t2}, {"SQL_ORDER_BY", "i"}},
      t2));
  bf::ofstream(test_temp_dir + "/empty.csv");
  createODBCSourceTable(t1,
                        {{"t", "TEXT"}, {"i", "INTEGER"}, {"d", "DOUBLE"}},
                        test_temp_dir + "/empty.csv",
                        wrapper_type_);
  sql("REFRESH FOREIGN TABLES " + t1 + " WITH (evict='true')");
  sqlAndCompareResult("SELECT " + t1 + ".i, " + t2 + ".i from " + t1 + ", " + t2 +
                          " WHERE " + t1 + ".i = " + t2 + ".i ORDER BY " + t1 + ".i",
                      {});
}

class UntouchedRefreshTest : public PrefetchLimitTest {};

TEST_F(UntouchedRefreshTest, DefaultRefresh) {
  sql(createForeignTableQuery({{"i", "INTEGER"},
                               {"text_encoded", "TEXT"},
                               {"text_unencoded", "TEXT ENCODING NONE"},
                               {"text_array", "TEXT[]"}},
                              getDataFilesPath() + "0_9.parquet",
                              wrapper_type_));
  auto mock_data_wrapper = std::make_shared<MockDataWrapper>();
  mock_data_wrapper->throwOnMetadataScan(true);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sql("REFRESH FOREIGN TABLES " + default_table_name);
  queryAndAssertException("SELECT COUNT(*) FROM " + default_table_name,
                          "populateChunkMetadata mock exception");
}

TEST_F(UntouchedRefreshTest, EvictRefresh) {
  sql(createForeignTableQuery({{"i", "INTEGER"},
                               {"text_encoded", "TEXT"},
                               {"text_unencoded", "TEXT ENCODING NONE"},
                               {"text_array", "TEXT[]"}},
                              getDataFilesPath() + "0_9.parquet",
                              wrapper_type_));
  auto mock_data_wrapper = std::make_shared<MockDataWrapper>();
  mock_data_wrapper->throwOnMetadataScan(true);
  setMockWrapper(mock_data_wrapper, default_table_name);
  sql("REFRESH FOREIGN TABLES " + default_table_name + " WITH (EVICT='TRUE')");
  queryAndAssertException("SELECT COUNT(*) FROM " + default_table_name,
                          "populateChunkMetadata mock exception");
}

TEST_F(UntouchedRefreshTest, AppendRefresh) {
  sql(createForeignTableQuery({{"i", "INTEGER"},
                               {"text_encoded", "TEXT"},
                               {"text_unencoded", "TEXT ENCODING NONE"},
                               {"text_array", "TEXT[]"}},
                              getDataFilesPath() + "0_9.parquet",
                              wrapper_type_,
                              {{"REFRESH_UPDATE_TYPE", "APPEND"}}));
  auto mock_data_wrapper = std::make_shared<MockDataWrapper>();
  mock_data_wrapper->throwOnMetadataScan(true);
  setMockWrapper(mock_data_wrapper, default_table_name);

  sql("REFRESH FOREIGN TABLES " + default_table_name);
  queryAndAssertException("SELECT COUNT(*) FROM " + default_table_name,
                          "populateChunkMetadata mock exception");
}

class PointCompressionIntegrationTest
    : public SelectQueryTest,
      public ::testing::WithParamInterface<std::string> {
 protected:
  void SetUp() override {
    wrapper_type_ = GetParam();
    SelectQueryTest::SetUp();
  }
};

TEST_P(PointCompressionIntegrationTest, Basic) {
  sql(createForeignTableQuery(
      {{"idx", "INT"}, {"p", "POINT"}, {"space", "INT"}, {"p2", "POINT"}},
      getDataFilesPath() + "GeoTypes/idx_lon_lat_space_lon_lat" + wrapper_ext(GetParam()),
      wrapper_type_));
  sqlAndCompareResult("select * from " + default_table_name,
                      {{i(0), "POINT (0 3)", i(0), "POINT (6 9)"},
                       {i(1), "POINT (1 4)", i(1), "POINT (7 10)"},
                       {i(2), "POINT (2 5)", i(2), "POINT (8 11)"}});
}

TEST_P(PointCompressionIntegrationTest, Nulls) {
  if (GetParam() == "csv") {
    GTEST_SKIP()
        << "TEMPORARILY DISABLED - CSV currently does not parse nulls correctly.";
  }
  sql(createForeignTableQuery(
      {{"idx", "INT"}, {"p", "POINT"}},
      getDataFilesPath() + "GeoTypes/lon_lat_nulls" + wrapper_ext(GetParam()),
      wrapper_type_));
  sqlAndCompareResult("select * from " + default_table_name,
                      {{i(0), "POINT (0 1)"}, {i(1), Null}, {i(2), Null}});
}

TEST_P(PointCompressionIntegrationTest, Reversed) {
  sql(createForeignTableQuery(
      {{"idx", "INT"}, {"p", "POINT"}},
      getDataFilesPath() + "GeoTypes/lon_lat_reversed" + wrapper_ext(GetParam()),
      wrapper_type_,
      {{"lonlat", "false"}}));
  sqlAndCompareResult("select * from " + default_table_name, {{i(0), "POINT (0 1)"}});
}

INSTANTIATE_TEST_SUITE_P(PointCompressionIntegrationTest,
                         PointCompressionIntegrationTest,
                         ::testing::Values("csv", "parquet"),
                         [](const auto& param_info) { return param_info.param; });

int main(int argc, char** argv) {
  g_enable_fsi = true;
  g_enable_s3_fsi = true;
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

  PkiEncryptor::setKeyStorePath("../../Tests/Encryption/ValidCert/");

  // get dirname of test binary
  test_binary_file_path = bf::canonical(argv[0]).parent_path().string();
  test_temp_dir = test_binary_file_path + "/fsi_temp_dir/";

  po::options_description desc("Options");
  desc.add_options()("run-odbc-tests", "Run ODBC DML tests.");
  desc.add_options()(
      "run-minio-tests",
      po::bool_switch(&g_run_minio)->default_value(g_run_minio)->implicit_value(true),
      "Run Minio tests.");
  desc.add_options()(
      "minio-hostname",
      po::value<std::string>(&g_minio_hostname)->default_value(g_minio_hostname),
      "the hostname of the Minio storage server, only used by tests using it.");
  po::variables_map vm = DBHandlerTestFixture::initTestArgs(argc, argv, desc);
  g_run_odbc = (vm.count("run-odbc-tests"));

#ifdef HAVE_AWS_S3
  heavydb_aws_sdk::init_sdk();
#endif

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
  return err;
}
