/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file   Calcite.h
 * @brief
 *
 */

#pragma once

#include "gen-cpp/calciteserver_types.h"
#include "gen-cpp/extension_functions_types.h"

#include <atomic>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace apache::thrift::transport;

namespace {
constexpr char const* kCalciteUserName = "calcite";
constexpr char const* kCalciteUserPassword = "HyperInteractive";
}  // namespace

class CalciteServerClient;
class CalciteServerIf;

namespace Catalog_Namespace {
class SessionInfo;
}  // namespace Catalog_Namespace

namespace query_state {
class QueryStateProxy;
}

struct SystemParameters;

class ThriftClientConnection;

// Forward declares for Thrift-generated classes
class TFilterPushDownInfo;
class TPlanResult;
class TCompletionHint;

class Calcite {
 public:
  Calcite(const int db_port,
          const int port,
          const std::string& data_dir,
          const size_t calcite_max_mem,
          const size_t service_timeout,
          const bool service_keepalive,
          const std::string& udf_filename = "");
  Calcite(const SystemParameters& db_parameters,
          const std::string& data_dir,
          const std::string& udf_filename = "");
  Calcite() = default;
  // sql_string may differ from what is in query_state due to legacy_syntax option.
  TPlanResult process(query_state::QueryStateProxy,
                      std::string sql_string,
                      const TQueryParsingOption& query_parsing_option,
                      const TOptimizationOption& optimization_option,
                      const std::string& calcite_session_id = "");
  std::vector<TCompletionHint> getCompletionHints(
      const Catalog_Namespace::SessionInfo& session_info,
      const std::vector<std::string>& visible_tables,
      const std::string sql_string,
      const int cursor);
  std::string getExtensionFunctionWhitelist();
  std::string getUserDefinedFunctionWhitelist();
  virtual void updateMetadata(std::string catalog, std::string table);
  void publishTableMetadata(const std::string& catalog,
                            const std::string& table,
                            const std::function<void()>& publish);
  void publishTablesMetadata(const std::string& catalog,
                             const std::set<std::string>& tables,
                             const std::function<void()>& publish);
  void markTableStatisticsDirty(const std::string& catalog, const std::string& table);
  void close_calcite_server(bool log = true);
  virtual ~Calcite();
  std::string getRuntimeExtensionFunctionWhitelist();
  void setRuntimeExtensionFunctions(const std::vector<TUserDefinedFunction>& udfs,
                                    const std::vector<TUserDefinedTableFunction>& udtfs,
                                    bool isruntime = true);
  static std::string const getInternalSessionProxyUserName() { return kCalciteUserName; }
  static std::string const getInternalSessionProxyPassword() {
    return kCalciteUserPassword;
  }
  TQueryParsingOption getCalciteQueryParsingOption(bool legacy_syntax,
                                                   bool is_explain,
                                                   bool is_explain_detail);
  TOptimizationOption getCalciteOptimizationOption(
      bool is_view_optimize,
      bool enable_watchdog,
      const std::vector<TFilterPushDownInfo>& filter_push_down_info,
      bool enable_experimental_query_rewrites,
      bool trust_unenforced_table_constraints);

 protected:
  using MetadataConnection =
      std::pair<std::shared_ptr<CalciteServerIf>, std::shared_ptr<TTransport>>;

 private:
  friend class CalciteMetadataTest;

  void init(const int db_port,
            const int port,
            const std::string& data_dir,
            const size_t calcite_max_mem,
            const std::string& udf_filename);
  void runServer(const int db_port,
                 const int port,
                 const std::string& data_dir,
                 const size_t calcite_max_mem,
                 const std::string& udf_filename);
  TPlanResult processImpl(query_state::QueryStateProxy,
                          std::string sql_string,
                          const TQueryParsingOption& query_parsing_option,
                          const TOptimizationOption& optimization_option,
                          const std::string& calcite_session_id);
  std::vector<std::string> get_db_objects(const std::string ra);
  void inner_close_calcite_server(bool log);
  virtual MetadataConnection openMetadataConnection();
  void updateMetadataImpl(MetadataConnection& connection,
                          const std::string& catalog,
                          const std::string& table,
                          bool statistics_only,
                          bool last_update);
  void refreshTableStatistics();
  void refreshCommittedMetadata();
  void refreshCommittedMetadata(uint64_t arrival_epoch);
  std::pair<std::shared_ptr<CalciteServerClient>, std::shared_ptr<TTransport>> getClient(
      int port);

#ifndef _MSC_VER
  bool owned_calcite_server_exited();
  void stop_owned_calcite_server();
#endif

  int ping(int retry_num = 0, int max_retry = 50);

  std::shared_ptr<ThriftClientConnection> connMgr_;
  bool server_available_{false};
  size_t service_timeout_{0};
  bool service_keepalive_ = true;
  int remote_calcite_port_ = -1;
  std::string ssl_trust_store_;
  std::string ssl_trust_password_;
  std::string ssl_key_file_;
  std::string ssl_keystore_;
  std::string ssl_keystore_password_;
  std::string ssl_ca_file_;
  std::string db_config_file_;
  // A committed schema change must be acknowledged before planning, unlike statistics.
  std::mutex committed_metadata_mutex_;
  std::set<std::pair<std::string, std::string>> pending_committed_metadata_;
  std::atomic<bool> has_pending_committed_metadata_{false};
  std::atomic<uint64_t> committed_failure_epoch_{0};
  std::exception_ptr last_committed_failure_;
  // Acquire refresh before statistics; never hold statistics across an RPC.
  std::mutex metadata_refresh_mutex_;
  std::mutex statistics_mutex_;
  std::set<std::pair<std::string, std::string>> dirty_statistics_;
  std::optional<std::pair<std::string, std::string>> last_failed_statistics_;
  std::once_flag shutdown_once_flag_;
#ifndef _MSC_VER
  int calcite_server_pid_ = -1;
#endif
};
