/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file   Calcite.cpp
 * @brief
 *
 */

#include "Calcite.h"
#include "Catalog/Catalog.h"
#include "Logger/Logger.h"
#include "Shared/ScalableDecimalOps.h"
#include "Shared/SysDefinitions.h"
#include "Shared/SystemParameters.h"
#include "Shared/ThriftClient.h"
#include "Shared/fixautotools.h"
#include "Shared/heavyai_path.h"
#include "Shared/measure.h"
#include "ThriftHandler/QueryState.h"

#include <thrift/protocol/TBinaryProtocol.h>
#include <thrift/transport/TSocket.h>
#include <thrift/transport/TTransportUtils.h>
#include <type_traits>

#ifdef _MSC_VER
#include <process.h>
#else
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#endif

#include "gen-cpp/CalciteServer.h"

#include "rapidjson/document.h"

#include <utility>

using namespace rapidjson;
using namespace apache::thrift;
using namespace apache::thrift::protocol;
using namespace apache::thrift::transport;

extern bool g_enable_join_key_normalization;
extern bool g_enable_ranked_bitmap_hashjoin;
extern bool g_enable_column_level_security;

namespace {
template <typename XDEBUG_OPTION,
          typename REMOTE_DEBUG_OPTION,
          typename... REMAINING_ARGS>
int wrapped_execlp(char const* path,
                   XDEBUG_OPTION&& x_debug,
                   REMOTE_DEBUG_OPTION&& remote_debug,
                   REMAINING_ARGS&&... standard_args) {
#ifdef ENABLE_JAVA_REMOTE_DEBUG
  return execlp(
      path, x_debug, remote_debug, std::forward<REMAINING_ARGS>(standard_args)...);
#else
  return execlp(path, std::forward<REMAINING_ARGS>(standard_args)...);
#endif
}
}  // namespace

static int start_calcite_server_as_daemon(const int db_port,
                                          const int port,
                                          const std::string& data_dir,
                                          const size_t calcite_max_mem,
                                          const std::string& ssl_trust_store,
                                          const std::string& ssl_trust_password_X,
                                          const std::string& ssl_keystore,
                                          const std::string& ssl_keystore_password_X,
                                          const std::string& ssl_key_file,
                                          const std::string& db_config_file,
                                          const std::string& udf_filename) {
  auto root_abs_path = heavyai::get_root_abs_path();
  std::string const xDebug = "-Xdebug";
  std::string const remoteDebug =
      "-agentlib:jdwp=transport=dt_socket,server=y,suspend=n,address=5005";
  // A planning preference only. Each query still has to pass the native
  // device, key, filter and memory checks before using the prefilter.
#ifdef HAVE_CUDA
  const bool prefer_ranked_filter =
      g_enable_ranked_bitmap_hashjoin && g_enable_join_key_normalization;
#else
  constexpr bool prefer_ranked_filter = false;
#endif
  const char* ranked_filter = prefer_ranked_filter
                                  ? "-Dheavydb.preferRankedDictionaryFilter=true"
                                  : "-Dheavydb.preferRankedDictionaryFilter=false";
  std::string xmxP = "-Xmx" + std::to_string(calcite_max_mem) + "m";
  std::string jarP = "-jar";
  std::string jarD =
      root_abs_path + "/bin/calcite-1.41.0-SNAPSHOT-jar-with-dependencies.jar";
  const char* decimal_ops = g_enable_scalable_decimal_ops
                                ? "--enable-scalable-decimal-ops=true"
                                : "--enable-scalable-decimal-ops=false";
  std::string extensionsP = "-e";
  std::string extensionsD = root_abs_path + "/QueryEngine/";
  std::string dataP = "-d";
  std::string dataD = data_dir;
  std::string localPortP = "-p";
  std::string localPortD = std::to_string(port);
  std::string dbPortP = "-m";
  std::string dbPortD = std::to_string(db_port);
  std::string TrustStoreP = "-T";
  std::string TrustPasswdP = "-P";
  std::string ConfigFileP = "-c";
  std::string KeyStoreP = "-Y";
  std::string KeyStorePasswdP = "-Z";
  // FIXME: this path should be getting pulled from logger rather than hardcoded
  std::string logDirectory =
      "-DLOG_DIR=" + data_dir + "/" + shared::kDefaultLogDirName + "/";
  std::string userDefinedFunctionsP = "";
  std::string userDefinedFunctionsD = "";

  if (!udf_filename.empty()) {
    userDefinedFunctionsP += "-u";
    userDefinedFunctionsD += udf_filename;
  }

  // If a config file hasn't been supplied then put the password in the params
  // otherwise send an empty string and Calcite should get it from the config file.
  std::string key_store_password = (db_config_file == "") ? ssl_keystore_password_X : "";
  std::string trust_store_password = (db_config_file == "") ? ssl_trust_password_X : "";
#ifdef _MSC_VER
  // TODO: enable UDF support
  std::vector<std::string> args_vec;
  args_vec.push_back("java");
  args_vec.push_back(xDebug);
  args_vec.push_back(remoteDebug);
  args_vec.push_back(xmxP);
  args_vec.emplace_back(ranked_filter);
  args_vec.push_back(logDirectory);
  args_vec.push_back(jarP);
  args_vec.push_back(jarD);
  args_vec.emplace_back(decimal_ops);
  args_vec.push_back(extensionsP);
  args_vec.push_back(extensionsD);
  args_vec.push_back(dataP);
  args_vec.push_back(dataD);
  args_vec.push_back(localPortP);
  args_vec.push_back(localPortD);
  args_vec.push_back(dbPortP);
  args_vec.push_back(dbPortD);
  if (!ssl_trust_store.empty()) {
    args_vec.push_back(TrustStoreP);
    args_vec.push_back(ssl_trust_store);
  }
  if (!trust_store_password.empty()) {
    args_vec.push_back(TrustPasswdP);
    args_vec.push_back(trust_store_password);
  }
  if (!ssl_keystore.empty()) {
    args_vec.push_back(KeyStoreP);
    args_vec.push_back(ssl_keystore);
  }
  if (!key_store_password.empty()) {
    args_vec.push_back(KeyStorePasswdP);
    args_vec.push_back(key_store_password);
  }
  if (!db_config_file.empty()) {
    args_vec.push_back(ConfigFileP);
    args_vec.push_back(db_config_file);
  }
  std::string args{boost::algorithm::join(args_vec, " ")};
  STARTUPINFO startup_info;
  PROCESS_INFORMATION proc_info;
  ZeroMemory(&startup_info, sizeof(startup_info));
  startup_info.cb = sizeof(startup_info);
  ZeroMemory(&proc_info, sizeof(proc_info));
  LOG(INFO) << "Startup command: " << args;
  std::wstring wargs = std::wstring(args.begin(), args.end());
  const auto ret = CreateProcess(NULL,
                                 (LPWSTR)wargs.c_str(),
                                 NULL,
                                 NULL,
                                 false,
                                 0,
                                 NULL,
                                 NULL,
                                 &startup_info,
                                 &proc_info);
  if (ret == 0) {
    LOG(FATAL) << "Failed to start Calcite server " << GetLastError();
  }
  CloseHandle(proc_info.hThread);
  CloseHandle(proc_info.hProcess);
  return -1;
#else
  const auto parent_pid = getpid();
  int pid = fork();
  if (pid < 0) {
    LOG(FATAL) << "Failed to fork Calcite server [errno=" << errno
               << "]: " << strerror(errno);
  }
  if (pid == 0) {
#ifdef __linux__
    struct sigaction default_signal_action {};
    default_signal_action.sa_handler = SIG_DFL;
    sigemptyset(&default_signal_action.sa_mask);
    sigset_t empty_signal_mask;
    sigemptyset(&empty_signal_mask);
    if (sigaction(SIGTERM, &default_signal_action, nullptr) != 0 ||
        sigprocmask(SIG_SETMASK, &empty_signal_mask, nullptr) != 0 ||
        prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || getppid() != parent_pid) {
      _exit(EXIT_FAILURE);
    }
#endif
    int i;

    if (udf_filename.empty()) {
      i = wrapped_execlp("java",
                         xDebug.c_str(),
                         remoteDebug.c_str(),
                         xmxP.c_str(),
                         ranked_filter,
                         logDirectory.c_str(),
                         jarP.c_str(),
                         jarD.c_str(),
                         decimal_ops,
                         extensionsP.c_str(),
                         extensionsD.c_str(),
                         dataP.c_str(),
                         dataD.c_str(),
                         localPortP.c_str(),
                         localPortD.c_str(),
                         dbPortP.c_str(),
                         dbPortD.c_str(),
                         TrustStoreP.c_str(),
                         ssl_trust_store.c_str(),
                         TrustPasswdP.c_str(),
                         trust_store_password.c_str(),
                         KeyStoreP.c_str(),
                         ssl_keystore.c_str(),
                         KeyStorePasswdP.c_str(),
                         key_store_password.c_str(),
                         ConfigFileP.c_str(),
                         db_config_file.c_str(),
                         (char*)0);
    } else {
      i = wrapped_execlp("java",
                         xDebug.c_str(),
                         remoteDebug.c_str(),
                         xmxP.c_str(),
                         ranked_filter,
                         logDirectory.c_str(),
                         jarP.c_str(),
                         jarD.c_str(),
                         decimal_ops,
                         extensionsP.c_str(),
                         extensionsD.c_str(),
                         dataP.c_str(),
                         dataD.c_str(),
                         localPortP.c_str(),
                         localPortD.c_str(),
                         dbPortP.c_str(),
                         dbPortD.c_str(),
                         TrustStoreP.c_str(),
                         ssl_trust_store.c_str(),
                         TrustPasswdP.c_str(),
                         trust_store_password.c_str(),
                         KeyStoreP.c_str(),
                         ssl_keystore.c_str(),
                         KeyStorePasswdP.c_str(),
                         key_store_password.c_str(),
                         ConfigFileP.c_str(),
                         db_config_file.c_str(),
                         userDefinedFunctionsP.c_str(),
                         userDefinedFunctionsD.c_str(),
                         (char*)0);
    }

    if (i) {
      int errsv = errno;
      LOG(FATAL) << "Failed to start Calcite server [errno=" << errsv
                 << "]: " << strerror(errsv);
    } else {
      LOG(INFO) << "Successfully started Calcite server";
    }
  }
  return pid;
#endif
}

std::pair<std::shared_ptr<CalciteServerClient>, std::shared_ptr<TTransport>>
Calcite::getClient(int port) {
  const auto transport = connMgr_->open_buffered_client_transport("localhost",
                                                                  port,
                                                                  ssl_ca_file_,
                                                                  true,
                                                                  service_keepalive_,
                                                                  service_timeout_,
                                                                  service_timeout_,
                                                                  service_timeout_);
  try {
    transport->open();

  } catch (TException& tx) {
    throw tx;
  } catch (std::exception& ex) {
    throw ex;
  }
  std::shared_ptr<TProtocol> protocol(new TBinaryProtocol(transport));
  std::shared_ptr<CalciteServerClient> client;
  client.reset(new CalciteServerClient(protocol));
  std::pair<std::shared_ptr<CalciteServerClient>, std::shared_ptr<TTransport>> ret;
  return std::make_pair(client, transport);
}

void Calcite::runServer(const int db_port,
                        const int port,
                        const std::string& data_dir,
                        const size_t calcite_max_mem,
                        const std::string& udf_filename) {
  LOG(INFO) << "Running Calcite server as a daemon";

  // ping server to see if for any reason there is an orphaned one
  int ping_time = ping();
  if (ping_time > -1) {
    // we have an orphaned server shut it down
    LOG(ERROR)
        << "Appears to be orphaned Calcite server already running, shutting it down";
    LOG(ERROR) << "Please check that you are not trying to run two servers on same port";
    LOG(ERROR) << "Attempting to shutdown orphaned Calcite server";
    try {
      auto clientP = getClient(remote_calcite_port_);
      clientP.first->shutdown();
      clientP.second->close();
      LOG(ERROR) << "orphaned Calcite server shutdown";

    } catch (const std::exception& tx) {
      LOG(ERROR) << "Failed to shutdown orphaned Calcite server, reason: " << tx.what();
    }

    constexpr int orphan_shutdown_retries = 300;
    for (int retry = 0; retry < orphan_shutdown_retries; ++retry) {
      if (ping() < 0) {
        break;
      }
      if (retry + 1 == orphan_shutdown_retries) {
        LOG(FATAL) << "Orphaned Calcite server did not release port [" << port << "]";
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }

  // Start Calcite only after any prior process has released the listening port.
#ifdef _MSC_VER
  start_calcite_server_as_daemon(db_port,
                                 port,
                                 data_dir,
                                 calcite_max_mem,
                                 ssl_trust_store_,
                                 ssl_trust_password_,
                                 ssl_keystore_,
                                 ssl_keystore_password_,
                                 ssl_key_file_,
                                 db_config_file_,
                                 udf_filename);
#else
  calcite_server_pid_ = start_calcite_server_as_daemon(db_port,
                                                       port,
                                                       data_dir,
                                                       calcite_max_mem,
                                                       ssl_trust_store_,
                                                       ssl_trust_password_,
                                                       ssl_keystore_,
                                                       ssl_keystore_password_,
                                                       ssl_key_file_,
                                                       db_config_file_,
                                                       udf_filename);
#endif

  // check for new server for 30 seconds max
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  int retry_max = 300;
  for (int i = 2; i <= retry_max; i++) {
#ifndef _MSC_VER
    if (owned_calcite_server_exited()) {
      LOG(FATAL) << "Calcite server process exited before becoming ready on port ["
                 << port << "]";
    }
#endif
    int ping_time = ping(i, retry_max);
    if (ping_time > -1) {
      LOG(INFO) << "Calcite server start took " << i * 100 << " ms ";
      LOG(INFO) << "ping took " << ping_time << " ms ";
      server_available_ = true;
      return;
    } else {
      // wait 100 ms
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
  server_available_ = false;
#ifndef _MSC_VER
  stop_owned_calcite_server();
#endif
  LOG(FATAL) << "Could not connect to Calcite remote server running on port [" << port
             << "]";
}

#ifndef _MSC_VER
bool Calcite::owned_calcite_server_exited() {
  if (calcite_server_pid_ <= 0) {
    return true;
  }

  int status = 0;
  const auto wait_result = waitpid(calcite_server_pid_, &status, WNOHANG);
  if (wait_result == 0) {
    return false;
  }
  if (wait_result == calcite_server_pid_ || (wait_result < 0 && errno == ECHILD)) {
    calcite_server_pid_ = -1;
    return true;
  }
  if (wait_result < 0 && errno != EINTR) {
    LOG(ERROR) << "Failed to inspect Calcite server process " << calcite_server_pid_
               << " [errno=" << errno << "]: " << strerror(errno);
  }
  return false;
}

void Calcite::stop_owned_calcite_server() {
  if (calcite_server_pid_ <= 0) {
    return;
  }

  const auto wait_for_exit = [this](const std::chrono::seconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      if (owned_calcite_server_exited()) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return owned_calcite_server_exited();
  };

  if (wait_for_exit(std::chrono::seconds(5))) {
    return;
  }

  LOG(WARNING) << "Calcite server process " << calcite_server_pid_
               << " did not exit after shutdown; sending SIGTERM";
  kill(calcite_server_pid_, SIGTERM);
  if (wait_for_exit(std::chrono::seconds(5))) {
    return;
  }

  LOG(ERROR) << "Calcite server process " << calcite_server_pid_
             << " did not exit after SIGTERM; sending SIGKILL";
  kill(calcite_server_pid_, SIGKILL);
  if (!wait_for_exit(std::chrono::seconds(5))) {
    LOG(ERROR) << "Calcite server process " << calcite_server_pid_
               << " could not be reaped after SIGKILL; abandoning the child during "
                  "shutdown";
  }
}
#endif

// ping existing server
// return -1 if no ping response
// params set to default values in header
int Calcite::ping(int retry_num, int max_retry) {
  try {
    auto ms = measure<>::execution([&]() {
      auto clientP = getClient(remote_calcite_port_);
      clientP.first->ping();
      clientP.second->close();
    });
    return ms;

  } catch (TException& tx) {
    if (retry_num >= max_retry) {
      LOG(ERROR) << "Problems connecting to Calcite. Thrift error - " << tx.what();
    }
    return -1;
  }
}

Calcite::Calcite(const int db_port,
                 const int calcite_port,
                 const std::string& data_dir,
                 const size_t calcite_max_mem,
                 const size_t service_timeout,
                 const bool service_keepalive,
                 const std::string& udf_filename)
    : server_available_(false)
    , service_timeout_(service_timeout)
    , service_keepalive_(service_keepalive) {
  init(db_port, calcite_port, data_dir, calcite_max_mem, udf_filename);
}

void Calcite::init(const int db_port,
                   const int calcite_port,
                   const std::string& data_dir,
                   const size_t calcite_max_mem,
                   const std::string& udf_filename) {
  LOG(INFO) << "Creating Calcite Handler,  Calcite Port is " << calcite_port
            << " base data dir is " << data_dir;
  connMgr_ = std::make_shared<ThriftClientConnection>();
  if (calcite_port < 0) {
    CHECK(false) << "JNI mode no longer supported.";
  }
  if (calcite_port == 0) {
    // dummy process for initheavy
    remote_calcite_port_ = calcite_port;
    server_available_ = false;
  } else {
    remote_calcite_port_ = calcite_port;
    runServer(db_port, calcite_port, data_dir, calcite_max_mem, udf_filename);
    server_available_ = true;
  }
}

Calcite::Calcite(const SystemParameters& system_parameters,
                 const std::string& data_dir,
                 const std::string& udf_filename)
    : service_timeout_(system_parameters.calcite_timeout)
    , service_keepalive_(system_parameters.calcite_keepalive)
    , ssl_trust_store_(system_parameters.ssl_trust_store)
    , ssl_trust_password_(system_parameters.ssl_trust_password)
    , ssl_key_file_(system_parameters.ssl_key_file)
    , ssl_keystore_(system_parameters.ssl_keystore)
    , ssl_keystore_password_(system_parameters.ssl_keystore_password)
    , ssl_ca_file_(system_parameters.ssl_trust_ca_file)
    , db_config_file_(system_parameters.config_file) {
  init(system_parameters.omnisci_server_port,
       system_parameters.calcite_port,
       data_dir,
       system_parameters.calcite_max_mem,
       udf_filename);
}

void Calcite::updateMetadata(std::string catalog, std::string table) {
  // DDL must complete its invalidation, even if a statistics refresh is in flight.
  std::lock_guard<std::mutex> refresh_lock(metadata_refresh_mutex_);
  decltype(dirty_statistics_) pending;
  // Retire only pre-RPC markers, leaving concurrent writes dirty on success.
  {
    std::lock_guard<std::mutex> lock(statistics_mutex_);
    for (auto it = dirty_statistics_.begin(); it != dirty_statistics_.end();) {
      const auto current = it++;
      if (current->first == catalog && (table.empty() || current->second == table)) {
        pending.insert(dirty_statistics_.extract(current));
      }
    }
  }
  try {
    MetadataConnection connection;
    updateMetadataImpl(connection, catalog, table, false, true);
  } catch (...) {
    std::lock_guard<std::mutex> lock(statistics_mutex_);
    dirty_statistics_.merge(pending);
    throw;
  }
}

void Calcite::publishTableMetadata(const std::string& catalog,
                                   const std::string& table,
                                   const std::function<void()>& publish) {
  publishTablesMetadata(catalog, {table}, publish);
}

void Calcite::publishTablesMetadata(const std::string& catalog,
                                    const std::set<std::string>& tables,
                                    const std::function<void()>& publish) {
  std::lock_guard<std::mutex> lock(committed_metadata_mutex_);
  using Marker = decltype(pending_committed_metadata_)::iterator;
  std::vector<std::pair<Marker, bool>> markers;
  markers.reserve(tables.size());
  try {
    for (const auto& table : tables) {
      markers.emplace_back(pending_committed_metadata_.emplace(catalog, table));
    }
    has_pending_committed_metadata_ = !pending_committed_metadata_.empty();
    publish();
  } catch (...) {
    for (const auto& [marker, inserted] : markers) {
      if (inserted) {
        pending_committed_metadata_.erase(marker);
      }
    }
    has_pending_committed_metadata_ = !pending_committed_metadata_.empty();
    throw;
  }
  for (const auto& entry : markers) {
    auto marker = entry.first;
    try {
      updateMetadata(catalog, marker->second);
    } catch (const std::exception& e) {
      LOG(ERROR) << "Catalog change committed for " << catalog << "." << marker->second
                 << "; Calcite invalidation must be retried before planning: "
                 << e.what();
      break;
    }
    pending_committed_metadata_.erase(marker);
  }
  has_pending_committed_metadata_ = !pending_committed_metadata_.empty();
}

void Calcite::refreshCommittedMetadata() {
  if (!has_pending_committed_metadata_) {
    return;
  }
  refreshCommittedMetadata(committed_failure_epoch_.load());
}

void Calcite::refreshCommittedMetadata(const uint64_t arrival_epoch) {
  std::lock_guard<std::mutex> lock(committed_metadata_mutex_);
  if (!pending_committed_metadata_.empty() && last_committed_failure_ &&
      arrival_epoch != committed_failure_epoch_) {
    std::rethrow_exception(last_committed_failure_);
  }
  while (!pending_committed_metadata_.empty()) {
    const auto it = pending_committed_metadata_.begin();
    try {
      updateMetadata(it->first, it->second);
    } catch (const apache::thrift::TException& e) {
      last_committed_failure_ =
          std::make_exception_ptr(apache::thrift::TApplicationException(
              "Pending schema invalidation for " + it->first + "." + it->second +
              " not acknowledged: " + e.what()));
      ++committed_failure_epoch_;
      std::rethrow_exception(last_committed_failure_);
    }
    pending_committed_metadata_.erase(it);
  }
  has_pending_committed_metadata_ = false;
  last_committed_failure_ = nullptr;
}

Calcite::MetadataConnection Calcite::openMetadataConnection() {
  return server_available_ ? MetadataConnection(getClient(remote_calcite_port_))
                           : MetadataConnection{};
}

void Calcite::updateMetadataImpl(MetadataConnection& connection,
                                 const std::string& catalog,
                                 const std::string& table,
                                 const bool statistics_only,
                                 const bool last_update) {
  auto ms = measure<>::execution([&]() {
    if (!connection.first) {
      connection = openMetadataConnection();
    }
    if (connection.first) {
      connection.first->updateMetadata(catalog, table, statistics_only);
      if (last_update) {
        connection.second->close();
      }
    }
  });
  if (connection.first) {
    LOG(INFO) << "Time to updateMetadata " << ms << " (ms), catalog=\"" << catalog
              << "\", table=\"" << table << "\"";
  } else {
    LOG(INFO) << "Not routing to Calcite, server is not up";
  }
}

void Calcite::markTableStatisticsDirty(const std::string& catalog,
                                       const std::string& table) {
  std::lock_guard<std::mutex> lock(statistics_mutex_);
  dirty_statistics_.emplace(catalog, table);
}

void Calcite::refreshTableStatistics() {
  // Other planners may use existing estimates while one caller refreshes them.
  std::unique_lock<std::mutex> refresh_lock(metadata_refresh_mutex_, std::try_to_lock);
  if (!refresh_lock.owns_lock()) {
    return;
  }
  decltype(dirty_statistics_) pending;
  {
    std::lock_guard<std::mutex> lock(statistics_mutex_);
    pending.swap(dirty_statistics_);
  }
  // Drain only this snapshot. Writes during an RPC belong to the next refresh.
  MetadataConnection connection;
  try {
    auto it = last_failed_statistics_ ? pending.upper_bound(*last_failed_statistics_)
                                      : pending.begin();
    last_failed_statistics_.reset();
    while (!pending.empty()) {
      if (it == pending.end()) {
        it = pending.begin();
      }
      try {
        updateMetadataImpl(connection, it->first, it->second, true, pending.size() == 1);
      } catch (const apache::thrift::TException& e) {
        // Stale statistics may affect the plan, but must not fail an unrelated query.
        // Stop this snapshot so a failed service is not called once per dirty table.
        LOG(WARNING) << "Statistics refresh failed for " << it->first << "." << it->second
                     << ": " << e.what() << "; deferring unfinished refreshes";
        if (connection.first) {
          last_failed_statistics_ = *it;
        }
        break;
      }
      it = pending.erase(it);
    }
  } catch (...) {
    std::lock_guard<std::mutex> lock(statistics_mutex_);
    dirty_statistics_.merge(pending);
    throw;
  }
  if (!pending.empty()) {
    std::lock_guard<std::mutex> lock(statistics_mutex_);
    dirty_statistics_.merge(pending);
  }
}

TPlanResult Calcite::process(query_state::QueryStateProxy query_state_proxy,
                             std::string sql_string,
                             const TQueryParsingOption& query_parsing_option,
                             const TOptimizationOption& optimization_option,
                             const std::string& calcite_session_id) {
  refreshCommittedMetadata();
  if (optimization_option.enable_experimental_query_rewrites) {
    refreshTableStatistics();
  }
  TPlanResult result = processImpl(query_state_proxy,
                                   std::move(sql_string),
                                   query_parsing_option,
                                   optimization_option,
                                   calcite_session_id);
  return result;
}

std::vector<TCompletionHint> Calcite::getCompletionHints(
    const Catalog_Namespace::SessionInfo& session_info,
    const std::vector<std::string>& visible_tables,
    const std::string sql_string,
    const int cursor) {
  refreshCommittedMetadata();
  std::vector<TCompletionHint> hints;
  auto& cat = session_info.getCatalog();
  const auto user = session_info.get_currentUser().userName;
  const auto session = session_info.get_session_id();
  const auto catalog = cat.getCurrentDB().dbName;
  auto client = getClient(remote_calcite_port_);
  client.first->getCompletionHints(
      hints, user, session, catalog, visible_tables, sql_string, cursor);
  return hints;
}

std::vector<std::string> Calcite::get_db_objects(const std::string ra) {
  std::vector<std::string> v_db_obj;
  Document document;
  document.Parse(ra.c_str());
  const Value& rels = document["rels"];
  CHECK(rels.IsArray());
  for (auto& v : rels.GetArray()) {
    std::string relOp(v["relOp"].GetString());
    if (!relOp.compare("EnumerableTableScan")) {
      std::string x;
      auto t = v["table"].GetArray();
      x = t[1].GetString();
      v_db_obj.push_back(x);
    }
  }

  return v_db_obj;
}

TPlanResult Calcite::processImpl(query_state::QueryStateProxy query_state_proxy,
                                 const std::string sql_string,
                                 const TQueryParsingOption& query_parsing_option,
                                 const TOptimizationOption& optimization_option,
                                 const std::string& calcite_session_id) {
  query_state::Timer timer = query_state_proxy.createTimer(__func__);
  const auto& user_session_info = query_state_proxy->getConstSessionInfo();
  const auto& cat = user_session_info->getCatalog();
  const std::string user = getInternalSessionProxyUserName();
  const std::string catalog = cat.getCurrentDB().dbName;
  LOG(INFO) << "User " << user << " catalog " << catalog << " sql '"
            << hide_sensitive_data_from_query(sql_string) << "'";
  LOG(IR) << "SQL query\n"
          << hide_sensitive_data_from_query(sql_string) << "\nEnd of SQL query";
  LOG(PTX) << "SQL query\n"
           << hide_sensitive_data_from_query(sql_string) << "\nEnd of SQL query";
  LOG(EXECUTOR) << "SQL query\n"
                << hide_sensitive_data_from_query(sql_string) << "\nEnd of SQL query";

  std::vector<TRestriction> trestrictions;
  Restrictions restrictions;
  if (user_session_info->get_currentUser().userId != -1) {
    CHECK_NE(user_session_info->get_currentUser().userName,
             getInternalSessionProxyUserName());
    restrictions = Catalog_Namespace::SysCatalog::instance().getRestrictions(
        user_session_info->get_currentUser().userName);
  }
  static const Restriction::Key deprecatedSamlKey = Restriction().getKey();
  for (auto& [k, r] : restrictions) {
    if (k == deprecatedSamlKey) {
      // TODO(sy): For backwards-compatibility. Maybe remove in OmniSciDB 6.0+.
      try {
        LOG(WARNING) << "WARNING: Row-level security (RLS) filtering is enabled for this "
                        "query. Some query results may be suppressed. Deprecated SAML "
                        "column name filter will be removed in a future release: "
                     << r.deprecatedSamlColumnName << ": " << join(r.values, ",");
      } catch (...) {  // Should never fail.
        LOG(WARNING) << "WARNING: Row-level security (RLS) filtering is enabled for this "
                        "query. Some query results may be suppressed. Deprecated SAML "
                        "column name filter will be removed in a future release.";
      }
      TRestriction trestriction;
      trestriction.database = "";
      trestriction.table = "";
      trestriction.column = r.deprecatedSamlColumnName;
      trestriction.values.insert(
          trestriction.values.end(), r.values.begin(), r.values.end());
      trestrictions.push_back(trestriction);
      continue;
    }
    if (r.dbId != cat.getDatabaseId()) {
      continue;
    }
    CHECK_EQ(std::get<0>(k), r.dbId)
        << "database ID key mismatch: " << std::get<0>(k) << "," << r.dbId;
    CHECK_EQ(std::get<1>(k), r.tableId)
        << "table ID key mismatch: " << std::get<1>(k) << "," << r.tableId;
    CHECK_EQ(std::get<2>(k), r.columnId)
        << "column ID key mismatch: " << std::get<2>(k) << "," << r.columnId;
    TableDescriptor const* td = cat.getMetadataForTable(r.tableId, false);
    CHECK(td) << "invalid table ID: " << r.tableId;
    ColumnDescriptor const* cd = cat.getMetadataForColumn(td->tableId, r.columnId);
    CHECK(cd) << "invalid column ID: " << r.columnId;
    CHECK_EQ(td->tableId, cd->tableId)
        << "table ID mismatch: " << td->tableId << "," << cd->tableId;
    try {
      VLOG(1) << "Row-level security (RLS) filtering is enabled for this query. Some "
                 "query results may be suppressed. Filter: "
              << catalog << "." << td->tableName << "." << cd->columnName << ": "
              << join(r.values, ",");
    } catch (...) {  // Should never fail.
      VLOG(1) << "Row-level security (RLS) filtering is enabled for this query. Some "
                 "query results may be suppressed.";
    }
    TRestriction trestriction;
    trestriction.database = catalog;
    trestriction.table = td->tableName;
    trestriction.column = cd->columnName;
    trestriction.values.insert(
        trestriction.values.end(), r.values.begin(), r.values.end());
    trestrictions.push_back(trestriction);
  }

  TPlanResult ret;
  if (server_available_) {
    try {
      // calcite_session_id would be an empty string when accessed by internal resources
      // that would not access `process` through handler instance, like for eg: Unit
      // Tests. In these cases we would use the session_id from query state.
      auto ms = measure<>::execution([&]() {
        auto clientP = getClient(remote_calcite_port_);
        clientP.first->process(ret,
                               user,
                               calcite_session_id.empty()
                                   ? user_session_info->get_session_id()
                                   : calcite_session_id,
                               catalog,
                               sql_string,
                               query_parsing_option,
                               optimization_option,
                               trestrictions);
        clientP.second->close();
      });

      // LOG(INFO) << ret.plan_result;
      LOG(INFO) << "Time in Thrift "
                << (ms > ret.execution_time_ms ? ms - ret.execution_time_ms : 0)
                << " (ms), Time in Java Calcite server " << ret.execution_time_ms
                << " (ms)";
    } catch (InvalidParseRequest& e) {
      throw std::invalid_argument(e.whyUp);
    } catch (const TTransportException& ex) {
      if (ex.getType() == TTransportException::TIMED_OUT) {
        LOG(WARNING) << "Calcite request timed out: " << ex.what();
      } else {
        LOG(FATAL) << "Error occurred trying to communicate with Calcite server, the "
                      "error was: '"
                   << ex.what() << "', heavydb restart will be required";
      }
      throw;
    } catch (const std::exception& ex) {
      LOG(FATAL)
          << "Error occurred trying to communicate with Calcite server, the error was: '"
          << ex.what() << "', heavydb restart will be required";
      return ret;  // satisfy return-type warning
    }
  } else {
    LOG(FATAL) << "Not routing to Calcite, server is not up";
  }
  return ret;
}

std::string Calcite::getExtensionFunctionWhitelist() {
  if (server_available_) {
    TPlanResult ret;
    std::string whitelist;

    auto clientP = getClient(remote_calcite_port_);
    clientP.first->getExtensionFunctionWhitelist(whitelist);
    clientP.second->close();
    VLOG(1) << whitelist;
    return whitelist;
  } else {
    LOG(FATAL) << "Not routing to Calcite, server is not up";
    return "";
  }
  CHECK(false);
  return "";
}

std::string Calcite::getUserDefinedFunctionWhitelist() {
  if (server_available_) {
    TPlanResult ret;
    std::string whitelist;

    auto clientP = getClient(remote_calcite_port_);
    clientP.first->getUserDefinedFunctionWhitelist(whitelist);
    clientP.second->close();
    VLOG(1) << "User defined functions whitelist loaded from Calcite: " << whitelist;
    return whitelist;
  } else {
    LOG(FATAL) << "Not routing to Calcite, server is not up";
    return "";
  }
  UNREACHABLE();
  return "";
}

void Calcite::close_calcite_server(bool log) {
  std::call_once(shutdown_once_flag_,
                 [this, log]() { this->inner_close_calcite_server(log); });
}

void Calcite::inner_close_calcite_server(bool log) {
  if (server_available_) {
    LOG_IF(INFO, log) << "Shutting down Calcite server";
    try {
      auto clientP = getClient(remote_calcite_port_);
      clientP.first->shutdown();
      clientP.second->close();
    } catch (const std::exception& e) {
      if (std::string(e.what()) != "connect() failed: Connection refused" &&
          std::string(e.what()) != "socket open() error: Connection refused" &&
          std::string(e.what()) != "No more data to read.") {
        std::cerr << "Error shutting down Calcite server: " << e.what() << std::endl;
      }  // else Calcite already shut down
    }
    LOG_IF(INFO, log) << "shut down Calcite";
    server_available_ = false;
  }
#ifndef _MSC_VER
  stop_owned_calcite_server();
#endif
}

Calcite::~Calcite() {
  close_calcite_server(false);
}

std::string Calcite::getRuntimeExtensionFunctionWhitelist() {
  if (server_available_) {
    TPlanResult ret;
    std::string whitelist;
    auto clientP = getClient(remote_calcite_port_);
    clientP.first->getRuntimeExtensionFunctionWhitelist(whitelist);
    clientP.second->close();
    VLOG(1) << "Runtime extension functions whitelist loaded from Calcite: " << whitelist;
    return whitelist;
  } else {
    LOG(FATAL) << "Not routing to Calcite, server is not up";
    return "";
  }
  UNREACHABLE();
  return "";
}

void Calcite::setRuntimeExtensionFunctions(
    const std::vector<TUserDefinedFunction>& udfs,
    const std::vector<TUserDefinedTableFunction>& udtfs,
    bool isruntime) {
  if (server_available_) {
    auto clientP = getClient(remote_calcite_port_);
    clientP.first->setRuntimeExtensionFunctions(udfs, udtfs, isruntime);
    clientP.second->close();
  } else {
    LOG(FATAL) << "Not routing to Calcite, server is not up";
  }
}

TQueryParsingOption Calcite::getCalciteQueryParsingOption(bool legacy_syntax,
                                                          bool is_explain,
                                                          bool is_explain_detail) {
  TQueryParsingOption query_parsing_info;
  query_parsing_info.legacy_syntax = legacy_syntax;
  query_parsing_info.is_explain = is_explain;
  query_parsing_info.is_explain_detail = is_explain_detail;
  // `EXPLAIN CALCITE DETAIL` requires `is_explain` set to TRUE
  CHECK_LE(is_explain_detail, is_explain);
  return query_parsing_info;
}

TOptimizationOption Calcite::getCalciteOptimizationOption(
    bool is_view_optimize,
    bool enable_watchdog,
    const std::vector<TFilterPushDownInfo>& filter_push_down_info,
    bool enable_experimental_query_rewrites,
    bool trust_unenforced_table_constraints) {
  TOptimizationOption optimization_option;
  optimization_option.filter_push_down_info = filter_push_down_info;
  optimization_option.is_view_optimize = is_view_optimize;
  optimization_option.enable_watchdog = enable_watchdog;
  optimization_option.enable_experimental_query_rewrites =
      enable_experimental_query_rewrites;
  optimization_option.trust_unenforced_table_constraints =
      trust_unenforced_table_constraints;
  return optimization_option;
}
