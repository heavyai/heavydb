/*
 * SPDX-FileCopyrightText: Copyright (c) 2014-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file		Catalog.cpp
 * @brief		Functions for database metadata access
 *
 */

#include "Catalog/Catalog.h"

#include <algorithm>
#include <boost/algorithm/string/predicate.hpp>
#include <boost/filesystem.hpp>
#include <boost/range/adaptor/map.hpp>
#include <boost/range/combine.hpp>
#include <boost/version.hpp>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <list>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#if BOOST_VERSION >= 106600
#include <boost/uuid/detail/sha1.hpp>
#else
#include <boost/uuid/sha1.hpp>
#endif
#include <rapidjson/document.h>
#include <rapidjson/istreamwrapper.h>
#include <rapidjson/ostreamwrapper.h>
#include <rapidjson/writer.h>

#include "Catalog/SysCatalog.h"

#include "QueryEngine/Execute.h"
#include "QueryEngine/TableOptimizer.h"

#include "DataMgr/FileMgr/FileBuffer.h"
#include "DataMgr/FileMgr/FileMgr.h"
#include "DataMgr/FileMgr/GlobalFileMgr.h"
#include "DataMgr/ForeignStorage/AbstractFileStorageDataWrapper.h"
#include "DataMgr/ForeignStorage/FsiChunkUtils.h"
#include "DataMgr/ForeignStorage/RegexParserDataWrapper.h"
#include "Fragmenter/Fragmenter.h"
#include "Fragmenter/InsertOrderFragmenter.h"
#include "Fragmenter/RasterFragmenter.h"
#include "Fragmenter/SortedOrderFragmenter.h"
#include "LockMgr/LockMgr.h"
#include "MigrationMgr/MigrationMgr.h"
#include "Parser/ParserNode.h"
#include "QueryEngine/Execute.h"
#include "QueryEngine/TableOptimizer.h"
#include "RefreshTimeCalculator.h"
#include "Shared/DateTimeParser.h"
#include "Shared/File.h"
#include "Shared/StringTransform.h"
#include "Shared/SysDefinitions.h"
#include "Shared/heavyai_path.h"
#include "Shared/measure.h"
#include "Shared/misc.h"
#include "Shared/timedate.h"

#include "MapDRelease.h"
#include "RWLocks.h"
#include "SharedDictionaryValidator.h"

using Chunk_NS::Chunk;
using File_Namespace::TableMetadataPolicy;
using Fragmenter_Namespace::InsertOrderFragmenter;
using Fragmenter_Namespace::RasterFragmenter;
using Fragmenter_Namespace::SortedOrderFragmenter;
using std::list;
using std::map;
using std::pair;
using std::runtime_error;
using std::string;
using std::vector;

bool g_enable_fsi{true};
bool g_enable_s3_fsi{false};
bool g_enable_logs_system_tables{true};
bool g_enable_logs_system_tables_auto_refresh{false};
// 10 minutes refresh interval by default
std::string g_logs_system_tables_refresh_interval{"600S"};
extern bool g_cache_string_hash;
extern bool g_enable_system_tables;

// Serialize temp tables to a json file in the Catalogs directory for Calcite parsing
// under unit testing.
bool g_serialize_temp_tables{false};

namespace {
void require_gdeflate_metadata(TableMetadataPolicy policy, int32_t max_rollback_epochs) {
  if (max_rollback_epochs != 0) {
    throw std::runtime_error("Native GDeflate storage requires zero rollback epochs.");
  }
  if (policy != TableMetadataPolicy::SidecarOnly) {
    throw std::runtime_error(
        "Native GDeflate storage requires STORAGE_METADATA='SIDECAR_ONLY'.");
  }
}
}  // namespace

void TableDescriptor::checkStorageCompressionWriteAllowed() const {
  if (!File_Namespace::g_enable_native_storage_compression &&
      storageCompression != "none") {
    throw std::runtime_error("Writing to table " + tableName +
                             " with STORAGE_COMPRESSION='" + storageCompression +
                             "' requires --enable-native-storage-compression. "
                             "To write new chunks uncompressed, ALTER TABLE to set "
                             "STORAGE_COMPRESSION='NONE'.");
  }
  checkStorageMetadataWriteAllowed();
}

void TableDescriptor::checkStorageMetadataWriteAllowed() const {
  if (storageMetadata == TableMetadataPolicy::SidecarOnly &&
      (g_multi_instance || !File_Namespace::g_enable_file_buffer_metadata_sidecar_only)) {
    throw std::runtime_error(
        "Writing to table " + tableName +
        " with STORAGE_METADATA='SIDECAR_ONLY' requires "
        "--enable-file-buffer-metadata-sidecar-only in single-instance mode.");
  }
}

bool TableDescriptor::supportsStorageCompression() const {
  return persistenceLevel == Data_Namespace::MemoryLevel::DISK_LEVEL && !isView &&
         !is_system_table && !is_in_memory_system_table && storageType.empty() &&
         !nShards && shard < 0 && !shardedColumnId &&
         !boost::iequals(partitions, "SHARDED");
}

void TableDescriptor::validateStorageMetadataPolicy(
    const TableMetadataPolicy policy) const {
  if (!supportsStorageCompression()) {
    throw std::runtime_error(
        "STORAGE_METADATA requires an unsharded persistent native user table.");
  }
  if (g_multi_instance && policy != TableMetadataPolicy::Pages) {
    throw std::runtime_error(
        "Sidecar metadata policies are not supported in multi-instance mode.");
  }
  if (storageCompression == "gdeflate") {
    require_gdeflate_metadata(policy, maxRollbackEpochs);
  }
  switch (policy) {
    case TableMetadataPolicy::Pages:
      return;
    case TableMetadataPolicy::SidecarCache:
      if (!File_Namespace::g_enable_file_mgr_manifests) {
        throw std::runtime_error(
            "SIDECAR_CACHE metadata requires --enable-file-mgr-manifests.");
      }
      return;
    case TableMetadataPolicy::SidecarOnly:
      if (maxRollbackEpochs != 0) {
        throw std::runtime_error("SIDECAR_ONLY metadata requires zero rollback epochs.");
      }
      if (!File_Namespace::g_enable_file_buffer_metadata_sidecar_only) {
        throw std::runtime_error(
            "SIDECAR_ONLY metadata requires --enable-file-buffer-metadata-sidecar-only.");
      }
      return;
  }
  throw std::runtime_error("Unknown STORAGE_METADATA policy.");
}

namespace Catalog_Namespace {

const int DEFAULT_INITIAL_VERSION = 1;  // start at version 1
const int MAPD_TEMP_TABLE_START_ID =
    1073741824;  // 2^30, give room for over a billion non-temp tables
const int MAPD_TEMP_DICT_START_ID =
    1073741824;  // 2^30, give room for over a billion non-temp dictionaries

const std::string Catalog::physicalTableNameTag_("_shard_#");

thread_local bool Catalog::thread_holds_read_lock = false;

using sys_read_lock = read_lock<SysCatalog>;
using cat_read_lock = read_lock<Catalog>;
using cat_write_lock = write_lock<Catalog>;
using cat_sqlite_lock = sqlite_lock<Catalog>;

// migration will be done as two step process this release
// will create and use new table
// next release will remove old table, doing this to have fall back path
// incase of migration failure
void Catalog::updateFrontendViewsToDashboards() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='mapd_dashboards'");
    if (sqliteConnector_.getNumRows() != 0) {
      // already done
      sqliteConnector_.query("END TRANSACTION");
      return;
    }
    sqliteConnector_.query(
        "CREATE TABLE mapd_dashboards (id integer primary key autoincrement, name text , "
        "userid integer references mapd_users, state text, image_hash text, update_time "
        "timestamp, "
        "metadata text, UNIQUE(userid, name) )");
    // now copy content from old table to new table
    sqliteConnector_.query(
        "insert into mapd_dashboards (id, name , "
        "userid, state, image_hash, update_time , "
        "metadata) "
        "SELECT viewid , name , userid, view_state, image_hash, update_time, "
        "view_metadata "
        "from mapd_frontend_views");
  } catch (const std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

namespace {

inline auto table_json_filepath(const std::string& base_path,
                                const std::string& db_name) {
  return boost::filesystem::path(base_path + "/" + shared::kCatalogDirectoryName + "/" +
                                 db_name + "_temp_tables.json");
}

std::map<int32_t, std::string> get_user_id_to_user_name_map();
}  // namespace

Catalog::Catalog(const string& basePath,
                 const DBMetadata& curDB,
                 std::shared_ptr<Data_Namespace::DataMgr> dataMgr,
                 std::shared_ptr<Calcite> calcite,
                 bool is_new_db,
                 const std::map<int32_t, std::string>& user_id_name_map,
                 const UserMetadata* system_objects_owner)
    : basePath_(basePath)
    , sqliteConnector_(curDB.dbName, basePath + "/" + shared::kCatalogDirectoryName + "/")
    , currentDB_(curDB)
    , dataMgr_(dataMgr)
    , calciteMgr_(calcite)
    , nextTempTableId_(MAPD_TEMP_TABLE_START_ID)
    , nextTempDictId_(MAPD_TEMP_DICT_START_ID) {
  mutex_desc_.dist_mutex = std::make_unique<heavyai::DistributedSharedMutex>(
      std::filesystem::path(basePath_) / shared::kLockfilesDirectoryName /
          shared::kCatalogDirectoryName / (currentDB_.dbName + ".lockfile"),
      [this](size_t) {
        if (!initialized_) {
          return;
        }
        const auto user_name_by_user_id = get_user_id_to_user_name_map();
        heavyai::unique_lock<heavyai::DistributedSharedMutex> dsqlite_lock(
            *sqlite_mutex_desc_.dist_mutex);
        reloadCatalogMetadataUnlocked(user_name_by_user_id);
      });
  sqlite_mutex_desc_.dist_mutex = std::make_unique<heavyai::DistributedSharedMutex>(
      std::filesystem::path(basePath_) / shared::kLockfilesDirectoryName /
      shared::kCatalogDirectoryName / (currentDB_.dbName + ".sqlite.lockfile"));

  if (!g_enable_fsi) {
    CHECK(!g_enable_system_tables) << "System tables require FSI to be enabled";
    CHECK(!g_enable_s3_fsi) << "S3 FSI requires FSI to be enabled";
  }

  if (!is_new_db) {
    CheckAndExecuteMigrations();
  }

  buildMaps(user_id_name_map);

  if (g_enable_fsi) {
    createDefaultServersIfNotExists();
  }
  if (!is_new_db) {
    createDashboardSystemRoles();
  }
  if (g_serialize_temp_tables) {
    boost::filesystem::remove(table_json_filepath(basePath_, currentDB_.dbName));
  }
  if (system_objects_owner) {
    conditionallyInitializeSystemObjects(*system_objects_owner);
  }
  // once all initialized use real object
  initialized_ = true;
}

Catalog::~Catalog() {
  // cat_write_lock write_lock(this);

  // must clean up heap-allocated TableDescriptor and ColumnDescriptor structs
  for (TableDescriptorMap::iterator tableDescIt = tableDescriptorMap_.begin();
       tableDescIt != tableDescriptorMap_.end();
       ++tableDescIt) {
    tableDescIt->second->fragmenter = nullptr;
    delete tableDescIt->second;
  }

  // TableDescriptorMapById points to the same descriptors.  No need to delete

  for (ColumnDescriptorMap::iterator columnDescIt = columnDescriptorMap_.begin();
       columnDescIt != columnDescriptorMap_.end();
       ++columnDescIt) {
    delete columnDescIt->second;
  }

  // ColumnDescriptorMapById points to the same descriptors.  No need to delete

  if (g_serialize_temp_tables) {
    boost::filesystem::remove(table_json_filepath(basePath_, currentDB_.dbName));
  }
}

void Catalog::updateColumnDescriptorSchema() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query("PRAGMA TABLE_INFO(mapd_columns)");
    std::vector<std::string> cols;
    for (size_t i = 0; i < sqliteConnector_.getNumRows(); i++) {
      cols.push_back(sqliteConnector_.getData<std::string>(i, 1));
    }
    if (std::find(cols.begin(), cols.end(), std::string("comment")) == cols.end()) {
      string query_string("ALTER TABLE mapd_columns ADD comment TEXT DEFAULT NULL");
      sqliteConnector_.query(query_string);
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateTableDescriptorSchema() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query("PRAGMA TABLE_INFO(mapd_tables)");
    std::vector<std::string> cols;
    for (size_t i = 0; i < sqliteConnector_.getNumRows(); i++) {
      cols.push_back(sqliteConnector_.getData<std::string>(i, 1));
    }
    if (std::find(cols.begin(), cols.end(), std::string("max_chunk_size")) ==
        cols.end()) {
      string queryString("ALTER TABLE mapd_tables ADD max_chunk_size BIGINT DEFAULT " +
                         std::to_string(DEFAULT_MAX_CHUNK_SIZE));
      sqliteConnector_.query(queryString);
    }
    if (std::find(cols.begin(), cols.end(), std::string("shard_column_id")) ==
        cols.end()) {
      string queryString("ALTER TABLE mapd_tables ADD shard_column_id BIGINT DEFAULT " +
                         std::to_string(0));
      sqliteConnector_.query(queryString);
    }
    if (std::find(cols.begin(), cols.end(), std::string("shard")) == cols.end()) {
      string queryString("ALTER TABLE mapd_tables ADD shard BIGINT DEFAULT " +
                         std::to_string(-1));
      sqliteConnector_.query(queryString);
    }
    if (std::find(cols.begin(), cols.end(), std::string("num_shards")) == cols.end()) {
      string queryString("ALTER TABLE mapd_tables ADD num_shards BIGINT DEFAULT " +
                         std::to_string(0));
      sqliteConnector_.query(queryString);
    }
    if (std::find(cols.begin(), cols.end(), std::string("key_metainfo")) == cols.end()) {
      string queryString("ALTER TABLE mapd_tables ADD key_metainfo TEXT DEFAULT '[]'");
      sqliteConnector_.query(queryString);
    }
    if (std::find(cols.begin(), cols.end(), std::string("userid")) == cols.end()) {
      string queryString("ALTER TABLE mapd_tables ADD userid integer DEFAULT " +
                         std::to_string(shared::kRootUserId));
      sqliteConnector_.query(queryString);
    }
    if (std::find(cols.begin(), cols.end(), std::string("sort_column_id")) ==
        cols.end()) {
      sqliteConnector_.query(
          "ALTER TABLE mapd_tables ADD sort_column_id INTEGER DEFAULT 0");
    }
    if (std::find(cols.begin(), cols.end(), std::string("storage_type")) == cols.end()) {
      string queryString("ALTER TABLE mapd_tables ADD storage_type TEXT DEFAULT ''");
      sqliteConnector_.query(queryString);
    }
    if (std::find(cols.begin(), cols.end(), "storage_compression") == cols.end()) {
      sqliteConnector_.query(
          "ALTER TABLE mapd_tables ADD storage_compression TEXT NOT NULL DEFAULT 'none'");
    }
    if (std::find(cols.begin(), cols.end(), "storage_metadata") == cols.end()) {
      sqliteConnector_.query(
          "ALTER TABLE mapd_tables ADD storage_metadata TEXT NOT NULL DEFAULT 'PAGES'");
      // GDeflate is the only prior declared codec that requires sidecar-only metadata.
      // Existing physical sidecars on other tables do not opt in their future chunks.
      sqliteConnector_.query(
          "UPDATE mapd_tables SET storage_metadata = 'SIDECAR_ONLY' "
          "WHERE storage_compression = 'gdeflate' COLLATE NOCASE");
    }
    if (std::find(cols.begin(), cols.end(), std::string("max_rollback_epochs")) ==
        cols.end()) {
      string queryString("ALTER TABLE mapd_tables ADD max_rollback_epochs INT DEFAULT " +
                         std::to_string(-1));
      sqliteConnector_.query(queryString);
    }
    if (std::find(cols.begin(), cols.end(), std::string("is_system_table")) ==
        cols.end()) {
      string queryString("ALTER TABLE mapd_tables ADD is_system_table BOOLEAN DEFAULT 0");
      sqliteConnector_.query(queryString);
    }
    if (std::find(cols.begin(), cols.end(), std::string("comment")) == cols.end()) {
      string query_string("ALTER TABLE mapd_tables ADD comment TEXT DEFAULT NULL");
      sqliteConnector_.query(query_string);
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateFixlenArrayColumns() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query(
        "select name from sqlite_master WHERE type='table' AND "
        "name='mapd_version_history'");
    if (sqliteConnector_.getNumRows() == 0) {
      sqliteConnector_.query(
          "CREATE TABLE mapd_version_history(version integer, migration_history text "
          "unique)");
    } else {
      sqliteConnector_.query(
          "select * from mapd_version_history where migration_history = "
          "'notnull_fixlen_arrays'");
      if (sqliteConnector_.getNumRows() != 0) {
        // legacy fixlen arrays had migrated
        // no need for further execution
        sqliteConnector_.query("END TRANSACTION");
        return;
      }
    }
    // Insert check for migration
    sqliteConnector_.query_with_text_params(
        "INSERT INTO mapd_version_history(version, migration_history) values(?,?)",
        std::vector<std::string>{std::to_string(MAPD_VERSION), "notnull_fixlen_arrays"});
    LOG(INFO) << "Updating mapd_columns, legacy fixlen arrays";
    // Upating all fixlen array columns
    string queryString("UPDATE mapd_columns SET is_notnull=1 WHERE coltype=" +
                       std::to_string(kARRAY) + " AND size>0;");
    sqliteConnector_.query(queryString);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateGeoColumns() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query(
        "select name from sqlite_master WHERE type='table' AND "
        "name='mapd_version_history'");
    if (sqliteConnector_.getNumRows() == 0) {
      sqliteConnector_.query(
          "CREATE TABLE mapd_version_history(version integer, migration_history text "
          "unique)");
    } else {
      sqliteConnector_.query(
          "select * from mapd_version_history where migration_history = "
          "'notnull_geo_columns'");
      if (sqliteConnector_.getNumRows() != 0) {
        // legacy geo columns had migrated
        // no need for further execution
        sqliteConnector_.query("END TRANSACTION");
        return;
      }
    }
    // Insert check for migration
    sqliteConnector_.query_with_text_params(
        "INSERT INTO mapd_version_history(version, migration_history) values(?,?)",
        std::vector<std::string>{std::to_string(MAPD_VERSION), "notnull_geo_columns"});
    LOG(INFO) << "Updating mapd_columns, legacy geo columns";
    // Upating all geo columns
    string queryString(
        "UPDATE mapd_columns SET is_notnull=1 WHERE coltype=" + std::to_string(kPOINT) +
        " OR coltype=" + std::to_string(kMULTIPOINT) + " OR coltype=" +
        std::to_string(kLINESTRING) + " OR coltype=" + std::to_string(kMULTILINESTRING) +
        " OR coltype=" + std::to_string(kPOLYGON) +
        " OR coltype=" + std::to_string(kMULTIPOLYGON) + ";");
    sqliteConnector_.query(queryString);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateFrontendViewSchema() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    // check table still exists
    sqliteConnector_.query(
        "SELECT name FROM sqlite_master WHERE type='table' AND "
        "name='mapd_frontend_views'");
    if (sqliteConnector_.getNumRows() == 0) {
      // table does not exists
      // no need to migrate
      sqliteConnector_.query("END TRANSACTION");
      return;
    }
    sqliteConnector_.query("PRAGMA TABLE_INFO(mapd_frontend_views)");
    std::vector<std::string> cols;
    for (size_t i = 0; i < sqliteConnector_.getNumRows(); i++) {
      cols.push_back(sqliteConnector_.getData<std::string>(i, 1));
    }
    if (std::find(cols.begin(), cols.end(), std::string("image_hash")) == cols.end()) {
      sqliteConnector_.query("ALTER TABLE mapd_frontend_views ADD image_hash text");
    }
    if (std::find(cols.begin(), cols.end(), std::string("update_time")) == cols.end()) {
      sqliteConnector_.query("ALTER TABLE mapd_frontend_views ADD update_time timestamp");
    }
    if (std::find(cols.begin(), cols.end(), std::string("view_metadata")) == cols.end()) {
      sqliteConnector_.query("ALTER TABLE mapd_frontend_views ADD view_metadata text");
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateLinkSchema() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query(
        "CREATE TABLE IF NOT EXISTS mapd_links (linkid integer primary key, userid "
        "integer references mapd_users, "
        "link text unique, view_state text, update_time timestamp, view_metadata text)");
    sqliteConnector_.query("PRAGMA TABLE_INFO(mapd_links)");
    std::vector<std::string> cols;
    for (size_t i = 0; i < sqliteConnector_.getNumRows(); i++) {
      cols.push_back(sqliteConnector_.getData<std::string>(i, 1));
    }
    if (std::find(cols.begin(), cols.end(), std::string("view_metadata")) == cols.end()) {
      sqliteConnector_.query("ALTER TABLE mapd_links ADD view_metadata text");
    }
  } catch (const std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateFrontendViewAndLinkUsers() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query("UPDATE mapd_links SET userid = 0 WHERE userid IS NULL");
    // check table still exists
    sqliteConnector_.query(
        "SELECT name FROM sqlite_master WHERE type='table' AND "
        "name='mapd_frontend_views'");
    if (sqliteConnector_.getNumRows() == 0) {
      // table does not exists
      // no need to migrate
      sqliteConnector_.query("END TRANSACTION");
      return;
    }
    sqliteConnector_.query(
        "UPDATE mapd_frontend_views SET userid = 0 WHERE userid IS NULL");
  } catch (const std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

// introduce DB version into the tables table
// if the DB does not have a version reset all pagesizes to 2097152 to be compatible with
// old value

void Catalog::updatePageSize() {
  cat_sqlite_lock sqlite_lock(this);
  if (currentDB_.dbName.length() == 0) {
    // updateDictionaryNames dbName length is zero nothing to do here
    return;
  }
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query("PRAGMA TABLE_INFO(mapd_tables)");
    std::vector<std::string> cols;
    for (size_t i = 0; i < sqliteConnector_.getNumRows(); i++) {
      cols.push_back(sqliteConnector_.getData<std::string>(i, 1));
    }
    if (std::find(cols.begin(), cols.end(), std::string("version_num")) == cols.end()) {
      LOG(INFO) << "Updating mapd_tables updatePageSize";
      // No version number
      // need to update the defaul tpagesize to old correct value
      sqliteConnector_.query("UPDATE mapd_tables SET frag_page_size = 2097152 ");
      // need to add new version info
      string queryString("ALTER TABLE mapd_tables ADD version_num BIGINT DEFAULT " +
                         std::to_string(DEFAULT_INITIAL_VERSION));
      sqliteConnector_.query(queryString);
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateDeletedColumnIndicator() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query("PRAGMA TABLE_INFO(mapd_columns)");
    std::vector<std::string> cols;
    for (size_t i = 0; i < sqliteConnector_.getNumRows(); i++) {
      cols.push_back(sqliteConnector_.getData<std::string>(i, 1));
    }
    if (std::find(cols.begin(), cols.end(), std::string("version_num")) == cols.end()) {
      LOG(INFO) << "Updating mapd_columns updateDeletedColumnIndicator";
      // need to add new version info
      string queryString("ALTER TABLE mapd_columns ADD version_num BIGINT DEFAULT " +
                         std::to_string(DEFAULT_INITIAL_VERSION));
      sqliteConnector_.query(queryString);
      // need to add new column to table defintion to indicate deleted column, column used
      // as bitmap for deleted rows.
      sqliteConnector_.query(
          "ALTER TABLE mapd_columns  ADD is_deletedcol boolean default 0 ");
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateDefaultColumnValues() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query("PRAGMA TABLE_INFO(mapd_columns)");
    std::vector<std::string> cols;
    for (size_t i = 0; i < sqliteConnector_.getNumRows(); i++) {
      cols.push_back(sqliteConnector_.getData<std::string>(i, 1));
    }
    if (std::find(cols.begin(), cols.end(), std::string("default_value")) == cols.end()) {
      LOG(INFO) << "Adding support for default values to mapd_columns";
      sqliteConnector_.query("ALTER TABLE mapd_columns ADD default_value TEXT");
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    LOG(ERROR) << "Failed to make metadata update for default values` support";
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

// introduce DB version into the dictionary tables
// if the DB does not have a version rename all dictionary tables

void Catalog::updateDictionaryNames() {
  cat_sqlite_lock sqlite_lock(this);
  if (currentDB_.dbName.length() == 0) {
    // updateDictionaryNames dbName length is zero nothing to do here
    return;
  }
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query("PRAGMA TABLE_INFO(mapd_dictionaries)");
    std::vector<std::string> cols;
    for (size_t i = 0; i < sqliteConnector_.getNumRows(); i++) {
      cols.push_back(sqliteConnector_.getData<std::string>(i, 1));
    }
    if (std::find(cols.begin(), cols.end(), std::string("version_num")) == cols.end()) {
      // No version number
      // need to rename dictionaries
      string dictQuery("SELECT dictid, name from mapd_dictionaries");
      sqliteConnector_.query(dictQuery);
      size_t numRows = sqliteConnector_.getNumRows();
      for (size_t r = 0; r < numRows; ++r) {
        int dictId = sqliteConnector_.getData<int>(r, 0);
        std::string dictName = sqliteConnector_.getData<string>(r, 1);

        std::string oldName = g_base_path + "/" + shared::kDataDirectoryName + "/" +
                              currentDB_.dbName + "_" + dictName;
        std::string newName = g_base_path + "/" + shared::kDataDirectoryName + "/DB_" +
                              std::to_string(currentDB_.dbId) + "_DICT_" +
                              std::to_string(dictId);

        int result = rename(oldName.c_str(), newName.c_str());

        if (result == 0) {
          LOG(INFO) << "Dictionary upgrade: successfully renamed " << oldName << " to "
                    << newName;
        } else {
          LOG(ERROR) << "Failed to rename old dictionary directory " << oldName << " to "
                     << newName + " dbname '" << currentDB_.dbName << "' error code "
                     << std::to_string(result);
        }
      }
      // need to add new version info
      string queryString("ALTER TABLE mapd_dictionaries ADD version_num BIGINT DEFAULT " +
                         std::to_string(DEFAULT_INITIAL_VERSION));
      sqliteConnector_.query(queryString);
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateLogicalToPhysicalTableLinkSchema() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query(
        "CREATE TABLE IF NOT EXISTS mapd_logical_to_physical("
        "logical_table_id integer, physical_table_id integer)");
  } catch (const std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateLogicalToPhysicalTableMap(const int32_t logical_tb_id) {
  /* this proc inserts/updates all pairs of (logical_tb_id, physical_tb_id) in
   * sqlite mapd_logical_to_physical table for given logical_tb_id as needed
   */

  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    const auto physicalTableIt = logicalToPhysicalTableMapById_.find(logical_tb_id);
    if (physicalTableIt != logicalToPhysicalTableMapById_.end()) {
      const auto physicalTables = physicalTableIt->second;
      CHECK(!physicalTables.empty());
      for (size_t i = 0; i < physicalTables.size(); i++) {
        int32_t physical_tb_id = physicalTables[i];
        sqliteConnector_.query_with_text_params(
            "INSERT OR REPLACE INTO mapd_logical_to_physical (logical_table_id, "
            "physical_table_id) VALUES (?1, ?2)",
            std::vector<std::string>{std::to_string(logical_tb_id),
                                     std::to_string(physical_tb_id)});
      }
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateDictionarySchema() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query("PRAGMA TABLE_INFO(mapd_dictionaries)");
    std::vector<std::string> cols;
    for (size_t i = 0; i < sqliteConnector_.getNumRows(); i++) {
      cols.push_back(sqliteConnector_.getData<std::string>(i, 1));
    }
    if (std::find(cols.begin(), cols.end(), std::string("refcount")) == cols.end()) {
      sqliteConnector_.query("ALTER TABLE mapd_dictionaries ADD refcount DEFAULT 1");
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateFsiSchemas() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query(getForeignServerSchema(true));
    sqliteConnector_.query(getForeignTableSchema(true));
    if (g_enable_fsi) {
      sqliteConnector_.query(getUserMappingSchema(true));
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::renameLegacyDataWrappers() {
  // TODO: Move common migration logic to a shared function.
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query(
        "select name from sqlite_master WHERE type='table' AND "
        "name='mapd_version_history'");
    static const std::string migration_name{"rename_legacy_data_wrappers"};
    if (sqliteConnector_.getNumRows() == 0) {
      sqliteConnector_.query(
          "CREATE TABLE mapd_version_history(version integer, migration_history text "
          "unique)");
    } else {
      sqliteConnector_.query(
          "select * from mapd_version_history where migration_history = "
          "'" +
          migration_name + "'");
      if (sqliteConnector_.getNumRows() != 0) {
        // Migration already done.
        sqliteConnector_.query("END TRANSACTION");
        return;
      }
    }
    LOG(INFO) << "Executing " << migration_name << " migration.";

    // Update legacy data wrapper names
    using foreign_storage::DataWrapperType;
    // clang-format off
    std::map<std::string, std::string> old_to_new_wrapper_names{
      {"OMNISCI_CSV", DataWrapperType::CSV},
      {"OMNISCI_PARQUET", DataWrapperType::PARQUET},
      {"OMNISCI_REGEX_PARSER", DataWrapperType::REGEX_PARSER},
#if defined(EE_FSI_ODBC)
      {"OMNISCI_ODBC", DataWrapperType::ODBC},
#endif
      {"OMNISCI_INTERNAL_CATALOG", DataWrapperType::INTERNAL_CATALOG},
      {"INTERNAL_OMNISCI_MEMORY_STATS", DataWrapperType::INTERNAL_MEMORY_STATS},
      {"INTERNAL_OMNISCI_STORAGE_STATS", DataWrapperType::INTERNAL_STORAGE_STATS}
    };
    // clang-format on

    for (const auto& [old_wrapper_name, new_wrapper_name] : old_to_new_wrapper_names) {
      sqliteConnector_.query_with_text_params(
          "UPDATE omnisci_foreign_servers SET data_wrapper_type = ? WHERE "
          "data_wrapper_type = ?",
          std::vector<std::string>{new_wrapper_name, old_wrapper_name});
    }

    // Record migration.
    sqliteConnector_.query_with_text_params(
        "INSERT INTO mapd_version_history(version, migration_history) values(?,?)",
        std::vector<std::string>{std::to_string(MAPD_VERSION), migration_name});
    LOG(INFO) << migration_name << " migration completed.";
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::updateCustomExpressionsSchema() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query(getCustomExpressionsSchema(true));
  } catch (const std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

const std::string Catalog::getForeignServerSchema(bool if_not_exists) {
  return "CREATE TABLE " + (if_not_exists ? std::string{"IF NOT EXISTS "} : "") +
         "omnisci_foreign_servers(id integer primary key, name text unique, " +
         "data_wrapper_type text, owner_user_id integer, creation_time integer, " +
         "options text)";
}

const std::string Catalog::getForeignTableSchema(bool if_not_exists) {
  return "CREATE TABLE " + (if_not_exists ? std::string{"IF NOT EXISTS "} : "") +
         "omnisci_foreign_tables(table_id integer unique, server_id integer, " +
         "options text, last_refresh_time integer, next_refresh_time integer, " +
         "FOREIGN KEY(table_id) REFERENCES mapd_tables(tableid), " +
         "FOREIGN KEY(server_id) REFERENCES omnisci_foreign_servers(id))";
}

const std::string Catalog::getCustomExpressionsSchema(bool if_not_exists) {
  return "CREATE TABLE " + (if_not_exists ? std::string{"IF NOT EXISTS "} : "") +
         "omnisci_custom_expressions(id integer primary key, name text, " +
         "expression_json text, data_source_type text, " +
         "data_source_id integer, is_deleted boolean)";
}

void Catalog::recordOwnershipOfObjectsInObjectPermissions() {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  std::vector<DBObject> objects;
  try {
    sqliteConnector_.query(
        "SELECT name FROM sqlite_master WHERE type='table' AND "
        "name='mapd_record_ownership_marker'");
    // check if mapd catalog - marker exists
    if (sqliteConnector_.getNumRows() != 0 && currentDB_.dbId == 1) {
      // already done
      sqliteConnector_.query("END TRANSACTION");
      return;
    }
    // check if different catalog - marker exists
    else if (sqliteConnector_.getNumRows() != 0 && currentDB_.dbId != 1) {
      sqliteConnector_.query("SELECT dummy FROM mapd_record_ownership_marker");
      // Check if migration is being performed on existing non mapd catalogs
      // Older non mapd dbs will have table but no record in them
      if (sqliteConnector_.getNumRows() != 0) {
        // already done
        sqliteConnector_.query("END TRANSACTION");
        return;
      }
    }
    // marker not exists - create one
    else {
      sqliteConnector_.query("CREATE TABLE mapd_record_ownership_marker (dummy integer)");
    }

    DBMetadata db;
    CHECK(SysCatalog::instance().getMetadataForDB(currentDB_.dbName, db));
    // place dbId as a refernce for migration being performed
    sqliteConnector_.query_with_text_params(
        "INSERT INTO mapd_record_ownership_marker (dummy) VALUES (?1)",
        std::vector<std::string>{std::to_string(db.dbOwner)});

    static const std::map<const DBObjectType, const AccessPrivileges>
        object_level_all_privs_lookup{
            {DatabaseDBObjectType, AccessPrivileges::ALL_DATABASE},
            {TableDBObjectType, AccessPrivileges::ALL_TABLE},
            {DashboardDBObjectType, AccessPrivileges::ALL_DASHBOARD},
            {ViewDBObjectType, AccessPrivileges::ALL_VIEW},
            {ServerDBObjectType, AccessPrivileges::ALL_SERVER}};

    // grant owner all permissions on DB
    DBObjectKey key;
    key.dbId = currentDB_.dbId;
    auto _key_place = [&key](auto type) {
      key.permissionType = type;
      return key;
    };
    for (auto& it : object_level_all_privs_lookup) {
      objects.emplace_back(_key_place(it.first), it.second, db.dbOwner);
      objects.back().setName(currentDB_.dbName);
    }

    {
      // other users tables and views
      string tableQuery(
          "SELECT tableid, name, userid, isview FROM mapd_tables WHERE userid > 0");
      sqliteConnector_.query(tableQuery);
      size_t numRows = sqliteConnector_.getNumRows();
      for (size_t r = 0; r < numRows; ++r) {
        int32_t tableid = sqliteConnector_.getData<int>(r, 0);
        std::string tableName = sqliteConnector_.getData<string>(r, 1);
        int32_t ownerid = sqliteConnector_.getData<int>(r, 2);
        bool isview = sqliteConnector_.getData<bool>(r, 3);

        DBObjectType type =
            isview ? DBObjectType::ViewDBObjectType : DBObjectType::TableDBObjectType;
        DBObjectKey key;
        key.dbId = currentDB_.dbId;
        key.objectId = tableid;
        key.permissionType = type;

        DBObject obj(tableName, type);
        obj.setObjectKey(key);
        obj.setOwner(ownerid);
        obj.setPrivileges(isview ? AccessPrivileges::ALL_VIEW
                                 : AccessPrivileges::ALL_TABLE);

        objects.push_back(obj);
      }
    }

    {
      // other users dashboards
      string tableQuery("SELECT id, name, userid FROM mapd_dashboards WHERE userid > 0");
      sqliteConnector_.query(tableQuery);
      size_t numRows = sqliteConnector_.getNumRows();
      for (size_t r = 0; r < numRows; ++r) {
        int32_t dashId = sqliteConnector_.getData<int>(r, 0);
        std::string dashName = sqliteConnector_.getData<string>(r, 1);
        int32_t ownerid = sqliteConnector_.getData<int>(r, 2);

        DBObjectType type = DBObjectType::DashboardDBObjectType;
        DBObjectKey key;
        key.dbId = currentDB_.dbId;
        key.objectId = dashId;
        key.permissionType = type;

        DBObject obj(dashName, type);
        obj.setObjectKey(key);
        obj.setOwner(ownerid);
        obj.setPrivileges(AccessPrivileges::ALL_DASHBOARD);

        objects.push_back(obj);
      }
    }
  } catch (const std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");

  // now apply the objects to the syscat to track the permisisons
  // moved outside transaction to avoid lock in sqlite
  try {
    SysCatalog::instance().populateRoleDbObjects(objects);
  } catch (const std::exception& e) {
    LOG(ERROR) << " Issue during migration of DB " << name() << " issue was " << e.what();
    throw std::runtime_error(" Issue during migration of DB " + name() + " issue was " +
                             e.what());
    // will need to remove the mapd_record_ownership_marker table and retry
  }
}

void Catalog::checkDateInDaysColumnMigration() {
  cat_sqlite_lock sqlite_lock(this);
  migrations::MigrationMgr::migrateDateInDaysMetadata(
      tableDescriptorMapById_, getCurrentDB().dbId, this, sqliteConnector_);
}

bool Catalog::checkDropRenderGroupColumnsMigration() {
  // do not take cat_sqlite_lock here as Catalog functions do that themselves
  return migrations::MigrationMgr::dropRenderGroupColumns(tableDescriptorMapById_, this);
}

void Catalog::createDashboardSystemRoles() {
  std::unordered_map<std::string, std::pair<int, std::string>> dashboards;
  std::vector<std::string> dashboard_ids;
  static const std::string migration_name{"dashboard_roles_migration"};
  {
    cat_sqlite_lock sqlite_lock(this);
    sqliteConnector_.query("BEGIN TRANSACTION");
    try {
      // migration_history should be present in all catalogs by now
      // if not then would be created before this migration
      sqliteConnector_.query(
          "select * from mapd_version_history where migration_history = '" +
          migration_name + "'");
      if (sqliteConnector_.getNumRows() != 0) {
        // no need for further execution
        sqliteConnector_.query("END TRANSACTION");
        return;
      }
      LOG(INFO) << "Performing dashboard internal roles Migration.";
      sqliteConnector_.query("select id, userid, metadata from mapd_dashboards");
      for (size_t i = 0; i < sqliteConnector_.getNumRows(); ++i) {
        if (SysCatalog::instance().getRoleGrantee(generate_dashboard_system_rolename(
                std::to_string(currentDB_.dbId),
                sqliteConnector_.getData<string>(i, 0)))) {
          // Successfully created roles during previous migration/crash
          // No need to include them
          continue;
        }
        dashboards[sqliteConnector_.getData<string>(i, 0)] = std::make_pair(
            sqliteConnector_.getData<int>(i, 1), sqliteConnector_.getData<string>(i, 2));
        dashboard_ids.push_back(sqliteConnector_.getData<string>(i, 0));
      }
    } catch (const std::exception& e) {
      sqliteConnector_.query("ROLLBACK TRANSACTION");
      throw;
    }
    sqliteConnector_.query("END TRANSACTION");
  }
  // All current grantees with shared dashboards.
  const auto active_grantees =
      SysCatalog::instance().getGranteesOfSharedDashboards(dashboard_ids);

  try {
    // NOTE(wamsi): Transactionally unsafe
    for (auto dash : dashboards) {
      createOrUpdateDashboardSystemRole(dash.second.second,
                                        dash.second.first,
                                        generate_dashboard_system_rolename(
                                            std::to_string(currentDB_.dbId), dash.first));
      auto result = active_grantees.find(dash.first);
      if (result != active_grantees.end()) {
        SysCatalog::instance().grantRoleBatch(
            {generate_dashboard_system_rolename(std::to_string(currentDB_.dbId),
                                                dash.first)},
            result->second);
      }
    }
    cat_sqlite_lock sqlite_lock(this);
    // check if this has already been completed
    sqliteConnector_.query(
        "select * from mapd_version_history where migration_history = '" +
        migration_name + "'");
    if (sqliteConnector_.getNumRows() != 0) {
      return;
    }
    sqliteConnector_.query_with_text_params(
        "INSERT INTO mapd_version_history(version, migration_history) values(?,?)",
        std::vector<std::string>{std::to_string(MAPD_VERSION), migration_name});
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to create dashboard system roles during migration: "
               << e.what();
    throw;
  }
  LOG(INFO) << "Successfully created dashboard system roles during migration.";
}

void Catalog::CheckAndExecuteMigrations() {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  updateTableDescriptorSchema();
  updateColumnDescriptorSchema();
  updateFixlenArrayColumns();
  updateGeoColumns();
  updateFrontendViewAndLinkUsers();
  updateFrontendViewSchema();
  updateLinkSchema();
  updateDictionaryNames();
  updateLogicalToPhysicalTableLinkSchema();
  updateDictionarySchema();
  updatePageSize();
  updateDeletedColumnIndicator();
  updateFrontendViewsToDashboards();
  recordOwnershipOfObjectsInObjectPermissions();
  if (g_enable_fsi) {
    updateFsiSchemas();
    renameLegacyDataWrappers();
  }
  updateCustomExpressionsSchema();
  updateDefaultColumnValues();
}

namespace {
std::map<int32_t, std::string> get_user_id_to_user_name_map() {
  auto users = SysCatalog::instance().getAllUserMetadata();
  std::map<int32_t, std::string> user_name_by_user_id;
  for (const auto& user : users) {
    user_name_by_user_id[user.userId] = user.userName;
  }
  return user_name_by_user_id;
}

std::string get_user_name_from_id(
    int32_t id,
    const std::map<int32_t, std::string>& user_name_by_user_id) {
  auto entry = user_name_by_user_id.find(id);
  if (entry != user_name_by_user_id.end()) {
    return entry->second;
  }
  // a user could be deleted and a dashboard still exist?
  return "Unknown";
}

void set_dict_key(ColumnDescriptor& cd) {
  CHECK_GT(cd.db_id, 0);
  auto& column_type = cd.columnType;
  if (column_type.is_dict_encoded_string() ||
      column_type.is_subtype_dict_encoded_string()) {
    column_type.setStringDictKey({cd.db_id, column_type.get_comp_param()});
  }
}
}  // namespace

void Catalog::buildDictionaryMapUnlocked() {
  std::string dictQuery(
      "SELECT dictid, name, nbits, is_shared, refcount from mapd_dictionaries");
  sqliteConnector_.query(dictQuery);
  auto numRows = sqliteConnector_.getNumRows();
  for (size_t r = 0; r < numRows; ++r) {
    auto dictId = sqliteConnector_.getData<int>(r, 0);
    auto dictName = sqliteConnector_.getData<string>(r, 1);
    auto dictNBits = sqliteConnector_.getData<int>(r, 2);
    auto is_shared = sqliteConnector_.getData<bool>(r, 3);
    auto refcount = sqliteConnector_.getData<int>(r, 4);
    auto fname = g_base_path + "/" + shared::kDataDirectoryName + "/DB_" +
                 std::to_string(currentDB_.dbId) + "_DICT_" + std::to_string(dictId);
    DictRef dict_ref(currentDB_.dbId, dictId);
    auto dd = new DictDescriptor(
        dict_ref, dictName, dictNBits, is_shared, refcount, fname, false);
    dictDescriptorMapByRef_[dict_ref].reset(dd);
  }
}

// NOTE(sy): Only used by --multi-instance clusters.
void Catalog::reloadTableMetadata(int table_id) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  reloadTableMetadataUnlocked(table_id);
}

// NOTE(sy): Only used by --multi-instance clusters.
void Catalog::reloadTableMetadataUnlocked(int table_id) {
  // Reload dictionaries first.
  // TODO(sy): Does dictionary reloading really belong here?
  //           We don't have dictionary locks in the system but maybe we need them.
  reloadDictionariesFromDiskUnlocked();

  // Delete this table's metadata from the in-memory cache before reloading.
  TableDescriptor* original_td = nullptr;
  std::list<ColumnDescriptor*> original_cds;
  if (auto it1 = tableDescriptorMapById_.find(table_id);
      it1 != tableDescriptorMapById_.end()) {
    original_td = it1->second;
    if (dynamic_cast<foreign_storage::ForeignTable*>(original_td)) {
      // If have a foreign table then we need to destroy the local data wrapper or it will
      // contain (potentially invalid) cached data.  This needs to be done before we
      // remove the table descriptors.
      dataMgr_->removeTableRelatedDS(currentDB_.dbId, table_id);
    } else {
      dataMgr_->removeMutableTableDiskCacheData(currentDB_.dbId, table_id);
    }
    tableDescriptorMapById_.erase(it1);
    if (auto it2 = tableDescriptorMap_.find(to_upper(original_td->tableName));
        it2 != tableDescriptorMap_.end()) {
      CHECK_EQ(original_td, it2->second);
      tableDescriptorMap_.erase(it2);
    }
    if (original_td->hasDeletedCol) {
      const auto ret = deletedColumnPerTable_.erase(original_td);
      CHECK_EQ(ret, size_t(1));
    }
    for (int column_id = 0; column_id < original_td->nColumns; ++column_id) {
      if (auto it3 = columnDescriptorMapById_.find({table_id, column_id});
          it3 != columnDescriptorMapById_.end()) {
        ColumnDescriptor* original_cd = it3->second;
        original_cds.push_back(original_cd);
        removeFromColumnMap(original_cd);
      }
    }
  }

  TableDescriptor* td;
  try {
    td = createTableFromDiskUnlocked(table_id);
  } catch (const NoTableFoundException& e) {
    // No entry found for table on disk.  Another node may have deleted it.
    if (original_td && original_td->supportsStorageCompression()) {
      clearTableStoragePolicies(table_id);
    }
    return;
  }

  if (auto tableDescIt = tableDescriptorMapById_.find(table_id);
      tableDescIt != tableDescriptorMapById_.end()) {
    tableDescIt->second->fragmenter = nullptr;
    delete tableDescIt->second;
  }

  // Reload the column descriptors.
  auto cds = sqliteGetColumnsForTableUnlocked(table_id);

  // Store the descriptors into the cache.
  if (original_td && original_td->supportsStorageCompression() &&
      !td->supportsStorageCompression()) {
    clearTableStoragePolicies(table_id);
  }
  publishTableStoragePolicies(*td);
  if (original_td) {
    td->mutex_ = original_td->mutex_;  // TODO(sy): Unnecessary?
    delete original_td;
    original_td = nullptr;
  }
  for (ColumnDescriptor* original_cd : original_cds) {
    delete original_cd;
  }
  original_cds.clear();
  tableDescriptorMap_[to_upper(td->tableName)] = td;
  tableDescriptorMapById_[td->tableId] = td;
  int32_t skip_physical_cols = 0;
  for (ColumnDescriptor* cd : cds) {
    addToColumnMap(cd);

    if (skip_physical_cols <= 0) {
      skip_physical_cols = cd->columnType.get_physical_cols();
    }

    if (cd->isDeletedCol) {
      td->hasDeletedCol = true;
      setDeletedColumnUnlocked(td, cd);
    } else if (cd->columnType.is_geometry() || skip_physical_cols-- <= 0) {
      td->columnIdBySpi_.push_back(cd->columnId);
    }
  }

  // Notify Calcite about the reloaded table.
  calciteMgr_->updateMetadata(currentDB_.dbName, td->tableName);
}

// NOTE(sy): Only used by --multi-instance clusters.
void Catalog::reloadCatalogMetadata(
    const std::map<int32_t, std::string>& user_name_by_user_id) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  reloadCatalogMetadataUnlocked(get_user_id_to_user_name_map());
}

// NOTE(sy): Only used by --multi-instance clusters.
void Catalog::reloadCatalogMetadataUnlocked(
    const std::map<int32_t, std::string>& user_name_by_user_id) {
  ////////// TABLES //////////

  sqliteConnector_.reset(basePath_ + "/" + shared::kCatalogDirectoryName + "/" +
                         currentDB_.dbName);
  initialize_constraint_storage(sqliteConnector_);

  // Notice when tables or columns have been created, dropped, or changed by other nodes.
  // Needed so that users will see reasonably-correct lists of what objects exist.

  // Load the list of table ID's that exist on disk storage.
  std::set<int> cluster_table_ids;
  std::string tableQuery("SELECT tableid from mapd_tables");
  sqliteConnector_.query(tableQuery);
  auto numRows = sqliteConnector_.getNumRows();
  for (size_t r = 0; r < numRows; ++r) {
    const auto table_id = sqliteConnector_.getData<int>(r, 0);
    cluster_table_ids.insert(table_id);
  }

  // Ignore any table ID's locked by other threads on this node.
  // Those other threads are already handling any necessary reloading for those tables.
  std::set<int> ignored_table_ids;
  for (ChunkKey const& k : lockmgr::TableSchemaLockMgr::instance().getLockedTables()) {
    CHECK_EQ(k.size(), 2U);
    if (k[CHUNK_KEY_DB_IDX] != currentDB_.dbId) {
      continue;
    }
    ignored_table_ids.insert(k[CHUNK_KEY_TABLE_IDX]);
  }

  // For this node's Catalog cache:
  // Newly created table schemas created by other nodes need to be loaded.
  // Unlocked table schemas might have been renamed by other nodes; just reload them all.
  // Deleted table schemas still in this node's cache need to be flushed.
  std::set<int> reload_table_ids;
  for (auto const& cluster_table_id : cluster_table_ids) {
    if (ignored_table_ids.find(cluster_table_id) == ignored_table_ids.end()) {
      reload_table_ids.insert(cluster_table_id);
    }
  }
  for (auto const& [cached_table_id, td] : tableDescriptorMapById_) {
    if (cluster_table_ids.find(cached_table_id) == cluster_table_ids.end()) {
      reload_table_ids.insert(cached_table_id);
    }
  }

  // Reload tables.
  for (auto const& reload_table_id : reload_table_ids) {
    reloadTableMetadataUnlocked(reload_table_id);
  }

  // Reopening SQLite discards TEMP records. Rebuild only for surviving local tables.
  for (const auto& [id, td] : tableDescriptorMapById_) {
    if (table_is_temporary(td) && td->shard < 0) {
      insertConstraintRecords(*td, split_key_metadata(td->keyMetainfo).constraints);
    }
  }

  ////////// NON-TABLES //////////

  dashboardDescriptorMap_.clear();
  linkDescriptorMap_.clear();
  linkDescriptorMapById_.clear();
  foreignServerMap_.clear();
  foreignServerMapById_.clear();
#if defined(HAVE_AWS_S3)
  userMappingMap_.clear();
#endif  // defined(HAVE_AWS_S3)
  custom_expr_map_by_id_.clear();

  if (g_enable_fsi) {
    buildForeignServerMapUnlocked();
    buildUserMappingMapUnlocked();
  }

  updateViewsInMapUnlocked();
  buildDashboardsMapUnlocked(user_name_by_user_id);
  buildLinksMapUnlocked();
  buildCustomExpressionsMapUnlocked();

  // Notify Calcite about the reloaded database.
  if (calciteMgr_) {
    calciteMgr_->updateMetadata(currentDB_.dbName, {});
  }
}

namespace {

template <typename TableDescriptorType>
void initialize_table_descriptor(TableDescriptorType& td,
                                 const int r,
                                 SqliteConnector& sqlite_connector,
                                 const std::string& db_name) {
  const auto& storage_type = sqlite_connector.getData<string>(r, 17);
  if (!storage_type.empty() && storage_type != StorageType::FOREIGN_TABLE) {
    const auto table_id = sqlite_connector.getData<int>(r, 0);
    const auto& table_name = sqlite_connector.getData<string>(r, 1);
    LOG(FATAL) << "Unable to read Catalog metadata: storage type is currently not a "
                  "supported table option (table "
               << table_name << " [" << table_id << "] in database " << db_name << ").";
  }

  if constexpr (std::is_same<TableDescriptor*, TableDescriptorType>::value) {
    if (storage_type == StorageType::FOREIGN_TABLE) {
      td = new foreign_storage::ForeignTable();
    } else {
      td = new TableDescriptor();
    }
  } else if constexpr (std::is_same<std::unique_ptr<TableDescriptor>,
                                    TableDescriptorType>::value) {
    if (storage_type == StorageType::FOREIGN_TABLE) {
      td = std::make_unique<foreign_storage::ForeignTable>();
    } else {
      td = std::make_unique<TableDescriptor>();
    }
  } else {
    UNREACHABLE() << "unsupported table descriptor class";
  }
}

void populate_table_descriptor(TableDescriptor* td,
                               const int r,
                               SqliteConnector& sqlite_connector) {
  const auto& storage_type = sqlite_connector.getData<string>(r, 17);
  td->storageType = storage_type;
  td->tableId = sqlite_connector.getData<int>(r, 0);
  td->tableName = sqlite_connector.getData<string>(r, 1);
  td->nColumns = sqlite_connector.getData<int>(r, 2);
  td->isView = sqlite_connector.getData<bool>(r, 3);
  td->fragments = sqlite_connector.getData<string>(r, 4);
  td->fragType =
      (Fragmenter_Namespace::FragmenterType)sqlite_connector.getData<int>(r, 5);
  td->maxFragRows = sqlite_connector.getData<int>(r, 6);
  td->maxChunkSize = sqlite_connector.getData<int64_t>(r, 7);
  td->fragPageSize = sqlite_connector.getData<int>(r, 8);
  td->maxRows = sqlite_connector.getData<int64_t>(r, 9);
  td->partitions = sqlite_connector.getData<string>(r, 10);
  td->shardedColumnId = sqlite_connector.getData<int>(r, 11);
  td->shard = sqlite_connector.getData<int>(r, 12);
  td->nShards = sqlite_connector.getData<int>(r, 13);
  td->keyMetainfo = sqlite_connector.getData<string>(r, 14);
  td->userId = sqlite_connector.getData<int>(r, 15);
  td->sortedColumnId =
      sqlite_connector.isNull(r, 16) ? 0 : sqlite_connector.getData<int>(r, 16);
  if (!td->isView) {
    td->fragmenter = nullptr;
  }
  td->maxRollbackEpochs = sqlite_connector.getData<int>(r, 18);
  td->is_system_table = sqlite_connector.getData<bool>(r, 19);
  if (!sqlite_connector.isNull(r, 20)) {
    td->comment = sqlite_connector.getData<std::string>(r, 20);
  }
  td->storageCompression = File_Namespace::canonical_table_storage_compression_codec(
      sqlite_connector.getData<std::string>(r, 21));
  td->storageMetadata = File_Namespace::parse_table_metadata_policy(
      sqlite_connector.getData<std::string>(r, 22));

  td->hasDeletedCol = false;
}
}  // namespace

std::unique_ptr<TableDescriptor> Catalog::getTableFromStorage(const int table_id) {
  std::string table_query(
      "SELECT tableid, name, ncolumns, isview, fragments, frag_type, max_frag_rows, "
      "max_chunk_size, frag_page_size, "
      "max_rows, partitions, shard_column_id, shard, num_shards, "
      "(SELECT m.key_metainfo FROM mapd_table_key_metadata m WHERE "
      "m.tableid=mapd_tables.tableid), userid, "
      "sort_column_id, storage_type, max_rollback_epochs, is_system_table, comment, "
      "storage_compression, storage_metadata FROM mapd_tables WHERE tableid = ?");

  sqliteConnector_.query_with_text_param(table_query, std::to_string(table_id));
  auto num_rows = sqliteConnector_.getNumRows();
  if (num_rows < 1) {
    return {};
  } else if (num_rows > 1) {
    throw std::runtime_error("Found more than one table with the same id: " +
                             std::to_string(table_id));
  }
  std::unique_ptr<TableDescriptor> td;
  initialize_table_descriptor(td, 0, sqliteConnector_, currentDB_.dbName);
  populate_table_descriptor(td.get(), 0, sqliteConnector_);
  return td;
}

void Catalog::buildTablesMapUnlocked() {
  std::string tableQuery(
      "SELECT tableid, name, ncolumns, isview, fragments, frag_type, max_frag_rows, "
      "max_chunk_size, frag_page_size, "
      "max_rows, partitions, shard_column_id, shard, num_shards, "
      "(SELECT m.key_metainfo FROM mapd_table_key_metadata m WHERE "
      "m.tableid=mapd_tables.tableid), userid, "
      "sort_column_id, storage_type, max_rollback_epochs, is_system_table, comment, "
      "storage_compression, storage_metadata from mapd_tables");
  sqliteConnector_.query(tableQuery);
  auto numRows = sqliteConnector_.getNumRows();
  for (size_t r = 0; r < numRows; ++r) {
    std::unique_ptr<TableDescriptor> td;
    initialize_table_descriptor(td, r, sqliteConnector_, currentDB_.dbName);
    populate_table_descriptor(td.get(), r, sqliteConnector_);
    publishTableStoragePolicies(*td);

    tableDescriptorMap_[to_upper(td->tableName)] = td.get();
    tableDescriptorMapById_[td->tableId] = td.get();
    td.release();
  }
}

namespace {
void populate_column_descriptor(ColumnDescriptor* cd,
                                const int r,
                                SqliteConnector& sqlite_connector,
                                const int db_id,
                                const bool is_physical_col) {
  cd->tableId = sqlite_connector.getData<int>(r, 0);
  cd->columnId = sqlite_connector.getData<int>(r, 1);
  cd->columnName = sqlite_connector.getData<string>(r, 2);
  cd->columnType.set_type((SQLTypes)sqlite_connector.getData<int>(r, 3));
  cd->columnType.set_subtype((SQLTypes)sqlite_connector.getData<int>(r, 4));
  cd->columnType.set_dimension(sqlite_connector.getData<int>(r, 5));
  cd->columnType.set_scale(sqlite_connector.getData<int>(r, 6));
  cd->columnType.set_notnull(sqlite_connector.getData<bool>(r, 7));
  cd->columnType.set_compression((EncodingType)sqlite_connector.getData<int>(r, 8));
  cd->columnType.set_comp_param(sqlite_connector.getData<int>(r, 9));
  cd->columnType.set_size(sqlite_connector.getData<int>(r, 10));
  cd->chunks = sqlite_connector.getData<string>(r, 11);
  cd->isSystemCol = sqlite_connector.getData<bool>(r, 12);
  cd->isVirtualCol = sqlite_connector.getData<bool>(r, 13);
  cd->virtualExpr = sqlite_connector.getData<string>(r, 14);
  cd->isDeletedCol = sqlite_connector.getData<bool>(r, 15);
  if (sqlite_connector.isNull(r, 16)) {
    cd->default_value = std::nullopt;
  } else {
    cd->default_value = std::make_optional(sqlite_connector.getData<string>(r, 16));
  }
  if (!sqlite_connector.isNull(r, 17)) {
    cd->comment = sqlite_connector.getData<std::string>(r, 17);
  }
  cd->isGeoPhyCol = is_physical_col;
  cd->db_id = db_id;
  set_dict_key(*cd);
}

}  // namespace

std::unique_ptr<ColumnDescriptor> Catalog::getColumnFromStorage(const int table_id,
                                                                const int column_id) {
  std::string column_query(
      "SELECT tableid, columnid, name, coltype, colsubtype, coldim, colscale, "
      "is_notnull, compression, comp_param, "
      "size, chunks, is_systemcol, is_virtualcol, virtual_expr, is_deletedcol, "
      "default_value, comment from "
      "mapd_columns WHERE tableid = ? AND columnid = ? ORDER BY tableid, "
      "columnid");
  sqliteConnector_.query_with_text_params(
      column_query, {std::to_string(table_id), std::to_string(column_id)});
  auto num_rows = sqliteConnector_.getNumRows();
  if (num_rows < 1) {
    return {};
  } else if (num_rows > 1) {
    throw std::runtime_error(
        "More than one column found with expected unique table and column ids.");
  }

  auto cd = std::make_unique<ColumnDescriptor>();

  populate_column_descriptor(
      cd.get(),
      0,
      sqliteConnector_,
      getDatabaseId(),
      shared::get_from_map(columnDescriptorMapById_, ColumnIdKey(table_id, column_id))
          ->isGeoPhyCol);

  return cd;
}

void Catalog::buildColumnsMapUnlocked() {
  std::string columnQuery(
      "SELECT tableid, columnid, name, coltype, colsubtype, coldim, colscale, "
      "is_notnull, compression, comp_param, "
      "size, chunks, is_systemcol, is_virtualcol, virtual_expr, is_deletedcol, "
      "default_value, comment from "
      "mapd_columns ORDER BY tableid, "
      "columnid");
  sqliteConnector_.query(columnQuery);
  auto numRows = sqliteConnector_.getNumRows();
  int32_t skip_physical_cols = 0;
  for (size_t r = 0; r < numRows; ++r) {
    ColumnDescriptor* cd = new ColumnDescriptor();
    populate_column_descriptor(
        cd, r, sqliteConnector_, getDatabaseId(), skip_physical_cols > 0);
    addToColumnMap(cd);

    if (skip_physical_cols <= 0) {
      skip_physical_cols = cd->columnType.get_physical_cols();
    }

    auto td_itr = tableDescriptorMapById_.find(cd->tableId);
    CHECK(td_itr != tableDescriptorMapById_.end());

    if (cd->isDeletedCol) {
      td_itr->second->hasDeletedCol = true;
      setDeletedColumnUnlocked(td_itr->second, cd);
    } else if (cd->columnType.is_geometry() || skip_physical_cols-- <= 0) {
      tableDescriptorMapById_[cd->tableId]->columnIdBySpi_.push_back(cd->columnId);
    }
  }

  // sort columnIdBySpi_ based on columnId
  for (auto& tit : tableDescriptorMapById_) {
    std::sort(tit.second->columnIdBySpi_.begin(),
              tit.second->columnIdBySpi_.end(),
              [](const size_t a, const size_t b) -> bool { return a < b; });
  }
}

void Catalog::updateViewUnlocked(TableDescriptor& td) {
  std::string viewQuery("SELECT sql FROM mapd_views where tableid = " +
                        std::to_string(td.tableId));
  sqliteConnector_.query(viewQuery);
  auto num_rows = sqliteConnector_.getNumRows();
  CHECK_EQ(num_rows, 1U) << "Expected single entry in mapd_views for view '"
                         << td.tableName << "', instead got " << num_rows;
  td.viewSQL = sqliteConnector_.getData<string>(0, 0);
}

void Catalog::updateViewsInMapUnlocked() {
  std::string viewQuery("SELECT tableid, sql FROM mapd_views");
  sqliteConnector_.query(viewQuery);
  auto numRows = sqliteConnector_.getNumRows();
  for (size_t r = 0; r < numRows; ++r) {
    auto tableId = sqliteConnector_.getData<int>(r, 0);
    auto td = tableDescriptorMapById_[tableId];
    td->viewSQL = sqliteConnector_.getData<string>(r, 1);
    td->fragmenter = nullptr;
  }
}

void Catalog::buildDashboardsMapUnlocked(
    const std::map<int32_t, std::string>& user_name_by_user_id) {
  std::string frontendViewQuery(
      "SELECT id, state, name, image_hash, strftime('%Y-%m-%dT%H:%M:%SZ', update_time), "
      "userid, "
      "metadata "
      "FROM mapd_dashboards");
  sqliteConnector_.query(frontendViewQuery);
  auto numRows = sqliteConnector_.getNumRows();
  for (size_t r = 0; r < numRows; ++r) {
    auto vd = std::make_shared<DashboardDescriptor>();
    vd->dashboardId = sqliteConnector_.getData<int>(r, 0);
    vd->dashboardState = sqliteConnector_.getData<string>(r, 1);
    vd->dashboardName = sqliteConnector_.getData<string>(r, 2);
    vd->imageHash = sqliteConnector_.getData<string>(r, 3);
    vd->updateTime = sqliteConnector_.getData<string>(r, 4);
    vd->userId = sqliteConnector_.getData<int>(r, 5);
    vd->dashboardMetadata = sqliteConnector_.getData<string>(r, 6);
    vd->user = get_user_name_from_id(vd->userId, user_name_by_user_id);
    vd->dashboardSystemRoleName = generate_dashboard_system_rolename(
        std::to_string(currentDB_.dbId), sqliteConnector_.getData<string>(r, 0));
    dashboardDescriptorMap_[std::to_string(vd->userId) + ":" + vd->dashboardName] = vd;
  }
}

void Catalog::buildLinksMapUnlocked() {
  std::string linkQuery(
      "SELECT linkid, userid, link, view_state, strftime('%Y-%m-%dT%H:%M:%SZ', "
      "update_time), view_metadata "
      "FROM mapd_links");
  sqliteConnector_.query(linkQuery);
  auto numRows = sqliteConnector_.getNumRows();
  for (size_t r = 0; r < numRows; ++r) {
    auto ld = new LinkDescriptor();
    ld->linkId = sqliteConnector_.getData<int>(r, 0);
    ld->userId = sqliteConnector_.getData<int>(r, 1);
    ld->link = sqliteConnector_.getData<string>(r, 2);
    ld->viewState = sqliteConnector_.getData<string>(r, 3);
    ld->updateTime = sqliteConnector_.getData<string>(r, 4);
    ld->viewMetadata = sqliteConnector_.getData<string>(r, 5);
    linkDescriptorMap_[std::to_string(currentDB_.dbId) + ld->link] = ld;
    linkDescriptorMapById_[ld->linkId] = ld;
  }
}

void Catalog::buildLogicalToPhysicalMapUnlocked() {
  /* rebuild map linking logical tables to corresponding physical ones */
  std::string logicalToPhysicalTableMapQuery(
      "SELECT logical_table_id, physical_table_id "
      "FROM mapd_logical_to_physical");
  sqliteConnector_.query(logicalToPhysicalTableMapQuery);
  auto numRows = sqliteConnector_.getNumRows();
  for (size_t r = 0; r < numRows; ++r) {
    auto logical_tb_id = sqliteConnector_.getData<int>(r, 0);
    auto physical_tb_id = sqliteConnector_.getData<int>(r, 1);
    const auto physicalTableIt = logicalToPhysicalTableMapById_.find(logical_tb_id);
    if (physicalTableIt == logicalToPhysicalTableMapById_.end()) {
      /* add new entity to the map logicalToPhysicalTableMapById_ */
      std::vector<int32_t> physicalTables{physical_tb_id};
      const auto it_ok =
          logicalToPhysicalTableMapById_.emplace(logical_tb_id, physicalTables);
      CHECK(it_ok.second);
    } else {
      /* update map logicalToPhysicalTableMapById_ */
      physicalTableIt->second.push_back(physical_tb_id);
    }
  }
}

// The catalog uses a series of maps to cache data that have been read from the sqlite
// tables. Usually we update these maps whenever we write using sqlite, so this function
// is responsible for initializing all of them based on the sqlite db state.
void Catalog::buildMaps(const std::map<int32_t, std::string>& user_name_by_user_id) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  initialize_constraint_storage(sqliteConnector_);
  buildDictionaryMapUnlocked();
  buildTablesMapUnlocked();

  if (g_enable_fsi) {
    buildForeignServerMapUnlocked();
    updateForeignTablesInMapUnlocked();
    buildUserMappingMapUnlocked();
  }

  buildColumnsMapUnlocked();
  updateViewsInMapUnlocked();
  buildDashboardsMapUnlocked(user_name_by_user_id);
  buildLinksMapUnlocked();
  buildLogicalToPhysicalMapUnlocked();
  buildCustomExpressionsMapUnlocked();
}

void Catalog::buildCustomExpressionsMapUnlocked() {
  sqliteConnector_.query(
      "SELECT id, name, expression_json, data_source_type, data_source_id, "
      "is_deleted "
      "FROM omnisci_custom_expressions");
  auto num_rows = sqliteConnector_.getNumRows();
  for (size_t row = 0; row < num_rows; row++) {
    auto custom_expr = getCustomExpressionFromConnector(row);
    custom_expr_map_by_id_[custom_expr->id] = std::move(custom_expr);
  }
}

std::unique_ptr<CustomExpression> Catalog::getCustomExpressionFromConnector(size_t row) {
  auto id = sqliteConnector_.getData<int>(row, 0);
  auto name = sqliteConnector_.getData<string>(row, 1);
  auto expression_json = sqliteConnector_.getData<string>(row, 2);
  auto data_source_type_str = sqliteConnector_.getData<string>(row, 3);
  auto data_source_id = sqliteConnector_.getData<int>(row, 4);
  auto is_deleted = sqliteConnector_.getData<bool>(row, 5);
  return std::make_unique<CustomExpression>(
      id,
      name,
      expression_json,
      CustomExpression::dataSourceTypeFromString(data_source_type_str),
      data_source_id,
      is_deleted);
}

namespace {
// A new dictionary may reuse an empty directory (what a crash between creating the
// directory and committing the table leaves behind) but not anything that could hold
// stale strings.
bool dictionary_directory_is_occupied(const boost::filesystem::path& path) {
  return boost::filesystem::exists(path) &&
         !(boost::filesystem::is_directory(path) && boost::filesystem::is_empty(path));
}

// A new dictionary id must map to an empty location. Dictionary ids are reused (the
// sqlite ids are not AUTOINCREMENT), so a directory with content is an orphan from an
// earlier table whose catalog rows were lost. Adopting it would load stale strings under
// a new schema, so treat it as an invalid disk state rather than continue. An empty
// directory holds nothing to adopt: a crash between creating it and committing the table
// leaves one, and aborting on it would fail every retry of the statement.
void check_dictionary_directory_unoccupied(const boost::filesystem::path& path) {
  CHECK(!dictionary_directory_is_occupied(path))
      << "Cannot create string dictionary: directory " << path.string()
      << " already exists and is not empty. It is likely left over from a table whose "
         "creation was not committed; move it aside and restart.";
}

void create_new_dictionary_directory(const boost::filesystem::path& path) {
  check_dictionary_directory_unoccupied(path);
  boost::filesystem::create_directory(path);  // no-op if the empty directory exists
}
}  // namespace

void Catalog::addTableToMap(const TableDescriptor* td,
                            const list<ColumnDescriptor>& columns,
                            const list<DictDescriptor>& dicts) {
  cat_write_lock write_lock(this);
  TableDescriptor* new_td;

  auto foreign_table = dynamic_cast<const foreign_storage::ForeignTable*>(td);
  if (foreign_table) {
    auto new_foreign_table = new foreign_storage::ForeignTable();
    *new_foreign_table = *foreign_table;
    new_td = new_foreign_table;
  } else {
    new_td = new TableDescriptor();
    *new_td = *td;
  }

  new_td->mutex_ = std::make_shared<std::mutex>();
  tableDescriptorMap_[to_upper(td->tableName)] = new_td;
  tableDescriptorMapById_[td->tableId] = new_td;
  for (auto cd : columns) {
    ColumnDescriptor* new_cd = new ColumnDescriptor();
    *new_cd = cd;
    addToColumnMap(new_cd);

    // Add deleted column to the map
    if (cd.isDeletedCol) {
      CHECK(new_td->hasDeletedCol);
      setDeletedColumnUnlocked(new_td, new_cd);
    }
  }

  std::sort(new_td->columnIdBySpi_.begin(),
            new_td->columnIdBySpi_.end(),
            [](const size_t a, const size_t b) -> bool { return a < b; });
  // TODO(sy): Why does addTableToMap() sort columnIdBySpi_ but not insert into it while
  // buildColumnsMapUnlocked() does both?

  DictRef dict_ref(currentDB_.dbId, -1);
  for (auto dd : dicts) {
    if (!dd.dictRef.dictId) {
      // Dummy entry created for a shard of a logical table, nothing to do.
      continue;
    }
    dict_ref.dictId = dd.dictRef.dictId;
    if (!dd.dictIsTemp) {
      create_new_dictionary_directory(dd.dictFolderPath);
    }
    DictDescriptor* new_dd = new DictDescriptor(dd);
    dictDescriptorMapByRef_[dict_ref].reset(new_dd);
  }
}

void Catalog::removeTableFromMap(const string& tableName,
                                 const int tableId,
                                 const bool is_on_error) {
  cat_write_lock write_lock(this);
  TableDescriptorMapById::iterator tableDescIt = tableDescriptorMapById_.find(tableId);
  if (tableDescIt == tableDescriptorMapById_.end()) {
    throw TableNotFoundException(tableName, currentDB_.dbName, " Cannot remove.");
  }

  TableDescriptor* td = tableDescIt->second;

  if (td->storageCompression != "none" ||
      td->storageMetadata != TableMetadataPolicy::Pages) {
    clearTableStoragePolicies(tableId);
  }
  if (td->hasDeletedCol) {
    const auto ret = deletedColumnPerTable_.erase(td);
    CHECK_EQ(ret, size_t(1));
  }

  tableDescriptorMapById_.erase(tableDescIt);
  warned_planner_foreign_keys_.erase(tableId);  // Exclusive catalog lock.
  tableDescriptorMap_.erase(to_upper(tableName));
  td->fragmenter = nullptr;
  dict_columns_by_table_id_.erase(tableId);

  bool isTemp = td->persistenceLevel == Data_Namespace::MemoryLevel::CPU_LEVEL;
  delete td;

  // delete all column descriptors for the table
  // no more link columnIds to sequential indexes!
  for (auto cit = columnDescriptorMapById_.begin();
       cit != columnDescriptorMapById_.end();) {
    if (tableId != std::get<0>(cit->first)) {
      ++cit;
    } else {
      int i = std::get<1>(cit++->first);
      ColumnIdKey cidKey(tableId, i);
      ColumnDescriptorMapById::iterator colDescIt = columnDescriptorMapById_.find(cidKey);
      ColumnDescriptor* cd = colDescIt->second;
      columnDescriptorMapById_.erase(colDescIt);
      ColumnKey cnameKey(tableId, to_upper(cd->columnName));
      columnDescriptorMap_.erase(cnameKey);
      const int dictId = cd->columnType.get_comp_param();
      // Dummy dictionaries created for a shard of a logical table have the id set to
      // zero.
      if (cd->columnType.get_compression() == kENCODING_DICT && dictId) {
        INJECT_TIMER(removingDicts);
        DictRef dict_ref(currentDB_.dbId, dictId);
        const auto dictIt = dictDescriptorMapByRef_.find(dict_ref);
        // If we're removing this table due to an error, it is possible that the string
        // dictionary reference was never populated. Don't crash, just continue cleaning
        // up the TableDescriptor and ColumnDescriptors
        if (!is_on_error) {
          CHECK(dictIt != dictDescriptorMapByRef_.end());
        } else {
          if (dictIt == dictDescriptorMapByRef_.end()) {
            continue;
          }
        }
        const auto& dd = dictIt->second;
        CHECK_GE(dd->refcount, 1);
        --dd->refcount;
        if (!dd->refcount) {
          dd->stringDict.reset();
          if (!isTemp) {
            File_Namespace::renameForDelete(dd->dictFolderPath);
          }
          dictDescriptorMapByRef_.erase(dictIt);
        }
      }

      delete cd;
    }
  }
}

void Catalog::addFrontendViewToMap(DashboardDescriptor& vd) {
  cat_write_lock write_lock(this);
  addFrontendViewToMapNoLock(vd);
}

void Catalog::addFrontendViewToMapNoLock(DashboardDescriptor& vd) {
  cat_write_lock write_lock(this);
  dashboardDescriptorMap_[std::to_string(vd.userId) + ":" + vd.dashboardName] =
      std::make_shared<DashboardDescriptor>(vd);
}

std::vector<DBObject> Catalog::parseDashboardObjects(const std::string& view_meta,
                                                     const int& user_id) {
  std::vector<DBObject> objects;
  DBObjectKey key;
  key.dbId = currentDB_.dbId;
  auto _key_place = [&key](auto type, auto id) {
    key.permissionType = type;
    key.objectId = id;
    return key;
  };
  for (auto object_name : parse_underlying_dashboard_objects(view_meta)) {
    auto td = getMetadataForTable(object_name, false);
    if (!td) {
      // Parsed object source is not present in current database
      // LOG the info and ignore
      LOG(INFO) << "Ignoring dashboard source Table/View: " << object_name
                << " no longer exists in current DB.";
      continue;
    }
    // Dashboard source can be Table or View
    const auto object_type = td->isView ? ViewDBObjectType : TableDBObjectType;
    const auto priv = td->isView ? AccessPrivileges::SELECT_FROM_VIEW
                                 : AccessPrivileges::SELECT_FROM_TABLE;
    objects.emplace_back(_key_place(object_type, td->tableId), priv, user_id);
    objects.back().setObjectType(td->isView ? ViewDBObjectType : TableDBObjectType);
    objects.back().setName(td->tableName);
  }
  return objects;
}

void Catalog::createOrUpdateDashboardSystemRole(const std::string& view_meta,
                                                const int32_t& user_id,
                                                const std::string& dash_role_name) {
  auto objects = parseDashboardObjects(view_meta, user_id);
  Role* rl = SysCatalog::instance().getRoleGrantee(dash_role_name);
  if (!rl) {
    // Dashboard role does not exist
    // create role and grant privileges
    // NOTE(wamsi): Transactionally unsafe
    SysCatalog::instance().createRole(
        dash_role_name, /*user_private_role=*/false, /*is_temporary=*/false);
    SysCatalog::instance().grantDBObjectPrivilegesBatch({dash_role_name}, objects, *this);
  } else {
    // Dashboard system role already exists
    // Add/remove privileges on objects
    std::set<DBObjectKey> revoke_keys;
    auto ex_objects = rl->getDbObjects(true);
    for (auto key : *ex_objects | boost::adaptors::map_keys) {
      if (key.permissionType != TableDBObjectType &&
          key.permissionType != ViewDBObjectType) {
        continue;
      }
      bool found = false;
      for (auto obj : objects) {
        found = key == obj.getObjectKey() ? true : false;
        if (found) {
          break;
        }
      }
      if (!found) {
        revoke_keys.insert(key);
      }
    }
    for (auto& key : revoke_keys) {
      // revoke privs on object since the object is no
      // longer used by the dashboard as source
      // NOTE(wamsi): Transactionally unsafe
      SysCatalog::instance().revokeDBObjectPrivileges(
          dash_role_name, *rl->findDbObject(key, true), *this);
    }
    // Update privileges on remaining objects
    // NOTE(wamsi): Transactionally unsafe
    SysCatalog::instance().grantDBObjectPrivilegesBatch({dash_role_name}, objects, *this);
  }
}

void Catalog::addLinkToMap(LinkDescriptor& ld) {
  cat_write_lock write_lock(this);
  LinkDescriptor* new_ld = new LinkDescriptor();
  *new_ld = ld;
  linkDescriptorMap_[std::to_string(currentDB_.dbId) + ld.link] = new_ld;
  linkDescriptorMapById_[ld.linkId] = new_ld;
}

void Catalog::instantiateFragmenter(TableDescriptor* td) const {
  auto time_ms = measure<>::execution([&]() {
    vector<Chunk> chunkVec;
    auto columnDescs = getAllColumnMetadataForTable(td->tableId, true, false, true);
    Chunk::translateColumnDescriptorsToChunkVec(columnDescs, chunkVec);
    ChunkKey chunkKeyPrefix = {currentDB_.dbId, td->tableId};
    if (td->fragType == Fragmenter_Namespace::FragmenterType::RASTER) {
      td->fragmenter = std::make_shared<RasterFragmenter>(chunkKeyPrefix,
                                                          chunkVec,
                                                          dataMgr_.get(),
                                                          const_cast<Catalog*>(this),
                                                          td->tableId,
                                                          td->shard,
                                                          td->maxFragRows,
                                                          td->maxChunkSize,
                                                          td->fragPageSize,
                                                          td->maxRows,
                                                          td->persistenceLevel,
                                                          !td->storageType.empty());
    } else if (td->sortedColumnId > 0) {
      td->fragmenter = std::make_shared<SortedOrderFragmenter>(chunkKeyPrefix,
                                                               chunkVec,
                                                               dataMgr_.get(),
                                                               const_cast<Catalog*>(this),
                                                               td->tableId,
                                                               td->shard,
                                                               td->maxFragRows,
                                                               td->maxChunkSize,
                                                               td->fragPageSize,
                                                               td->maxRows,
                                                               td->persistenceLevel);
    } else {
      td->fragmenter = std::make_shared<InsertOrderFragmenter>(chunkKeyPrefix,
                                                               chunkVec,
                                                               dataMgr_.get(),
                                                               const_cast<Catalog*>(this),
                                                               td->tableId,
                                                               td->shard,
                                                               td->maxFragRows,
                                                               td->maxChunkSize,
                                                               td->fragPageSize,
                                                               td->maxRows,
                                                               td->persistenceLevel,
                                                               !td->storageType.empty());
    }
  });
  LOG(INFO) << "Instantiating Fragmenter for table " << td->tableName << " took "
            << time_ms << "ms";
}

foreign_storage::ForeignTable* Catalog::getForeignTableUnlocked(
    const std::string& tableName) const {
  auto tableDescIt = tableDescriptorMap_.find(to_upper(tableName));
  if (tableDescIt == tableDescriptorMap_.end()) {  // check to make sure table exists
    return nullptr;
  }
  return dynamic_cast<foreign_storage::ForeignTable*>(tableDescIt->second);
}

const foreign_storage::ForeignTable* Catalog::getForeignTable(
    const std::string& tableName) const {
  cat_read_lock read_lock(this);
  return getForeignTableUnlocked(tableName);
}

const TableDescriptor* Catalog::getMetadataForTable(const string& tableName,
                                                    const bool populateFragmenter) const {
  // we give option not to populate fragmenter (default true/yes) as it can be heavy for
  // pure metadata calls
  cat_read_lock read_lock(this);
  auto td = getMutableMetadataForTableUnlocked(tableName);
  if (!td) {
    return nullptr;
  }
  read_lock.unlock();
  if (populateFragmenter) {
    std::unique_lock<std::mutex> td_lock(*td->mutex_.get());
    if (td->fragmenter == nullptr && !td->isView) {
      instantiateFragmenter(td);
    }
  }
  return td;  // returns pointer to table descriptor
}

const TableDescriptor* Catalog::getMetadataForTable(int table_id,
                                                    bool populateFragmenter) const {
  cat_read_lock read_lock(this);
  auto td = getMutableMetadataForTableUnlocked(table_id);
  if (!td) {
    return nullptr;
  }
  read_lock.unlock();
  if (populateFragmenter) {
    std::unique_lock<std::mutex> td_lock(*td->mutex_.get());
    if (td->fragmenter == nullptr && !td->isView) {
      instantiateFragmenter(td);
    }
  }
  return td;
}

int64_t Catalog::getTotalNumRows() const {
  cat_read_lock read_lock(this);
  size_t total_num_rows{0};
  for (auto [id, td] : tableDescriptorMapById_) {
    // Count foreign tables, tables, temporary tables, but not views & system tables
    if (td->isView || td->is_system_table) {
      continue;
    }
    std::unique_lock<std::mutex> td_lock(*td->mutex_.get());
    if (td->fragmenter == nullptr) {
      instantiateFragmenter(td);
    }
    total_num_rows += td->fragmenter->getNumRows();
  }
  return total_num_rows;
}

std::optional<std::string> Catalog::getTableName(int32_t table_id) const {
  cat_read_lock read_lock(this);
  auto td = getMutableMetadataForTableUnlocked(table_id);
  if (!td) {
    return {};
  }
  return td->tableName;
}

std::optional<int32_t> Catalog::getTableId(const std::string& table_name) const {
  cat_read_lock read_lock(this);
  auto td = getMutableMetadataForTableUnlocked(table_name);
  if (!td) {
    return {};
  }
  return td->tableId;
}

TableDescriptor* Catalog::getMutableMetadataForTableUnlocked(
    const std::string& table_name) const {
  auto it = tableDescriptorMap_.find(to_upper(table_name));
  if (it == tableDescriptorMap_.end()) {
    return nullptr;
  }
  return it->second;
}

TableDescriptor* Catalog::getMutableMetadataForTableUnlocked(int table_id) const {
  auto tableDescIt = tableDescriptorMapById_.find(table_id);
  if (tableDescIt == tableDescriptorMapById_.end()) {  // check to make sure table exists
    return nullptr;
  }
  return tableDescIt->second;
}

const DictDescriptor* Catalog::getMetadataForDict(const int dict_id,
                                                  const bool load_dict) const {
  cat_read_lock read_lock(this);
  const DictRef dictRef(currentDB_.dbId, dict_id);
  auto dictDescIt = dictDescriptorMapByRef_.find(dictRef);
  if (dictDescIt ==
      dictDescriptorMapByRef_.end()) {  // check to make sure dictionary exists
    return nullptr;
  }
  auto& dd = dictDescIt->second;

  if (load_dict) {
    std::lock_guard string_dict_lock(*dd->string_dict_mutex);
    if (!dd->stringDict) {
      auto time_ms = measure<>::execution([&]() {
        if (dd->dictIsTemp) {
          dd->stringDict = std::make_shared<StringDictionary>(
              dd->dictRef, dd->dictFolderPath, true, true, g_cache_string_hash);
        } else {
          dd->stringDict = std::make_shared<StringDictionary>(
              dd->dictRef, dd->dictFolderPath, false, true, g_cache_string_hash);
        }
      });
      LOG(INFO) << "Time to load Dictionary " << dd->dictRef.dbId << "_"
                << dd->dictRef.dictId << " was " << time_ms << "ms";
    }
  }

  return dd.get();
}

const ColumnDescriptor* Catalog::getMetadataForColumn(int tableId,
                                                      const string& columnName) const {
  cat_read_lock read_lock(this);

  ColumnKey columnKey(tableId, to_upper(columnName));
  auto colDescIt = columnDescriptorMap_.find(columnKey);
  if (colDescIt ==
      columnDescriptorMap_.end()) {  // need to check to make sure column exists for table
    return nullptr;
  }
  return colDescIt->second;
}

const ColumnDescriptor* Catalog::getMetadataForColumn(int table_id, int column_id) const {
  cat_read_lock read_lock(this);
  ColumnIdKey columnIdKey(table_id, column_id);
  auto colDescIt = columnDescriptorMapById_.find(columnIdKey);
  if (colDescIt == columnDescriptorMapById_
                       .end()) {  // need to check to make sure column exists for table
    return nullptr;
  }
  return colDescIt->second;
}

const std::optional<std::string> Catalog::getColumnName(int table_id,
                                                        int column_id) const {
  cat_read_lock read_lock(this);
  auto it = columnDescriptorMapById_.find(ColumnIdKey{table_id, column_id});
  if (it == columnDescriptorMapById_.end()) {
    return {};
  }
  return it->second->columnName;
}

const int Catalog::getColumnIdBySpiUnlocked(const int table_id, const size_t spi) const {
  const auto tabDescIt = tableDescriptorMapById_.find(table_id);
  CHECK(tableDescriptorMapById_.end() != tabDescIt);
  const auto& columnIdBySpi = tabDescIt->second->columnIdBySpi_;

  auto spx = spi;
  int phi = 0;
  if (spx >= SPIMAP_MAGIC1)  // see Catalog.h
  {
    phi = (spx - SPIMAP_MAGIC1) % SPIMAP_MAGIC2;
    spx = (spx - SPIMAP_MAGIC1) / SPIMAP_MAGIC2;
  }

  CHECK(0 < spx && spx <= columnIdBySpi.size())
      << "spx = " << spx << ", size = " << columnIdBySpi.size();
  return columnIdBySpi[spx - 1] + phi;
}

const int Catalog::getColumnIdBySpi(const int table_id, const size_t spi) const {
  cat_read_lock read_lock(this);
  return getColumnIdBySpiUnlocked(table_id, spi);
}

const ColumnDescriptor* Catalog::getMetadataForColumnBySpi(const int tableId,
                                                           const size_t spi) const {
  cat_read_lock read_lock(this);

  const auto columnId = getColumnIdBySpiUnlocked(tableId, spi);
  ColumnIdKey columnIdKey(tableId, columnId);
  const auto colDescIt = columnDescriptorMapById_.find(columnIdKey);
  return columnDescriptorMapById_.end() == colDescIt ? nullptr : colDescIt->second;
}

void Catalog::deleteMetadataForDashboards(const std::vector<int32_t> dashboard_ids,
                                          const UserMetadata& user) {
  std::stringstream invalid_ids, restricted_ids;

  for (int32_t dashboard_id : dashboard_ids) {
    if (!getMetadataForDashboard(dashboard_id)) {
      invalid_ids << (!invalid_ids.str().empty() ? ", " : "") << dashboard_id;
      continue;
    }
    DBObject object(dashboard_id, DashboardDBObjectType);
    object.loadKey(*this);
    object.setPrivileges(AccessPrivileges::DELETE_DASHBOARD);
    std::vector<DBObject> privs = {object};
    if (!SysCatalog::instance().checkPrivileges(user, privs)) {
      restricted_ids << (!restricted_ids.str().empty() ? ", " : "") << dashboard_id;
    }
  }

  if (invalid_ids.str().size() > 0 || restricted_ids.str().size() > 0) {
    std::stringstream error_message;
    error_message << "Delete dashboard(s) failed with error(s):";
    if (invalid_ids.str().size() > 0) {
      error_message << "\nDashboard id: " << invalid_ids.str()
                    << " - Dashboard id does not exist";
    }
    if (restricted_ids.str().size() > 0) {
      error_message
          << "\nDashboard id: " << restricted_ids.str()
          << " - User should be either owner of dashboard or super user to delete it";
    }
    throw std::runtime_error(error_message.str());
  }
  std::vector<DBObject> dash_objs;

  for (int32_t dashboard_id : dashboard_ids) {
    dash_objs.emplace_back(dashboard_id, DashboardDBObjectType);
  }
  // BE-5245: Transactionally unsafe (like other combined Catalog/Syscatalog operations)
  SysCatalog::instance().revokeDBObjectPrivilegesFromAllBatch(dash_objs, this);
  {
    cat_write_lock write_lock(this);
    cat_sqlite_lock sqlite_lock(this);

    sqliteConnector_.query("BEGIN TRANSACTION");
    try {
      for (int32_t dashboard_id : dashboard_ids) {
        auto dash = getMetadataForDashboard(dashboard_id);
        // Dash should still exist if revokeDBObjectPrivileges passed but throw and
        // rollback if already deleted
        if (!dash) {
          throw std::runtime_error(
              std::string("Delete dashboard(s) failed with error(s):\nDashboard id: ") +
              std::to_string(dashboard_id) + " - Dashboard id does not exist ");
        }
        std::string user_id = std::to_string(dash->userId);
        std::string dash_name = dash->dashboardName;
        auto viewDescIt = dashboardDescriptorMap_.find(user_id + ":" + dash_name);
        dashboardDescriptorMap_.erase(viewDescIt);
        sqliteConnector_.query_with_text_params(
            "DELETE FROM mapd_dashboards WHERE name = ? and userid = ?",
            std::vector<std::string>{dash_name, user_id});
      }
    } catch (std::exception& e) {
      sqliteConnector_.query("ROLLBACK TRANSACTION");
      throw;
    }
    sqliteConnector_.query("END TRANSACTION");
  }
}

const DashboardDescriptor* Catalog::getMetadataForDashboard(
    const string& userId,
    const string& dashName) const {
  cat_read_lock read_lock(this);

  auto viewDescIt = dashboardDescriptorMap_.find(userId + ":" + dashName);
  if (viewDescIt == dashboardDescriptorMap_.end()) {  // check to make sure view exists
    return nullptr;
  }
  return viewDescIt->second.get();  // returns pointer to view descriptor
}

const DashboardDescriptor* Catalog::getMetadataForDashboard(const int32_t id) const {
  cat_read_lock read_lock(this);
  std::string userId;
  std::string name;
  bool found{false};
  {
    for (auto descp : dashboardDescriptorMap_) {
      auto dash = descp.second.get();
      if (dash->dashboardId == id) {
        userId = std::to_string(dash->userId);
        name = dash->dashboardName;
        found = true;
        break;
      }
    }
  }
  if (found) {
    return getMetadataForDashboard(userId, name);
  }
  return nullptr;
}

const LinkDescriptor* Catalog::getMetadataForLink(const string& link) const {
  cat_read_lock read_lock(this);
  auto linkDescIt = linkDescriptorMap_.find(link);
  if (linkDescIt == linkDescriptorMap_.end()) {  // check to make sure view exists
    return nullptr;
  }
  return linkDescIt->second;  // returns pointer to view descriptor
}

const LinkDescriptor* Catalog::getMetadataForLink(int linkId) const {
  cat_read_lock read_lock(this);
  auto linkDescIt = linkDescriptorMapById_.find(linkId);
  if (linkDescIt == linkDescriptorMapById_.end()) {  // check to make sure view exists
    return nullptr;
  }
  return linkDescIt->second;
}

const foreign_storage::ForeignTable* Catalog::getForeignTable(int table_id) const {
  cat_read_lock read_lock(this);
  const auto table = getMutableMetadataForTableUnlocked(table_id);
  CHECK(table);
  auto foreign_table = dynamic_cast<const foreign_storage::ForeignTable*>(table);
  CHECK(foreign_table);
  return foreign_table;
}

void Catalog::getAllColumnMetadataForTableImpl(
    const TableDescriptor* td,
    list<const ColumnDescriptor*>& columnDescriptors,
    const bool fetchSystemColumns,
    const bool fetchVirtualColumns,
    const bool fetchPhysicalColumns) const {
  int32_t skip_physical_cols = 0;
  for (const auto& columnDescriptor : columnDescriptorMapById_) {
    if (!fetchPhysicalColumns && skip_physical_cols > 0) {
      --skip_physical_cols;
      continue;
    }
    auto cd = columnDescriptor.second;
    if (cd->tableId != td->tableId) {
      continue;
    }
    if (!fetchSystemColumns && cd->isSystemCol) {
      continue;
    }
    if (!fetchVirtualColumns && cd->isVirtualCol) {
      continue;
    }
    if (!fetchPhysicalColumns) {
      const auto& col_ti = cd->columnType;
      skip_physical_cols = col_ti.get_physical_cols();
    }
    columnDescriptors.push_back(cd);
  }
}

std::list<const ColumnDescriptor*> Catalog::getAllColumnMetadataForTable(
    const int tableId,
    const bool fetchSystemColumns,
    const bool fetchVirtualColumns,
    const bool fetchPhysicalColumns) const {
  cat_read_lock read_lock(this);
  std::list<const ColumnDescriptor*> columnDescriptors;
  const TableDescriptor* td = getMutableMetadataForTableUnlocked(tableId);
  getAllColumnMetadataForTableImpl(td,
                                   columnDescriptors,
                                   fetchSystemColumns,
                                   fetchVirtualColumns,
                                   fetchPhysicalColumns);
  return columnDescriptors;
}

list<const TableDescriptor*> Catalog::getAllTableMetadata() const {
  cat_read_lock read_lock(this);
  list<const TableDescriptor*> table_list;
  for (auto p : tableDescriptorMapById_) {
    table_list.push_back(p.second);
  }
  return table_list;
}

namespace {
void update_fixedlen_geo_type_sizes(
    const Catalog_Namespace::ColumnDescriptorMapById& col_by_id_map,
    std::vector<ColumnDescriptor>& columns) {
  for (auto& column : columns) {
    if (column.columnType.is_geometry()) {
      bool is_fixed_len = true;
      int fixedlen_size = 0;
      for (int i = 0; i < column.columnType.get_physical_cols(); ++i) {
        auto cd = shared::get_from_map(
            col_by_id_map, ColumnIdKey{column.tableId, column.columnId + i + 1});
        if (cd->columnType.get_size() < 0) {
          is_fixed_len = false;
          break;
        }
        fixedlen_size += cd->columnType.get_size();
      }
      if (is_fixed_len) {
        column.columnType.set_size(fixedlen_size);
      }
    }
  }
}
}  // namespace

std::vector<ColumnDescriptor> Catalog::getAllColumnMetadataCopyForColumnsSystemTable()
    const {
  cat_read_lock read_lock(this);
  std::vector<ColumnDescriptor> columns;
  columns.reserve(columnDescriptorMapById_.size());
  for (const auto& [_, cd] : columnDescriptorMapById_) {
    columns.emplace_back(*cd);
  }
  update_fixedlen_geo_type_sizes(columnDescriptorMapById_, columns);
  return columns;
}

std::vector<TableDescriptor> Catalog::getAllTableMetadataCopy() const {
  cat_read_lock read_lock(this);
  std::vector<TableDescriptor> tables;
  tables.reserve(tableDescriptorMapById_.size());
  for (auto table_entry : tableDescriptorMapById_) {
    tables.emplace_back(*table_entry.second);
    tables.back().fragmenter = nullptr;
  }
  return tables;
}

list<const DashboardDescriptor*> Catalog::getAllDashboardsMetadata() const {
  cat_read_lock read_lock(this);
  list<const DashboardDescriptor*> dashboards;
  for (auto dashboard_entry : dashboardDescriptorMap_) {
    dashboards.push_back(dashboard_entry.second.get());
  }
  return dashboards;
}

std::vector<DashboardDescriptor> Catalog::getAllDashboardsMetadataForSysTable() const {
  cat_read_lock read_lock(this);
  std::vector<DashboardDescriptor> dashboards;
  dashboards.reserve(dashboardDescriptorMap_.size());
  for (auto dashboard_entry : dashboardDescriptorMap_) {
    const auto& cat_dashboard = dashboard_entry.second;
    dashboards.emplace_back();
    auto& dashboard = dashboards.back();
    dashboard.dashboardId = cat_dashboard->dashboardId;
    dashboard.dashboardName = cat_dashboard->dashboardName;
    dashboard.userId = cat_dashboard->userId;
    dashboard.updateTime = cat_dashboard->updateTime;
    dashboard.dashboardMetadata = cat_dashboard->dashboardMetadata;
  }
  return dashboards;
}

DictRef Catalog::addDictionaryTransactional(ColumnDescriptor& cd) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  DictRef ref{};
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    ref = addDictionaryNontransactional(cd);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
  return ref;
}

DictRef Catalog::addDictionaryNontransactional(ColumnDescriptor& cd) {
  cat_write_lock write_lock(this);
  const auto& td = *tableDescriptorMapById_[cd.tableId];
  list<DictDescriptor> dds;
  setColumnDictionary(cd, dds, td, true);
  auto& dd = dds.back();
  CHECK(dd.dictRef.dictId);

  if (!dd.dictIsTemp) {
    create_new_dictionary_directory(dd.dictFolderPath);
  }
  DictDescriptor* new_dd = new DictDescriptor(dd);
  dictDescriptorMapByRef_[dd.dictRef].reset(new_dd);
  return dd.dictRef;
}

void Catalog::delDictionaryTransactional(const ColumnDescriptor& cd) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    delDictionaryNontransactional(cd);
  } catch (std::exception& e) {
    // Discard first, as the other rollback paths do: a ROLLBACK that fails must not leave
    // decrements queued for a later caller to apply.
    pendingRefcountDecrements_.clear();
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
  applyPendingDictionaryRefcountDecrementsUnlocked();
}

void Catalog::applyPendingDictionaryRefcountDecrements() {
  cat_write_lock write_lock(this);
  applyPendingDictionaryRefcountDecrementsUnlocked();
}

void Catalog::applyPendingDictionaryRefcountDecrementsUnlocked() {
  for (const auto& dict_ref : pendingRefcountDecrements_) {
    // The descriptor is gone if the count reached zero and the dictionary was removed.
    if (const auto it = dictDescriptorMapByRef_.find(dict_ref);
        it != dictDescriptorMapByRef_.end() && it->second->refcount > 0) {
      --it->second->refcount;
    }
  }
  pendingRefcountDecrements_.clear();
}

void Catalog::delDictionaryNontransactional(const ColumnDescriptor& cd) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  if (!(cd.columnType.is_string() || cd.columnType.is_string_array())) {
    return;
  }
  if (!(cd.columnType.get_compression() == kENCODING_DICT)) {
    return;
  }
  const auto dictId = cd.columnType.get_comp_param();
  const auto td = getMetadataForTable(cd.tableId, false);
  CHECK(td);
  // Physical shards can carry a dummy dictionary rather than an owned reference.
  if (dictId == 0 && td->shard >= 0) {
    return;
  }
  CHECK_GT(dictId, 0);
  // decrement and zero check dict ref count
  sqliteConnector_.query_with_text_param(
      "UPDATE mapd_dictionaries SET refcount = refcount - 1 WHERE dictid = ?",
      std::to_string(dictId));
  sqliteConnector_.query_with_text_param(
      "SELECT refcount FROM mapd_dictionaries WHERE dictid = ?", std::to_string(dictId));
  const auto refcount = sqliteConnector_.getData<int>(0, 0);
  VLOG(3) << "Dictionary " << dictId << "from dropped table has reference count "
          << refcount;
  const DictRef dictRef(currentDB_.dbId, dictId);
  // Keep the in-memory count in step with the stored one once the transaction commits.
  // Otherwise, dropping a column that shares this dictionary leaves it too high, and a
  // later DROP TABLE never sees it reach zero in removeTableFromMap(), so the dictionary
  // directory is not removed even though its catalog row is deleted.
  pendingRefcountDecrements_.push_back(dictRef);
  if (refcount > 0) {
    return;
  }
  sqliteConnector_.query_with_text_param("DELETE FROM mapd_dictionaries WHERE dictid = ?",
                                         std::to_string(dictId));
  File_Namespace::renameForDelete(g_base_path + "/" + shared::kDataDirectoryName +
                                  "/DB_" + std::to_string(currentDB_.dbId) + "_DICT_" +
                                  std::to_string(dictId));

  dictDescriptorMapByRef_.erase(dictRef);
}

std::list<const DictDescriptor*> Catalog::getAllDictionariesWithColumnInName(
    const ColumnDescriptor* cd) {
  cat_read_lock read_lock(this);
  std::list<const DictDescriptor*> dds;

  auto table_name_opt = getTableName(cd->tableId);
  CHECK(table_name_opt.has_value());
  auto table_name = table_name_opt.value();

  for (const auto& [dkey, dd] : dictDescriptorMapByRef_) {
    if (dd->dictName.find(table_name + "_" + cd->columnName + "_dict") !=
        std::string::npos) {
      dds.push_back(dd.get());
    }
  }

  return dds;
}

void Catalog::getDictionary(const ColumnDescriptor& cd,
                            std::map<int, StringDictionary*>& stringDicts) {
  // learn 'committed' ColumnDescriptor of this column
  auto cit = columnDescriptorMap_.find(ColumnKey(cd.tableId, to_upper(cd.columnName)));
  CHECK(cit != columnDescriptorMap_.end());
  auto& ccd = *cit->second;

  if (!(ccd.columnType.is_string() || ccd.columnType.is_string_array())) {
    return;
  }
  if (!(ccd.columnType.get_compression() == kENCODING_DICT)) {
    return;
  }
  if (!(ccd.columnType.get_comp_param() > 0)) {
    return;
  }

  auto dictId = ccd.columnType.get_comp_param();
  getMetadataForDict(dictId);

  const DictRef dictRef(currentDB_.dbId, dictId);
  auto dit = dictDescriptorMapByRef_.find(dictRef);
  CHECK(dit != dictDescriptorMapByRef_.end());
  CHECK(dit->second);
  CHECK(dit->second.get()->stringDict);
  stringDicts[ccd.columnId] = dit->second.get()->stringDict.get();
}

size_t Catalog::getTotalMemorySizeForDictionariesForDatabase() const {
  std::vector<std::shared_ptr<StringDictionary>> dictionaries;
  {
    cat_read_lock read_lock(this);
    for (const auto& [ref, descriptor] : dictDescriptorMapByRef_) {
      if (ref.dbId == currentDB_.dbId) {
        std::lock_guard dict_lock(*descriptor->string_dict_mutex);
        if (descriptor->stringDict) {
          dictionaries.push_back(descriptor->stringDict);
        }
      }
    }
  }
  size_t bytes{0};
  for (const auto& dictionary : dictionaries) {
    bytes += dictionary->computeCacheSize();
  }
  return bytes;
}

void Catalog::alterColumnTypeTransactional(const ColumnDescriptor& cd) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    const auto table_id = cd.tableId;

    auto catalog_cd = getMetadataForColumn(table_id, cd.columnId);

    CHECK(catalog_cd) << " can not alter non existing column";

    using BindType = SqliteConnector::BindType;
    std::vector<BindType> types(11, BindType::TEXT);
    if (!cd.default_value.has_value()) {
      types[8] = BindType::NULL_TYPE;
    }
    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_columns SET "
        "coltype = ?,"
        "colsubtype = ?,"
        "coldim = ?,"
        "colscale = ?,"
        "is_notnull = ?,"
        "compression = ?,"
        "comp_param = ?,"
        "size = ?,"
        "default_value = ? "
        "WHERE tableid = ? and columnid = ?",
        std::vector<std::string>{std::to_string(cd.columnType.get_type()),
                                 std::to_string(cd.columnType.get_subtype()),
                                 std::to_string(cd.columnType.get_dimension()),
                                 std::to_string(cd.columnType.get_scale()),
                                 std::to_string(cd.columnType.get_notnull()),
                                 std::to_string(cd.columnType.get_compression()),
                                 std::to_string(cd.columnType.get_comp_param()),
                                 std::to_string(cd.columnType.get_size()),
                                 cd.default_value.value_or("NULL"),
                                 std::to_string(table_id),
                                 std::to_string(cd.columnId)},

        types);

    auto ncd = new ColumnDescriptor(cd);

    ColumnDescriptorMap::iterator columnDescIt =
        columnDescriptorMap_.find(ColumnKey(cd.tableId, to_upper(cd.columnName)));
    CHECK(columnDescIt != columnDescriptorMap_.end());
    auto ocd = columnDescIt->second;

    updateInColumnMap(ncd, ocd);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

int Catalog::getNextAddedColumnId(const TableDescriptor& td) {
  cat_read_lock read_lock(this);
  sqliteConnector_.query_with_text_params(
      "SELECT max(columnid) + 1 FROM mapd_columns WHERE tableid = ?",
      std::vector<std::string>{std::to_string(td.tableId)});
  return sqliteConnector_.getData<int>(0, 0);
}

void Catalog::addColumnTransactional(const TableDescriptor& td, ColumnDescriptor& cd) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    addColumnNontransactional(td, cd);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::addColumnNontransactional(const TableDescriptor& td, ColumnDescriptor& cd) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  cd.tableId = td.tableId;
  cd.db_id = getDatabaseId();
  if (td.nShards > 0 && td.shard < 0) {
    for (const auto shard : getPhysicalTablesDescriptors(&td)) {
      auto shard_cd = cd;
      addColumnNontransactional(*shard, shard_cd);
    }
  }
  if (cd.columnType.get_compression() == kENCODING_DICT) {
    addDictionaryNontransactional(cd);
  }

  using BindType = SqliteConnector::BindType;
  std::vector<BindType> types(17, BindType::TEXT);
  if (!cd.default_value.has_value()) {
    types[16] = BindType::NULL_TYPE;
  }
  sqliteConnector_.query_with_text_params(
      "INSERT INTO mapd_columns (tableid, columnid, name, coltype, colsubtype, coldim, "
      "colscale, is_notnull, "
      "compression, comp_param, size, chunks, is_systemcol, is_virtualcol, virtual_expr, "
      "is_deletedcol, default_value) "
      "VALUES (?, "
      "(SELECT max(columnid) + 1 FROM mapd_columns WHERE tableid = ?), "
      "?, ?, ?, "
      "?, "
      "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
      std::vector<std::string>{std::to_string(td.tableId),
                               std::to_string(td.tableId),
                               cd.columnName,
                               std::to_string(cd.columnType.get_type()),
                               std::to_string(cd.columnType.get_subtype()),
                               std::to_string(cd.columnType.get_dimension()),
                               std::to_string(cd.columnType.get_scale()),
                               std::to_string(cd.columnType.get_notnull()),
                               std::to_string(cd.columnType.get_compression()),
                               std::to_string(cd.columnType.get_comp_param()),
                               std::to_string(cd.columnType.get_size()),
                               "",
                               std::to_string(cd.isSystemCol),
                               std::to_string(cd.isVirtualCol),
                               cd.virtualExpr,
                               std::to_string(cd.isDeletedCol),
                               cd.default_value.value_or("NULL")},
      types);

  sqliteConnector_.query_with_text_params(
      "UPDATE mapd_tables SET ncolumns = ncolumns + 1 WHERE tableid = ?",
      std::vector<std::string>{std::to_string(td.tableId)});

  sqliteConnector_.query_with_text_params(
      "SELECT columnid FROM mapd_columns WHERE tableid = ? AND name = ?",
      std::vector<std::string>{std::to_string(td.tableId), cd.columnName});
  cd.columnId = sqliteConnector_.getData<int>(0, 0);

  ++tableDescriptorMapById_[td.tableId]->nColumns;
  auto ncd = new ColumnDescriptor(cd);
  addToColumnMap(ncd);
  addColumnDescriptor(ncd);
  calciteMgr_->updateMetadata(currentDB_.dbName, td.tableName);
}

// NOTE: this function is deprecated
void Catalog::addColumn(const TableDescriptor& td, ColumnDescriptor& cd) {
  // caller must handle sqlite/chunk transaction TOGETHER
  cd.tableId = td.tableId;
  cd.db_id = getDatabaseId();
  if (td.nShards > 0 && td.shard < 0) {
    for (const auto shard : getPhysicalTablesDescriptors(&td)) {
      auto shard_cd = cd;
      addColumn(*shard, shard_cd);
    }
  }
  if (cd.columnType.get_compression() == kENCODING_DICT) {
    addDictionaryNontransactional(cd);
  }

  using BindType = SqliteConnector::BindType;
  std::vector<BindType> types(17, BindType::TEXT);
  if (!cd.default_value.has_value()) {
    types[16] = BindType::NULL_TYPE;
  }
  sqliteConnector_.query_with_text_params(
      "INSERT INTO mapd_columns (tableid, columnid, name, coltype, colsubtype, coldim, "
      "colscale, is_notnull, "
      "compression, comp_param, size, chunks, is_systemcol, is_virtualcol, virtual_expr, "
      "is_deletedcol, default_value) "
      "VALUES (?, "
      "(SELECT max(columnid) + 1 FROM mapd_columns WHERE tableid = ?), "
      "?, ?, ?, "
      "?, "
      "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
      std::vector<std::string>{std::to_string(td.tableId),
                               std::to_string(td.tableId),
                               cd.columnName,
                               std::to_string(cd.columnType.get_type()),
                               std::to_string(cd.columnType.get_subtype()),
                               std::to_string(cd.columnType.get_dimension()),
                               std::to_string(cd.columnType.get_scale()),
                               std::to_string(cd.columnType.get_notnull()),
                               std::to_string(cd.columnType.get_compression()),
                               std::to_string(cd.columnType.get_comp_param()),
                               std::to_string(cd.columnType.get_size()),
                               "",
                               std::to_string(cd.isSystemCol),
                               std::to_string(cd.isVirtualCol),
                               cd.virtualExpr,
                               std::to_string(cd.isDeletedCol),
                               cd.default_value.value_or("NULL")},
      types);

  sqliteConnector_.query_with_text_params(
      "UPDATE mapd_tables SET ncolumns = ncolumns + 1 WHERE tableid = ?",
      std::vector<std::string>{std::to_string(td.tableId)});

  sqliteConnector_.query_with_text_params(
      "SELECT columnid FROM mapd_columns WHERE tableid = ? AND name = ?",
      std::vector<std::string>{std::to_string(td.tableId), cd.columnName});
  cd.columnId = sqliteConnector_.getData<int>(0, 0);

  ++tableDescriptorMapById_[td.tableId]->nColumns;
  auto ncd = new ColumnDescriptor(cd);
  addToColumnMap(ncd);
  columnDescriptorsForRoll.emplace_back(nullptr, ncd);
}

namespace {
void validate_table_constraint_dependencies_for_column_change(
    const Catalog& catalog,
    const TableDescriptor* td,
    const ColumnDescriptor* cd,
    const std::string& operation);
}

void Catalog::dropColumnTransactional(const TableDescriptor& td,
                                      const ColumnDescriptor& cd) {
  validate_table_constraint_dependencies_for_column_change(*this, &td, &cd, "drop");
  {
    // In order to avoid a lock-order inversion, system catalog operations need
    // to occur outside catalog locks
    dropColumnPolicies(td, cd);
    SysCatalog::instance().revokeDBObjectPrivilegesFromAll(
        DBObject(td.tableName, cd.columnName, ColumnDBObjectType), this);
    if (td.nShards > 0 && td.shard < 0) {
      for (const auto shard : getPhysicalTablesDescriptors(&td)) {
        const auto shard_cd = getMetadataForColumn(shard->tableId, cd.columnId);
        CHECK(shard_cd);
        SysCatalog::instance().revokeDBObjectPrivilegesFromAll(
            DBObject(shard->tableName, shard_cd->columnName, ColumnDBObjectType), this);
      }
    }
  }

  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    dropColumnNontransactional(td, cd);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::dropColumnNontransactional(const TableDescriptor& td,
                                         const ColumnDescriptor& cd) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  sqliteConnector_.query_with_text_params(
      "DELETE FROM mapd_columns where tableid = ? and columnid = ?",
      std::vector<std::string>{std::to_string(td.tableId), std::to_string(cd.columnId)});

  sqliteConnector_.query_with_text_params(
      "UPDATE mapd_tables SET ncolumns = ncolumns - 1 WHERE tableid = ?",
      std::vector<std::string>{std::to_string(td.tableId)});

  ColumnDescriptorMap::iterator columnDescIt =
      columnDescriptorMap_.find(ColumnKey(cd.tableId, to_upper(cd.columnName)));
  CHECK(columnDescIt != columnDescriptorMap_.end());

  auto ocd = columnDescIt->second;
  removeFromColumnMap(ocd);
  --tableDescriptorMapById_[td.tableId]->nColumns;
  removeColumnDescriptor(ocd);
  calciteMgr_->updateMetadata(currentDB_.dbName, td.tableName);

  // for each shard
  if (td.nShards > 0 && td.shard < 0) {
    for (const auto shard : getPhysicalTablesDescriptors(&td)) {
      const auto shard_cd = getMetadataForColumn(shard->tableId, cd.columnId);
      CHECK(shard_cd);
      dropColumnNontransactional(*shard, *shard_cd);
    }
  }
}

void Catalog::dropColumnPolicies(const TableDescriptor& td, const ColumnDescriptor& cd) {
  SysCatalog::instance().dropPoliciesForColumn(*this, td.tableName, cd.columnName);

  // for each shard
  if (td.nShards > 0 && td.shard < 0) {
    for (const auto shard : getPhysicalTablesDescriptors(&td)) {
      const auto shard_cd = getMetadataForColumn(shard->tableId, cd.columnId);
      CHECK(shard_cd);
      dropColumnPolicies(*shard, *shard_cd);
    }
  }
}

// NOTE: this function is deprecated
void Catalog::dropColumn(const TableDescriptor& td, const ColumnDescriptor& cd) {
  validate_table_constraint_dependencies_for_column_change(*this, &td, &cd, "drop");
  SysCatalog::instance().revokeDBObjectPrivilegesFromAll(
      DBObject(td.tableName, cd.columnName, ColumnDBObjectType), this);
  SysCatalog::instance().dropPoliciesForColumn(*this, td.tableName, cd.columnName);
  {
    cat_write_lock write_lock(this);
    cat_sqlite_lock sqlite_lock(this);
    // caller must handle sqlite/chunk transaction TOGETHER
    sqliteConnector_.query_with_text_params(
        "DELETE FROM mapd_columns where tableid = ? and columnid = ?",
        std::vector<std::string>{std::to_string(td.tableId),
                                 std::to_string(cd.columnId)});

    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_tables SET ncolumns = ncolumns - 1 WHERE tableid = ?",
        std::vector<std::string>{std::to_string(td.tableId)});

    ColumnDescriptorMap::iterator columnDescIt =
        columnDescriptorMap_.find(ColumnKey(cd.tableId, to_upper(cd.columnName)));
    CHECK(columnDescIt != columnDescriptorMap_.end());

    columnDescriptorsForRoll.emplace_back(columnDescIt->second, nullptr);
    removeFromColumnMap(columnDescIt->second);
    --tableDescriptorMapById_[td.tableId]->nColumns;
  }

  // for each shard
  if (td.nShards > 0 && td.shard < 0) {
    for (const auto shard : getPhysicalTablesDescriptors(&td)) {
      const auto shard_cd = getMetadataForColumn(shard->tableId, cd.columnId);
      CHECK(shard_cd);
      dropColumn(*shard, *shard_cd);
    }
  }
}

void Catalog::removeColumnDescriptor(const ColumnDescriptor* cd) {
  if (!cd) {
    return;
  }

  auto tabDescIt = tableDescriptorMapById_.find(cd->tableId);
  CHECK(tableDescriptorMapById_.end() != tabDescIt);
  auto td = tabDescIt->second;
  auto& cd_by_spi = td->columnIdBySpi_;
  cd_by_spi.erase(std::remove(cd_by_spi.begin(), cd_by_spi.end(), cd->columnId),
                  cd_by_spi.end());
  delete cd;
  std::sort(cd_by_spi.begin(), cd_by_spi.end());
}

void Catalog::addColumnDescriptor(const ColumnDescriptor* cd) {
  if (!cd || cd->isGeoPhyCol) {
    return;
  }

  auto tabDescIt = tableDescriptorMapById_.find(cd->tableId);
  CHECK(tableDescriptorMapById_.end() != tabDescIt);
  auto td = tabDescIt->second;
  auto& cd_by_spi = td->columnIdBySpi_;

  if (cd_by_spi.end() == std::find(cd_by_spi.begin(), cd_by_spi.end(), cd->columnId)) {
    cd_by_spi.push_back(cd->columnId);
  }
  std::sort(cd_by_spi.begin(), cd_by_spi.end());
}

// NOTE: this function is deprecated
void Catalog::rollLegacy(const bool forward) {
  cat_write_lock write_lock(this);
  std::set<const TableDescriptor*> tds;

  for (const auto& cdr : columnDescriptorsForRoll) {
    auto ocd = cdr.first;
    auto ncd = cdr.second;
    CHECK(ocd || ncd);
    auto tabDescIt = tableDescriptorMapById_.find((ncd ? ncd : ocd)->tableId);
    CHECK(tableDescriptorMapById_.end() != tabDescIt);
    auto td = tabDescIt->second;
    auto& vc = td->columnIdBySpi_;
    if (forward) {
      if (ocd) {
        if (nullptr == ncd ||
            ncd->columnType.get_comp_param() != ocd->columnType.get_comp_param()) {
          delDictionaryNontransactional(*ocd);
        }

        vc.erase(std::remove(vc.begin(), vc.end(), ocd->columnId), vc.end());

        delete ocd;
      }
      if (ncd) {
        // append columnId if its new and not phy geo
        if (vc.end() == std::find(vc.begin(), vc.end(), ncd->columnId)) {
          if (!ncd->isGeoPhyCol) {
            vc.push_back(ncd->columnId);
          }
        }
      }
      tds.insert(td);
    } else {
      if (ocd) {
        addToColumnMap(ocd);
      }
      // roll back the dict of new column
      if (ncd) {
        removeFromColumnMap(ncd);
        if (nullptr == ocd ||
            ocd->columnType.get_comp_param() != ncd->columnType.get_comp_param()) {
          delDictionaryNontransactional(*ncd);
        }
        delete ncd;
      }
    }
  }
  columnDescriptorsForRoll.clear();
  if (!forward) {
    pendingRefcountDecrements_.clear();
  }

  if (forward) {
    for (const auto td : tds) {
      calciteMgr_->updateMetadata(currentDB_.dbName, td->tableName);
    }
  }
}

void Catalog::expandGeoColumn(const ColumnDescriptor& cd,
                              list<ColumnDescriptor>& columns) {
  const auto& col_ti = cd.columnType;
  if (IS_GEO(col_ti.get_type())) {
    switch (col_ti.get_type()) {
      case kPOINT: {
        ColumnDescriptor physical_cd_coords(true);
        physical_cd_coords.columnName = cd.columnName + "_coords";
        SQLTypeInfo coords_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        // Raw data: compressed/uncompressed coords
        coords_ti.set_subtype(kTINYINT);
        size_t unit_size;
        if (col_ti.get_compression() == kENCODING_GEOINT &&
            col_ti.get_comp_param() == 32) {
          unit_size = 4 * sizeof(int8_t);
        } else {
          CHECK(col_ti.get_compression() == kENCODING_NONE);
          unit_size = 8 * sizeof(int8_t);
        }
        coords_ti.set_size(2 * unit_size);
        physical_cd_coords.columnType = coords_ti;
        columns.push_back(physical_cd_coords);

        // If adding more physical columns - update SQLTypeInfo::get_physical_cols()

        break;
      }
      case kMULTIPOINT:
      case kLINESTRING: {
        ColumnDescriptor physical_cd_coords(true);
        physical_cd_coords.columnName = cd.columnName + "_coords";
        SQLTypeInfo coords_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        // Raw data: compressed/uncompressed coords
        coords_ti.set_subtype(kTINYINT);
        physical_cd_coords.columnType = coords_ti;
        columns.push_back(physical_cd_coords);

        ColumnDescriptor physical_cd_bounds(true);
        physical_cd_bounds.columnName = cd.columnName + "_bounds";
        SQLTypeInfo bounds_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        bounds_ti.set_subtype(kDOUBLE);
        bounds_ti.set_size(4 * sizeof(double));
        physical_cd_bounds.columnType = bounds_ti;
        columns.push_back(physical_cd_bounds);

        // If adding more physical columns - update SQLTypeInfo::get_physical_cols()

        break;
      }
      case kMULTILINESTRING: {
        ColumnDescriptor physical_cd_coords(true);
        physical_cd_coords.columnName = cd.columnName + "_coords";
        SQLTypeInfo coords_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        // Raw data: compressed/uncompressed coords
        coords_ti.set_subtype(kTINYINT);
        physical_cd_coords.columnType = coords_ti;
        columns.push_back(physical_cd_coords);

        ColumnDescriptor physical_cd_linestring_sizes(true);
        physical_cd_linestring_sizes.columnName = cd.columnName + "_linestring_sizes";
        SQLTypeInfo linestring_sizes_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        linestring_sizes_ti.set_subtype(kINT);
        physical_cd_linestring_sizes.columnType = linestring_sizes_ti;
        columns.push_back(physical_cd_linestring_sizes);

        ColumnDescriptor physical_cd_bounds(true);
        physical_cd_bounds.columnName = cd.columnName + "_bounds";
        SQLTypeInfo bounds_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        bounds_ti.set_subtype(kDOUBLE);
        bounds_ti.set_size(4 * sizeof(double));
        physical_cd_bounds.columnType = bounds_ti;
        columns.push_back(physical_cd_bounds);

        // If adding more physical columns - update SQLTypeInfo::get_physical_cols()

        break;
      }
      case kPOLYGON: {
        ColumnDescriptor physical_cd_coords(true);
        physical_cd_coords.columnName = cd.columnName + "_coords";
        SQLTypeInfo coords_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        // Raw data: compressed/uncompressed coords
        coords_ti.set_subtype(kTINYINT);
        physical_cd_coords.columnType = coords_ti;
        columns.push_back(physical_cd_coords);

        ColumnDescriptor physical_cd_ring_sizes(true);
        physical_cd_ring_sizes.columnName = cd.columnName + "_ring_sizes";
        SQLTypeInfo ring_sizes_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        ring_sizes_ti.set_subtype(kINT);
        physical_cd_ring_sizes.columnType = ring_sizes_ti;
        columns.push_back(physical_cd_ring_sizes);

        ColumnDescriptor physical_cd_bounds(true);
        physical_cd_bounds.columnName = cd.columnName + "_bounds";
        SQLTypeInfo bounds_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        bounds_ti.set_subtype(kDOUBLE);
        bounds_ti.set_size(4 * sizeof(double));
        physical_cd_bounds.columnType = bounds_ti;
        columns.push_back(physical_cd_bounds);

        // If adding more physical columns - update SQLTypeInfo::get_physical_cols()

        break;
      }
      case kMULTIPOLYGON: {
        ColumnDescriptor physical_cd_coords(true);
        physical_cd_coords.columnName = cd.columnName + "_coords";
        SQLTypeInfo coords_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        // Raw data: compressed/uncompressed coords
        coords_ti.set_subtype(kTINYINT);
        physical_cd_coords.columnType = coords_ti;
        columns.push_back(physical_cd_coords);

        ColumnDescriptor physical_cd_ring_sizes(true);
        physical_cd_ring_sizes.columnName = cd.columnName + "_ring_sizes";
        SQLTypeInfo ring_sizes_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        ring_sizes_ti.set_subtype(kINT);
        physical_cd_ring_sizes.columnType = ring_sizes_ti;
        columns.push_back(physical_cd_ring_sizes);

        ColumnDescriptor physical_cd_poly_rings(true);
        physical_cd_poly_rings.columnName = cd.columnName + "_poly_rings";
        SQLTypeInfo poly_rings_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        poly_rings_ti.set_subtype(kINT);
        physical_cd_poly_rings.columnType = poly_rings_ti;
        columns.push_back(physical_cd_poly_rings);

        ColumnDescriptor physical_cd_bounds(true);
        physical_cd_bounds.columnName = cd.columnName + "_bounds";
        SQLTypeInfo bounds_ti = SQLTypeInfo(kARRAY, col_ti.get_notnull());
        bounds_ti.set_subtype(kDOUBLE);
        bounds_ti.set_size(4 * sizeof(double));
        physical_cd_bounds.columnType = bounds_ti;
        columns.push_back(physical_cd_bounds);

        // If adding more physical columns - update SQLTypeInfo::get_physical_cols()

        break;
      }
      default:
        throw runtime_error("Unrecognized geometry type.");
        break;
    }
  }
}

namespace {
int64_t get_next_refresh_time(const foreign_storage::ForeignTable& foreign_table) {
  auto timing_type_entry =
      foreign_table.options.find(foreign_storage::ForeignTable::REFRESH_TIMING_TYPE_KEY);
  CHECK(timing_type_entry != foreign_table.options.end());
  if (timing_type_entry->second ==
      foreign_storage::ForeignTable::SCHEDULE_REFRESH_TIMING_TYPE) {
    return foreign_storage::RefreshTimeCalculator::getNextRefreshTime(
        foreign_table.options);
  }
  return foreign_storage::ForeignTable::NULL_REFRESH_TIME;
}
}  // namespace

void Catalog::createTable(
    TableDescriptor& td,
    const list<ColumnDescriptor>& cols,
    const std::vector<Parser::SharedDictionaryDef>& shared_dict_defs,
    bool isLogicalTable) {
  cat_write_lock write_lock(this);
  if (td.storageCompression != "none") {
    if (!td.supportsStorageCompression()) {
      throw std::runtime_error(
          "STORAGE_COMPRESSION requires an unsharded persistent native user table.");
    }
    td.storageCompression =
        File_Namespace::table_storage_compression_config(td.storageCompression).codec;
  }
  if (td.storageMetadata != TableMetadataPolicy::Pages ||
      td.storageCompression == "gdeflate") {
    td.validateStorageMetadataPolicy(td.storageMetadata);
  }
  list<ColumnDescriptor> cds = cols;
  list<DictDescriptor> dds;
  std::set<std::string> toplevel_column_names;
  list<ColumnDescriptor> columns;

  for (auto cd : cds) {
    if (cd.columnName == "rowid") {
      throw std::runtime_error(
          "Cannot create column with name rowid. rowid is a system defined column.");
    }
    columns.push_back(cd);
    toplevel_column_names.insert(cd.columnName);
    if (cd.columnType.is_geometry()) {
      expandGeoColumn(cd, columns);
    }
  }
  cds.clear();

  ColumnDescriptor cd;
  // add row_id column -- Must be last column in the table
  cd.columnName = "rowid";
  cd.isSystemCol = true;
  cd.columnType = SQLTypeInfo(kBIGINT, true);
#ifdef MATERIALIZED_ROWID
  cd.isVirtualCol = false;
#else
  cd.isVirtualCol = true;
  cd.virtualExpr = "MAPD_FRAG_ID * MAPD_ROWS_PER_FRAG + MAPD_FRAG_ROW_ID";
#endif
  columns.push_back(cd);
  toplevel_column_names.insert(cd.columnName);

  if (td.hasDeletedCol) {
    ColumnDescriptor cd_del;
    cd_del.columnName = "$deleted$";
    cd_del.isSystemCol = true;
    cd_del.isVirtualCol = false;
    cd_del.columnType = SQLTypeInfo(kBOOLEAN, true);
    cd_del.isDeletedCol = true;

    columns.push_back(cd_del);
  }

  for (auto& column : columns) {
    column.db_id = getDatabaseId();
  }

  td.nColumns = columns.size();
  const auto keys = split_key_metadata(td.keyMetainfo);
  // TODO(sy): don't take disk locks or touch sqlite connector for temporary tables
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  if (td.persistenceLevel == Data_Namespace::MemoryLevel::DISK_LEVEL) {
    try {
      sqliteConnector_.query_with_text_params(
          R"(INSERT INTO mapd_tables (name, userid, ncolumns, isview, fragments, frag_type, max_frag_rows, max_chunk_size, frag_page_size, max_rows, partitions, shard_column_id, shard, num_shards, sort_column_id, storage_type, storage_compression, storage_metadata, max_rollback_epochs, is_system_table, key_metainfo) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?))",
          std::vector<std::string>{
              td.tableName,
              std::to_string(td.userId),
              std::to_string(td.nColumns),
              std::to_string(td.isView),
              "",
              std::to_string(td.fragType),
              std::to_string(td.maxFragRows),
              std::to_string(td.maxChunkSize),
              std::to_string(td.fragPageSize),
              std::to_string(td.maxRows),
              td.partitions,
              std::to_string(td.shardedColumnId),
              std::to_string(td.shard),
              std::to_string(td.nShards),
              std::to_string(td.sortedColumnId),
              td.storageType,
              td.storageCompression,
              File_Namespace::table_metadata_policy_name(td.storageMetadata),
              std::to_string(td.maxRollbackEpochs),
              std::to_string(td.is_system_table),
              keys.directives});

      // now get the auto generated tableid
      sqliteConnector_.query_with_text_param(
          "SELECT tableid FROM mapd_tables WHERE name = ?", td.tableName);
      td.tableId = sqliteConnector_.getData<int>(0, 0);
      int colId = 1;
      for (auto cd : columns) {
        if (cd.columnType.get_compression() == kENCODING_DICT) {
          const bool is_foreign_col =
              setColumnSharedDictionary(cd, cds, dds, td, shared_dict_defs);
          if (!is_foreign_col) {
            // Ideally we would like to not persist string dictionaries for system tables,
            // since system table content can be highly dynamic and string dictionaries
            // are not currently vacuumed.  However, in distributed this causes issues
            // when the cluster is out of sync (when the agg resets but leaves persist) so
            // for the sake of testing we need to leave this as normal dictionaries until
            // we solve the distributed issue.
            auto use_temp_dictionary = false;  // td.is_system_table;
            setColumnDictionary(cd, dds, td, isLogicalTable, use_temp_dictionary);
          }
        }

        if (toplevel_column_names.count(cd.columnName)) {
          if (!cd.isGeoPhyCol) {
            td.columnIdBySpi_.push_back(colId);
          }
        }

        using BindType = SqliteConnector::BindType;
        std::vector<BindType> types(17, BindType::TEXT);
        if (!cd.default_value.has_value()) {
          types[16] = BindType::NULL_TYPE;
        }
        sqliteConnector_.query_with_text_params(
            "INSERT INTO mapd_columns (tableid, columnid, name, coltype, colsubtype, "
            "coldim, colscale, is_notnull, "
            "compression, comp_param, size, chunks, is_systemcol, is_virtualcol, "
            "virtual_expr, is_deletedcol, default_value) "
            "VALUES (?, ?, ?, ?, ?, "
            "?, "
            "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            std::vector<std::string>{std::to_string(td.tableId),
                                     std::to_string(colId),
                                     cd.columnName,
                                     std::to_string(cd.columnType.get_type()),
                                     std::to_string(cd.columnType.get_subtype()),
                                     std::to_string(cd.columnType.get_dimension()),
                                     std::to_string(cd.columnType.get_scale()),
                                     std::to_string(cd.columnType.get_notnull()),
                                     std::to_string(cd.columnType.get_compression()),
                                     std::to_string(cd.columnType.get_comp_param()),
                                     std::to_string(cd.columnType.get_size()),
                                     "",
                                     std::to_string(cd.isSystemCol),
                                     std::to_string(cd.isVirtualCol),
                                     cd.virtualExpr,
                                     std::to_string(cd.isDeletedCol),
                                     cd.default_value.value_or("NULL")},
            types);
        cd.tableId = td.tableId;
        cd.columnId = colId++;
        cds.push_back(cd);
      }
      if (td.isView) {
        sqliteConnector_.query_with_text_params(
            "INSERT INTO mapd_views (tableid, sql) VALUES (?,?)",
            std::vector<std::string>{std::to_string(td.tableId), td.viewSQL});
      }
      if (td.storageType == StorageType::FOREIGN_TABLE) {
        auto& foreign_table = dynamic_cast<foreign_storage::ForeignTable&>(td);
        foreign_table.next_refresh_time = get_next_refresh_time(foreign_table);
        sqliteConnector_.query_with_text_params(
            "INSERT INTO omnisci_foreign_tables (table_id, server_id, options, "
            "last_refresh_time, next_refresh_time) VALUES (?, ?, ?, ?, ?)",
            std::vector<std::string>{std::to_string(foreign_table.tableId),
                                     std::to_string(foreign_table.foreign_server->id),
                                     foreign_table.getOptionsAsJsonString(),
                                     std::to_string(foreign_table.last_refresh_time),
                                     std::to_string(foreign_table.next_refresh_time)});
      }
    } catch (std::exception& e) {
      sqliteConnector_.query("ROLLBACK TRANSACTION");
      throw;
    }
  } else {  // Temporary table
    td.tableId = nextTempTableId_++;
    int colId = 1;
    for (auto cd : columns) {
      if (cd.columnType.get_compression() == kENCODING_DICT) {
        const bool is_foreign_col =
            setColumnSharedDictionary(cd, cds, dds, td, shared_dict_defs);

        if (!is_foreign_col) {
          // Create a new temporary dictionary
          std::string fileName("");
          std::string folderPath("");
          DictRef dict_ref(currentDB_.dbId, nextTempDictId_);
          nextTempDictId_++;
          DictDescriptor dd(dict_ref,
                            fileName,
                            cd.columnType.get_comp_param(),
                            false,
                            1,
                            folderPath,
                            true);  // Is dictName (2nd argument) used?
          dds.push_back(dd);
          if (!cd.columnType.is_array()) {
            cd.columnType.set_size(cd.columnType.get_comp_param() / 8);
          }
          cd.columnType.set_comp_param(dict_ref.dictId);
          set_dict_key(cd);
        }
      }
      if (toplevel_column_names.count(cd.columnName)) {
        if (!cd.isGeoPhyCol) {
          td.columnIdBySpi_.push_back(colId);
        }
      }
      cd.tableId = td.tableId;
      cd.columnId = colId++;
      cds.push_back(cd);
    }

    if (g_serialize_temp_tables) {
      serializeTableJsonUnlocked(&td, cds);
    }
  }

  try {
    auto cache = dataMgr_->getPersistentStorageMgr()->getDiskCache();
    if (cache) {
      CHECK(!cache->hasCachedMetadataForKeyPrefix({getCurrentDB().dbId, td.tableId}))
          << "Disk cache at " + cache->getCacheDirectory()
          << " contains preexisting data for new table.  Please "
             "delete or clear cache before continuing";
    }

    publishTableStoragePolicies(td);
    addTableToMap(&td, cds, dds);
    if (isLogicalTable) {
      insertConstraintRecords(td, keys.constraints);
    }
    calciteMgr_->updateMetadata(currentDB_.dbName, td.tableName);
  } catch (std::exception& e) {
    end_transaction_or_abort(
        sqliteConnector_, "ROLLBACK TRANSACTION", "CREATE TABLE " + td.tableName);
    if (getMutableMetadataForTableUnlocked(td.tableId)) {
      removeTableFromMap(td.tableName, td.tableId, true);
    } else if (td.storageCompression != "none" ||
               td.storageMetadata != TableMetadataPolicy::Pages) {
      // Registration precedes publication of the in-memory descriptor.
      clearTableStoragePolicies(td.tableId);
    }
    throw;
  }
  // Catalog access is serialized by the catalog locks, so a transaction can only fail to
  // end through a bug or an outside actor (e.g. SQLITE_BUSY from another connection to
  // the catalog file, SQLITE_FULL, an I/O error). The in-memory catalog may then differ
  // from the stored one, and restarting reloads it from disk.
  end_transaction_or_abort(
      sqliteConnector_, "END TRANSACTION", "CREATE TABLE " + td.tableName);

  if (td.storageType != StorageType::FOREIGN_TABLE) {
    write_lock.unlock();
    sqlite_lock.unlock();
    getMetadataForTable(td.tableName,
                        true);  // cause instantiateFragmenter() to be called
  }
}

void Catalog::serializeTableJsonUnlocked(const TableDescriptor* td,
                                         const std::list<ColumnDescriptor>& cds) const {
  // relies on the catalog write lock
  using namespace rapidjson;

  VLOG(1) << "Serializing temporary table " << td->tableName << " to JSON for Calcite.";

  const auto db_name = currentDB_.dbName;
  const auto file_path = table_json_filepath(basePath_, db_name);

  Document d;
  if (boost::filesystem::exists(file_path)) {
    // look for an existing file for this database
    std::ifstream reader(file_path.string());
    CHECK(reader.is_open());
    IStreamWrapper json_read_wrapper(reader);
    d.ParseStream(json_read_wrapper);
  } else {
    d.SetObject();
  }
  CHECK(d.IsObject());
  CHECK(!d.HasMember(StringRef(td->tableName.c_str())));

  Value table(kObjectType);
  table.AddMember(
      "name", Value().SetString(StringRef(td->tableName.c_str())), d.GetAllocator());
  table.AddMember("id", Value().SetInt(td->tableId), d.GetAllocator());
  table.AddMember("columns", Value(kArrayType), d.GetAllocator());

  for (const auto& cd : cds) {
    Value column(kObjectType);
    column.AddMember(
        "name", Value().SetString(StringRef(cd.columnName)), d.GetAllocator());
    column.AddMember("coltype",
                     Value().SetInt(static_cast<int>(cd.columnType.get_type())),
                     d.GetAllocator());
    column.AddMember("colsubtype",
                     Value().SetInt(static_cast<int>(cd.columnType.get_subtype())),
                     d.GetAllocator());
    column.AddMember("compression",
                     Value().SetInt(static_cast<int>(cd.columnType.get_compression())),
                     d.GetAllocator());
    column.AddMember("comp_param",
                     Value().SetInt(static_cast<int>(cd.columnType.get_comp_param())),
                     d.GetAllocator());
    column.AddMember("size",
                     Value().SetInt(static_cast<int>(cd.columnType.get_size())),
                     d.GetAllocator());
    column.AddMember(
        "coldim", Value().SetInt(cd.columnType.get_dimension()), d.GetAllocator());
    column.AddMember(
        "colscale", Value().SetInt(cd.columnType.get_scale()), d.GetAllocator());
    column.AddMember(
        "is_notnull", Value().SetBool(cd.columnType.get_notnull()), d.GetAllocator());
    column.AddMember("is_systemcol", Value().SetBool(cd.isSystemCol), d.GetAllocator());
    column.AddMember("is_virtualcol", Value().SetBool(cd.isVirtualCol), d.GetAllocator());
    column.AddMember("is_deletedcol", Value().SetBool(cd.isDeletedCol), d.GetAllocator());
    table["columns"].PushBack(column, d.GetAllocator());
  }
  d.AddMember(StringRef(td->tableName.c_str()), table, d.GetAllocator());

  // Overwrite the existing file
  std::ofstream writer(file_path.string(), std::ios::trunc | std::ios::out);
  CHECK(writer.is_open());
  OStreamWrapper json_wrapper(writer);

  Writer<OStreamWrapper> json_writer(json_wrapper);
  d.Accept(json_writer);
  writer.close();
}

void Catalog::dropTableFromJsonUnlocked(const std::string& table_name) const {
  // relies on the catalog write lock
  using namespace rapidjson;

  VLOG(1) << "Dropping temporary table " << table_name << " to JSON for Calcite.";

  const auto db_name = currentDB_.dbName;
  const auto file_path = table_json_filepath(basePath_, db_name);

  CHECK(boost::filesystem::exists(file_path));
  Document d;

  std::ifstream reader(file_path.string());
  CHECK(reader.is_open());
  IStreamWrapper json_read_wrapper(reader);
  d.ParseStream(json_read_wrapper);

  CHECK(d.IsObject());
  auto table_name_ref = StringRef(table_name.c_str());
  CHECK(d.HasMember(table_name_ref));
  CHECK(d.RemoveMember(table_name_ref));

  // Overwrite the existing file
  std::ofstream writer(file_path.string(), std::ios::trunc | std::ios::out);
  CHECK(writer.is_open());
  OStreamWrapper json_wrapper(writer);

  Writer<OStreamWrapper> json_writer(json_wrapper);
  d.Accept(json_writer);
  writer.close();
}

void Catalog::createForeignServer(
    std::unique_ptr<foreign_storage::ForeignServer> foreign_server,
    bool if_not_exists) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  createForeignServerNoLocks(std::move(foreign_server), if_not_exists);
}

void Catalog::createForeignServerNoLocks(
    std::unique_ptr<foreign_storage::ForeignServer> foreign_server,
    bool if_not_exists) {
  const auto& name = foreign_server->name;

  sqliteConnector_.query_with_text_params(
      "SELECT name from omnisci_foreign_servers where name = ?",
      std::vector<std::string>{name});

  if (sqliteConnector_.getNumRows() == 0) {
    foreign_server->creation_time = std::time(nullptr);
    sqliteConnector_.query_with_text_params(
        "INSERT INTO omnisci_foreign_servers (name, data_wrapper_type, owner_user_id, "
        "creation_time,  "
        "options) "
        "VALUES (?, ?, ?, ?, ?)",
        std::vector<std::string>{name,
                                 foreign_server->data_wrapper_type,
                                 std::to_string(foreign_server->user_id),
                                 std::to_string(foreign_server->creation_time),
                                 foreign_server->getOptionsAsJsonString()});
    sqliteConnector_.query_with_text_params(
        "SELECT id from omnisci_foreign_servers where name = ?",
        std::vector<std::string>{name});
    CHECK_EQ(sqliteConnector_.getNumRows(), size_t(1));
    foreign_server->id = sqliteConnector_.getData<int32_t>(0, 0);
    std::shared_ptr<foreign_storage::ForeignServer> foreign_server_shared =
        std::move(foreign_server);
    CHECK(foreignServerMap_.find(name) == foreignServerMap_.end())
        << "Attempting to insert a foreign server into foreign server map that already "
           "exists.";
    foreignServerMap_[name] = foreign_server_shared;
    foreignServerMapById_[foreign_server_shared->id] = foreign_server_shared;
  } else if (!if_not_exists) {
    throw std::runtime_error{"A foreign server with name \"" + foreign_server->name +
                             "\" already exists."};
  }

  const auto& server_it = foreignServerMap_.find(name);
  CHECK(server_it != foreignServerMap_.end());
  CHECK(foreignServerMapById_.find(server_it->second->id) != foreignServerMapById_.end());
}

const foreign_storage::ForeignServer* Catalog::getForeignServer(
    const std::string& server_name) const {
  foreign_storage::ForeignServer* foreign_server = nullptr;
  cat_read_lock read_lock(this);

  if (foreignServerMap_.find(server_name) != foreignServerMap_.end()) {
    foreign_server = foreignServerMap_.find(server_name)->second.get();
  }
  return foreign_server;
}

const std::unique_ptr<const foreign_storage::ForeignServer>
Catalog::getForeignServerFromStorage(const std::string& server_name) {
  std::unique_ptr<foreign_storage::ForeignServer> foreign_server = nullptr;
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query_with_text_params(
      "SELECT id, name, data_wrapper_type, options, owner_user_id, creation_time "
      "FROM omnisci_foreign_servers WHERE name = ?",
      std::vector<std::string>{server_name});
  if (sqliteConnector_.getNumRows() > 0) {
    foreign_server = std::make_unique<foreign_storage::ForeignServer>(
        sqliteConnector_.getData<int>(0, 0),
        sqliteConnector_.getData<std::string>(0, 1),
        sqliteConnector_.getData<std::string>(0, 2),
        sqliteConnector_.getData<std::string>(0, 3),
        sqliteConnector_.getData<std::int32_t>(0, 4),
        sqliteConnector_.getData<std::int32_t>(0, 5));
  }
  return foreign_server;
}

const std::unique_ptr<const foreign_storage::ForeignTable>
Catalog::getForeignTableFromStorage(int table_id) {
  std::unique_ptr<foreign_storage::ForeignTable> foreign_table = nullptr;
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query_with_text_params(
      "SELECT table_id, server_id, options, last_refresh_time, next_refresh_time from "
      "omnisci_foreign_tables WHERE table_id = ?",
      std::vector<std::string>{to_string(table_id)});
  auto num_rows = sqliteConnector_.getNumRows();
  if (num_rows > 0) {
    CHECK_EQ(size_t(1), num_rows);
    foreign_table = std::make_unique<foreign_storage::ForeignTable>(
        sqliteConnector_.getData<int>(0, 0),
        foreignServerMapById_[sqliteConnector_.getData<int32_t>(0, 1)].get(),
        sqliteConnector_.getData<std::string>(0, 2),
        sqliteConnector_.getData<int64_t>(0, 3),
        sqliteConnector_.getData<int64_t>(0, 4));
  }
  return foreign_table;
}

void Catalog::changeForeignServerOwner(const std::string& server_name,
                                       const int new_owner_id) {
  cat_write_lock write_lock(this);
  foreign_storage::ForeignServer* foreign_server =
      foreignServerMap_.find(server_name)->second.get();
  CHECK(foreign_server);
  setForeignServerProperty(server_name, "owner_user_id", std::to_string(new_owner_id));
  // update in-memory server
  foreign_server->user_id = new_owner_id;
}

void Catalog::setForeignServerDataWrapper(const std::string& server_name,
                                          const std::string& data_wrapper) {
  cat_write_lock write_lock(this);
  auto data_wrapper_type = to_upper(data_wrapper);
  // update in-memory server
  foreign_storage::ForeignServer* foreign_server =
      foreignServerMap_.find(server_name)->second.get();
  CHECK(foreign_server);
  std::string saved_data_wrapper_type = foreign_server->data_wrapper_type;
  foreign_server->data_wrapper_type = data_wrapper_type;
  try {
    foreign_server->validate();
  } catch (const std::exception& e) {
    // validation did not succeed:
    // revert to saved data_wrapper_type & throw exception
    foreign_server->data_wrapper_type = saved_data_wrapper_type;
    throw;
  }
  setForeignServerProperty(server_name, "data_wrapper_type", data_wrapper_type);
}

void Catalog::setForeignServerOptions(const std::string& server_name,
                                      const std::string& options) {
  cat_write_lock write_lock(this);
  // update in-memory server
  foreign_storage::ForeignServer* foreign_server =
      foreignServerMap_.find(server_name)->second.get();
  CHECK(foreign_server);
  auto saved_options = foreign_server->options;
  foreign_server->populateOptionsMap(options, true);
  try {
    foreign_server->validate();
  } catch (const std::exception& e) {
    // validation did not succeed:
    // revert to saved options & throw exception
    foreign_server->options = saved_options;
    throw;
  }
  setForeignServerProperty(server_name, "options", options);
}

void Catalog::renameForeignServer(const std::string& server_name,
                                  const std::string& name) {
  cat_write_lock write_lock(this);
  auto foreign_server_it = foreignServerMap_.find(server_name);
  CHECK(foreign_server_it != foreignServerMap_.end());
  setForeignServerProperty(server_name, "name", name);
  auto foreign_server_shared = foreign_server_it->second;
  foreign_server_shared->name = name;
  foreignServerMap_[name] = foreign_server_shared;
  foreignServerMap_.erase(foreign_server_it);
}

void Catalog::dropForeignServer(const std::string& server_name) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  sqliteConnector_.query_with_text_params(
      "SELECT id from omnisci_foreign_servers where name = ?",
      std::vector<std::string>{server_name});
  auto num_rows = sqliteConnector_.getNumRows();
  if (num_rows > 0) {
    CHECK_EQ(size_t(1), num_rows);
    auto server_id = sqliteConnector_.getData<int32_t>(0, 0);
    sqliteConnector_.query_with_text_param(
        "SELECT table_id from omnisci_foreign_tables where server_id = ?",
        std::to_string(server_id));
    if (sqliteConnector_.getNumRows() > 0) {
      throw std::runtime_error{"Foreign server \"" + server_name +
                               "\" is referenced "
                               "by existing foreign tables and cannot be dropped."};
    }
    sqliteConnector_.query("BEGIN TRANSACTION");
    try {
      if (g_enable_fsi) {
        dropAllUserMappingsForServer(server_id);
      }
      sqliteConnector_.query_with_text_params(
          "DELETE FROM omnisci_foreign_servers WHERE name = ?",
          std::vector<std::string>{server_name});
    } catch (const std::exception& e) {
      sqliteConnector_.query("ROLLBACK TRANSACTION");
      throw;
    }
    sqliteConnector_.query("END TRANSACTION");
    foreignServerMap_.erase(server_name);
    foreignServerMapById_.erase(server_id);
  }
}

void Catalog::getForeignServersForUser(
    const rapidjson::Value* filters,
    const UserMetadata& user,
    std::vector<const foreign_storage::ForeignServer*>& results) {
  sys_read_lock syscat_read_lock(&SysCatalog::instance());
  cat_read_lock read_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  // Customer facing and internal SQlite names
  std::map<std::string, std::string> col_names{{"server_name", "name"},
                                               {"data_wrapper", "data_wrapper_type"},
                                               {"created_at", "creation_time"},
                                               {"options", "options"}};

  // TODO add "owner" when FSI privilege is implemented
  std::stringstream filter_string;
  std::vector<std::string> arguments;

  if (filters != nullptr) {
    // Create SQL WHERE clause for SQLite query
    int num_filters = 0;
    filter_string << " WHERE";
    for (auto& filter_def : filters->GetArray()) {
      if (num_filters > 0) {
        filter_string << " " << std::string(filter_def["chain"].GetString());
        ;
      }

      if (col_names.find(std::string(filter_def["attribute"].GetString())) ==
          col_names.end()) {
        throw std::runtime_error{"Attribute with name \"" +
                                 std::string(filter_def["attribute"].GetString()) +
                                 "\" does not exist."};
      }

      filter_string << " " << col_names[std::string(filter_def["attribute"].GetString())];

      bool equals_operator = false;
      if (std::strcmp(filter_def["operation"].GetString(), "EQUALS") == 0) {
        filter_string << " = ? ";
        equals_operator = true;
      } else {
        filter_string << " LIKE ? ";
      }

      bool timestamp_column =
          (std::strcmp(filter_def["attribute"].GetString(), "created_at") == 0);

      if (timestamp_column && !equals_operator) {
        throw std::runtime_error{"LIKE operator is incompatible with TIMESTAMP data"};
      }

      if (timestamp_column && equals_operator) {
        arguments.push_back(std::to_string(
            dateTimeParse<kTIMESTAMP>(filter_def["value"].GetString(), 0)));
      } else {
        arguments.emplace_back(filter_def["value"].GetString());
      }

      num_filters++;
    }
  }
  // Create select query for the omnisci_foreign_servers table
  std::string query = std::string("SELECT name from omnisci_foreign_servers ");
  query += filter_string.str();

  sqliteConnector_.query_with_text_params(query, arguments);
  auto num_rows = sqliteConnector_.getNumRows();

  if (sqliteConnector_.getNumRows() == 0) {
    return;
  }

  CHECK(sqliteConnector_.getNumCols() == 1);
  // Return pointers to objects
  results.reserve(num_rows);
  for (size_t row = 0; row < num_rows; ++row) {
    const auto& server_name = sqliteConnector_.getData<std::string>(row, 0);
    if (shared::contains(INTERNAL_SERVERS, server_name)) {
      continue;
    }
    const foreign_storage::ForeignServer* foreign_server = getForeignServer(server_name);
    CHECK(foreign_server != nullptr);

    DBObject dbObject(foreign_server->name, ServerDBObjectType);
    dbObject.loadKey(*this);
    std::vector<DBObject> privObjects = {dbObject};
    if (!SysCatalog::instance().hasAnyPrivileges(user, privObjects)) {
      // skip server, as there are no privileges to access it
      continue;
    }
    results.push_back(foreign_server);
  }
}

std::vector<const foreign_storage::ForeignTable*>
Catalog::getAllForeignTablesForForeignServer(const int32_t foreign_server_id) {
  cat_read_lock read_lock(this);
  std::vector<const foreign_storage::ForeignTable*> foreign_tables;
  for (auto entry : tableDescriptorMapById_) {
    auto table_descriptor = entry.second;
    if (table_descriptor->storageType == StorageType::FOREIGN_TABLE) {
      auto foreign_table = dynamic_cast<foreign_storage::ForeignTable*>(table_descriptor);
      CHECK(foreign_table);
      if (foreign_table->foreign_server->id == foreign_server_id) {
        foreign_tables.emplace_back(foreign_table);
      }
    }
  }
  return foreign_tables;
}

const std::string Catalog::getUserMappingSchema(bool if_not_exists) {
  return "CREATE TABLE " + (if_not_exists ? std::string{"IF NOT EXISTS "} : "") +
         "omnisci_user_mappings(id integer primary key, user_id integer, " +
         "foreign_server_id integer, type text, options blob, " +
         "FOREIGN KEY(user_id) REFERENCES mapd_users(userid), " +
         "FOREIGN KEY(foreign_server_id) REFERENCES omnisci_foreign_servers(id), " +
         "UNIQUE(user_id, foreign_server_id))";
}

void Catalog::createUserMapping(
    std::unique_ptr<foreign_storage::UserMapping> user_mapping,
    bool if_not_exists) {
  if (user_mapping->user_id >= shared::kTempUserIdRange) {
    throw std::runtime_error{"A temporary user may not be given a user mapping."};
  }

  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  sqliteConnector_.query_with_text_params(
      "SELECT id from omnisci_user_mappings where user_id = ? and foreign_server_id = ?",
      std::vector<std::string>{std::to_string(user_mapping->user_id),
                               std::to_string(user_mapping->foreign_server_id)});

  if (sqliteConnector_.getNumRows() == 0) {
    const std::vector<std::string> params{std::to_string(user_mapping->user_id),
                                          std::to_string(user_mapping->foreign_server_id),
                                          user_mapping->type,
                                          user_mapping->options};
    using BindType = SqliteConnector::BindType;
    const std::vector<BindType> bind_types{
        BindType::TEXT, BindType::TEXT, BindType::TEXT, BindType::BLOB};
    sqliteConnector_.query_with_text_params(
        "INSERT INTO omnisci_user_mappings (user_id, foreign_server_id, type, options) "
        "VALUES (?, ?, ?, ?)",
        params,
        bind_types);
    sqliteConnector_.query_with_text_params(
        "SELECT id from omnisci_user_mappings where user_id = ? and foreign_server_id = "
        "?",
        std::vector<std::string>{std::to_string(user_mapping->user_id),
                                 std::to_string(user_mapping->foreign_server_id)});
    CHECK_EQ(sqliteConnector_.getNumRows(), size_t(1));
    user_mapping->id = sqliteConnector_.getData<int32_t>(0, 0);
    userMappingMap_[UserMappingKey{user_mapping->user_id,
                                   user_mapping->foreign_server_id}] =
        std::move(user_mapping);
  } else if (!if_not_exists) {
    throw std::runtime_error{
        "A user mapping already exists for user and foreign server."};
  }
}

const foreign_storage::UserMapping* Catalog::getUserMapping(
    const int32_t user_id,
    const int32_t foreign_server_id) const {
  cat_read_lock read_lock(this);
  foreign_storage::UserMapping* user_mapping = nullptr;
  if (const auto user_mapping_entry =
          userMappingMap_.find(UserMappingKey{user_id, foreign_server_id});
      user_mapping_entry != userMappingMap_.end()) {
    user_mapping = user_mapping_entry->second.get();
  } else if (const auto user_mapping_entry = userMappingMap_.find(
                 UserMappingKey{shared::kRootUserId, foreign_server_id});
             user_mapping_entry != userMappingMap_.end() &&
             user_mapping_entry->second->type ==
                 foreign_storage::UserMappingType::PUBLIC) {
    // If there is no user specific mapping, return a public user mapping,
    // if one exists
    user_mapping = user_mapping_entry->second.get();
  }
  return user_mapping;
}

const std::unique_ptr<const foreign_storage::UserMapping>
Catalog::getUserMappingFromStorage(const int32_t user_id, const int foreign_server_id) {
  std::unique_ptr<foreign_storage::UserMapping> user_mapping = nullptr;
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query_with_text_params(
      "SELECT id, user_id, foreign_server_id, type, options FROM "
      "omnisci_user_mappings WHERE user_id = ? AND foreign_server_id = ?",
      std::vector<std::string>{std::to_string(user_id),
                               std::to_string(foreign_server_id)});
  if (sqliteConnector_.getNumRows() > 0) {
    user_mapping = std::make_unique<foreign_storage::UserMapping>(
        sqliteConnector_.getData<int32_t>(0, 0),
        sqliteConnector_.getData<int32_t>(0, 1),
        sqliteConnector_.getData<int32_t>(0, 2),
        sqliteConnector_.getData<std::string>(0, 3),
        sqliteConnector_.getData<std::string>(0, 4));
  }
  return user_mapping;
}

void Catalog::dropUserMapping(const int32_t user_id,
                              const int32_t foreign_server_id,
                              const bool if_exists) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  sqliteConnector_.query_with_text_params(
      "SELECT id from omnisci_user_mappings where user_id = ? and foreign_server_id = ?",
      std::vector<std::string>{std::to_string(user_id),
                               std::to_string(foreign_server_id)});
  auto num_rows = sqliteConnector_.getNumRows();
  if (num_rows > 0) {
    CHECK_EQ(size_t(1), num_rows);
    auto user_mapping_id = sqliteConnector_.getData<int32_t>(0, 0);
    sqliteConnector_.query_with_text_params(
        "DELETE FROM omnisci_user_mappings WHERE id = ?",
        std::vector<std::string>{std::to_string(user_mapping_id)});
    userMappingMap_.erase(UserMappingKey{user_id, foreign_server_id});
  } else if (!if_exists) {
    throw std::runtime_error{
        "A user mapping does not exist for user and foreign server."};
  }
}

void Catalog::dropAllUserMappingsForUser(const int32_t user_id) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  sqliteConnector_.query_with_text_params(
      "DELETE FROM omnisci_user_mappings WHERE user_id = ?",
      std::vector<std::string>{std::to_string(user_id)});

  for (auto it = userMappingMap_.begin(), last = userMappingMap_.end(); it != last;) {
    if (it->second->user_id == user_id) {
      it = userMappingMap_.erase(it);
    } else {
      it++;
    }
  }
}

void Catalog::dropAllUserMappingsForServer(const int32_t foreign_server_id) {
  sqliteConnector_.query_with_text_params(
      "DELETE FROM omnisci_user_mappings WHERE foreign_server_id = ?",
      std::vector<std::string>{std::to_string(foreign_server_id)});

  for (auto it = userMappingMap_.begin(), last = userMappingMap_.end(); it != last;) {
    if (it->second->foreign_server_id == foreign_server_id) {
      it = userMappingMap_.erase(it);
    } else {
      it++;
    }
  }
}

// returns the table epoch or -1 if there is something wrong with the shared epoch
int32_t Catalog::getTableEpoch(const int32_t db_id, const int32_t table_id) const {
  cat_read_lock read_lock(this);
  const auto td = getMetadataForTable(table_id, false);
  if (!td) {
    std::stringstream table_not_found_error_message;
    table_not_found_error_message << "Table (" << db_id << "," << table_id
                                  << ") not found";
    throw std::runtime_error(table_not_found_error_message.str());
  }
  const auto physicalTableIt = logicalToPhysicalTableMapById_.find(table_id);
  if (physicalTableIt != logicalToPhysicalTableMapById_.end()) {
    // check all shards have same checkpoint
    const auto physicalTables = physicalTableIt->second;
    CHECK(!physicalTables.empty());
    size_t curr_epoch{0}, first_epoch{0};
    int32_t first_table_id{0};
    bool are_epochs_inconsistent{false};
    for (size_t i = 0; i < physicalTables.size(); i++) {
      int32_t physical_tb_id = physicalTables[i];
      const TableDescriptor* phys_td = getMetadataForTable(physical_tb_id, false);
      CHECK(phys_td);

      curr_epoch = dataMgr_->getTableEpoch(db_id, physical_tb_id);
      LOG(INFO) << "Got sharded table epoch for db id: " << db_id
                << ", table id: " << physical_tb_id << ", epoch: " << curr_epoch;
      if (i == 0) {
        first_epoch = curr_epoch;
        first_table_id = physical_tb_id;
      } else if (first_epoch != curr_epoch) {
        are_epochs_inconsistent = true;
        LOG(ERROR) << "Epochs on shards do not all agree on table id: " << table_id
                   << ", db id: " << db_id
                   << ". First table (table id: " << first_table_id
                   << ") has epoch: " << first_epoch << ". Table id: " << physical_tb_id
                   << ", has inconsistent epoch: " << curr_epoch
                   << ". See previous INFO logs for all epochs and their table ids.";
      }
    }
    if (are_epochs_inconsistent) {
      // oh dear the shards do not agree on the epoch for this table
      return -1;
    }
    return curr_epoch;
  } else {
    auto epoch = dataMgr_->getTableEpoch(db_id, table_id);
    LOG(INFO) << "Got table epoch for db id: " << db_id << ", table id: " << table_id
              << ", epoch: " << epoch;
    return epoch;
  }
}

void Catalog::setTableEpoch(const int db_id, const int table_id, int new_epoch) {
  LOG(INFO) << "Set table epoch db:" << db_id << " Table ID  " << table_id
            << " back to new epoch " << new_epoch;
  const auto td = getMetadataForTable(table_id, false);
  if (!td) {
    std::stringstream table_not_found_error_message;
    table_not_found_error_message << "Table (" << db_id << "," << table_id
                                  << ") not found";
    throw std::runtime_error(table_not_found_error_message.str());
  }
  if (td->persistenceLevel != Data_Namespace::MemoryLevel::DISK_LEVEL) {
    std::stringstream is_temp_table_error_message;
    is_temp_table_error_message << "Cannot set epoch on temporary table";
    throw std::runtime_error(is_temp_table_error_message.str());
  }

  File_Namespace::FileMgrParams file_mgr_params;
  file_mgr_params.epoch = new_epoch;
  file_mgr_params.max_rollback_epochs = td->maxRollbackEpochs;

  const auto physical_tables = getPhysicalTablesDescriptors(td, false);
  CHECK(!physical_tables.empty());
  for (const auto table : physical_tables) {
    auto table_id = table->tableId;
    LOG(INFO) << "Set sharded table epoch db:" << db_id << " Table ID  " << table_id
              << " back to new epoch " << new_epoch;
    // Should have table lock from caller so safe to do this after, avoids
    // having to repopulate data on error
    removeChunks(table_id);
    dataMgr_->getGlobalFileMgr()->setFileMgrParams(db_id, table_id, file_mgr_params);
    Executor::invalidateCardinalityCacheForTable({db_id, getLogicalTableId(table_id)});
    markTableStatisticsDirty(table_id);
  }
}

void Catalog::alterPhysicalTableMetadata(
    const TableDescriptor* td,
    const TableDescriptorUpdateParams& table_update_params) {
  // Only called from parent alterTableParamMetadata, expect already to have catalog and
  // sqlite write locks

  // Sqlite transaction should have already been begun in parent alterTableCatalogMetadata

  TableDescriptor* mutable_td = getMutableMetadataForTableUnlocked(td->tableId);
  CHECK(mutable_td);
  if (td->maxRollbackEpochs != table_update_params.max_rollback_epochs) {
    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_tables SET max_rollback_epochs = ? WHERE tableid = ?",
        std::vector<std::string>{std::to_string(table_update_params.max_rollback_epochs),
                                 std::to_string(td->tableId)});
    mutable_td->maxRollbackEpochs = table_update_params.max_rollback_epochs;
  }

  if (td->maxRows != table_update_params.max_rows) {
    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_tables SET max_rows = ? WHERE tableid = ?",
        std::vector<std::string>{std::to_string(table_update_params.max_rows),
                                 std::to_string(td->tableId)});
    mutable_td->maxRows = table_update_params.max_rows;
  }
}

void Catalog::alterTableMetadata(const TableDescriptor* td,
                                 const TableDescriptorUpdateParams& table_update_params) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    const auto physical_table_it = logicalToPhysicalTableMapById_.find(td->tableId);
    if (physical_table_it != logicalToPhysicalTableMapById_.end()) {
      const auto physical_tables = physical_table_it->second;
      CHECK(!physical_tables.empty());
      for (size_t i = 0; i < physical_tables.size(); i++) {
        int32_t physical_tb_id = physical_tables[i];
        const TableDescriptor* phys_td = getMetadataForTable(physical_tb_id, false);
        CHECK(phys_td);
        alterPhysicalTableMetadata(phys_td, table_update_params);
      }
    }
    alterPhysicalTableMetadata(td, table_update_params);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    LOG(FATAL) << "Table '" << td->tableName << "' catalog update failed";
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::validateStorageForRollback(const TableDescriptor* td) const {
  if (td->storageCompression == "gdeflate") {
    throw std::runtime_error("Native GDeflate storage requires zero rollback epochs.");
  }
  if (td->storageMetadata == TableMetadataPolicy::SidecarOnly) {
    throw std::runtime_error("SIDECAR_ONLY metadata requires zero rollback epochs.");
  }
  if (td->isView || !td->storageType.empty() ||
      td->persistenceLevel != Data_Namespace::MemoryLevel::DISK_LEVEL) {
    return;
  }
  // ALTER changes only future writes. Earlier chunks may still use GDeflate or
  // sidecar-only metadata. Inspect all zero-retention tables before changing any;
  // positive-to-positive changes need no chunk scan.
  for (const auto* physical : getPhysicalTablesDescriptors(td, false)) {
    if (physical->maxRollbackEpochs == 0) {
      dataMgr_->getGlobalFileMgr()->validateTableStorageForRollback(
          currentDB_.dbId, physical->tableId, physical->maxRollbackEpochs);
    }
  }
}

void Catalog::setTableKeyMetainfo(const int32_t table_id,
                                  const std::string& key_metainfo) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    auto update = [&](const int32_t update_table_id) {
      sqliteConnector_.query_with_text_params(
          "UPDATE mapd_tables SET key_metainfo = ? WHERE tableid = ?",
          std::vector<std::string>{key_metainfo, std::to_string(update_table_id)});
      TableDescriptor* mutable_td = getMutableMetadataForTableUnlocked(update_table_id);
      CHECK(mutable_td);
      mutable_td->keyMetainfo = key_metainfo;
    };
    update(table_id);
    const auto physical_table_it = logicalToPhysicalTableMapById_.find(table_id);
    if (physical_table_it != logicalToPhysicalTableMapById_.end()) {
      for (const auto physical_tb_id : physical_table_it->second) {
        update(physical_tb_id);
      }
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    LOG(FATAL) << "Table id " << table_id << " key_metainfo update failed";
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::setMaxRollbackEpochs(const int32_t table_id,
                                   const int32_t max_rollback_epochs) {
  // Must be called from AlterTableParamStmt or other method that takes executor and
  // TableSchema locks
  if (max_rollback_epochs <= -1) {
    throw std::runtime_error("Cannot set max_rollback_epochs < 0.");
  }
  const auto td = getMetadataForTable(
      table_id, false);  // Deep copy as there will be gap between read and write locks
  CHECK(td);             // Existence should have already been checked in
                         // ParserNode::AlterTableParmStmt
  TableDescriptorUpdateParams table_update_params(td);
  table_update_params.max_rollback_epochs = max_rollback_epochs;
  if (table_update_params == td) {  // Operator is overloaded to test for equality
    LOG(INFO) << "Setting max_rollback_epochs for table " << table_id
              << " to existing value, skipping operation";
    return;
  }
  if (max_rollback_epochs != 0) {
    validateStorageForRollback(td);
  }
  Executor::clearExternalCaches(true, td, getDatabaseId());
  File_Namespace::FileMgrParams file_mgr_params;
  file_mgr_params.epoch = -1;  // Use existing epoch
  file_mgr_params.max_rollback_epochs = max_rollback_epochs;
  setTableFileMgrParams(table_id, file_mgr_params);
  alterTableMetadata(td, table_update_params);
}

void Catalog::clearTableStoragePolicies(int32_t table_id) const {
  auto* gfm = dataMgr_->getGlobalFileMgr();
  gfm->setTableStorageCompression(currentDB_.dbId, table_id, "none");
  gfm->setTableMetadataPolicy(currentDB_.dbId, table_id, TableMetadataPolicy::Pages);
}

void Catalog::publishTableStoragePolicies(const TableDescriptor& td) const {
  // Metadata-only catalog migrations have no storage manager. Read-only servers do:
  // register their persisted policies without requiring either writer to be enabled.
  if (dataMgr_ && td.supportsStorageCompression()) {
    auto* gfm = dataMgr_->getGlobalFileMgr();
    gfm->setTableMetadataPolicy(currentDB_.dbId, td.tableId, td.storageMetadata);
    gfm->setTableStorageCompression(currentDB_.dbId, td.tableId, td.storageCompression);
  }
}

void Catalog::setStorageCompression(int32_t table_id, const std::string& codec) {
  // The caller holds the table schema write lock, excluding writers during publication.
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  auto* td = getMutableMetadataForTableUnlocked(table_id);
  if (!td) {
    throw std::runtime_error("Table not found: " + std::to_string(table_id));
  }
  if (!td->supportsStorageCompression()) {
    throw std::runtime_error(
        "STORAGE_COMPRESSION requires an unsharded persistent native user table.");
  }
  auto policy = File_Namespace::table_storage_compression_config(codec).codec;
  if (policy == "gdeflate") {
    require_gdeflate_metadata(td->storageMetadata, td->maxRollbackEpochs);
    td->validateStorageMetadataPolicy(td->storageMetadata);
  }
  if (policy == td->storageCompression) {
    return;
  }
  auto* gfm = dataMgr_->getGlobalFileMgr();
  gfm->setTableStorageCompression(currentDB_.dbId, table_id, policy);
  try {
    // One autocommit statement: on failure both the descriptor and disk keep the old
    // policy. Restore the writer policy before releasing the schema lock.
    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_tables SET storage_compression = ? WHERE tableid = ?",
        {policy, std::to_string(table_id)});
  } catch (...) {
    gfm->setTableStorageCompression(currentDB_.dbId, table_id, td->storageCompression);
    throw;
  }
  td->storageCompression.swap(policy);
}

void Catalog::setStorageMetadata(int32_t table_id, TableMetadataPolicy policy) {
  // The caller holds the table schema write lock throughout publication.
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  auto* td = getMutableMetadataForTableUnlocked(table_id);
  if (!td) {
    throw std::runtime_error("Table not found: " + std::to_string(table_id));
  }
  td->validateStorageMetadataPolicy(policy);
  if (policy == td->storageMetadata) {
    return;
  }
  auto* gfm = dataMgr_->getGlobalFileMgr();
  gfm->setTableMetadataPolicy(currentDB_.dbId, table_id, policy);
  try {
    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_tables SET storage_metadata = ? WHERE tableid = ?",
        {File_Namespace::table_metadata_policy_name(policy), std::to_string(table_id)});
  } catch (...) {
    gfm->setTableMetadataPolicy(currentDB_.dbId, table_id, td->storageMetadata);
    throw;
  }
  td->storageMetadata = policy;
}

void Catalog::setMaxRows(const int32_t table_id, const int64_t max_rows) {
  if (max_rows < 0) {
    throw std::runtime_error("Max rows cannot be a negative number.");
  }
  const auto td = getMetadataForTable(table_id);
  CHECK(td);
  TableDescriptorUpdateParams table_update_params(td);
  table_update_params.max_rows = max_rows;
  if (table_update_params == td) {
    LOG(INFO) << "Max rows value of " << max_rows
              << " is the same as the existing value. Skipping update.";
    return;
  }
  alterTableMetadata(td, table_update_params);
  CHECK(td->fragmenter);
  td->fragmenter->dropFragmentsToSize(max_rows);
}

// For testing purposes only
void Catalog::setUncappedTableEpoch(const std::string& table_name) {
  const auto locked_td =
      lockmgr::TableSchemaLockContainer<lockmgr::WriteLock>::acquireTableDescriptor(
          *this, table_name, false);
  const auto* td = locked_td();
  CHECK(td);
  validateStorageForRollback(td);

  Executor::clearExternalCaches(true, td, getDatabaseId());

  TableDescriptorUpdateParams table_update_params(td);
  table_update_params.max_rollback_epochs = -1;

  alterTableMetadata(td, table_update_params);
  File_Namespace::FileMgrParams file_mgr_params;
  file_mgr_params.max_rollback_epochs = -1;
  setTableFileMgrParams(td->tableId, file_mgr_params);
}

void Catalog::setTableFileMgrParams(
    const int table_id,
    const File_Namespace::FileMgrParams& file_mgr_params) {
  // Expects parent to have write lock
  const auto td = getMetadataForTable(table_id, false);
  const auto db_id = this->getDatabaseId();
  if (!td) {
    std::stringstream table_not_found_error_message;
    table_not_found_error_message << "Table (" << db_id << "," << table_id
                                  << ") not found";
    throw std::runtime_error(table_not_found_error_message.str());
  }
  if (td->persistenceLevel != Data_Namespace::MemoryLevel::DISK_LEVEL) {
    std::stringstream is_temp_table_error_message;
    is_temp_table_error_message << "Cannot set storage params on temporary table";
    throw std::runtime_error(is_temp_table_error_message.str());
  }

  const auto physical_tables = getPhysicalTablesDescriptors(td, false);
  CHECK(!physical_tables.empty());
  for (const auto table : physical_tables) {
    auto table_id = table->tableId;
    removeChunks(table_id);
    dataMgr_->getGlobalFileMgr()->setFileMgrParams(db_id, table_id, file_mgr_params);
  }
}

std::vector<TableEpochInfo> Catalog::getTableEpochs(const int32_t db_id,
                                                    const int32_t table_id) const {
  cat_read_lock read_lock(this);
  std::vector<TableEpochInfo> table_epochs;
  const auto physical_table_it = logicalToPhysicalTableMapById_.find(table_id);
  if (physical_table_it != logicalToPhysicalTableMapById_.end()) {
    const auto physical_tables = physical_table_it->second;
    CHECK(!physical_tables.empty());

    for (const auto physical_tb_id : physical_tables) {
      const auto phys_td = getMutableMetadataForTableUnlocked(physical_tb_id);
      CHECK(phys_td);

      auto table_id = phys_td->tableId;
      auto epoch = dataMgr_->getTableEpoch(db_id, phys_td->tableId);
      table_epochs.emplace_back(table_id, epoch);
      LOG(INFO) << "Got sharded table epoch for db id: " << db_id
                << ", table id:  " << table_id << ", epoch: " << epoch;
    }
  } else {
    auto epoch = dataMgr_->getTableEpoch(db_id, table_id);
    LOG(INFO) << "Got table epoch for db id: " << db_id << ", table id:  " << table_id
              << ", epoch: " << epoch;
    table_epochs.emplace_back(table_id, epoch);
  }
  return table_epochs;
}

void Catalog::setTableEpochs(const int32_t db_id,
                             const std::vector<TableEpochInfo>& table_epochs) const {
  const auto td = getMetadataForTable(table_epochs[0].table_id, false);
  CHECK(td);
  File_Namespace::FileMgrParams file_mgr_params;
  file_mgr_params.max_rollback_epochs = td->maxRollbackEpochs;

  for (const auto& table_epoch_info : table_epochs) {
    removeChunks(table_epoch_info.table_id);
    file_mgr_params.epoch = table_epoch_info.table_epoch;
    dataMgr_->getGlobalFileMgr()->setFileMgrParams(
        db_id, table_epoch_info.table_id, file_mgr_params);
    Executor::invalidateCardinalityCacheForTable(
        {db_id, getLogicalTableId(table_epoch_info.table_id)});
    // Keep successful shard resets dirty even if a later epoch is rejected.
    markTableStatisticsDirty(table_epoch_info.table_id);
    LOG(INFO) << "Set table epoch for db id: " << db_id
              << ", table id: " << table_epoch_info.table_id
              << ", back to epoch: " << table_epoch_info.table_epoch;
  }
}

namespace {
std::string table_epochs_to_string(const std::vector<TableEpochInfo>& table_epochs) {
  std::string table_epochs_str{"["};
  bool first_entry{true};
  for (const auto& table_epoch : table_epochs) {
    if (first_entry) {
      first_entry = false;
    } else {
      table_epochs_str += ", ";
    }
    table_epochs_str += "(table_id: " + std::to_string(table_epoch.table_id) +
                        ", epoch: " + std::to_string(table_epoch.table_epoch) + ")";
  }
  table_epochs_str += "]";
  return table_epochs_str;
}
}  // namespace

void Catalog::setTableEpochsLogExceptions(
    const int32_t db_id,
    const std::vector<TableEpochInfo>& table_epochs) const {
  try {
    setTableEpochs(db_id, table_epochs);
  } catch (std::exception& e) {
    LOG(ERROR) << "An error occurred when attempting to set table epochs. DB id: "
               << db_id << ", Table epochs: " << table_epochs_to_string(table_epochs)
               << ", Error: " << e.what();
  }
}

const ColumnDescriptor* Catalog::getDeletedColumn(const TableDescriptor* td) const {
  cat_read_lock read_lock(this);
  const auto it = deletedColumnPerTable_.find(td);
  return it != deletedColumnPerTable_.end() ? it->second : nullptr;
}

const bool Catalog::checkMetadataForDeletedRecs(const TableDescriptor* td,
                                                int delete_column_id) const {
  // check if there are rows deleted by examining the deletedColumn metadata
  CHECK(td);
  auto fragmenter = td->fragmenter;
  if (fragmenter) {
    return fragmenter->hasDeletedRows(delete_column_id);
  } else {
    return false;
  }
}

const ColumnDescriptor* Catalog::getDeletedColumnIfRowsDeleted(
    const TableDescriptor* td) const {
  std::vector<const TableDescriptor*> tds;
  const ColumnDescriptor* cd;
  {
    cat_read_lock read_lock(this);

    const auto it = deletedColumnPerTable_.find(td);
    // if not a table that supports delete return nullptr,  nothing more to do
    if (it == deletedColumnPerTable_.end()) {
      return nullptr;
    }
    cd = it->second;
    tds = getPhysicalTablesDescriptors(td, false);
  }
  // individual tables are still protected by higher level locks
  for (auto tdd : tds) {
    if (checkMetadataForDeletedRecs(tdd, cd->columnId)) {
      return cd;
    }
  }
  // no deletes so far recorded in metadata
  return nullptr;
}

void Catalog::setDeletedColumn(const TableDescriptor* td, const ColumnDescriptor* cd) {
  cat_write_lock write_lock(this);
  setDeletedColumnUnlocked(td, cd);
}

void Catalog::setDeletedColumnUnlocked(const TableDescriptor* td,
                                       const ColumnDescriptor* cd) {
  const auto it_ok = deletedColumnPerTable_.emplace(td, cd);
  CHECK(it_ok.second);
}

namespace {

const ColumnDescriptor* get_foreign_col(
    const Catalog& cat,
    const Parser::SharedDictionaryDef& shared_dict_def) {
  const auto& table_name = shared_dict_def.get_foreign_table();
  const auto td = cat.getMetadataForTable(table_name, false);
  CHECK(td);
  const auto& foreign_col_name = shared_dict_def.get_foreign_column();
  return cat.getMetadataForColumn(td->tableId, foreign_col_name);
}

void copy_shared_dictionary_type(SQLTypeInfo& target, const SQLTypeInfo& source) {
  const bool scalar_text =
      target.is_dict_encoded_string() && source.is_dict_encoded_string();
  const bool notnull = target.get_notnull();
  target = source;
  if (scalar_text) {
    // Sharing a dictionary does not share the source column's NULL constraint.
    target.set_notnull(notnull);
  }
}

}  // namespace

void Catalog::addReferenceToForeignDict(ColumnDescriptor& referencing_column,
                                        Parser::SharedDictionaryDef shared_dict_def,
                                        const bool persist_reference) {
  cat_write_lock write_lock(this);
  const auto foreign_ref_col = get_foreign_col(*this, shared_dict_def);
  CHECK(foreign_ref_col);
  copy_shared_dictionary_type(referencing_column.columnType, foreign_ref_col->columnType);
  const int dict_id = referencing_column.columnType.get_comp_param();
  const DictRef dict_ref(currentDB_.dbId, dict_id);
  const auto dictIt = dictDescriptorMapByRef_.find(dict_ref);
  CHECK(dictIt != dictDescriptorMapByRef_.end());
  const auto& dd = dictIt->second;
  CHECK_GE(dd->refcount, 1);
  ++dd->refcount;
  if (persist_reference) {
    cat_sqlite_lock sqlite_lock(this);
    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_dictionaries SET refcount = refcount + 1 WHERE dictid = ?",
        {std::to_string(dict_id)});
  }
}

bool Catalog::setColumnSharedDictionary(
    ColumnDescriptor& cd,
    std::list<ColumnDescriptor>& cdd,
    std::list<DictDescriptor>& dds,
    const TableDescriptor td,
    const std::vector<Parser::SharedDictionaryDef>& shared_dict_defs) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  if (shared_dict_defs.empty()) {
    return false;
  }
  for (const auto& shared_dict_def : shared_dict_defs) {
    // check if the current column is a referencing column
    const auto& column = shared_dict_def.get_column();
    if (cd.columnName == column) {
      if (!shared_dict_def.get_foreign_table().compare(td.tableName)) {
        // Dictionaries are being shared in table to be created
        const auto& ref_column = shared_dict_def.get_foreign_column();
        auto colIt =
            std::find_if(cdd.begin(), cdd.end(), [ref_column](const ColumnDescriptor it) {
              return !ref_column.compare(it.columnName);
            });
        CHECK(colIt != cdd.end());
        copy_shared_dictionary_type(cd.columnType, colIt->columnType);

        const int dict_id = colIt->columnType.get_comp_param();
        CHECK_GE(dict_id, 1);
        auto dictIt = std::find_if(
            dds.begin(), dds.end(), [this, dict_id](const DictDescriptor it) {
              return it.dictRef.dbId == this->currentDB_.dbId &&
                     it.dictRef.dictId == dict_id;
            });
        if (dictIt != dds.end()) {
          // There exists dictionary definition of a dictionary column
          CHECK_GE(dictIt->refcount, 1);
          ++dictIt->refcount;
          if (!table_is_temporary(&td)) {
            // Persist reference count
            sqliteConnector_.query_with_text_params(
                "UPDATE mapd_dictionaries SET refcount = refcount + 1 WHERE dictid = ?",
                {std::to_string(dict_id)});
          }
        } else {
          // The dictionary is referencing a column which is referencing a column in
          // diffrent table
          auto root_dict_def = compress_reference_path(shared_dict_def, shared_dict_defs);
          addReferenceToForeignDict(cd, root_dict_def, !table_is_temporary(&td));
        }
      } else {
        const auto& foreign_table_name = shared_dict_def.get_foreign_table();
        const auto foreign_td = getMetadataForTable(foreign_table_name, false);
        if (table_is_temporary(foreign_td)) {
          if (!table_is_temporary(&td)) {
            throw std::runtime_error(
                "Only temporary tables can share dictionaries with other temporary "
                "tables.");
          }
          addReferenceToForeignDict(cd, shared_dict_def, false);
        } else {
          addReferenceToForeignDict(cd, shared_dict_def, !table_is_temporary(&td));
        }
      }
      return true;
    }
  }
  return false;
}

void Catalog::setColumnDictionary(ColumnDescriptor& cd,
                                  std::list<DictDescriptor>& dds,
                                  const TableDescriptor& td,
                                  bool is_logical_table,
                                  bool use_temp_dictionary) {
  cat_write_lock write_lock(this);

  std::string dictName{"Initial_key"};
  int dictId{0};
  std::string folderPath;
  if (is_logical_table) {
    cat_sqlite_lock sqlite_lock(this);

    sqliteConnector_.query_with_text_params(
        "INSERT INTO mapd_dictionaries (name, nbits, is_shared, refcount) VALUES (?, ?, "
        "?, 1)",
        std::vector<std::string>{
            dictName, std::to_string(cd.columnType.get_comp_param()), "0"});
    sqliteConnector_.query_with_text_param(
        "SELECT dictid FROM mapd_dictionaries WHERE name = ?", dictName);
    dictId = sqliteConnector_.getData<int>(0, 0);
    dictName = td.tableName + "_" + cd.columnName + "_dict" + std::to_string(dictId);
    sqliteConnector_.query_with_text_param(
        "UPDATE mapd_dictionaries SET name = ? WHERE name = 'Initial_key'", dictName);
    folderPath = g_base_path + "/" + shared::kDataDirectoryName + "/DB_" +
                 std::to_string(currentDB_.dbId) + "_DICT_" + std::to_string(dictId);
  }
  DictDescriptor dd(currentDB_.dbId,
                    dictId,
                    dictName,
                    cd.columnType.get_comp_param(),
                    false,
                    1,
                    folderPath,
                    use_temp_dictionary);
  dds.push_back(dd);
  if (!cd.columnType.is_array()) {
    cd.columnType.set_size(cd.columnType.get_comp_param() / 8);
  }
  cd.columnType.set_comp_param(dictId);
  set_dict_key(cd);
}

void Catalog::createShardedTable(
    TableDescriptor& td,
    const list<ColumnDescriptor>& cols,
    const std::vector<Parser::SharedDictionaryDef>& shared_dict_defs) {
  /* create logical table */
  TableDescriptor* tdl = &td;
  createTable(*tdl, cols, shared_dict_defs, true);  // create logical table
  int32_t logical_tb_id = tdl->tableId;
  std::string logical_table_name = tdl->tableName;

  /* create physical tables and link them to the logical table */
  std::vector<int32_t> physicalTables;
  for (int32_t i = 1; i <= td.nShards; i++) {
    TableDescriptor* tdp = &td;
    tdp->tableName = generatePhysicalTableName(logical_table_name, i);
    tdp->shard = i - 1;
    createTable(*tdp, cols, shared_dict_defs, false);  // create physical table
    int32_t physical_tb_id = tdp->tableId;

    /* add physical table to the vector of physical tables */
    physicalTables.push_back(physical_tb_id);
  }

  if (!physicalTables.empty()) {
    cat_write_lock write_lock(this);
    /* add logical to physical tables correspondence to the map */
    const auto it_ok =
        logicalToPhysicalTableMapById_.emplace(logical_tb_id, physicalTables);
    CHECK(it_ok.second);
    /* update sqlite mapd_logical_to_physical in sqlite database */
    if (!table_is_temporary(&td)) {
      updateLogicalToPhysicalTableMap(logical_tb_id);
    }
  }
}

void Catalog::truncateTable(const TableDescriptor* td) {
  // truncate all corresponding physical tables
  const auto physical_tables = getPhysicalTablesDescriptors(td);
  for (const auto table : physical_tables) {
    doTruncateTable(table);
    markTableStatisticsDirty(table->tableId);
  }
}

void Catalog::doTruncateTable(const TableDescriptor* td) {
  // must destroy fragmenter before deleteChunks is called.
  removeFragmenterForTable(td->tableId);

  const int tableId = td->tableId;
  ChunkKey chunkKeyPrefix = {currentDB_.dbId, tableId};
  // assuming deleteChunksWithPrefix is atomic
  dataMgr_->deleteChunksWithPrefix(chunkKeyPrefix, MemoryLevel::CPU_LEVEL);
  dataMgr_->deleteChunksWithPrefix(chunkKeyPrefix, MemoryLevel::GPU_LEVEL);

  dataMgr_->removeTableRelatedDS(currentDB_.dbId, tableId);
  // Truncate destroys the old physical store, not the table's future-write policy.
  publishTableStoragePolicies(*td);

  cat_write_lock write_lock(this);
  // clean up any dictionaries
  // delete all column descriptors for the table
  for (const auto& columnDescriptor : columnDescriptorMapById_) {
    auto cd = columnDescriptor.second;
    if (cd->tableId != td->tableId) {
      continue;
    }
    const int dict_id = cd->columnType.get_comp_param();
    // Dummy dictionaries created for a shard of a logical table have the id set to zero.
    if (cd->columnType.get_compression() == kENCODING_DICT && dict_id) {
      const DictRef dict_ref(currentDB_.dbId, dict_id);
      const auto dictIt = dictDescriptorMapByRef_.find(dict_ref);
      CHECK(dictIt != dictDescriptorMapByRef_.end());
      const auto& dd = dictIt->second;
      CHECK_GE(dd->refcount, 1);
      // if this is the only table using this dict reset the dict
      if (dd->refcount == 1) {
        // close the dictionary
        dd->stringDict.reset();
        File_Namespace::renameForDelete(dd->dictFolderPath);
        if (!dd->dictIsTemp) {
          boost::filesystem::create_directory(dd->dictFolderPath);
        }
      }

      DictDescriptor* new_dd = new DictDescriptor(dd->dictRef,
                                                  dd->dictName,
                                                  dd->dictNBits,
                                                  dd->dictIsShared,
                                                  dd->refcount,
                                                  dd->dictFolderPath,
                                                  dd->dictIsTemp);
      dictDescriptorMapByRef_.erase(dictIt);
      // now create new Dict -- need to figure out what to do here for temp tables
      dictDescriptorMapByRef_[new_dd->dictRef].reset(new_dd);
      getMetadataForDict(new_dd->dictRef.dictId);
    }
  }
}

// NOTE(Misiu): Only used by --multi-instance clusters.
void Catalog::refreshDictionaryCachesForTableUnlocked(const TableDescriptor& td) {
  for (auto col_id = 0; col_id < td.nColumns; ++col_id) {
    if (auto it = columnDescriptorMapById_.find({td.tableId, col_id});
        it != columnDescriptorMapById_.end()) {
      auto cd = it->second;
      auto dict_id = cd->columnType.get_comp_param();
      if (cd->columnType.get_compression() == kENCODING_DICT && dict_id) {
        DictRef dict_ref(currentDB_.dbId, dict_id);
        if (auto dict_it = dictDescriptorMapByRef_.find(dict_ref);
            dict_it != dictDescriptorMapByRef_.end()) {
          // getMetadataForDict() will only reload if the stringDict is null.
          std::lock_guard dict_lock(*dict_it->second->string_dict_mutex);
          dict_it->second->stringDict.reset();
        }
        getMetadataForDict(dict_id, true);
      }
    }
  }
}

// NOTE(sy): Only used by --multi-instance clusters.
void Catalog::invalidateCachesForTable(const int table_id) {
  // When called, exactly one thread has a LockMgr data or insert lock for the table.
  ChunkKey const table_key{getDatabaseId(), table_id};
  std::shared_ptr<std::mutex> fragmenter_mutex;
  {
    cat_read_lock read_lock(this);
    auto td = getMutableMetadataForTableUnlocked(table_id);
    CHECK(td);
    fragmenter_mutex = td->mutex_;
  }

  // The table lock spans the reload. Invalidate by the fragmenter's physical key
  // before taking its mutex: dropping cached owners can call back into storage.
  Executor::clearExternalCachesForTable(false, {getDatabaseId(), table_id}, table_key);

  // Keep metadata readers from repopulating the fragmenter from the old file manager.
  // Storage calls back into the catalog, so do not hold the catalog lock across I/O.
  std::unique_lock fragmenter_lock(*fragmenter_mutex);
  bool is_foreign;
  bool refresh_statistics;
  {
    cat_read_lock read_lock(this);
    auto td = getMutableMetadataForTableUnlocked(table_id);
    CHECK(td);
    CHECK(td->mutex_ == fragmenter_mutex);
    refreshDictionaryCachesForTableUnlocked(*td);
    is_foreign = dynamic_cast<foreign_storage::ForeignTable*>(td) != nullptr;
    refresh_statistics = !td->isView && !td->isForeignTable();
    td->fragmenter.reset();
  }
  getDataMgr().deleteChunksWithPrefix(table_key, MemoryLevel::GPU_LEVEL);
  getDataMgr().deleteChunksWithPrefix(table_key, MemoryLevel::CPU_LEVEL);
  getDataMgr().getGlobalFileMgr()->closeFileMgr(table_key[CHUNK_KEY_DB_IDX],
                                                table_key[CHUNK_KEY_TABLE_IDX]);
  if (is_foreign) {
    dataMgr_->getPersistentStorageMgr()->getForeignStorageMgr()->refreshTable(table_key,
                                                                              true);
  } else {
    dataMgr_->removeMutableTableDiskCacheData(currentDB_.dbId, table_id);
  }
  fragmenter_lock.unlock();
  CHECK(getMetadataForTable(table_id, true));
  if (refresh_statistics) {
    markTableStatisticsDirty(table_id);
  }
}

void Catalog::removeFragmenterForTable(const int table_id) const {
  cat_write_lock write_lock(this);
  auto td = getMetadataForTable(table_id, false);
  if (td->fragmenter != nullptr) {
    auto tableDescIt = tableDescriptorMapById_.find(table_id);
    CHECK(tableDescIt != tableDescriptorMapById_.end());
    tableDescIt->second->fragmenter = nullptr;
    CHECK(td->fragmenter == nullptr);
  }
}

File_Namespace::StorageRewriteStats Catalog::rewriteTableStorage(
    const int table_id,
    const File_Namespace::NativeStorageCompressionConfig& config) const {
  // The caller's schema write lock keeps td and its retention policy stable.
  cat_read_lock lock(this);
  auto td = getMutableMetadataForTableUnlocked(table_id);
  CHECK(td);
  lock.unlock();
  if (td->isView || td->isForeignTable() || td->isTemporaryTable() || td->nShards ||
      td->shard >= 0) {
    throw std::runtime_error(
        "STORAGE_COMPRESSION requires an unsharded persistent native table.");
  }
  if (config.enabled && boost::iequals(config.codec, "gdeflate")) {
    require_gdeflate_metadata(td->storageMetadata, td->maxRollbackEpochs);
    td->validateStorageMetadataPolicy(td->storageMetadata);
  }
  const auto db_id = getDatabaseId();
  const ChunkKey prefix{db_id, table_id};
  auto* file_mgr = dataMgr_->getGlobalFileMgr();
  file_mgr->prepareTableStorageRewrite(db_id, table_id, td->maxRollbackEpochs);
  Executor::clearExternalCachesForTable(true, {db_id, table_id}, prefix);

  // getTotalNumRows and cold metadata lookup can both instantiate a fragmenter
  // and replace its file manager. Do not acquire catalog or DataMgr buffer
  // locks while holding this mutex; use only the native storage operations.
  std::lock_guard<std::mutex> table_lock(*td->mutex_);
  try {
    const auto stats = file_mgr->rewriteStoragePayloadsWithPrefix(prefix, config);
    file_mgr->checkpoint(db_id, table_id);
    return stats;
  } catch (...) {
    // Drop staged pages, not the published epoch. A checkpoint may already
    // have published the complete new representation; zero-retention tables
    // cannot be rewound to an older version.
    td->fragmenter.reset();
    file_mgr->closeFileMgr(db_id, table_id);
    throw;
  }
}

void Catalog::rewriteTableStorageMetadata(int32_t table_id) const {
  // The caller holds the table schema write lock, as for a payload rewrite.
  cat_read_lock lock(this);
  auto* td = getMutableMetadataForTableUnlocked(table_id);
  CHECK(td);
  lock.unlock();
  if (g_multi_instance) {
    throw std::runtime_error(
        "Storage metadata maintenance is not supported in multi-instance mode.");
  }
  td->validateStorageMetadataPolicy(td->storageMetadata);
  const auto db_id = getDatabaseId();
  const ChunkKey prefix{db_id, table_id};
  auto* file_mgr = dataMgr_->getGlobalFileMgr();
  file_mgr->prepareTableStorageRewrite(db_id, table_id, td->maxRollbackEpochs);
  Executor::clearExternalCachesForTable(true, {db_id, table_id}, prefix);
  std::lock_guard<std::mutex> table_lock(*td->mutex_);
  try {
    file_mgr->rewriteTableMetadata(db_id, table_id);
  } catch (const File_Namespace::TableMetadataRewriteError&) {
    // Only a failure after physical conversion started requires reopening at
    // the published epoch. A preflight rejection preserves the live manager.
    td->fragmenter.reset();
    file_mgr->closeFileMgr(db_id, table_id);
    throw;
  }
}

namespace {

std::string constraint_column_list_to_string(const std::vector<std::string>& columns) {
  return boost::algorithm::join(columns, ", ");
}

void validate_constraint_column(const std::string& table_name,
                                const ColumnDescriptor& cd) {
  if (cd.isSystemCol || cd.isVirtualCol) {
    throw std::runtime_error("Column " + cd.columnName +
                             " cannot be used in a table constraint.");
  }
  if (cd.columnType.is_array() || cd.columnType.is_geometry()) {
    throw std::runtime_error("Column " + table_name + "." + cd.columnName + " has type " +
                             cd.columnType.toString() +
                             ", which is not supported in a table constraint.");
  }
}

std::vector<std::string> normalize_constraint_columns(
    const Catalog& catalog,
    const TableDescriptor* td,
    const std::vector<std::string>& column_names) {
  if (column_names.empty()) {
    throw std::runtime_error("Table constraint must reference at least one column.");
  }

  std::unordered_set<std::string> normalized_column_names;
  std::vector<std::string> result;
  result.reserve(column_names.size());
  for (const auto& column_name : column_names) {
    const auto cd = catalog.getMetadataForColumn(td->tableId, column_name);
    if (!cd) {
      throw std::runtime_error("Column " + column_name + " does not exist for table " +
                               td->tableName + ".");
    }
    validate_constraint_column(td->tableName, *cd);
    const auto normalized_name = boost::to_upper_copy<std::string>(cd->columnName);
    if (!normalized_column_names.insert(normalized_name).second) {
      throw std::runtime_error("Column " + cd->columnName +
                               " appears more than once in a table constraint.");
    }
    result.emplace_back(cd->columnName);
  }
  return result;
}

std::vector<std::string> normalize_constraint_columns(
    const std::string& table_name,
    const std::list<ColumnDescriptor>& columns,
    const std::vector<std::string>& column_names) {
  if (column_names.empty()) {
    throw std::runtime_error("Table constraint must reference at least one column.");
  }

  std::unordered_set<std::string> normalized_column_names;
  std::vector<std::string> result;
  result.reserve(column_names.size());
  for (const auto& column_name : column_names) {
    const auto column_it =
        std::find_if(columns.begin(), columns.end(), [&column_name](const auto& cd) {
          return boost::iequals(cd.columnName, column_name);
        });
    if (column_it == columns.end()) {
      throw std::runtime_error("Column " + column_name + " does not exist for table " +
                               table_name + ".");
    }
    validate_constraint_column(table_name, *column_it);
    const auto normalized_name = boost::to_upper_copy<std::string>(column_it->columnName);
    if (!normalized_column_names.insert(normalized_name).second) {
      throw std::runtime_error("Column " + column_it->columnName +
                               " appears more than once in a table constraint.");
    }
    result.emplace_back(column_it->columnName);
  }
  return result;
}

std::optional<std::vector<int32_t>> get_column_ordinals_for_table(
    const Catalog& catalog,
    const TableDescriptor* td,
    const std::vector<std::string>& column_names) {
  std::unordered_map<std::string, int32_t> column_ordinals;
  const auto deleted_cd = catalog.getDeletedColumn(td);
  int32_t ordinal = 0;
  for (const auto cd :
       catalog.getAllColumnMetadataForTable(td->tableId, true, true, false)) {
    if (cd == deleted_cd) {
      continue;
    }
    column_ordinals.emplace(boost::to_upper_copy<std::string>(cd->columnName), ordinal++);
  }

  std::vector<int32_t> ordinals;
  ordinals.reserve(column_names.size());
  for (const auto& column_name : column_names) {
    const auto it = column_ordinals.find(boost::to_upper_copy<std::string>(column_name));
    if (it == column_ordinals.end()) {
      return std::nullopt;
    }
    ordinals.emplace_back(it->second);
  }
  return ordinals;
}

std::vector<SQLTypeInfo> get_column_types_for_table(
    const Catalog& catalog,
    const TableDescriptor* td,
    const std::vector<std::string>& column_names) {
  std::vector<SQLTypeInfo> types;
  types.reserve(column_names.size());
  for (const auto& column_name : column_names) {
    const auto cd = catalog.getMetadataForColumn(td->tableId, column_name);
    if (!cd) {
      throw std::runtime_error("Column " + column_name + " does not exist for table " +
                               td->tableName + ".");
    }
    types.emplace_back(cd->columnType);
  }
  return types;
}

std::vector<SQLTypeInfo> get_column_types_for_columns(
    const std::string& table_name,
    const std::list<ColumnDescriptor>& columns,
    const std::vector<std::string>& column_names) {
  std::vector<SQLTypeInfo> types;
  types.reserve(column_names.size());
  for (const auto& column_name : column_names) {
    const auto column_it =
        std::find_if(columns.begin(), columns.end(), [&column_name](const auto& cd) {
          return boost::iequals(cd.columnName, column_name);
        });
    if (column_it == columns.end()) {
      throw std::runtime_error("Column " + column_name + " does not exist for table " +
                               table_name + ".");
    }
    types.emplace_back(column_it->columnType);
  }
  return types;
}

bool foreign_key_column_types_match(const SQLTypeInfo& source,
                                    const SQLTypeInfo& referenced) {
  // Physical encodings and nullability do not change the referential value domain.
  // Precision, scale, and collection element type do.
  return source.get_type() == referenced.get_type() &&
         source.get_subtype() == referenced.get_subtype() &&
         source.get_dimension() == referenced.get_dimension() &&
         source.get_scale() == referenced.get_scale();
}

void validate_foreign_key_column_types(
    const std::string& source_table_name,
    const std::vector<std::string>& source_column_names,
    const std::vector<SQLTypeInfo>& source_types,
    const std::string& referenced_table_name,
    const std::vector<std::string>& referenced_column_names,
    const std::vector<SQLTypeInfo>& referenced_types) {
  CHECK_EQ(source_column_names.size(), source_types.size());
  CHECK_EQ(referenced_column_names.size(), referenced_types.size());
  CHECK_EQ(source_types.size(), referenced_types.size());
  for (size_t i = 0; i < source_types.size(); ++i) {
    if (!foreign_key_column_types_match(source_types[i], referenced_types[i])) {
      throw std::runtime_error("Foreign key column " + source_table_name + "." +
                               source_column_names[i] + " has type " +
                               source_types[i].toString() + ", but referenced column " +
                               referenced_table_name + "." + referenced_column_names[i] +
                               " has type " + referenced_types[i].toString() + ".");
    }
  }
}

bool foreign_keys_match(const TableConstraint& lhs, const TableConstraint& rhs) {
  const auto& lref = lhs.foreign_key_reference;
  const auto& rref = rhs.foreign_key_reference;
  // Duplicate detection runs before the referenced columns have been validated.
  if (!lref || !rref || !boost::iequals(lref->table_name, rref->table_name) ||
      lhs.column_names.size() != lref->column_names.size() ||
      rhs.column_names.size() != rref->column_names.size()) {
    return false;
  }
  const auto lpairs = boost::combine(lhs.column_names, lref->column_names);
  const auto rpairs = boost::combine(rhs.column_names, rref->column_names);
  const auto same_pair = [](const auto& l, const auto& r) {
    return boost::iequals(boost::get<0>(l), boost::get<0>(r)) &&
           boost::iequals(boost::get<1>(l), boost::get<1>(r));
  };
  return std::is_permutation(
      lpairs.begin(), lpairs.end(), rpairs.begin(), rpairs.end(), same_pair);
}

bool column_sets_match(const std::vector<std::string>& lhs,
                       const std::vector<std::string>& rhs) {
  return std::is_permutation(
      lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), [](const auto& l, const auto& r) {
        return boost::iequals(l, r);
      });
}

bool is_unique_constraint(const TableConstraint& constraint) {
  return constraint.type == TableConstraintType::PrimaryKey ||
         constraint.type == TableConstraintType::Unique;
}

bool constraint_names_match(const TableConstraint& lhs, const TableConstraint& rhs) {
  return lhs.name && rhs.name && boost::iequals(*lhs.name, *rhs.name);
}

std::vector<std::string> get_constraint_names(
    const std::vector<TableConstraint>& constraints) {
  std::vector<std::string> names;
  names.reserve(constraints.size());
  for (const auto& constraint : constraints) {
    if (constraint.name && !constraint.name->empty()) {
      names.emplace_back(*constraint.name);
    }
  }
  return names;
}

std::string generated_constraint_name(const std::string& table_name,
                                      const TableConstraint& constraint,
                                      const std::vector<std::string>& reserved_names) {
  const auto suffix = [&] {
    switch (constraint.type) {
      case TableConstraintType::PrimaryKey:
        return std::string{"pkey"};
      case TableConstraintType::Unique:
        return std::string{"key"};
      case TableConstraintType::ForeignKey:
        return std::string{"fkey"};
    }
    throw std::runtime_error("Unknown table constraint type.");
  }();
  const auto base_name = table_name + "_" +
                         boost::algorithm::join(constraint.column_names, "_") + "_" +
                         suffix;
  auto candidate = base_name;
  size_t suffix_number = 2;
  const auto name_exists = [&](const std::string& name) {
    return std::any_of(
        reserved_names.begin(), reserved_names.end(), [&](const auto& reserved_name) {
          return boost::iequals(reserved_name, name);
        });
  };
  while (name_exists(candidate)) {
    candidate = base_name + "_" + std::to_string(suffix_number++);
  }
  return candidate;
}

void validate_new_constraint_against_existing(
    const std::string& table_name,
    const std::vector<TableConstraint>& existing_constraints,
    const TableConstraint& normalized_constraint) {
  for (const auto& existing_constraint : existing_constraints) {
    if (constraint_names_match(existing_constraint, normalized_constraint)) {
      throw std::runtime_error("Constraint " + *normalized_constraint.name +
                               " already exists on table " + table_name + ".");
    }
    if (normalized_constraint.type == TableConstraintType::PrimaryKey &&
        existing_constraint.type == TableConstraintType::PrimaryKey) {
      throw std::runtime_error("Table " + table_name + " already has a primary key.");
    }
    if (existing_constraint.type != normalized_constraint.type) {
      continue;
    }
    const bool equivalent =
        normalized_constraint.type == TableConstraintType::ForeignKey
            ? foreign_keys_match(existing_constraint, normalized_constraint)
            : column_sets_match(existing_constraint.column_names,
                                normalized_constraint.column_names);
    if (equivalent) {
      throw std::runtime_error(
          "Equivalent " + table_constraint_type_to_string(normalized_constraint.type) +
          " constraint already exists on table " + table_name + ".");
    }
  }
}

bool references_unique_constraint(
    const std::vector<TableConstraint>& referenced_constraints,
    const std::vector<std::string>& reference_column_names) {
  for (const auto& referenced_constraint : referenced_constraints) {
    if (is_unique_constraint(referenced_constraint) &&
        column_sets_match(referenced_constraint.column_names, reference_column_names)) {
      return true;
    }
  }
  return false;
}

void validate_foreign_key_lifetime(const TableDescriptor* child,
                                   const TableDescriptor* parent) {
  if (table_is_temporary(parent) && !table_is_temporary(child)) {
    throw std::runtime_error("Persistent tables cannot reference temporary table " +
                             parent->tableName + ".");
  }
  if (g_multi_instance && table_is_temporary(child) && !table_is_temporary(parent)) {
    throw std::runtime_error(
        "Temporary tables cannot reference shared persistent table " + parent->tableName +
        " in multi-instance mode.");
  }
}

bool constraint_uses_source_column(const TableConstraint& constraint,
                                   const std::string& column_name) {
  return std::any_of(constraint.column_names.begin(),
                     constraint.column_names.end(),
                     [&column_name](const auto& constrained_column) {
                       return boost::iequals(constrained_column, column_name);
                     });
}

bool foreign_key_references_table(const TableConstraint& constraint,
                                  const std::string& table_name) {
  return constraint.type == TableConstraintType::ForeignKey &&
         constraint.foreign_key_reference &&
         boost::iequals(constraint.foreign_key_reference->table_name, table_name);
}

bool foreign_key_references_column(const TableConstraint& constraint,
                                   const std::string& column_name) {
  return std::any_of(constraint.foreign_key_reference->column_names.begin(),
                     constraint.foreign_key_reference->column_names.end(),
                     [&column_name](const auto& referenced_column) {
                       return boost::iequals(referenced_column, column_name);
                     });
}

void validate_table_constraint_dependencies_for_drop(const Catalog& catalog,
                                                     const TableDescriptor* td) {
  CHECK(td);
  for (const auto& [source, constraint] :
       catalog.getReferencingConstraints(td->tableId)) {
    if (source == td->tableName) {
      continue;
    }
    throw std::runtime_error("Cannot drop table " + td->tableName +
                             " because foreign key " +
                             constraint.name.value_or("<unnamed>") + " on table " +
                             source + " references it.");
  }
}

void validate_table_constraint_dependencies_for_rename(const Catalog& catalog,
                                                       const TableDescriptor* td) {
  CHECK(td);
  for (const auto& [source, constraint] :
       catalog.getReferencingConstraints(td->tableId)) {
    if (source == td->tableName) {
      throw std::runtime_error(
          "Renaming table " + td->tableName + " with self-referencing foreign key " +
          constraint.name.value_or("<unnamed>") +
          " is not supported. Drop the constraint before renaming and recreate it "
          "afterward.");
    }
    throw std::runtime_error("Cannot rename table " + td->tableName +
                             " because foreign key " +
                             constraint.name.value_or("<unnamed>") + " on table " +
                             source + " references it.");
  }
}

void validate_table_constraint_dependencies_for_column_change(
    const Catalog& catalog,
    const TableDescriptor* td,
    const ColumnDescriptor* cd,
    const std::string& operation) {
  CHECK(td);
  CHECK(cd);
  const auto reject = [&](const std::string& source, const TableConstraint& constraint) {
    throw std::runtime_error("Cannot " + operation + " column " + td->tableName + "." +
                             cd->columnName + " because constraint " +
                             constraint.name.value_or("<unnamed>") + " on table " +
                             source + " depends on it.");
  };
  for (const auto& constraint : catalog.getTableConstraints(td)) {
    if (constraint_uses_source_column(constraint, cd->columnName)) {
      reject(td->tableName, constraint);
    }
  }
  for (const auto& [source, constraint] :
       catalog.getReferencingConstraints(td->tableId)) {
    if (foreign_key_references_column(constraint, cd->columnName)) {
      reject(source, constraint);
    }
  }
}

void validate_table_constraint_dependencies_for_constraint_drop(
    const Catalog& catalog,
    const TableDescriptor* td,
    const TableConstraint& dropped_constraint) {
  if (!is_unique_constraint(dropped_constraint)) {
    return;
  }
  const auto existing_constraints = catalog.getTableConstraints(td);
  if (std::any_of(existing_constraints.begin(),
                  existing_constraints.end(),
                  [&](const auto& constraint) {
                    return is_unique_constraint(constraint) &&
                           !constraint_names_match(constraint, dropped_constraint) &&
                           column_sets_match(constraint.column_names,
                                             dropped_constraint.column_names);
                  })) {
    return;
  }
  for (const auto& [source, constraint] :
       catalog.getReferencingConstraints(td->tableId)) {
    if (column_sets_match(constraint.foreign_key_reference->column_names,
                          dropped_constraint.column_names)) {
      throw std::runtime_error("Cannot drop constraint " +
                               dropped_constraint.name.value_or("<unnamed>") +
                               " on table " + td->tableName + " because foreign key " +
                               constraint.name.value_or("<unnamed>") + " on table " +
                               source + " depends on it.");
    }
  }
}

}  // namespace

void Catalog::insertConstraintRecords(const TableDescriptor& td,
                                      const std::vector<StoredConstraint>& constraints) {
  insert_constraint_records(
      sqliteConnector_,
      td.tableId,
      table_is_temporary(&td),
      constraints,
      [&](const std::string& name) {
        const auto parent = getMutableMetadataForTableUnlocked(name);
        if (!parent || parent->shard >= 0 ||
            (table_is_temporary(parent) && !table_is_temporary(&td))) {
          throw std::runtime_error("Invalid referenced table " + name + " for " +
                                   td.tableName + ".");
        }
        return parent->tableId;
      });
}

std::vector<std::pair<std::string, TableConstraint>> Catalog::getReferencingConstraints(
    int parent_id) const {
  cat_sqlite_lock lock(this);
  sqliteConnector_.query_with_text_param(
      "SELECT owner,definition FROM mapd_constraints WHERE parent=?1 UNION ALL "
      "SELECT owner,definition FROM mapd_temp_constraints WHERE parent=?1 "
      "ORDER BY owner",
      std::to_string(parent_id));
  std::vector<std::pair<std::string, TableConstraint>> result;
  for (size_t i = 0; i < sqliteConnector_.getNumRows(); ++i) {
    const auto source = tableDescriptorMapById_.at(sqliteConnector_.getData<int>(i, 0));
    auto keys = parse_table_constraints_from_key_metainfo(
        "[" + sqliteConnector_.getData<std::string>(i, 1) + "]");
    if (keys.size() != 1 || !keys.front().foreign_key_reference) {
      throw std::runtime_error("Invalid indexed foreign key on table " +
                               source->tableName + ".");
    }
    result.emplace_back(source->tableName, std::move(keys.front()));
  }
  return result;
}

std::vector<TableConstraint> Catalog::getTableConstraints(
    const TableDescriptor* td) const {
  CHECK(td);
  cat_read_lock read_lock(this);
  try {
    return parse_table_constraints_from_key_metainfo(td->keyMetainfo);
  } catch (const std::runtime_error& e) {
    throw std::runtime_error("Invalid constraint metadata for table " + td->tableName +
                             ": " + e.what());
  }
}

std::map<std::string, std::vector<int32_t>> Catalog::getForeignKeyColumnOrdinals(
    const TableDescriptor* td) const {
  cat_read_lock read_lock(this);
  std::map<std::string, std::vector<int32_t>> ordinals;
  for (const auto& constraint : getTableConstraints(td)) {
    if (!constraint.foreign_key_reference || !constraint.name) {
      continue;
    }
    const auto& reference = *constraint.foreign_key_reference;
    const auto foreign_td = getMetadataForTable(reference.table_name, false);
    auto columns = foreign_td ? get_column_ordinals_for_table(
                                    *this, foreign_td, reference.column_names)
                              : std::nullopt;
    if (!columns) {
      {
        // Catalog readers can discover the same invalid declaration concurrently.
        std::lock_guard<std::mutex> lock(planner_fk_warning_mutex_);
        if (!warned_planner_foreign_keys_[td->tableId].insert(*constraint.name).second) {
          continue;
        }
      }
      LOG(WARNING) << "Skipping foreign key " << *constraint.name << " on table "
                   << td->tableName << " in planner statistics: "
                   << (foreign_td ? "missing referenced column in "
                                  : "missing referenced table ")
                   << reference.table_name << "("
                   << constraint_column_list_to_string(reference.column_names) << ").";
      continue;
    }
    ordinals.emplace(*constraint.name, std::move(*columns));
  }
  return ordinals;
}

void Catalog::validateColumnConstraintDependencies(const TableDescriptor* td,
                                                   const ColumnDescriptor* cd,
                                                   const std::string& operation) const {
  validate_table_constraint_dependencies_for_column_change(*this, td, cd, operation);
}

TableConstraint Catalog::normalizeTableConstraint(
    const TableDescriptor* td,
    const TableConstraint& constraint) const {
  CHECK(td);
  if (td->isView) {
    throw std::runtime_error("Table constraints cannot be added to views.");
  }

  TableConstraint normalized_constraint = constraint;
  normalized_constraint.enforced = false;
  normalized_constraint.column_names =
      normalize_constraint_columns(*this, td, constraint.column_names);
  if (normalized_constraint.type == TableConstraintType::PrimaryKey) {
    for (const auto& column : normalized_constraint.column_names) {
      if (!getMetadataForColumn(td->tableId, column)->columnType.get_notnull()) {
        throw std::runtime_error("Primary key column " + td->tableName + "." + column +
                                 " must be NOT NULL before adding a primary key.");
      }
    }
  }

  const auto existing_constraints = getTableConstraints(td);
  if (!normalized_constraint.name || normalized_constraint.name->empty()) {
    normalized_constraint.name = generated_constraint_name(
        td->tableName, normalized_constraint, get_constraint_names(existing_constraints));
  }
  validate_new_constraint_against_existing(
      td->tableName, existing_constraints, normalized_constraint);

  if (normalized_constraint.type != TableConstraintType::ForeignKey) {
    normalized_constraint.foreign_key_reference = {};
    return normalized_constraint;
  }

  if (!constraint.foreign_key_reference) {
    throw std::runtime_error("Foreign key constraint is missing a referenced table.");
  }
  auto reference = *constraint.foreign_key_reference;
  const auto foreign_td = getMetadataForTable(reference.table_name, false);
  if (!foreign_td) {
    throw std::runtime_error("Referenced table " + reference.table_name +
                             " does not exist.");
  }
  reference.table_name = foreign_td->tableName;
  validate_foreign_key_lifetime(td, foreign_td);
  reference.column_names =
      normalize_constraint_columns(*this, foreign_td, reference.column_names);
  if (reference.column_names.size() != normalized_constraint.column_names.size()) {
    throw std::runtime_error(
        "Foreign key column count does not match referenced key "
        "column count.");
  }
  validate_foreign_key_column_types(
      td->tableName,
      normalized_constraint.column_names,
      get_column_types_for_table(*this, td, normalized_constraint.column_names),
      foreign_td->tableName,
      reference.column_names,
      get_column_types_for_table(*this, foreign_td, reference.column_names));

  const auto referenced_constraints = getTableConstraints(foreign_td);
  if (!references_unique_constraint(referenced_constraints, reference.column_names)) {
    throw std::runtime_error("Foreign key on table " + td->tableName +
                             " references non-unique columns " +
                             constraint_column_list_to_string(reference.column_names) +
                             " on table " + foreign_td->tableName + ".");
  }

  normalized_constraint.foreign_key_reference = reference;
  return normalized_constraint;
}

std::vector<TableConstraint> Catalog::normalizeTableConstraintsForCreate(
    const TableDescriptor* td,
    std::list<ColumnDescriptor>& columns,
    const std::vector<TableConstraint>& constraints) const {
  CHECK(td);
  if (td->isView) {
    throw std::runtime_error("Table constraints cannot be added to views.");
  }

  std::vector<TableConstraint> normalized_constraints;
  normalized_constraints.reserve(constraints.size());
  // Explicit names take priority even when their declarations appear later.
  auto reserved_names = get_constraint_names(constraints);

  for (const auto& constraint : constraints) {
    TableConstraint normalized_constraint = constraint;
    normalized_constraint.enforced = false;
    normalized_constraint.column_names =
        normalize_constraint_columns(td->tableName, columns, constraint.column_names);
    if (!normalized_constraint.name || normalized_constraint.name->empty()) {
      normalized_constraint.name =
          generated_constraint_name(td->tableName, normalized_constraint, reserved_names);
      reserved_names.emplace_back(*normalized_constraint.name);
    }
    validate_new_constraint_against_existing(
        td->tableName, normalized_constraints, normalized_constraint);
    if (normalized_constraint.type != TableConstraintType::ForeignKey) {
      normalized_constraint.foreign_key_reference = {};
    }
    normalized_constraints.emplace_back(std::move(normalized_constraint));
  }

  for (const auto& constraint : normalized_constraints) {
    if (constraint.type == TableConstraintType::PrimaryKey) {
      for (auto& cd : columns) {
        if (constraint_uses_source_column(constraint, cd.columnName)) {
          cd.columnType.set_notnull(true);
        }
      }
    }
  }

  for (auto& normalized_constraint : normalized_constraints) {
    if (normalized_constraint.type != TableConstraintType::ForeignKey) {
      continue;
    }
    if (!normalized_constraint.foreign_key_reference) {
      throw std::runtime_error("Foreign key constraint is missing a referenced table.");
    }

    auto reference = *normalized_constraint.foreign_key_reference;
    const auto self_reference = boost::iequals(reference.table_name, td->tableName);
    const TableDescriptor* foreign_td = nullptr;
    if (!self_reference) {
      foreign_td = getMetadataForTable(reference.table_name, false);
      if (!foreign_td) {
        throw std::runtime_error("Referenced table " + reference.table_name +
                                 " does not exist.");
      }
    }

    reference.table_name = self_reference ? td->tableName : foreign_td->tableName;
    if (!self_reference) {
      validate_foreign_key_lifetime(td, foreign_td);
    }
    reference.column_names =
        self_reference
            ? normalize_constraint_columns(td->tableName, columns, reference.column_names)
            : normalize_constraint_columns(*this, foreign_td, reference.column_names);

    if (reference.column_names.size() != normalized_constraint.column_names.size()) {
      throw std::runtime_error(
          "Foreign key column count does not match referenced key "
          "column count.");
    }
    validate_foreign_key_column_types(
        td->tableName,
        normalized_constraint.column_names,
        get_column_types_for_columns(
            td->tableName, columns, normalized_constraint.column_names),
        reference.table_name,
        reference.column_names,
        self_reference
            ? get_column_types_for_columns(td->tableName, columns, reference.column_names)
            : get_column_types_for_table(*this, foreign_td, reference.column_names));

    const auto referenced_constraints =
        self_reference ? normalized_constraints : getTableConstraints(foreign_td);
    if (!references_unique_constraint(referenced_constraints, reference.column_names)) {
      const auto foreign_table_name =
          self_reference ? td->tableName : foreign_td->tableName;
      throw std::runtime_error("Foreign key on table " + td->tableName +
                               " references non-unique columns " +
                               constraint_column_list_to_string(reference.column_names) +
                               " on table " + foreign_table_name + ".");
    }

    normalized_constraint.foreign_key_reference = reference;
  }

  return normalized_constraints;
}

void Catalog::addTableConstraint(const TableDescriptor* td,
                                 const TableConstraint& constraint) {
  CHECK(td);
  const auto normalized_constraint = normalizeTableConstraint(td, constraint);
  updateTableConstraintMetadata(
      td,
      [&](const auto& metadata) {
        return append_table_constraint_to_key_metainfo(metadata, normalized_constraint);
      },
      "ADD CONSTRAINT");
}

void Catalog::dropTableConstraint(const TableDescriptor* td,
                                  const std::string& constraint_name) {
  if (!td) {
    throw std::invalid_argument("Cannot drop a constraint from a null table.");
  }
  if (constraint_name.empty()) {
    throw std::invalid_argument("Table constraint name cannot be empty.");
  }

  const auto constraints = getTableConstraints(td);
  const auto constraint_it =
      std::find_if(constraints.begin(), constraints.end(), [&](const auto& constraint) {
        return constraint.name && boost::iequals(*constraint.name, constraint_name);
      });
  if (constraint_it == constraints.end()) {
    throw std::runtime_error("Constraint " + constraint_name +
                             " does not exist on table " + td->tableName + ".");
  }
  validate_table_constraint_dependencies_for_constraint_drop(*this, td, *constraint_it);
  updateTableConstraintMetadata(
      td,
      [&](const auto& metadata) {
        return remove_table_constraint_from_key_metainfo(metadata, constraint_name);
      },
      "DROP CONSTRAINT");
}

void Catalog::validateConstraintOwner(const TableDescriptor* td) {
  if (td->shard >= 0) {
    throw std::runtime_error("Cannot alter constraints on physical shard " +
                             td->tableName + ". Alter the logical table instead.");
  }
}

void Catalog::updateTableConstraintMetadata(
    const TableDescriptor* td,
    const std::function<std::string(const std::string&)>& update,
    const std::string& operation) {
  validateConstraintOwner(td);
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  std::map<int, std::string> updated_metadata;
  updated_metadata.emplace(td->tableId, update(td->keyMetainfo));
  for (const auto shard : getPhysicalTablesDescriptors(td, false)) {
    if (shard->tableId != td->tableId) {
      updated_metadata.emplace(shard->tableId, update(shard->keyMetainfo));
    }
  }
  const auto context = "ALTER TABLE " + td->tableName + " " + operation;
  calciteMgr_->publishTableMetadata(currentDB_.dbName, td->tableName, [&] {
    sqliteConnector_.query("BEGIN TRANSACTION");
    try {
      delete_constraint_records(sqliteConnector_, td->tableId, table_is_temporary(td));
      insertConstraintRecords(
          *td, split_key_metadata(updated_metadata.at(td->tableId)).constraints);
    } catch (const std::exception&) {
      end_transaction_or_abort(sqliteConnector_, "ROLLBACK TRANSACTION", context);
      throw;
    }
    end_transaction_or_abort(sqliteConnector_, "END TRANSACTION", context);
    for (auto& [table_id, metadata] : updated_metadata) {
      tableDescriptorMapById_.at(table_id)->keyMetainfo.swap(metadata);
      warned_planner_foreign_keys_.erase(table_id);
    }
  });
}

// used by rollback_table_epoch to clean up in memory artifacts after a rollback
void Catalog::removeChunks(const int table_id) const {
  removeFragmenterForTable(table_id);

  // remove the chunks from in memory structures
  ChunkKey chunkKey = {currentDB_.dbId, table_id};

  dataMgr_->deleteChunksWithPrefix(chunkKey, MemoryLevel::CPU_LEVEL);
  dataMgr_->deleteChunksWithPrefix(chunkKey, MemoryLevel::GPU_LEVEL);
}

void Catalog::dropTable(const TableDescriptor* td) {
  validate_table_constraint_dependencies_for_drop(*this, td);
  SysCatalog::instance().revokeDBObjectPrivilegesFromAll(
      DBObject(td->tableName, td->isView ? ViewDBObjectType : TableDBObjectType), this);
  SysCatalog::instance().dropPoliciesForTable(*this, td->tableName);
  std::vector<const TableDescriptor*> tables_to_drop;
  {
    cat_read_lock read_lock(this);
    const auto physicalTableIt = logicalToPhysicalTableMapById_.find(td->tableId);
    if (physicalTableIt != logicalToPhysicalTableMapById_.end()) {
      // remove all corresponding physical tables if this is a logical table
      const auto physicalTables = physicalTableIt->second;
      CHECK(!physicalTables.empty());
      for (size_t i = 0; i < physicalTables.size(); i++) {
        int32_t physical_tb_id = physicalTables[i];
        const TableDescriptor* phys_td =
            getMutableMetadataForTableUnlocked(physical_tb_id);
        CHECK(phys_td);
        tables_to_drop.emplace_back(phys_td);
      }
    }
    tables_to_drop.emplace_back(td);
  }

  for (auto table : tables_to_drop) {
    eraseTablePhysicalData(table);
  }
  deleteTableCatalogMetadata(td, tables_to_drop);
}

void Catalog::deleteTableCatalogMetadata(
    const TableDescriptor* logical_table,
    const std::vector<const TableDescriptor*>& physical_tables) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  std::set<std::string> names;
  for (const auto table : physical_tables) {
    names.insert(table->tableName);
  }
  calciteMgr_->publishTablesMetadata(currentDB_.dbName, names, [&] {
    sqliteConnector_.query("BEGIN TRANSACTION");
    try {
      sqliteConnector_.query_with_text_param(
          "DELETE FROM mapd_logical_to_physical WHERE logical_table_id = ?",
          std::to_string(logical_table->tableId));
      for (auto table : physical_tables) {
        executeDropTableSqliteQueries(table);
      }
      sqliteConnector_.query("END TRANSACTION");
    } catch (...) {
      end_transaction_or_abort(sqliteConnector_, "ROLLBACK TRANSACTION", "drop table");
      throw;
    }
    logicalToPhysicalTableMapById_.erase(logical_table->tableId);
    for (auto table : physical_tables) {
      if (g_serialize_temp_tables && table_is_temporary(table)) {
        dropTableFromJsonUnlocked(table->tableName);
      }
      INJECT_TIMER(removeTableFromMap_);
      removeTableFromMap(table->tableName, table->tableId);
    }
  });
}

void Catalog::executeDropTableSqliteQueries(const TableDescriptor* td) {
  const int tableId = td->tableId;
  delete_constraint_records(sqliteConnector_, tableId, table_is_temporary(td));
  sqliteConnector_.query_with_text_param("DELETE FROM mapd_tables WHERE tableid = ?",
                                         std::to_string(tableId));
  sqliteConnector_.query_with_text_params(
      "select comp_param from mapd_columns where compression = ? and tableid = ?",
      std::vector<std::string>{std::to_string(kENCODING_DICT), std::to_string(tableId)});
  int numRows = sqliteConnector_.getNumRows();
  std::vector<int> dict_id_list;
  for (int r = 0; r < numRows; ++r) {
    dict_id_list.push_back(sqliteConnector_.getData<int>(r, 0));
  }
  for (auto dict_id : dict_id_list) {
    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_dictionaries SET refcount = refcount - 1 WHERE dictid = ?",
        std::vector<std::string>{std::to_string(dict_id)});
  }
  sqliteConnector_.query_with_text_params(
      "DELETE FROM mapd_dictionaries WHERE dictid in (select comp_param from "
      "mapd_columns where compression = ? "
      "and tableid = ?) and refcount = 0",
      std::vector<std::string>{std::to_string(kENCODING_DICT), std::to_string(tableId)});
  sqliteConnector_.query_with_text_param("DELETE FROM mapd_columns WHERE tableid = ?",
                                         std::to_string(tableId));
  if (td->isView) {
    sqliteConnector_.query_with_text_param("DELETE FROM mapd_views WHERE tableid = ?",
                                           std::to_string(tableId));
  }
  if (td->storageType == StorageType::FOREIGN_TABLE) {
    sqliteConnector_.query_with_text_param(
        "DELETE FROM omnisci_foreign_tables WHERE table_id = ?", std::to_string(tableId));
  }
}

namespace {
void rename_column(const std::string& renamed_table,
                   const std::string& renamed_column,
                   const int column_id,
                   const int table_id,
                   const int db_id,
                   Catalog_Namespace::Catalog& catalog) {
  DBObject object(renamed_table, renamed_column, ColumnDBObjectType);
  DBObjectKey key;
  key.dbId = db_id;
  key.objectId = table_id;
  key.subObjectId = column_id;
  key.permissionType = static_cast<int>(DBObjectType::ColumnDBObjectType);
  object.setObjectKey(key);
  auto objdescs = SysCatalog::instance().getMetadataForObject(
      db_id, static_cast<int>(DBObjectType::ColumnDBObjectType), table_id, column_id);
  for (auto obj : objdescs) {
    Grantee* grnt = SysCatalog::instance().getGrantee(obj->roleName);
    if (grnt) {
      grnt->renameDbObject(object);
    }
  }
  SysCatalog::instance().renameObjectsInDescriptorMap(object, catalog);
}
}  // namespace

void Catalog::renameTable(const TableDescriptor* td, const string& newTableName) {
  validate_table_constraint_dependencies_for_rename(*this, td);
  {
    cat_write_lock write_lock(this);
    cat_sqlite_lock sqlite_lock(this);
    // rename all corresponding physical tables if this is a logical table
    std::vector<std::pair<std::string, std::string>> names;
    std::vector<int> ids;
    const auto physicalTableIt = logicalToPhysicalTableMapById_.find(td->tableId);
    if (physicalTableIt != logicalToPhysicalTableMapById_.end()) {
      const auto physicalTables = physicalTableIt->second;
      CHECK(!physicalTables.empty());
      for (size_t i = 0; i < physicalTables.size(); i++) {
        int32_t physical_tb_id = physicalTables[i];
        const TableDescriptor* phys_td =
            getMutableMetadataForTableUnlocked(physical_tb_id);
        CHECK(phys_td);
        std::string newPhysTableName =
            generatePhysicalTableName(newTableName, static_cast<int32_t>(i + 1));
        names.emplace_back(phys_td->tableName, newPhysTableName);
        ids.push_back(phys_td->tableId);
      }
    }
    names.emplace_back(td->tableName, newTableName);
    ids.push_back(td->tableId);
    renamePhysicalTables(names, ids);
  }
  {
    DBObject object(newTableName, TableDBObjectType);
    // update table name in direct and effective priv map
    DBObjectKey key;
    key.dbId = currentDB_.dbId;
    key.objectId = td->tableId;
    key.permissionType = static_cast<int>(DBObjectType::TableDBObjectType);
    object.setObjectKey(key);
    auto objdescs = SysCatalog::instance().getMetadataForObject(
        currentDB_.dbId, static_cast<int>(DBObjectType::TableDBObjectType), td->tableId);
    for (auto obj : objdescs) {
      Grantee* grnt = SysCatalog::instance().getGrantee(obj->roleName);
      if (grnt) {
        grnt->renameDbObject(object);
      }
    }
    SysCatalog::instance().renameObjectsInDescriptorMap(object, *this);
  }
  {
    // Rename all column objects
    auto col_descs = SysCatalog::instance().getMetadataForSubObjects(
        currentDB_.dbId, static_cast<int>(DBObjectType::ColumnDBObjectType), td->tableId);
    for (const auto& col_desc : col_descs) {
      auto column_descriptor = getMetadataForColumn(td->tableId, col_desc->subObjectId);
      CHECK(column_descriptor);
      rename_column(newTableName,
                    column_descriptor->columnName,
                    column_descriptor->columnId,
                    td->tableId,
                    currentDB_.dbId,
                    *this);
    }
  }
}

void Catalog::renamePhysicalTables(
    const std::vector<std::pair<std::string, std::string>>& names,
    const std::vector<int>& tableIds) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  std::set<std::string> changed;
  for (const auto& [from, to] : names) {
    changed.insert(from);
    changed.insert(to);
  }
  calciteMgr_->publishTablesMetadata(currentDB_.dbName, changed, [&] {
    sqliteConnector_.query("BEGIN TRANSACTION");
    try {
      for (size_t i = 0; i < names.size(); i++) {
        int tableId = tableIds[i];
        const std::string& newTableName = names[i].second;
        sqliteConnector_.query_with_text_params(
            "UPDATE mapd_tables SET name = ? WHERE tableid = ?",
            std::vector<std::string>{newTableName, std::to_string(tableId)});
      }
      sqliteConnector_.query("END TRANSACTION");
    } catch (...) {
      end_transaction_or_abort(sqliteConnector_, "ROLLBACK TRANSACTION", "rename tables");
      throw;
    }
    for (size_t i = 0; i < names.size(); i++) {
      const auto& [curTableName, newTableName] = names[i];

      TableDescriptorMap::iterator tableDescIt =
          tableDescriptorMap_.find(to_upper(curTableName));
      CHECK(tableDescIt != tableDescriptorMap_.end());

      // Get table descriptor to change it
      TableDescriptor* changeTd = tableDescIt->second;
      changeTd->tableName = newTableName;
      tableDescriptorMap_.erase(tableDescIt);  // erase entry under old name
      tableDescriptorMap_[to_upper(newTableName)] = changeTd;
    }
  });
}

// Collect an 'overlay' mapping of the tableNames->tableId
//    to account for possible chained renames
//    (for swap:  a->b, b->c, c->d, d->a)
const TableDescriptor* Catalog::getCachedTableDescriptor(
    const std::map<std::string, int>& cached_table_map,
    const std::string& cur_table_name) {
  if (auto it = cached_table_map.find(cur_table_name); it != cached_table_map.end()) {
    auto table_id = it->second;
    return (table_id == -1) ? NULL : getMetadataForTable(table_id);
  }
  return getMetadataForTable(cur_table_name);
}

namespace {
void replace_cached_table_name(std::map<std::string, int>& cachedTableMap,
                               const std::string& curTableName,
                               const std::string& newTableName,
                               int tableId) {
  // mark old/cur name as deleted
  cachedTableMap[curTableName] = -1;

  // insert the 'new' name
  cachedTableMap[newTableName] = tableId;
}
}  // namespace

void Catalog::renameTables(
    const std::vector<std::pair<std::string, std::string>>& names) {
  // tableId of all tables being renamed
  //    ... in matching order to 'names'
  std::vector<int> tableIds;

  // (sorted & unique) list of tables ids for locking
  //     (with names index of src in case of error)
  //     <tableId, strIndex>
  //  std::map is by definition/implementation sorted
  //  std::map current usage below tests to avoid over-write
  std::map<int, size_t> uniqueOrderedTableIds;

  // mapping of modified tables names -> tableId
  std::map<std::string, int> cachedTableMap;

  // -------- Setup --------

  // gather tableIds pre-execute; build maps
  for (size_t i = 0; i < names.size(); i++) {
    const auto& [curTableName, newTableName] = names[i];

    // make sure the table being renamed exists,
    //    or will exist when executed in 'name' order
    auto td = getCachedTableDescriptor(cachedTableMap, curTableName);
    CHECK(td);
    validate_table_constraint_dependencies_for_rename(*this, td);

    tableIds.push_back(td->tableId);
    if (uniqueOrderedTableIds.find(td->tableId) == uniqueOrderedTableIds.end()) {
      // don't overwrite as it should map to the first names index 'i'
      uniqueOrderedTableIds[td->tableId] = i;
    }
    replace_cached_table_name(cachedTableMap, curTableName, newTableName, td->tableId);
  }

  CHECK_EQ(tableIds.size(), names.size());

  // The outer Stmt created a write lock before calling the catalog rename table
  //   -> TODO: might want to sort out which really should set the lock :
  //      the comment in the outer scope indicates it should be in here
  //      but it's not clear if the access done there *requires* it out there
  //
  // Lock tables pre-execute (may/will be in different order than rename occurs)
  // const auto execute_write_lock = heavyai::unique_lock<heavyai::shared_mutex>(
  //     *legacylockmgr::LockMgr<heavyai::shared_mutex, bool>::getMutex(
  //        legacylockmgr::ExecutorOuterLock, true));

  // acquire the locks for all tables being renamed
  lockmgr::LockedTableDescriptors tableLocks;
  for (auto& idPair : uniqueOrderedTableIds) {
    const std::string& tableName = names[idPair.second].first;
    tableLocks.emplace_back(
        std::make_unique<lockmgr::TableSchemaLockContainer<lockmgr::WriteLock>>(
            lockmgr::TableSchemaLockContainer<lockmgr::WriteLock>::acquireTableDescriptor(
                *this, tableName, false)));
  }

  // -------- Rename --------

  {
    cat_write_lock write_lock(this);
    // collect all (tables + physical tables) into a single list
    std::vector<std::pair<std::string, std::string>> allNames;
    std::vector<int> allTableIds;

    for (size_t i = 0; i < names.size(); i++) {
      int tableId = tableIds[i];
      const auto& [curTableName, newTableName] = names[i];

      // rename all corresponding physical tables if this is a logical table
      const auto physicalTableIt = logicalToPhysicalTableMapById_.find(tableId);
      if (physicalTableIt != logicalToPhysicalTableMapById_.end()) {
        const auto physicalTables = physicalTableIt->second;
        CHECK(!physicalTables.empty());
        for (size_t k = 0; k < physicalTables.size(); k++) {
          int32_t physical_tb_id = physicalTables[k];
          const TableDescriptor* phys_td =
              getMutableMetadataForTableUnlocked(physical_tb_id);
          CHECK(phys_td);
          std::string newPhysTableName = generatePhysicalTableName(newTableName, (k + 1));
          allNames.emplace_back(phys_td->tableName, newPhysTableName);
          allTableIds.push_back(phys_td->tableId);
        }
      }
      allNames.emplace_back(curTableName, newTableName);
      allTableIds.push_back(tableId);
    }

    renamePhysicalTables(allNames, allTableIds);
  }

  // now update the SysCatalog
  for (size_t i = 0; i < names.size(); i++) {
    int tableId = tableIds[i];
    const std::string& newTableName = names[i].second;
    {
      // update table name in direct and effective priv map
      DBObjectKey key;
      key.dbId = currentDB_.dbId;
      key.objectId = tableId;
      key.permissionType = static_cast<int>(DBObjectType::TableDBObjectType);

      DBObject object(newTableName, TableDBObjectType);
      object.setObjectKey(key);

      auto objdescs = SysCatalog::instance().getMetadataForObject(
          currentDB_.dbId, static_cast<int>(DBObjectType::TableDBObjectType), tableId);
      for (auto obj : objdescs) {
        Grantee* grnt = SysCatalog::instance().getGrantee(obj->roleName);
        if (grnt) {
          grnt->renameDbObject(object);
        }
      }
      SysCatalog::instance().renameObjectsInDescriptorMap(object, *this);
    }
    {
      // Rename all column objects
      auto col_descs = SysCatalog::instance().getMetadataForSubObjects(
          currentDB_.dbId, static_cast<int>(DBObjectType::ColumnDBObjectType), tableId);
      for (const auto& col_desc : col_descs) {
        auto column_descriptor = getMetadataForColumn(tableId, col_desc->subObjectId);
        CHECK(column_descriptor);
        rename_column(newTableName,
                      column_descriptor->columnName,
                      column_descriptor->columnId,
                      tableId,
                      currentDB_.dbId,
                      *this);
      }
    }
  }
}

void Catalog::renameColumn(const TableDescriptor* td,
                           const ColumnDescriptor* cd,
                           const string& newColumnName) {
  validate_table_constraint_dependencies_for_column_change(*this, td, cd, "rename");
  {
    cat_write_lock write_lock(this);
    cat_sqlite_lock sqlite_lock(this);
    const auto old_prefix_size = cd->columnName.size();
    calciteMgr_->publishTableMetadata(currentDB_.dbName, td->tableName, [&] {
      sqliteConnector_.query("BEGIN TRANSACTION");
      try {
        for (int i = 0; i <= cd->columnType.get_physical_cols(); ++i) {
          auto cdx = getMetadataForColumn(td->tableId, cd->columnId + i);
          CHECK(cdx);
          std::string new_column_name = cdx->columnName;
          new_column_name.replace(0, cd->columnName.size(), newColumnName);
          sqliteConnector_.query_with_text_params(
              "UPDATE mapd_columns SET name = ? WHERE tableid = ? AND columnid = ?",
              std::vector<std::string>{new_column_name,
                                       std::to_string(td->tableId),
                                       std::to_string(cdx->columnId)});
        }
      } catch (std::exception& e) {
        sqliteConnector_.query("ROLLBACK TRANSACTION");
        throw;
      }
      sqliteConnector_.query("END TRANSACTION");
      for (int i = 0; i <= cd->columnType.get_physical_cols(); ++i) {
        auto cdx = getMetadataForColumn(td->tableId, cd->columnId + i);
        CHECK(cdx);
        ColumnDescriptorMap::iterator columnDescIt = columnDescriptorMap_.find(
            std::make_tuple(td->tableId, to_upper(cdx->columnName)));
        CHECK(columnDescIt != columnDescriptorMap_.end());
        ColumnDescriptor* changeCd = columnDescIt->second;
        changeCd->columnName.replace(0, old_prefix_size, newColumnName);
        columnDescriptorMap_.erase(columnDescIt);  // erase entry under old name
        columnDescriptorMap_[std::make_tuple(td->tableId,
                                             to_upper(changeCd->columnName))] = changeCd;
      }
    });
  }
  rename_column(
      td->tableName, newColumnName, cd->columnId, td->tableId, currentDB_.dbId, *this);
}

int32_t Catalog::createDashboard(DashboardDescriptor& vd) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    // TODO(andrew): this should be an upsert
    sqliteConnector_.query_with_text_params(
        "SELECT id FROM mapd_dashboards WHERE name = ? and userid = ?",
        std::vector<std::string>{vd.dashboardName, std::to_string(vd.userId)});
    if (sqliteConnector_.getNumRows() > 0) {
      sqliteConnector_.query_with_text_params(
          "UPDATE mapd_dashboards SET state = ?, image_hash = ?, metadata = ?, "
          "update_time = "
          "datetime('now') where name = ? "
          "and userid = ?",
          std::vector<std::string>{vd.dashboardState,
                                   vd.imageHash,
                                   vd.dashboardMetadata,
                                   vd.dashboardName,
                                   std::to_string(vd.userId)});
    } else {
      sqliteConnector_.query_with_text_params(
          "INSERT INTO mapd_dashboards (name, state, image_hash, metadata, "
          "update_time, "
          "userid) "
          "VALUES "
          "(?,?,?,?, "
          "datetime('now'), ?)",
          std::vector<std::string>{vd.dashboardName,
                                   vd.dashboardState,
                                   vd.imageHash,
                                   vd.dashboardMetadata,
                                   std::to_string(vd.userId)});
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");

  // now get the auto generated dashboardId
  try {
    sqliteConnector_.query_with_text_params(
        "SELECT id, strftime('%Y-%m-%dT%H:%M:%SZ', update_time) FROM mapd_dashboards "
        "WHERE name = ? and userid = ?",
        std::vector<std::string>{vd.dashboardName, std::to_string(vd.userId)});
    vd.dashboardId = sqliteConnector_.getData<int>(0, 0);
    vd.updateTime = sqliteConnector_.getData<std::string>(0, 1);
  } catch (std::exception& e) {
    throw;
  }
  vd.dashboardSystemRoleName = generate_dashboard_system_rolename(
      std::to_string(currentDB_.dbId), std::to_string(vd.dashboardId));
  addFrontendViewToMap(vd);
  sqlite_lock.unlock();
  write_lock.unlock();
  if (!isInfoSchemaDb()) {
    // NOTE(wamsi): Transactionally unsafe
    createOrUpdateDashboardSystemRole(
        vd.dashboardMetadata, vd.userId, vd.dashboardSystemRoleName);
  }
  return vd.dashboardId;
}

void Catalog::replaceDashboard(DashboardDescriptor& vd) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  CHECK(sqliteConnector_.getSqlitePtr());
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query_with_text_params(
        "SELECT id FROM mapd_dashboards WHERE id = ?",
        std::vector<std::string>{std::to_string(vd.dashboardId)});
    if (sqliteConnector_.getNumRows() > 0) {
      sqliteConnector_.query_with_text_params(
          "UPDATE mapd_dashboards SET name = ?, state = ?, image_hash = ?, metadata = "
          "?, userid = ?, update_time = datetime('now') where id = ? ",
          std::vector<std::string>{vd.dashboardName,
                                   vd.dashboardState,
                                   vd.imageHash,
                                   vd.dashboardMetadata,
                                   std::to_string(vd.userId),
                                   std::to_string(vd.dashboardId)});
    } else {
      LOG(ERROR) << "Error replacing dashboard id " << vd.dashboardId
                 << " does not exist in db";
      throw runtime_error("Error replacing dashboard id " +
                          std::to_string(vd.dashboardId) + " does not exist in db");
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");

  bool found{false};
  for (auto descp : dashboardDescriptorMap_) {
    auto dash = descp.second.get();
    if (dash->dashboardId == vd.dashboardId) {
      found = true;
      auto viewDescIt = dashboardDescriptorMap_.find(std::to_string(dash->userId) + ":" +
                                                     dash->dashboardName);
      if (viewDescIt ==
          dashboardDescriptorMap_.end()) {  // check to make sure view exists
        LOG(ERROR) << "No metadata for dashboard for user " << dash->userId
                   << " dashboard " << dash->dashboardName << " does not exist in map";
        throw runtime_error("No metadata for dashboard for user " +
                            std::to_string(dash->userId) + " dashboard " +
                            dash->dashboardName + " does not exist in map");
      }
      dashboardDescriptorMap_.erase(viewDescIt);
      break;
    }
  }
  if (!found) {
    LOG(ERROR) << "Error replacing dashboard id " << vd.dashboardId
               << " does not exist in map";
    throw runtime_error("Error replacing dashboard id " + std::to_string(vd.dashboardId) +
                        " does not exist in map");
  }

  // now reload the object
  sqliteConnector_.query_with_text_params(
      "SELECT id, strftime('%Y-%m-%dT%H:%M:%SZ', update_time)  FROM "
      "mapd_dashboards "
      "WHERE id = ?",
      std::vector<std::string>{std::to_string(vd.dashboardId)});
  vd.updateTime = sqliteConnector_.getData<string>(0, 1);
  vd.dashboardSystemRoleName = generate_dashboard_system_rolename(
      std::to_string(currentDB_.dbId), std::to_string(vd.dashboardId));
  addFrontendViewToMapNoLock(vd);
  sqlite_lock.unlock();
  write_lock.unlock();
  if (!isInfoSchemaDb()) {
    // NOTE(wamsi): Transactionally unsafe
    createOrUpdateDashboardSystemRole(
        vd.dashboardMetadata, vd.userId, vd.dashboardSystemRoleName);
  }
}

std::string Catalog::calculateSHA1(const std::string& data) {
  boost::uuids::detail::sha1 sha1;
  boost::uuids::detail::sha1::digest_type digest;
  sha1.process_bytes(data.c_str(), data.length());
  sha1.get_digest(digest);
  std::stringstream ss;
  for (size_t i = 0; i < 5; i++) {
    ss << std::hex << reinterpret_cast<unsigned int*>(digest)[i];
  }
  return ss.str();
}

std::string Catalog::createLink(LinkDescriptor& ld, size_t min_length) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    ld.link = calculateSHA1(ld.viewState + ld.viewMetadata + std::to_string(ld.userId))
                  .substr(0, 8);
    sqliteConnector_.query_with_text_params(
        "SELECT linkid FROM mapd_links WHERE link = ? and userid = ?",
        std::vector<std::string>{ld.link, std::to_string(ld.userId)});
    if (sqliteConnector_.getNumRows() > 0) {
      sqliteConnector_.query_with_text_params(
          "UPDATE mapd_links SET update_time = datetime('now') WHERE userid = ? AND "
          "link = ?",
          std::vector<std::string>{std::to_string(ld.userId), ld.link});
    } else {
      sqliteConnector_.query_with_text_params(
          "INSERT INTO mapd_links (userid, link, view_state, view_metadata, "
          "update_time) VALUES (?,?,?,?, datetime('now'))",
          std::vector<std::string>{
              std::to_string(ld.userId), ld.link, ld.viewState, ld.viewMetadata});
    }
    // now get the auto generated dashid
    sqliteConnector_.query_with_text_param(
        "SELECT linkid, strftime('%Y-%m-%dT%H:%M:%SZ', update_time) FROM mapd_links "
        "WHERE link = ?",
        ld.link);
    ld.linkId = sqliteConnector_.getData<int>(0, 0);
    ld.updateTime = sqliteConnector_.getData<std::string>(0, 1);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
  addLinkToMap(ld);
  return ld.link;
}

const ColumnDescriptor* Catalog::getShardColumnMetadataForTable(
    const TableDescriptor* td) const {
  cat_read_lock read_lock(this);

  const auto column_descriptors =
      getAllColumnMetadataForTable(td->tableId, false, true, true);

  const ColumnDescriptor* shard_cd{nullptr};
  int i = 1;
  for (auto cd_itr = column_descriptors.begin(); cd_itr != column_descriptors.end();
       ++cd_itr, ++i) {
    if (i == td->shardedColumnId) {
      shard_cd = *cd_itr;
    }
  }
  return shard_cd;
}

std::vector<int32_t> Catalog::getPhysicalTableIds(int32_t table_id) const {
  cat_read_lock lock(this);
  auto it = logicalToPhysicalTableMapById_.find(table_id);
  return it == logicalToPhysicalTableMapById_.end() ? std::vector<int32_t>{table_id}
                                                    : it->second;
}

std::vector<const TableDescriptor*> Catalog::getPhysicalTablesDescriptors(
    const TableDescriptor* logical_table_desc,
    bool populate_fragmenter) const {
  cat_read_lock read_lock(this);
  const auto physicalTableIt =
      logicalToPhysicalTableMapById_.find(logical_table_desc->tableId);
  if (physicalTableIt == logicalToPhysicalTableMapById_.end()) {
    return {logical_table_desc};
  }
  const auto physicalTablesIds = physicalTableIt->second;
  CHECK(!physicalTablesIds.empty());
  read_lock.unlock();
  std::vector<const TableDescriptor*> physicalTables;
  for (size_t i = 0; i < physicalTablesIds.size(); i++) {
    physicalTables.push_back(
        getMetadataForTable(physicalTablesIds[i], populate_fragmenter));
  }
  return physicalTables;
}

std::vector<std::pair<int32_t, int32_t>> Catalog::getAllPersistedTableAndShardIds()
    const {
  cat_read_lock read_lock(this);
  std::vector<std::pair<int32_t, int32_t>> table_and_shard_ids;
  table_and_shard_ids.reserve(tableDescriptorMapById_.size());
  for (const auto [table_id, td] : tableDescriptorMapById_) {
    // Only include ids for physical persisted tables
    if (!td->isView && !td->isTemporaryTable() && !td->isForeignTable() &&
        logicalToPhysicalTableMapById_.find(table_id) ==
            logicalToPhysicalTableMapById_.end()) {
      table_and_shard_ids.emplace_back(table_id, td->shard);
    }
  }
  return table_and_shard_ids;
}

const std::map<int, const ColumnDescriptor*> Catalog::getDictionaryToColumnMapping() {
  cat_read_lock read_lock(this);

  std::map<int, const ColumnDescriptor*> mapping;

  const auto tables = getAllTableMetadata();
  for (const auto td : tables) {
    if (td->shard >= 0) {
      // skip shards, they're not standalone tables
      continue;
    }

    for (auto& cd : getAllColumnMetadataForTable(td->tableId, false, false, true)) {
      const auto& ti = cd->columnType;
      if (ti.is_string()) {
        if (ti.get_compression() == kENCODING_DICT) {
          // if foreign reference, get referenced tab.col
          const auto dict_id = ti.get_comp_param();

          // ignore temp (negative) dictionaries
          if (dict_id > 0 && mapping.end() == mapping.find(dict_id)) {
            mapping[dict_id] = cd;
          }
        }
      }
    }
  }

  return mapping;
}

bool Catalog::filterTableByTypeAndUser(const TableDescriptor* td,
                                       const UserMetadata& user_metadata,
                                       const GetTablesType get_tables_type) const {
  if (td->shard >= 0) {
    // skip shards, they're not standalone tables
    return false;
  }
  switch (get_tables_type) {
    case GET_PHYSICAL_TABLES: {
      if (td->isView) {
        return false;
      }
      break;
    }
    case GET_VIEWS: {
      if (!td->isView) {
        return false;
      }
      break;
    }
    default:
      break;
  }
  DBObject dbObject(td->tableName, td->isView ? ViewDBObjectType : TableDBObjectType);
  dbObject.loadKey(*this);
  std::vector<DBObject> privObjects = {dbObject};
  if (!(td->isView
            ? SysCatalog::instance().hasAnyPrivileges(user_metadata, privObjects)
            : SysCatalog::instance().hasAnyTablePrivileges(user_metadata, privObjects))) {
    return false;
  }
  return true;
}

std::vector<std::string> Catalog::getTableNamesForUser(
    const UserMetadata& user_metadata,
    const GetTablesType get_tables_type) const {
  sys_read_lock syscat_read_lock(&SysCatalog::instance());
  cat_read_lock read_lock(this);
  std::vector<std::string> table_names;
  const auto tables = getAllTableMetadata();
  for (const auto td : tables) {
    if (filterTableByTypeAndUser(td, user_metadata, get_tables_type)) {
      table_names.push_back(td->tableName);
    }
  }
  return table_names;
}

std::vector<TableMetadata> Catalog::getTablesMetadataForUser(
    const UserMetadata& user_metadata,
    const GetTablesType get_tables_type,
    const std::string& filter_table_name) const {
  sys_read_lock syscat_read_lock(&SysCatalog::instance());
  cat_read_lock read_lock(this);

  std::vector<TableMetadata> tables_metadata;
  const auto tables = getAllTableMetadata();
  for (const auto td : tables) {
    if (filterTableByTypeAndUser(td, user_metadata, get_tables_type)) {
      if (!filter_table_name.empty()) {
        if (td->tableName != filter_table_name) {
          continue;
        }
      }
      TableMetadata table_metadata(td);  // Makes a copy, not safe to access raw table
                                         // descriptor outside catalog lock
      tables_metadata.emplace_back(table_metadata);
    }
  }
  return tables_metadata;
}

int Catalog::getLogicalTableId(const int physicalTableId) const {
  cat_read_lock read_lock(this);
  for (const auto& l : logicalToPhysicalTableMapById_) {
    if (l.second.end() != std::find_if(l.second.begin(),
                                       l.second.end(),
                                       [&](decltype(*l.second.begin()) tid) -> bool {
                                         return physicalTableId == tid;
                                       })) {
      return l.first;
    }
  }
  return physicalTableId;
}

void Catalog::markTableStatisticsDirty(int table_id) const {
  cat_read_lock read_lock(this);
  const auto td = getMetadataForTable(getLogicalTableId(table_id), false);
  if (td) {
    calciteMgr_->markTableStatisticsDirty(currentDB_.dbName, td->tableName);
  }
}

void Catalog::checkpoint(const int logicalTableId) const {
  const auto td = getMetadataForTable(logicalTableId);
  const auto shards = getPhysicalTablesDescriptors(td);
  for (const auto shard : shards) {
    getDataMgr().checkpoint(getCurrentDB().dbId, shard->tableId);
  }
}

void Catalog::checkpointWithAutoRollback(const int logical_table_id) const {
  auto table_epochs = getTableEpochs(getDatabaseId(), logical_table_id);
  try {
    checkpoint(logical_table_id);
  } catch (...) {
    setTableEpochsLogExceptions(getDatabaseId(), table_epochs);
    throw;
  }
}

void Catalog::resetTableEpochFloor(const int logicalTableId) const {
  cat_read_lock read_lock(this);
  const auto td = getMetadataForTable(logicalTableId, false);
  const auto shards = getPhysicalTablesDescriptors(td, false);
  for (const auto shard : shards) {
    getDataMgr().resetTableEpochFloor(getCurrentDB().dbId, shard->tableId);
  }
}

void Catalog::eraseDbMetadata() {
  // Pin the table descriptors and take catalog locks before Calcite's publication lock.
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  const auto tables = getAllTableMetadata();
  calciteMgr_->publishTableMetadata(currentDB_.dbName, "", [&] {
    for (const auto table : tables) {
      executeDropTableSqliteQueries(table);
      if (g_serialize_temp_tables && table_is_temporary(table)) {
        dropTableFromJsonUnlocked(table->tableName);
      }
      removeTableFromMap(table->tableName, table->tableId);
    }
    // Physically erase database metadata
    boost::filesystem::remove(basePath_ + "/" + shared::kCatalogDirectoryName + "/" +
                              currentDB_.dbName);
  });
}

void Catalog::eraseDbPhysicalData() {
  const auto tables = getAllTableMetadata();
  for (const auto table : tables) {
    eraseTablePhysicalData(table);
  }
}

void Catalog::eraseTablePhysicalData(const TableDescriptor* td) {
  const int tableId = td->tableId;
  // must destroy fragmenter before deleteChunks is called.
  removeFragmenterForTable(tableId);

  ChunkKey chunkKeyPrefix = {currentDB_.dbId, tableId};
  {
    INJECT_TIMER(deleteChunksWithPrefix);
    // assuming deleteChunksWithPrefix is atomic
    dataMgr_->deleteChunksWithPrefix(chunkKeyPrefix, MemoryLevel::CPU_LEVEL);
    dataMgr_->deleteChunksWithPrefix(chunkKeyPrefix, MemoryLevel::GPU_LEVEL);
  }
  if (!td->isView) {
    INJECT_TIMER(Remove_Table);
    dataMgr_->removeTableRelatedDS(currentDB_.dbId, tableId);
    if (td->storageCompression != "none" ||
        td->storageMetadata != TableMetadataPolicy::Pages) {
      // Erasing physical data and retiring catalog metadata are separate operations.
      // A rolled-back DROP must not leave a surviving table with a raw writer.
      publishTableStoragePolicies(*td);
    }
  }
}

std::string Catalog::generatePhysicalTableName(const std::string& logicalTableName,
                                               const size_t shardNumber) {
  std::string physicalTableName =
      logicalTableName + physicalTableNameTag_ + std::to_string(shardNumber);
  return (physicalTableName);
}

void Catalog::buildForeignServerMapUnlocked() {
  CHECK(g_enable_fsi);
  sqliteConnector_.query(
      "SELECT id, name, data_wrapper_type, options, owner_user_id, creation_time FROM "
      "omnisci_foreign_servers");
  auto num_rows = sqliteConnector_.getNumRows();

  for (size_t row = 0; row < num_rows; row++) {
    auto foreign_server = std::make_shared<foreign_storage::ForeignServer>(
        sqliteConnector_.getData<int>(row, 0),
        sqliteConnector_.getData<std::string>(row, 1),
        sqliteConnector_.getData<std::string>(row, 2),
        sqliteConnector_.getData<std::string>(row, 3),
        sqliteConnector_.getData<std::int32_t>(row, 4),
        sqliteConnector_.getData<std::int32_t>(row, 5));
    foreignServerMap_[foreign_server->name] = foreign_server;
    foreignServerMapById_[foreign_server->id] = foreign_server;
  }
}

void Catalog::buildUserMappingMapUnlocked() {
  sqliteConnector_.query(
      "SELECT id, user_id, foreign_server_id, type, options FROM "
      "omnisci_user_mappings");
  auto num_rows = sqliteConnector_.getNumRows();
  for (size_t row = 0; row < num_rows; row++) {
    auto user_mapping = std::make_unique<foreign_storage::UserMapping>(
        sqliteConnector_.getData<int32_t>(row, 0),
        sqliteConnector_.getData<int32_t>(row, 1),
        sqliteConnector_.getData<int32_t>(row, 2),
        sqliteConnector_.getData<std::string>(row, 3),
        sqliteConnector_.getData<std::string>(row, 4));
    userMappingMap_[UserMappingKey{user_mapping->user_id,
                                   user_mapping->foreign_server_id}] =
        std::move(user_mapping);
  }
}

void Catalog::updateForeignTablesInMapUnlocked() {
  CHECK(g_enable_fsi);
  sqliteConnector_.query(
      "SELECT table_id, server_id, options, last_refresh_time, next_refresh_time from "
      "omnisci_foreign_tables");
  auto num_rows = sqliteConnector_.getNumRows();
  for (size_t r = 0; r < num_rows; r++) {
    const auto table_id = sqliteConnector_.getData<int32_t>(r, 0);
    const auto server_id = sqliteConnector_.getData<int32_t>(r, 1);
    const auto& options = sqliteConnector_.getData<std::string>(r, 2);
    const auto last_refresh_time = sqliteConnector_.getData<int64_t>(r, 3);
    const auto next_refresh_time = sqliteConnector_.getData<int64_t>(r, 4);

    CHECK(tableDescriptorMapById_.find(table_id) != tableDescriptorMapById_.end());
    auto foreign_table =
        dynamic_cast<foreign_storage::ForeignTable*>(tableDescriptorMapById_[table_id]);
    CHECK(foreign_table);
    foreign_table->foreign_server = foreignServerMapById_[server_id].get();
    CHECK(foreign_table->foreign_server);
    foreign_table->populateOptionsMap(options);
    foreign_table->last_refresh_time = last_refresh_time;
    foreign_table->next_refresh_time = next_refresh_time;
    if (foreign_table->is_system_table) {
      foreign_table->is_in_memory_system_table =
          shared::contains(foreign_storage::DataWrapperType::IN_MEMORY_DATA_WRAPPERS,
                           foreign_table->foreign_server->data_wrapper_type);
    }
  }
}

void Catalog::reloadForeignTableUnlocked(foreign_storage::ForeignTable& foreign_table) {
  CHECK(g_enable_fsi);
  CHECK_NE(foreign_table.tableId, 0)
      << "reloadForeignTable expects a table with valid id";
  sqliteConnector_.query(
      "SELECT server_id, options, last_refresh_time, next_refresh_time from "
      "omnisci_foreign_tables WHERE table_id == " +
      std::to_string(foreign_table.tableId));
  auto num_rows = sqliteConnector_.getNumRows();
  CHECK_EQ(num_rows, 1U) << "Expected single entry in omnisci_foreign_tables for table'"
                         << foreign_table.tableName << "', instead got " << num_rows;
  const auto server_id = sqliteConnector_.getData<int32_t>(0, 0);
  const auto& options = sqliteConnector_.getData<std::string>(0, 1);
  const auto last_refresh_time = sqliteConnector_.getData<int64_t>(0, 2);
  const auto next_refresh_time = sqliteConnector_.getData<int64_t>(0, 3);

  foreign_table.foreign_server = foreignServerMapById_[server_id].get();
  CHECK(foreign_table.foreign_server);
  foreign_table.populateOptionsMap(options);
  foreign_table.last_refresh_time = last_refresh_time;
  foreign_table.next_refresh_time = next_refresh_time;
  if (foreign_table.is_system_table) {
    foreign_table.is_in_memory_system_table =
        shared::contains(foreign_storage::DataWrapperType::IN_MEMORY_DATA_WRAPPERS,
                         foreign_table.foreign_server->data_wrapper_type);
  }
}

void Catalog::reloadDictionariesFromDiskUnlocked() {
  std::string dictQuery(
      "SELECT dictid, name, nbits, is_shared, refcount from mapd_dictionaries");
  sqliteConnector_.query(dictQuery);
  auto numRows = sqliteConnector_.getNumRows();
  for (size_t r = 0; r < numRows; ++r) {
    auto dictId = sqliteConnector_.getData<int>(r, 0);
    auto dictName = sqliteConnector_.getData<string>(r, 1);
    auto dictNBits = sqliteConnector_.getData<int>(r, 2);
    auto is_shared = sqliteConnector_.getData<bool>(r, 3);
    auto refcount = sqliteConnector_.getData<int>(r, 4);
    auto fname = g_base_path + "/" + shared::kDataDirectoryName + "/DB_" +
                 std::to_string(currentDB_.dbId) + "_DICT_" + std::to_string(dictId);
    DictRef dict_ref(currentDB_.dbId, dictId);
    DictDescriptor dd(dict_ref, dictName, dictNBits, is_shared, refcount, fname, false);
    if (auto it = dictDescriptorMapByRef_.find(dict_ref);
        it == dictDescriptorMapByRef_.end()) {
      dictDescriptorMapByRef_[dict_ref] = std::make_unique<DictDescriptor>(dd);
    } else {
      *it->second = dd;
    }
  }
}

std::list<ColumnDescriptor*> Catalog::sqliteGetColumnsForTableUnlocked(int32_t table_id) {
  std::list<ColumnDescriptor*> cds;
  // TODO(Misiu): Change ColumnDescriptorMap_ to use smartpointers.  Right now we use
  // temporary smartpointers that release their memory once initialized.
  std::list<std::unique_ptr<ColumnDescriptor>> smart_cds;
  std::string columnQuery(
      "SELECT tableid, columnid, name, coltype, colsubtype, coldim, colscale, "
      "is_notnull, compression, comp_param, size, chunks, is_systemcol, is_virtualcol, "
      "virtual_expr, is_deletedcol, default_value from mapd_columns WHERE tableid = " +
      std::to_string(table_id) + " ORDER BY tableid, columnid");
  sqliteConnector_.query(columnQuery);
  auto numRows = sqliteConnector_.getNumRows();
  int32_t skip_physical_cols = 0;
  for (size_t r = 0; r < numRows; ++r) {
    std::unique_ptr<ColumnDescriptor> cd = std::make_unique<ColumnDescriptor>();
    cd->tableId = sqliteConnector_.getData<int>(r, 0);
    cd->columnId = sqliteConnector_.getData<int>(r, 1);
    cd->columnName = sqliteConnector_.getData<string>(r, 2);
    cd->columnType.set_type((SQLTypes)sqliteConnector_.getData<int>(r, 3));
    cd->columnType.set_subtype((SQLTypes)sqliteConnector_.getData<int>(r, 4));
    cd->columnType.set_dimension(sqliteConnector_.getData<int>(r, 5));
    cd->columnType.set_scale(sqliteConnector_.getData<int>(r, 6));
    cd->columnType.set_notnull(sqliteConnector_.getData<bool>(r, 7));
    cd->columnType.set_compression((EncodingType)sqliteConnector_.getData<int>(r, 8));
    cd->columnType.set_comp_param(sqliteConnector_.getData<int>(r, 9));
    cd->columnType.set_size(sqliteConnector_.getData<int>(r, 10));
    cd->chunks = sqliteConnector_.getData<string>(r, 11);
    cd->isSystemCol = sqliteConnector_.getData<bool>(r, 12);
    cd->isVirtualCol = sqliteConnector_.getData<bool>(r, 13);
    cd->virtualExpr = sqliteConnector_.getData<string>(r, 14);
    cd->isDeletedCol = sqliteConnector_.getData<bool>(r, 15);
    if (sqliteConnector_.isNull(r, 16)) {
      cd->default_value = std::nullopt;
    } else {
      cd->default_value = std::make_optional(sqliteConnector_.getData<string>(r, 16));
    }
    cd->isGeoPhyCol = skip_physical_cols-- > 0;
    cd->db_id = getDatabaseId();
    set_dict_key(*cd);
    smart_cds.emplace_back(std::move(cd));
  }
  // Once we have correctly initialized all columns, release their ownership as we
  // currently handle them as free pointers.
  for (auto& cd : smart_cds) {
    cds.emplace_back(cd.release());
  }
  return cds;
}

TableDescriptor* Catalog::createTableFromDiskUnlocked(int32_t table_id) {
  auto td = getTableFromStorage(table_id);
  if (!td) {
    throw NoTableFoundException(table_id);
  }

  if (td->isView) {
    updateViewUnlocked(*td);
  } else {
    td->fragmenter = nullptr;
  }

  if (auto ftd = dynamic_cast<foreign_storage::ForeignTable*>(td.get())) {
    reloadForeignTableUnlocked(*ftd);
  }

  return td.release();
}

void Catalog::setForeignServerProperty(const std::string& server_name,
                                       const std::string& property,
                                       const std::string& value) {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query_with_text_params(
      "SELECT id from omnisci_foreign_servers where name = ?",
      std::vector<std::string>{server_name});
  auto num_rows = sqliteConnector_.getNumRows();
  if (num_rows > 0) {
    CHECK_EQ(size_t(1), num_rows);
    auto server_id = sqliteConnector_.getData<int32_t>(0, 0);
    sqliteConnector_.query_with_text_params(
        "UPDATE omnisci_foreign_servers SET " + property + " = ? WHERE id = ?",
        std::vector<std::string>{value, std::to_string(server_id)});
  } else {
    throw std::runtime_error{"Can not change property \"" + property +
                             "\" for foreign server." + " Foreign server \"" +
                             server_name + "\" is not found."};
  }
}

void Catalog::createDefaultServersIfNotExists() {
  CHECK(g_enable_fsi);
  foreign_storage::OptionsMap options;
  options[foreign_storage::AbstractFileStorageDataWrapper::STORAGE_TYPE_KEY] =
      foreign_storage::AbstractFileStorageDataWrapper::LOCAL_FILE_STORAGE_TYPE;

  std::vector<std::pair<std::string, std::string>> server_names_and_types{
      {shared::kDefaultDelimitedServerName, foreign_storage::DataWrapperType::CSV},
#ifdef ENABLE_IMPORT_PARQUET
      {shared::kDefaultParquetServerName, foreign_storage::DataWrapperType::PARQUET},
#endif
      {shared::kDefaultRasterServerName, foreign_storage::DataWrapperType::RASTER},
      {shared::kDefaultRegexServerName, foreign_storage::DataWrapperType::REGEX_PARSER}};

  for (const auto& [name, type] : server_names_and_types) {
    auto server = std::make_unique<foreign_storage::ForeignServer>(
        name, type, options, shared::kRootUserId);
    server->validate();
    createForeignServerNoLocks(std::move(server), true);
  }
}

// prepare a fresh file reload on next table access
void Catalog::setForReload(const int32_t tableId) {
  const auto td = getMetadataForTable(tableId);
  for (const auto shard : getPhysicalTablesDescriptors(td)) {
    const auto tableEpoch = getTableEpoch(currentDB_.dbId, shard->tableId);
    setTableEpoch(currentDB_.dbId, shard->tableId, tableEpoch);
  }
}

// get a table's data dirs
std::vector<std::string> Catalog::getTableDataDirectories(
    const TableDescriptor* td) const {
  const auto global_file_mgr = getDataMgr().getGlobalFileMgr();
  std::vector<std::string> file_paths;
  for (auto shard : getPhysicalTablesDescriptors(td)) {
    const auto file_mgr = global_file_mgr->getFileMgr(currentDB_.dbId, shard->tableId);
    boost::filesystem::path file_path(file_mgr->getFileMgrBasePath());
    file_paths.push_back(file_path.filename().string());
  }
  return file_paths;
}

// get a column's dict dir basename
std::string Catalog::getColumnDictDirectory(const ColumnDescriptor* cd,
                                            bool file_name_only) const {
  if ((cd->columnType.is_string() || cd->columnType.is_string_array()) &&
      cd->columnType.get_compression() == kENCODING_DICT &&
      cd->columnType.get_comp_param() > 0) {
    const auto dictId = cd->columnType.get_comp_param();
    const DictRef dictRef(currentDB_.dbId, dictId);
    const auto dit = dictDescriptorMapByRef_.find(dictRef);
    CHECK(dit != dictDescriptorMapByRef_.end());
    CHECK(dit->second);
    if (file_name_only) {
      boost::filesystem::path file_path(dit->second->dictFolderPath);
      return file_path.filename().string();
    } else {
      return dit->second->dictFolderPath;
    }
  }
  return std::string();
}

// get a table's dict dirs
std::vector<std::string> Catalog::getTableDictDirectories(
    const TableDescriptor* td) const {
  std::vector<std::string> file_paths;
  for (auto cd : getAllColumnMetadataForTable(td->tableId, false, false, true)) {
    auto file_base = getColumnDictDirectory(cd);
    if (!file_base.empty() &&
        file_paths.end() == std::find(file_paths.begin(), file_paths.end(), file_base)) {
      file_paths.push_back(file_base);
    }
  }
  return file_paths;
}

std::set<std::string> Catalog::getTableDictDirectoryPaths(int32_t table_id) const {
  cat_read_lock read_lock(this);
  std::set<std::string> directory_paths;
  auto it = dict_columns_by_table_id_.find(table_id);
  if (it != dict_columns_by_table_id_.end()) {
    for (auto cd : it->second) {
      auto directory_path = getColumnDictDirectory(cd, false);
      if (!directory_path.empty()) {
        directory_paths.emplace(directory_path);
      }
    }
  }
  return directory_paths;
}

// returns table schema in a string
// NOTE(sy): Might be able to replace dumpSchema() later with
//           dumpCreateTable() after a deeper review of the TableArchiver code.
std::string Catalog::dumpSchema(const TableDescriptor* td) const {
  CHECK(!td->is_system_table);
  cat_read_lock read_lock(this);

  std::ostringstream os;
  os << "CREATE TABLE @T (";
  // gather column defines
  const auto cds = getAllColumnMetadataForTable(td->tableId, false, false, false);
  std::string comma;
  std::vector<std::string> shared_dicts;
  std::map<const std::string, const ColumnDescriptor*> dict_root_cds;
  for (const auto cd : cds) {
    if (!(cd->isSystemCol || cd->isVirtualCol)) {
      const auto& ti = cd->columnType;
      os << comma << quoteIfRequired(cd->columnName);
      // CHAR is perculiar... better dump it as TEXT(32) like \d does
      if (ti.get_type() == SQLTypes::kCHAR) {
        os << " "
           << "TEXT";
      } else if (ti.get_subtype() == SQLTypes::kCHAR) {
        os << " "
           << "TEXT[]";
      } else {
        os << " " << ti.get_type_name();
      }
      os << (ti.get_notnull() ? " NOT NULL" : "");
      if (cd->default_value.has_value()) {
        os << " DEFAULT " << cd->getDefaultValueLiteral();
      }
      if (ti.is_string() || (ti.is_array() && ti.get_subtype() == kTEXT)) {
        auto size = ti.is_array() ? ti.get_logical_size() : ti.get_size();
        if (ti.get_compression() == kENCODING_DICT) {
          // if foreign reference, get referenced tab.col
          const auto dict_id = ti.get_comp_param();
          const DictRef dict_ref(currentDB_.dbId, dict_id);
          const auto dict_it = dictDescriptorMapByRef_.find(dict_ref);
          CHECK(dict_it != dictDescriptorMapByRef_.end());
          const auto dict_name = dict_it->second->dictName;
          // when migrating a table, any foreign dict ref will be dropped
          // and the first cd of a dict will become root of the dict
          if (dict_root_cds.end() == dict_root_cds.find(dict_name)) {
            dict_root_cds[dict_name] = cd;
            os << " ENCODING " << ti.get_compression_name() << "(" << (size * 8) << ")";
          } else {
            const auto dict_root_cd = dict_root_cds[dict_name];
            shared_dicts.push_back("SHARED DICTIONARY (" + cd->columnName +
                                   ") REFERENCES @T(" + dict_root_cd->columnName + ")");
            // "... shouldn't specify an encoding, it borrows from the referenced
            // column"
          }
        } else {
          os << " ENCODING NONE";
        }
      } else if (ti.is_date_in_days() ||
                 (ti.get_size() > 0 && ti.get_size() != ti.get_logical_size())) {
        const auto comp_param = ti.get_comp_param() ? ti.get_comp_param() : 32;
        os << " ENCODING " << ti.get_compression_name() << "(" << comp_param << ")";
      } else if (ti.is_geometry()) {
        if (ti.get_compression() == kENCODING_GEOINT) {
          os << " ENCODING " << ti.get_compression_name() << "(" << ti.get_comp_param()
             << ")";
        } else {
          os << " ENCODING NONE";
        }
      }
      comma = ", ";
    }
  }
  // gather SHARED DICTIONARYs
  if (shared_dicts.size()) {
    os << ", " << boost::algorithm::join(shared_dicts, ", ");
  }
  std::vector<std::string> constraint_definitions;
  gatherTableConstraintInfo(constraint_definitions, td, true);
  for (const auto& definition : constraint_definitions) {
    os << ", " << definition;
  }
  // gather WITH options ...
  std::vector<std::string> with_options;
  with_options.push_back("FRAGMENT_SIZE=" + std::to_string(td->maxFragRows));
  with_options.push_back("MAX_CHUNK_SIZE=" + std::to_string(td->maxChunkSize));
  with_options.push_back("PAGE_SIZE=" + std::to_string(td->fragPageSize));
  with_options.push_back("MAX_ROWS=" + std::to_string(td->maxRows));
  if (td->storageCompression != "none") {
    with_options.push_back("STORAGE_COMPRESSION='" + td->storageCompression + "'");
  }
  if (td->storageMetadata != TableMetadataPolicy::Pages) {
    with_options.push_back(
        std::string{"STORAGE_METADATA='"} +
        File_Namespace::table_metadata_policy_name(td->storageMetadata) + "'");
  }
  with_options.emplace_back(td->hasDeletedCol ? "VACUUM='DELAYED'"
                                              : "VACUUM='IMMEDIATE'");
  if (!td->partitions.empty()) {
    with_options.push_back("PARTITIONS='" + td->partitions + "'");
  }
  if (td->nShards > 0) {
    const auto shard_cd = getMetadataForColumn(td->tableId, td->shardedColumnId);
    CHECK(shard_cd);
    os << ", SHARD KEY(" << shard_cd->columnName << ")";
    with_options.push_back("SHARD_COUNT=" + std::to_string(td->nShards));
  }
  if (td->sortedColumnId > 0) {
    const auto sort_cd = getMetadataForColumn(td->tableId, td->sortedColumnId);
    CHECK(sort_cd);
    with_options.push_back("SORT_COLUMN='" + sort_cd->columnName + "'");
  }
  if (td->maxRollbackEpochs != DEFAULT_MAX_ROLLBACK_EPOCHS &&
      td->maxRollbackEpochs != -1) {
    with_options.push_back("MAX_ROLLBACK_EPOCHS=" +
                           std::to_string(td->maxRollbackEpochs));
  }
  os << ") WITH (" + boost::algorithm::join(with_options, ", ") + ");";
  return os.str();
}

#include "Parser/ReservedKeywords.h"

//! returns true if the string contains one or more spaces
inline bool contains_spaces(std::string_view str) {
  return std::find_if(str.begin(), str.end(), [](const unsigned char& ch) {
           return std::isspace(ch);
         }) != str.end();
}

//! returns true if the string contains one or more OmniSci SQL reserved characters
inline bool contains_sql_reserved_chars(
    std::string_view str,
    std::string_view chars = "`~!@#$%^&*()-=+[{]}\\|;:'\",<.>/?") {
  return str.find_first_of(chars) != std::string_view::npos;
}

//! returns true if the string equals an OmniSci SQL reserved keyword
inline bool is_reserved_sql_keyword(std::string_view str) {
  return reserved_keywords.find(to_upper(std::string(str))) != reserved_keywords.end();
}

// returns a "CREATE TABLE" statement in a string for "SHOW CREATE TABLE"
std::string Catalog::dumpCreateTable(const TableDescriptor* td,
                                     bool multiline_formatting,
                                     bool dump_defaults) const {
  cat_read_lock read_lock(this);
  return dumpCreateTableUnlocked(td, multiline_formatting, dump_defaults);
}

std::optional<std::string> Catalog::dumpCreateTable(int32_t table_id,
                                                    bool multiline_formatting,
                                                    bool dump_defaults) const {
  cat_read_lock read_lock(this);
  const auto td = getMutableMetadataForTableUnlocked(table_id);
  if (!td) {
    return {};
  }
  return dumpCreateTableUnlocked(td, multiline_formatting, dump_defaults);
}

namespace {
std::string escape_comment_guards(const std::string& str) {
  std::string out_str;
  out_str = std::regex_replace(str, std::regex{"/\\*"}, "\\\\/*");
  out_str = std::regex_replace(out_str, std::regex{"\\*/"}, "*\\\\/");
  return out_str;
}
}  // namespace

std::string Catalog::dumpCreateTableUnlocked(const TableDescriptor* td,
                                             bool multiline_formatting,
                                             bool dump_defaults) const {
  auto foreign_table = dynamic_cast<const foreign_storage::ForeignTable*>(td);
  std::ostringstream os;

  std::string table_comment = "";
  if (td->comment.has_value()) {
    table_comment = " /* " + escape_comment_guards(td->comment.value()) + " */";
  }

  if (foreign_table && !td->is_system_table) {
    os << "CREATE FOREIGN TABLE " << td->tableName << table_comment << " (";
  } else if (!td->isView) {
    os << "CREATE ";
    if (td->persistenceLevel == Data_Namespace::MemoryLevel::CPU_LEVEL) {
      os << "TEMPORARY ";
    }
    os << "TABLE " + td->tableName + table_comment + " (";
  } else {
    os << "CREATE VIEW " + td->tableName + " AS " << td->viewSQL;
    return os.str();
  }
  // scan column defines
  std::vector<std::string> additional_info;
  std::set<std::string> shared_dict_column_names;

  gatherAdditionalInfo(additional_info, shared_dict_column_names, td);

  // gather column defines
  const auto cds = getAllColumnMetadataForTable(td->tableId, false, false, false);
  bool force_multiline_formatting = false;
  for (const auto cd : cds) {
    if (!(cd->isSystemCol || cd->isVirtualCol)) {
      if (cd->comment.has_value()) {
        force_multiline_formatting = true;
        break;
      }
    }
  }
  multiline_formatting = multiline_formatting || force_multiline_formatting;

  std::map<const std::string, const ColumnDescriptor*> dict_root_cds;
  bool first = true;
  for (const auto cd : cds) {
    if (!(cd->isSystemCol || cd->isVirtualCol)) {
      const auto& ti = cd->columnType;
      if (!first) {
        os << ",";
        if (!multiline_formatting) {
          os << " ";
        }
      } else {
        first = false;
      }
      if (multiline_formatting) {
        os << "\n  ";
      }
      // column name
      os << quoteIfRequired(cd->columnName);
      // CHAR is perculiar... better dump it as TEXT(32) like \d does
      if (ti.get_type() == SQLTypes::kCHAR) {
        os << " "
           << "TEXT";
      } else if (ti.get_subtype() == SQLTypes::kCHAR) {
        os << " "
           << "TEXT[]";
      } else {
        os << " " << ti.get_type_name();
      }
      os << (ti.get_notnull() ? " NOT NULL" : "");
      if (cd->default_value.has_value()) {
        os << " DEFAULT " << cd->getDefaultValueLiteral();
      }
      if (shared_dict_column_names.find(cd->columnName) ==
          shared_dict_column_names.end()) {
        // avoids "Column ... shouldn't specify an encoding, it borrows it
        //    from the referenced column"
        if (ti.is_string() || (ti.is_array() && ti.get_subtype() == kTEXT)) {
          auto size = ti.is_array() ? ti.get_logical_size() : ti.get_size();
          if (ti.get_compression() == kENCODING_DICT) {
            os << " ENCODING " << ti.get_compression_name() << "(" << (size * 8) << ")";
          } else {
            os << " ENCODING NONE";
          }
        } else if (ti.is_date_in_days() ||
                   (ti.get_size() > 0 && ti.get_size() != ti.get_logical_size())) {
          const auto comp_param = ti.get_comp_param() ? ti.get_comp_param() : 32;
          os << " ENCODING " << ti.get_compression_name() << "(" << comp_param << ")";
        } else if (ti.is_geometry()) {
          if (ti.get_compression() == kENCODING_GEOINT) {
            os << " ENCODING " << ti.get_compression_name() << "(" << ti.get_comp_param()
               << ")";
          } else {
            os << " ENCODING NONE";
          }
        }
      }
      if (cd->comment.has_value()) {
        os << " /* " << escape_comment_guards(cd->comment.value()) << " */";
      }
    }
  }
  // gather SHARED DICTIONARYs
  if (additional_info.size()) {
    std::string comma;
    if (!multiline_formatting) {
      comma = ", ";
    } else {
      comma = ",\n  ";
    }
    os << comma;
    os << boost::algorithm::join(additional_info, comma);
  }
  os << ")";

  std::vector<std::string> with_options;
  if (foreign_table && !td->is_system_table) {
    if (multiline_formatting) {
      os << "\n";
    } else {
      os << " ";
    }
    os << "SERVER " << foreign_table->foreign_server->name;

    // gather WITH options ...
    for (const auto& [option, value] : foreign_table->options) {
      with_options.emplace_back(option + "='" + value + "'");
    }
  }

  if (dump_defaults || td->maxFragRows != DEFAULT_FRAGMENT_ROWS) {
    with_options.push_back("FRAGMENT_SIZE=" + std::to_string(td->maxFragRows));
  }
  if (dump_defaults || td->maxChunkSize != DEFAULT_MAX_CHUNK_SIZE) {
    with_options.push_back("MAX_CHUNK_SIZE=" + std::to_string(td->maxChunkSize));
  }
  if (!foreign_table && (dump_defaults || td->fragPageSize != DEFAULT_PAGE_SIZE)) {
    with_options.push_back("PAGE_SIZE=" + std::to_string(td->fragPageSize));
  }
  if (!foreign_table && (dump_defaults || td->maxRows != DEFAULT_MAX_ROWS)) {
    with_options.push_back("MAX_ROWS=" + std::to_string(td->maxRows));
  }
  if (td->supportsStorageCompression() &&
      (dump_defaults || td->storageCompression != "none")) {
    with_options.push_back("STORAGE_COMPRESSION='" + td->storageCompression + "'");
  }
  if (td->supportsStorageCompression() &&
      (dump_defaults || td->storageMetadata != TableMetadataPolicy::Pages)) {
    with_options.push_back(
        std::string{"STORAGE_METADATA='"} +
        File_Namespace::table_metadata_policy_name(td->storageMetadata) + "'");
  }
  if ((dump_defaults || td->maxRollbackEpochs != DEFAULT_MAX_ROLLBACK_EPOCHS) &&
      td->maxRollbackEpochs != -1) {
    with_options.push_back("MAX_ROLLBACK_EPOCHS=" +
                           std::to_string(td->maxRollbackEpochs));
  }
  if (!foreign_table && (dump_defaults || !td->hasDeletedCol)) {
    with_options.emplace_back(td->hasDeletedCol ? "VACUUM='DELAYED'"
                                                : "VACUUM='IMMEDIATE'");
  }
  if (!foreign_table && !td->partitions.empty()) {
    with_options.push_back("PARTITIONS='" + td->partitions + "'");
  }
  if (!foreign_table && td->nShards > 0) {
    const auto shard_cd = getMetadataForColumn(td->tableId, td->shardedColumnId);
    CHECK(shard_cd);
    with_options.push_back("SHARD_COUNT=" + std::to_string(td->nShards));
  }
  if (!foreign_table && td->sortedColumnId > 0) {
    const auto sort_cd = getMetadataForColumn(td->tableId, td->sortedColumnId);
    CHECK(sort_cd);
    with_options.push_back("SORT_COLUMN='" + sort_cd->columnName + "'");
  }

  if (!with_options.empty()) {
    if (!multiline_formatting) {
      os << " ";
    } else {
      os << "\n";
    }
    os << "WITH (" + boost::algorithm::join(with_options, ", ") + ")";
  }
  os << ";";
  return os.str();
}

std::string Catalog::dumpCreateServer(const std::string& name,
                                      bool multiline_formatting) const {
  cat_read_lock read_lock(this);
  auto server_it = foreignServerMap_.find(name);
  if (server_it == foreignServerMap_.end()) {
    throw std::runtime_error("Foreign server " + name + " does not exist.");
  }
  auto server = server_it->second.get();
  std::ostringstream os;
  os << "CREATE SERVER " << name << " FOREIGN DATA WRAPPER " << server->data_wrapper_type;
  std::vector<std::string> with_options;
  for (const auto& [option, value] : server->options) {
    with_options.emplace_back(option + "='" + value + "'");
  }
  if (!with_options.empty()) {
    if (!multiline_formatting) {
      os << " ";
    } else {
      os << "\n";
    }
    os << "WITH (" + boost::algorithm::join(with_options, ", ") + ")";
  }
  os << ";";
  return os.str();
}

bool Catalog::validateNonExistentTableOrView(const std::string& name,
                                             const bool if_not_exists) {
  if (getMetadataForTable(name, false)) {
    if (if_not_exists) {
      return false;
    }
    throw std::runtime_error("Table or View with name \"" + name + "\" already exists.");
  }
  return true;
}

std::vector<std::string> Catalog::getAllForeignTableNamesForRefresh() const {
  cat_read_lock read_lock(this);
  std::vector<std::string> table_names;
  for (auto entry : tableDescriptorMapById_) {
    auto table_descriptor = entry.second;
    if (table_descriptor->storageType == StorageType::FOREIGN_TABLE) {
      auto foreign_table = dynamic_cast<foreign_storage::ForeignTable*>(table_descriptor);
      CHECK(foreign_table);
      auto timing_type_entry = foreign_table->options.find(
          foreign_storage::ForeignTable::REFRESH_TIMING_TYPE_KEY);
      CHECK(timing_type_entry != foreign_table->options.end());
      auto current_time = foreign_storage::RefreshTimeCalculator::getCurrentTime();
      if (timing_type_entry->second ==
              foreign_storage::ForeignTable::SCHEDULE_REFRESH_TIMING_TYPE &&
          foreign_table->next_refresh_time <= current_time) {
        table_names.emplace_back(foreign_table->tableName);
      }
    }
  }
  return table_names;
}

void Catalog::updateForeignTableRefreshTimes(const int32_t table_id) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  CHECK(tableDescriptorMapById_.find(table_id) != tableDescriptorMapById_.end());
  auto table_descriptor = tableDescriptorMapById_.find(table_id)->second;
  CHECK(table_descriptor);
  auto foreign_table = dynamic_cast<foreign_storage::ForeignTable*>(table_descriptor);
  CHECK(foreign_table);
  auto last_refresh_time = foreign_storage::RefreshTimeCalculator::getCurrentTime();
  auto next_refresh_time = get_next_refresh_time(*foreign_table);
  sqliteConnector_.query_with_text_params(
      "UPDATE omnisci_foreign_tables SET last_refresh_time = ?, next_refresh_time = ? "
      "WHERE table_id = ?",
      std::vector<std::string>{std::to_string(last_refresh_time),
                               std::to_string(next_refresh_time),
                               std::to_string(foreign_table->tableId)});
  foreign_table->last_refresh_time = last_refresh_time;
  foreign_table->next_refresh_time = next_refresh_time;
}

// TODO(Misiu): This function should be merged with setForeignServerOptions via
// inheritance rather than replication similar functions.
void Catalog::setForeignTableOptions(const std::string& table_name,
                                     foreign_storage::OptionsMap& options_map,
                                     bool clear_existing_options) {
  cat_write_lock write_lock(this);
  // update in-memory table
  auto foreign_table = getForeignTableUnlocked(table_name);
  auto saved_options = foreign_table->options;
  foreign_table->populateOptionsMap(std::move(options_map), clear_existing_options);
  try {
    foreign_table->validateOptionValues();
  } catch (const std::exception& e) {
    // validation did not succeed:
    // revert to saved options & throw exception
    foreign_table->options = saved_options;
    throw;
  }
  setForeignTableProperty(
      foreign_table, "options", foreign_table->getOptionsAsJsonString());
}

void Catalog::setForeignTableProperty(const foreign_storage::ForeignTable* table,
                                      const std::string& property,
                                      const std::string& value) {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query_with_text_params(
      "SELECT table_id from omnisci_foreign_tables where table_id = ?",
      std::vector<std::string>{std::to_string(table->tableId)});
  auto num_rows = sqliteConnector_.getNumRows();
  if (num_rows > 0) {
    CHECK_EQ(size_t(1), num_rows);
    sqliteConnector_.query_with_text_params(
        "UPDATE omnisci_foreign_tables SET " + property + " = ? WHERE table_id = ?",
        std::vector<std::string>{value, std::to_string(table->tableId)});
  } else {
    throw std::runtime_error{"Can not change property \"" + property +
                             "\" for foreign table." + " Foreign table \"" +
                             table->tableName + "\" is not found."};
  }
}

std::string Catalog::quoteIfRequired(const std::string& column_name) const {
  if (is_reserved_sql_keyword(column_name) || contains_spaces(column_name) ||
      contains_sql_reserved_chars(column_name)) {
    return get_quoted_string(column_name, '"', '"');
  } else {
    return column_name;
  }
}

// this will gather information that represents the shared dictionary columns
// as they are on the table NOW not at original creation
void Catalog::gatherAdditionalInfo(std::vector<std::string>& additional_info,
                                   std::set<std::string>& shared_dict_column_names,
                                   const TableDescriptor* td) const {
  if (td->nShards > 0) {
    ColumnIdKey columnIdKey(td->tableId, td->shardedColumnId);
    auto scd = columnDescriptorMapById_.find(columnIdKey)->second;
    CHECK(scd);
    std::string txt = "SHARD KEY (" + quoteIfRequired(scd->columnName) + ")";
    additional_info.emplace_back(txt);
  }
  const auto cds = getAllColumnMetadataForTable(td->tableId, false, false, false);
  for (const auto cd : cds) {
    if (!(cd->isSystemCol || cd->isVirtualCol)) {
      const SQLTypeInfo& ti = cd->columnType;
      if (ti.get_compression() != kENCODING_DICT) {
        continue;
      }
      auto dictId = ti.get_comp_param();

      // now we need to check how many other users have this dictionary

      DictRef dict_ref(currentDB_.dbId, dictId);
      const auto dictIt = dictDescriptorMapByRef_.find(dict_ref);
      if (dictIt == dictDescriptorMapByRef_.end()) {
        LOG(ERROR) << "missing dictionary " << dictId << " for table " << td->tableName;
        continue;
      }

      const auto& dd = dictIt->second;
      if (dd->refcount > 1) {
        auto lowest_table = td->tableId;
        auto lowest_column = cd->columnId;
        std::string lowest_column_name;
        // we have multiple tables using this dictionary
        // find the other occurances and keep the "lowest"
        for (auto const& [key, val] : columnDescriptorMap_) {
          if (val->columnType.get_compression() == kENCODING_DICT &&
              val->columnType.get_comp_param() == dictId &&
              !(val->tableId == td->tableId && val->columnId == cd->columnId)) {
            if (val->tableId < lowest_table) {
              lowest_table = val->tableId;
              lowest_column = val->columnId;
              lowest_column_name = val->columnName;
            }
            if (val->columnId < lowest_column) {
              lowest_column = val->columnId;
              lowest_column_name = val->columnName;
            }
          }
        }
        if (lowest_table != td->tableId || lowest_column != cd->columnId) {
          // we are referencing a different tables dictionary
          auto lowest_td = tableDescriptorMapById_.find(lowest_table)->second;
          CHECK(lowest_td);
          std::string txt = "SHARED DICTIONARY (" + quoteIfRequired(cd->columnName) +
                            ") REFERENCES " + lowest_td->tableName + "(" +
                            quoteIfRequired(lowest_column_name) + ")";

          additional_info.emplace_back(txt);
          shared_dict_column_names.insert(cd->columnName);
        }
      }
    }
  }
  gatherTableConstraintInfo(additional_info, td, false);
}

void Catalog::gatherTableConstraintInfo(std::vector<std::string>& additional_info,
                                        const TableDescriptor* td,
                                        bool for_archive) const {
  for (const auto& constraint : getTableConstraints(td)) {
    // A single-table archive must not depend on tables it does not contain.
    if (for_archive && constraint.type == TableConstraintType::ForeignKey &&
        !foreign_key_references_table(constraint, td->tableName)) {
      continue;
    }
    std::vector<std::string> quoted_columns;
    quoted_columns.reserve(constraint.column_names.size());
    for (const auto& column_name : constraint.column_names) {
      quoted_columns.emplace_back(quoteIfRequired(column_name));
    }

    std::string constraint_sql;
    if (constraint.name && !constraint.name->empty()) {
      constraint_sql += "CONSTRAINT " + quoteIfRequired(*constraint.name) + " ";
    }
    constraint_sql += table_constraint_type_to_string(constraint.type) + " (" +
                      boost::algorithm::join(quoted_columns, ", ") + ")";

    if (constraint.type == TableConstraintType::ForeignKey &&
        constraint.foreign_key_reference) {
      std::vector<std::string> quoted_reference_columns;
      quoted_reference_columns.reserve(
          constraint.foreign_key_reference->column_names.size());
      for (const auto& column_name : constraint.foreign_key_reference->column_names) {
        quoted_reference_columns.emplace_back(quoteIfRequired(column_name));
      }
      const auto& referenced_table = constraint.foreign_key_reference->table_name;
      const auto reference_name =
          for_archive && boost::iequals(referenced_table, td->tableName)
              ? std::string{"@T"}
              : quoteIfRequired(referenced_table);
      constraint_sql += " REFERENCES " + reference_name + " (" +
                        boost::algorithm::join(quoted_reference_columns, ", ") + ")";
    }
    additional_info.emplace_back(constraint_sql);
  }
}

int32_t Catalog::createCustomExpression(
    std::unique_ptr<CustomExpression> custom_expression) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  int32_t custom_expression_id{-1};
  try {
    auto data_source_type_str =
        CustomExpression::dataSourceTypeToString(custom_expression->data_source_type);
    auto data_source_id_str = std::to_string(custom_expression->data_source_id);
    std::string custom_expr_select_query{
        "SELECT id FROM omnisci_custom_expressions WHERE name = ? and data_source_type = "
        "? and data_source_id = ? and is_deleted = ?"};
    std::vector<std::string> custom_expr_select_params{custom_expression->name,
                                                       data_source_type_str,
                                                       data_source_id_str,
                                                       std::to_string(false)};
    sqliteConnector_.query_with_text_params(custom_expr_select_query,
                                            custom_expr_select_params);
    if (sqliteConnector_.getNumRows() > 0) {
      throw std::runtime_error{
          "A custom expression with the given "
          "name and data source already exists."};
    }
    sqliteConnector_.query_with_text_params(
        "INSERT INTO omnisci_custom_expressions(name, expression_json, "
        "data_source_type, data_source_id, is_deleted) VALUES (?,?,?,?,?)",
        std::vector<std::string>{custom_expression->name,
                                 custom_expression->expression_json,
                                 data_source_type_str,
                                 data_source_id_str,
                                 std::to_string(false)});
    sqliteConnector_.query_with_text_params(custom_expr_select_query,
                                            custom_expr_select_params);
    CHECK_EQ(sqliteConnector_.getNumRows(), static_cast<size_t>(1));
    custom_expression->id = sqliteConnector_.getData<int32_t>(0, 0);
    custom_expression_id = custom_expression->id;
    CHECK(custom_expr_map_by_id_.find(custom_expression->id) ==
          custom_expr_map_by_id_.end());
    custom_expr_map_by_id_[custom_expression->id] = std::move(custom_expression);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
  CHECK_GT(custom_expression_id, 0);
  return custom_expression_id;
}

const CustomExpression* Catalog::getCustomExpression(int32_t custom_expression_id) const {
  cat_read_lock read_lock(this);
  auto it = custom_expr_map_by_id_.find(custom_expression_id);
  if (it != custom_expr_map_by_id_.end()) {
    return it->second.get();
  }
  return nullptr;
}

const std::unique_ptr<const CustomExpression> Catalog::getCustomExpressionFromStorage(
    int32_t custom_expression_id) {
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query_with_text_params(
      "SELECT id, name, expression_json, data_source_type, data_source_id, "
      "is_deleted FROM omnisci_custom_expressions WHERE id = ?",
      std::vector<std::string>{to_string(custom_expression_id)});
  if (sqliteConnector_.getNumRows() > 0) {
    CHECK_EQ(sqliteConnector_.getNumRows(), static_cast<size_t>(1));
    return getCustomExpressionFromConnector(0);
  }
  return nullptr;
}

std::vector<const CustomExpression*> Catalog::getCustomExpressionsForUser(
    const UserMetadata& user) const {
  std::vector<const CustomExpression*> all_custom_expressions;
  {
    // Get custom expression pointers separately in order to avoid holding the catalog
    // read lock while checking privileges (which may cause a deadlock).
    cat_read_lock read_lock(this);
    for (const auto& [id, custom_expression] : custom_expr_map_by_id_) {
      all_custom_expressions.emplace_back(custom_expression.get());
    }
  }

  std::vector<const CustomExpression*> filtered_custom_expressions;
  for (const auto custom_expression : all_custom_expressions) {
    CHECK(custom_expression->data_source_type == DataSourceType::TABLE);
    DBObject db_object{custom_expression->data_source_id, TableDBObjectType};
    db_object.loadKey(*this);
    db_object.setPrivileges(AccessPrivileges::SELECT_FROM_TABLE);
    if (SysCatalog::instance().checkPrivileges(user, {db_object})) {
      filtered_custom_expressions.emplace_back(custom_expression);
    }
  }
  return filtered_custom_expressions;
}

void Catalog::updateCustomExpression(int32_t custom_expression_id,
                                     const std::string& expression_json) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  auto it = custom_expr_map_by_id_.find(custom_expression_id);
  if (it == custom_expr_map_by_id_.end() || it->second->is_deleted) {
    throw std::runtime_error{"Custom expression with id \"" +
                             std::to_string(custom_expression_id) + "\" does not exist."};
  }
  auto old_expression_json = it->second->expression_json;
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    sqliteConnector_.query_with_text_params(
        "SELECT id FROM omnisci_custom_expressions WHERE id = ?",
        std::vector<std::string>{std::to_string(custom_expression_id)});
    CHECK_EQ(sqliteConnector_.getNumRows(), static_cast<size_t>(1));
    sqliteConnector_.query_with_text_params(
        "UPDATE omnisci_custom_expressions SET expression_json = ? WHERE id = ?",
        std::vector<std::string>{expression_json, std::to_string(custom_expression_id)});
    it->second->expression_json = expression_json;
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    it->second->expression_json = old_expression_json;
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::deleteCustomExpressions(const std::vector<int32_t>& custom_expression_ids,
                                      bool do_soft_delete) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);

  std::vector<int32_t> invalid_ids;
  for (const auto id : custom_expression_ids) {
    if (custom_expr_map_by_id_.find(id) == custom_expr_map_by_id_.end()) {
      invalid_ids.emplace_back(id);
    }
  }
  if (!invalid_ids.empty()) {
    throw std::runtime_error{"Custom expressions with ids: " + join(invalid_ids, ",") +
                             " do not exist."};
  }
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    for (const auto id : custom_expression_ids) {
      sqliteConnector_.query_with_text_params(
          "SELECT id FROM omnisci_custom_expressions WHERE id = ?",
          std::vector<std::string>{std::to_string(id)});
      CHECK_EQ(sqliteConnector_.getNumRows(), static_cast<size_t>(1));
      if (do_soft_delete) {
        sqliteConnector_.query_with_text_params(
            "UPDATE omnisci_custom_expressions SET is_deleted = ? WHERE id = ?",
            std::vector<std::string>{std::to_string(true), std::to_string(id)});
      } else {
        sqliteConnector_.query_with_text_params(
            "DELETE FROM omnisci_custom_expressions WHERE id = ?",
            std::vector<std::string>{std::to_string(id)});
      }
    }

    for (const auto id : custom_expression_ids) {
      if (do_soft_delete) {
        auto it = custom_expr_map_by_id_.find(id);
        CHECK(it != custom_expr_map_by_id_.end());
        it->second->is_deleted = true;
      } else {
        custom_expr_map_by_id_.erase(id);
      }
    }
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

namespace {
int32_t validate_and_get_user_id(const std::string& user_name) {
  UserMetadata user;
  if (!SysCatalog::instance().getMetadataForUser(user_name, user)) {
    throw std::runtime_error{"User with username \"" + user_name + "\" does not exist."};
  }
  return user.userId;
}

std::string convert_object_owners_map_to_string(
    int32_t db_id,
    int32_t new_owner_id,
    const std::map<int32_t, std::vector<DBObject>>& old_owner_db_objects) {
  std::stringstream result;
  for (const auto& [old_owner_id, db_objects] : old_owner_db_objects) {
    result << "db_id: " << db_id << ", new_owner_user_id: " << new_owner_id
           << ", old_owner_user_id: " << old_owner_id << ", db_objects: [";
    bool first_object{true};
    for (const auto& db_object : db_objects) {
      if (first_object) {
        first_object = false;
      } else {
        result << ", ";
      }
      result << "\"object_id: " << db_object.getObjectKey().objectId
             << ", object_type: " << DBObjectTypeToString(db_object.getType()) << "\"";
    }
    result << "]\n";
  }
  return result.str();
}

void add_db_object(const std::string& object_name,
                   DBObjectType object_type,
                   int32_t user_id,
                   const AccessPrivileges& privileges,
                   std::map<int32_t, std::vector<DBObject>>& db_objects) {
  DBObject db_object{object_name, object_type};
  db_object.setPrivileges(privileges);
  db_objects[user_id].emplace_back(db_object);
}
}  // namespace

void Catalog::reassignOwners(const std::set<std::string>& old_owners,
                             const std::string& new_owner) {
  CHECK(!old_owners.empty());
  int32_t new_owner_id = validate_and_get_user_id(new_owner);
  std::map<int32_t, std::string> old_owners_user_name_by_id;
  std::set<int32_t> old_owner_ids;
  for (const auto& old_owner : old_owners) {
    auto old_owner_id = validate_and_get_user_id(old_owner);
    if (old_owner_id != new_owner_id) {
      old_owner_ids.emplace(old_owner_id);
      old_owners_user_name_by_id[old_owner_id] = old_owner;
    }
  }

  // An empty set after the above loop implies reassignment to the same user (i.e. all
  // users in the old_owners set is the same as new_owner). Do nothing in this case.
  if (old_owner_ids.empty()) {
    return;
  }

  std::map<int32_t, std::vector<DBObject>> old_owner_db_objects;
  {
    cat_write_lock write_lock(this);
    cat_sqlite_lock sqlite_lock(this);
    sqliteConnector_.query("BEGIN TRANSACTION");
    try {
      for (const auto old_user_id : old_owner_ids) {
        sqliteConnector_.query_with_text_params(
            "UPDATE mapd_tables SET userid = ? WHERE userid = ?",
            std::vector<std::string>{std::to_string(new_owner_id),
                                     std::to_string(old_user_id)});

        sqliteConnector_.query_with_text_params(
            "UPDATE mapd_dashboards SET userid = ? WHERE userid = ?",
            std::vector<std::string>{std::to_string(new_owner_id),
                                     std::to_string(old_user_id)});

        if (g_enable_fsi) {
          sqliteConnector_.query_with_text_params(
              "UPDATE omnisci_foreign_servers SET owner_user_id = ? "
              "WHERE owner_user_id = ?",
              std::vector<std::string>{std::to_string(new_owner_id),
                                       std::to_string(old_user_id)});
        }
      }

      for (const auto& [table_name, td] : tableDescriptorMap_) {
        if (shared::contains(old_owner_ids, td->userId)) {
          if (td->isView) {
            add_db_object(td->tableName,
                          DBObjectType::ViewDBObjectType,
                          td->userId,
                          AccessPrivileges::ALL_VIEW,
                          old_owner_db_objects);
          } else {
            add_db_object(td->tableName,
                          DBObjectType::TableDBObjectType,
                          td->userId,
                          AccessPrivileges::ALL_TABLE,
                          old_owner_db_objects);
          }
          td->userId = new_owner_id;
        }
      }

      DashboardDescriptorMap new_owner_dashboard_map;
      for (auto it = dashboardDescriptorMap_.begin();
           it != dashboardDescriptorMap_.end();) {
        if (auto dashboard = it->second;
            shared::contains(old_owner_ids, dashboard->userId)) {
          DBObject db_object{dashboard->dashboardId, DBObjectType::DashboardDBObjectType};
          db_object.setPrivileges(AccessPrivileges::ALL_DASHBOARD);
          old_owner_db_objects[dashboard->userId].emplace_back(db_object);

          // Dashboards in the dashboardDescriptorMap_ use keys with the format
          // "{user id}:{dashboard name}". Ensure that map entries are replaced
          // with the new owner's user id.
          std::string old_key{std::to_string(dashboard->userId) + ":" +
                              dashboard->dashboardName};
          CHECK_EQ(it->first, old_key);
          std::string new_key{std::to_string(new_owner_id) + ":" +
                              dashboard->dashboardName};
          CHECK(dashboardDescriptorMap_.find(new_key) == dashboardDescriptorMap_.end());
          new_owner_dashboard_map[new_key] = dashboard;
          dashboard->userId = new_owner_id;
          dashboard->user = new_owner;
          it = dashboardDescriptorMap_.erase(it);
        } else {
          it++;
        }
      }
      dashboardDescriptorMap_.merge(new_owner_dashboard_map);

      if (g_enable_fsi) {
        for (const auto& [server_name, server] : foreignServerMap_) {
          if (shared::contains(old_owner_ids, server->user_id)) {
            add_db_object(server->name,
                          DBObjectType::ServerDBObjectType,
                          server->user_id,
                          AccessPrivileges::ALL_SERVER,
                          old_owner_db_objects);
            server->user_id = new_owner_id;
          }
        }
      }

      // Ensure new owner is set in the DB objects.
      for (auto& [old_owner_id, db_objects] : old_owner_db_objects) {
        for (auto& db_object : db_objects) {
          db_object.loadKey(*this);
          CHECK_EQ(db_object.getOwner(), new_owner_id);
          const auto& object_key = db_object.getObjectKey();
          CHECK_EQ(object_key.dbId, getDatabaseId());
          CHECK_NE(object_key.objectId, -1);
        }
      }
    } catch (std::exception& e) {
      sqliteConnector_.query("ROLLBACK TRANSACTION");
      restoreOldOwnersInMemory(
          old_owners_user_name_by_id, old_owner_db_objects, new_owner_id);
      throw;
    }
    sqliteConnector_.query("END TRANSACTION");
  }

  try {
    SysCatalog::instance().reassignObjectOwners(
        old_owner_db_objects, new_owner_id, *this);
  } catch (std::exception& e) {
    restoreOldOwners(old_owners_user_name_by_id, old_owner_db_objects, new_owner_id);
    throw;
  }
}

void Catalog::restoreOldOwners(
    const std::map<int32_t, std::string>& old_owners_user_name_by_id,
    const std::map<int32_t, std::vector<DBObject>>& old_owner_db_objects,
    int32_t new_owner_id) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    for (const auto& [old_owner_id, db_objects] : old_owner_db_objects) {
      for (const auto& db_object : db_objects) {
        auto object_id = db_object.getObjectKey().objectId;
        CHECK_GT(object_id, 0);
        std::vector<std::string> query_params{std::to_string(old_owner_id),
                                              std::to_string(new_owner_id),
                                              std::to_string(object_id)};
        auto object_type = db_object.getType();
        if (object_type == DBObjectType::TableDBObjectType ||
            object_type == DBObjectType::ViewDBObjectType) {
          sqliteConnector_.query_with_text_params(
              "UPDATE mapd_tables SET userid = ? WHERE userid = ? AND tableid = ?",
              query_params);
        } else if (object_type == DBObjectType::DashboardDBObjectType) {
          sqliteConnector_.query_with_text_params(
              "UPDATE mapd_dashboards SET userid = ? WHERE userid = ? AND id = ?",
              query_params);
        } else if (object_type == DBObjectType::ServerDBObjectType) {
          CHECK(g_enable_fsi);
          sqliteConnector_.query_with_text_params(
              "UPDATE omnisci_foreign_servers SET owner_user_id = ? "
              "WHERE owner_user_id = ? AND id = ?",
              query_params);
        } else {
          UNREACHABLE() << "Unexpected DB object type: " << static_cast<int>(object_type);
        }
      }
    }
    restoreOldOwnersInMemory(
        old_owners_user_name_by_id, old_owner_db_objects, new_owner_id);
  } catch (std::exception& e) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    LOG(FATAL)
        << "Unable to restore database objects ownership after an error occurred. "
           "Database object ownership information may be in an inconsistent state. " +
               convert_object_owners_map_to_string(
                   getDatabaseId(), new_owner_id, old_owner_db_objects);
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::restoreOldOwnersInMemory(
    const std::map<int32_t, std::string>& old_owners_user_name_by_id,
    const std::map<int32_t, std::vector<DBObject>>& old_owner_db_objects,
    int32_t new_owner_id) {
  for (const auto& [old_owner_id, db_objects] : old_owner_db_objects) {
    for (const auto& db_object : db_objects) {
      auto object_id = db_object.getObjectKey().objectId;
      auto object_type = db_object.getType();
      if (object_type == DBObjectType::TableDBObjectType ||
          object_type == DBObjectType::ViewDBObjectType) {
        auto it = tableDescriptorMapById_.find(object_id);
        CHECK(it != tableDescriptorMapById_.end());
        CHECK(it->second);
        it->second->userId = old_owner_id;
      } else if (object_type == DBObjectType::DashboardDBObjectType) {
        auto it = dashboardDescriptorMap_.find(std::to_string(new_owner_id) + ":" +
                                               db_object.getName());
        CHECK(it != dashboardDescriptorMap_.end());
        CHECK(it->second);
        it->second->userId = old_owner_id;
        auto user_name_it = old_owners_user_name_by_id.find(old_owner_id);
        CHECK(user_name_it != old_owners_user_name_by_id.end());
        it->second->user = user_name_it->second;
        dashboardDescriptorMap_[std::to_string(old_owner_id) + ":" +
                                db_object.getName()] = it->second;
        dashboardDescriptorMap_.erase(it);
      } else if (object_type == DBObjectType::ServerDBObjectType) {
        auto it = foreignServerMapById_.find(object_id);
        CHECK(it != foreignServerMapById_.end());
        CHECK(it->second);
        it->second->user_id = old_owner_id;
      } else {
        UNREACHABLE() << "Unexpected DB object type: " << static_cast<int>(object_type);
      }
    }
  }
}

void Catalog::conditionallyInitializeSystemObjects(const UserMetadata& root_user) {
  if (g_enable_system_tables && isInfoSchemaDb()) {
    initializeSystemServers();
    initializeSystemTables();
    initializeSystemDashboards(root_user);
  }
}

bool Catalog::isInfoSchemaDb() const {
  return name() == shared::kInfoSchemaDbName;
}

void Catalog::initializeSystemServers() {
  createSystemTableServer(CATALOG_SERVER_NAME,
                          foreign_storage::DataWrapperType::INTERNAL_CATALOG);
  createSystemTableServer(MEMORY_STATS_SERVER_NAME,
                          foreign_storage::DataWrapperType::INTERNAL_MEMORY_STATS);
  createSystemTableServer(STORAGE_STATS_SERVER_NAME,
                          foreign_storage::DataWrapperType::INTERNAL_STORAGE_STATS);
  createSystemTableServer(EXECUTOR_STATS_SERVER_NAME,
                          foreign_storage::DataWrapperType::INTERNAL_EXECUTOR_STATS);
  createSystemTableServer(ML_METADATA_SERVER_NAME,
                          foreign_storage::DataWrapperType::INTERNAL_ML_MODEL_METADATA);

  if (g_enable_logs_system_tables) {
    foreign_storage::OptionsMap log_server_options;
    log_server_options
        [foreign_storage::AbstractFileStorageDataWrapper::STORAGE_TYPE_KEY] =
            foreign_storage::AbstractFileStorageDataWrapper::LOCAL_FILE_STORAGE_TYPE;
    log_server_options[foreign_storage::AbstractFileStorageDataWrapper::BASE_PATH_KEY] =
        logger::get_log_dir_path().string();
    createSystemTableServer(LOGS_SERVER_NAME,
                            foreign_storage::DataWrapperType::INTERNAL_LOGS,
                            log_server_options);
  }
}

namespace {
inline SQLTypeInfo get_encoded_text_type() {
  return {kTEXT, 0, 0, false, kENCODING_DICT, 32, kNULLT};
}

inline SQLTypeInfo get_var_array_type(SQLTypes type) {
  SQLTypeInfo sql_type_info{kARRAY, 0, 0, false, kENCODING_NONE, 0, type};
  sql_type_info.set_size(-1);
  return sql_type_info;
}

inline SQLTypeInfo get_var_encoded_text_array_type() {
  auto sql_type_info = get_var_array_type(kTEXT);
  sql_type_info.set_compression(kENCODING_DICT);
  sql_type_info.set_comp_param(32);
  return sql_type_info;
}

void set_common_log_system_table_options(foreign_storage::ForeignTable& foreign_table) {
  using foreign_storage::ForeignTable;
  if (g_enable_logs_system_tables_auto_refresh) {
    foreign_table.options[ForeignTable::REFRESH_TIMING_TYPE_KEY] =
        ForeignTable::SCHEDULE_REFRESH_TIMING_TYPE;
    // Set start date time to 1 minute from now.
    auto start_epoch = foreign_storage::RefreshTimeCalculator::getCurrentTime() + 60;
    foreign_table.options[ForeignTable::REFRESH_START_DATE_TIME_KEY] =
        shared::convert_temporal_to_iso_format(start_epoch, kTIMESTAMP, 0);
    foreign_table.options[ForeignTable::REFRESH_INTERVAL_KEY] =
        g_logs_system_tables_refresh_interval;
  } else {
    foreign_table.options[ForeignTable::REFRESH_TIMING_TYPE_KEY] =
        ForeignTable::MANUAL_REFRESH_TIMING_TYPE;
  }
  foreign_table.options[ForeignTable::REFRESH_UPDATE_TYPE_KEY] =
      ForeignTable::APPEND_REFRESH_UPDATE_TYPE;
  using foreign_storage::AbstractFileStorageDataWrapper;
  foreign_table.options[AbstractFileStorageDataWrapper::ALLOW_FILE_ROLL_OFF_KEY] = "TRUE";
}

void set_common_db_log_system_table_options(
    foreign_storage::ForeignTable& foreign_table) {
  // Each log entry should start with a timestamp.
  using foreign_storage::RegexFileBufferParser;
  foreign_table.options[RegexFileBufferParser::LINE_START_REGEX_KEY] =
      "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}\\.\\d{6}";
  using foreign_storage::AbstractFileStorageDataWrapper;
  foreign_table.options[AbstractFileStorageDataWrapper::REGEX_PATH_FILTER_KEY] =
      ".*heavydb\\.INFO\\..*";
  set_common_log_system_table_options(foreign_table);
}

void clear_cached_table_data(const Data_Namespace::DataMgr* data_mgr,
                             int32_t db_id,
                             int32_t table_id) {
  auto cache = data_mgr->getPersistentStorageMgr()->getDiskCache();
  if (cache) {
    cache->clearForTablePrefix({db_id, table_id});
  }
}

void drop_tables(Catalog& catalog, const std::vector<std::string>& table_names) {
  for (const auto& table_name : table_names) {
    if (auto td = catalog.getMetadataForTable(table_name, false)) {
      clear_cached_table_data(
          &catalog.getDataMgr(), catalog.getDatabaseId(), td->tableId);
      catalog.dropTable(td);
    }
  }
}
}  // namespace

void Catalog::initializeSystemTables() {
  initializeUsersSystemTable();
  initializeDatabasesSystemTable();
  initializePermissionsSystemTable();
  initializeRolesSystemTable();
  initializeTablesSystemTable();
  initializeColumnsSystemTable();
  initializeDashboardsSystemTable();
  initializeRoleAssignmentsSystemTable();
  initializeMemorySummarySystemTable();
  initializeMemoryDetailsSystemTable();
  initializeStorageDetailsSystemTable();
  initializeExecutorResourcePoolSummarySystemTable();
  initializeMLModelMetadataSystemTable();

  if (g_enable_logs_system_tables) {
    initializeServerLogsSystemTables();
    initializeRequestLogsSystemTables();
    initializeWebServerLogsSystemTables();
    initializeWebServerAccessLogsSystemTables();
  } else {
    drop_tables(*this,
                {SERVER_LOGS_SYS_TABLE_NAME,
                 REQUEST_LOGS_SYS_TABLE_NAME,
                 WS_SERVER_LOGS_SYS_TABLE_NAME,
                 WS_SERVER_ACCESS_LOGS_SYS_TABLE_NAME});
    if (getForeignServer(LOGS_SERVER_NAME)) {
      dropForeignServer(LOGS_SERVER_NAME);
    }
  }
}

void Catalog::initializeUsersSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(USERS_SYS_TABLE_NAME,
                           CATALOG_SERVER_NAME,
                           {{"user_id", {kINT}},
                            {"user_name", get_encoded_text_type()},
                            {"is_super_user", {kBOOLEAN}},
                            {"default_db_id", {kINT}},
                            {"default_db_name", get_encoded_text_type()},
                            {"can_login", {kBOOLEAN}}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeDatabasesSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(DATABASES_SYS_TABLE_NAME,
                           CATALOG_SERVER_NAME,
                           {{"database_id", {kINT}},
                            {"database_name", get_encoded_text_type()},
                            {"owner_id", {kINT}},
                            {"owner_user_name", get_encoded_text_type()}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializePermissionsSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(PERMISSIONS_SYS_TABLE_NAME,
                           CATALOG_SERVER_NAME,
                           {{"role_name", get_encoded_text_type()},
                            {"is_user_role", {kBOOLEAN}},
                            {"database_id", {kINT}},
                            {"database_name", get_encoded_text_type()},
                            {"object_name", get_encoded_text_type()},
                            {"object_id", {kINT}},
                            {"object_owner_id", {kINT}},
                            {"object_owner_user_name", get_encoded_text_type()},
                            {"object_permission_type", get_encoded_text_type()},
                            {"object_permissions", get_var_encoded_text_array_type()}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeRolesSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(ROLES_SYS_TABLE_NAME,
                           CATALOG_SERVER_NAME,
                           {{"role_name", get_encoded_text_type()}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeTablesSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(TABLES_SYS_TABLE_NAME,
                           CATALOG_SERVER_NAME,
                           {{"database_id", {kINT}},
                            {"database_name", get_encoded_text_type()},
                            {"table_id", {kINT}},
                            {"table_name", get_encoded_text_type()},
                            {"owner_id", {kINT}},
                            {"owner_user_name", get_encoded_text_type()},
                            {"column_count", {kINT}},
                            {"table_type", get_encoded_text_type()},
                            {"view_sql", get_encoded_text_type()},
                            {"max_fragment_size", {kINT}},
                            {"max_chunk_size", {kBIGINT}},
                            {"fragment_page_size", {kINT}},
                            {"max_rows", {kBIGINT}},
                            {"max_rollback_epochs", {kINT}},
                            {"shard_count", {kINT}},
                            {"ddl_statement", get_encoded_text_type()},
                            {"comment", get_encoded_text_type()}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeColumnsSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(COLUMNS_SYS_TABLE_NAME,
                           CATALOG_SERVER_NAME,
                           {
                               {"database_id", {kINT}},
                               {"database_name", get_encoded_text_type()},
                               {"table_id", {kINT}},
                               {"table_name", get_encoded_text_type()},
                               {"column_id", {kINT}},
                               {"column_name", get_encoded_text_type()},
                               {"data_type", get_encoded_text_type()},
                               {"data_encoding", get_encoded_text_type()},
                               {"data_size", {kINT}},
                               {"is_nullable", {kBOOLEAN}},
                               {"default_value", get_encoded_text_type()},
                               {"comment", get_encoded_text_type()},
                           },
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeDashboardsSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(DASHBOARDS_SYS_TABLE_NAME,
                           CATALOG_SERVER_NAME,
                           {{"database_id", {kINT}},
                            {"database_name", get_encoded_text_type()},
                            {"dashboard_id", {kINT}},
                            {"dashboard_name", get_encoded_text_type()},
                            {"owner_id", {kINT}},
                            {"owner_user_name", get_encoded_text_type()},
                            {"last_updated_at", {kTIMESTAMP}},
                            {"data_sources", get_var_encoded_text_array_type()}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeRoleAssignmentsSystemTable() {
  auto [foreign_table, columns] = getSystemTableSchema(
      ROLE_ASSIGNMENTS_SYS_TABLE_NAME,
      CATALOG_SERVER_NAME,
      {{"role_name", get_encoded_text_type()}, {"user_name", get_encoded_text_type()}},
      true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeMemorySummarySystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(MEMORY_SUMMARY_SYS_TABLE_NAME,
                           MEMORY_STATS_SERVER_NAME,
                           {{"node", get_encoded_text_type()},
                            {"device_id", {kINT}},
                            {"device_type", get_encoded_text_type()},
                            {"max_page_count", {kBIGINT}},
                            {"page_size", {kBIGINT}},
                            {"allocated_page_count", {kBIGINT}},
                            {"used_page_count", {kBIGINT}},
                            {"free_page_count", {kBIGINT}}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeMemoryDetailsSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(MEMORY_DETAILS_SYS_TABLE_NAME,
                           MEMORY_STATS_SERVER_NAME,
                           {{"node", get_encoded_text_type()},
                            {"database_id", {kINT}},
                            {"database_name", get_encoded_text_type()},
                            {"table_id", {kINT}},
                            {"table_name", get_encoded_text_type()},
                            {"column_id", {kINT}},
                            {"column_name", get_encoded_text_type()},
                            {"chunk_key", get_var_array_type(kINT)},
                            {"device_id", {kINT}},
                            {"device_type", get_encoded_text_type()},
                            {"memory_status", get_encoded_text_type()},
                            {"page_count", {kBIGINT}},
                            {"page_size", {kBIGINT}},
                            {"slab_id", {kINT}},
                            {"start_page", {kBIGINT}},
                            {"last_touch_epoch", {kBIGINT}}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeStorageDetailsSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(STORAGE_DETAILS_SYS_TABLE_NAME,
                           STORAGE_STATS_SERVER_NAME,
                           {{"node", get_encoded_text_type()},
                            {"database_id", {kINT}},
                            {"database_name", get_encoded_text_type()},
                            {"table_id", {kINT}},
                            {"table_name", get_encoded_text_type()},
                            {"epoch", {kINT}},
                            {"epoch_floor", {kINT}},
                            {"fragment_count", {kINT}},
                            {"shard_id", {kINT}},
                            {"data_file_count", {kINT}},
                            {"metadata_file_count", {kINT}},
                            {"total_data_file_size", {kBIGINT}},
                            {"total_data_page_count", {kBIGINT}},
                            {"total_free_data_page_count", {kBIGINT}},
                            {"total_metadata_file_size", {kBIGINT}},
                            {"total_metadata_page_count", {kBIGINT}},
                            {"total_free_metadata_page_count", {kBIGINT}},
                            {"total_dictionary_data_file_size", {kBIGINT}}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeExecutorResourcePoolSummarySystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(EXECUTOR_RESOURCE_POOL_SUMMARY_SYS_TABLE_NAME,
                           EXECUTOR_STATS_SERVER_NAME,
                           {{"total_cpu_slots", {kINT}},
                            {"total_gpu_slots", {kINT}},
                            {"total_cpu_result_mem", {kBIGINT}},
                            {"total_cpu_buffer_pool_mem", {kBIGINT}},
                            {"total_gpu_buffer_pool_mem", {kBIGINT}},
                            {"allocated_cpu_slots", {kINT}},
                            {"allocated_gpu_slots", {kINT}},
                            {"allocated_cpu_result_mem", {kBIGINT}},
                            {"allocated_cpu_buffer_pool_mem", {kBIGINT}},
                            {"allocated_gpu_buffer_pool_mem", {kBIGINT}},
                            {"allocated_cpu_buffers", {kINT}},
                            {"allocated_gpu_buffers", {kINT}},
                            {"allocated_temp_cpu_buffer_pool_mem", {kBIGINT}},
                            {"allocated_temp_gpu_buffer_pool_mem", {kBIGINT}},
                            {"total_requests", {kBIGINT}},
                            {"outstanding_requests", {kINT}},
                            {"outstanding_cpu_slots_requests", {kINT}},
                            {"outstanding_gpu_slots_requests", {kINT}},
                            {"outstanding_cpu_result_mem_requests", {kINT}},
                            {"outstanding_cpu_buffer_pool_mem_requests", {kINT}},
                            {"outstanding_gpu_buffer_pool_mem_requests", {kINT}}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeMLModelMetadataSystemTable() {
  auto [foreign_table, columns] =
      getSystemTableSchema(ML_MODEL_METADATA_SYS_TABLE_NAME,
                           ML_METADATA_SERVER_NAME,
                           {{"model_name", get_encoded_text_type()},
                            {"model_type", get_encoded_text_type()},
                            {"predicted", get_encoded_text_type()},
                            {"features", get_var_encoded_text_array_type()},
                            {"training_query", get_encoded_text_type()},
                            {"num_logical_features", {kBIGINT}},
                            {"num_physical_features", {kBIGINT}},
                            {"num_categorical_features", {kBIGINT}},
                            {"num_numeric_features", {kBIGINT}},
                            {"train_fraction", {kDOUBLE}},
                            {"eval_fraction", {kDOUBLE}}},
                           true);
  recreateSystemTableIfUpdated(foreign_table, columns);
}

void Catalog::initializeServerLogsSystemTables() {
  auto [foreign_table, columns] =
      getSystemTableSchema(SERVER_LOGS_SYS_TABLE_NAME,
                           LOGS_SERVER_NAME,
                           {{"node", get_encoded_text_type()},
                            {"log_timestamp", {kTIMESTAMP}},
                            {"severity", get_encoded_text_type()},
                            {"process_id", {kINT}},
                            {"query_id", {kINT}},
                            {"thread_id", {kINT}},
                            {"file_location", get_encoded_text_type()},
                            {"message", get_encoded_text_type()}},
                           false);
  set_common_db_log_system_table_options(foreign_table);
  using foreign_storage::RegexFileBufferParser;
  // Matches server logs like those seen in the "heavydb.INFO.20220518-210103.log" test
  // file.
  foreign_table.options[RegexFileBufferParser::LINE_REGEX_KEY] =
      "^([^\\s]+)\\s(\\w)\\s(\\d+)\\s(\\d+)\\s(\\d+)\\s([^\\s]+)\\s(.+)$";
  if (recreateSystemTableIfUpdated(foreign_table, columns)) {
    // Clear table cache if the table schema is updated
    clear_cached_table_data(dataMgr_.get(), currentDB_.dbId, foreign_table.tableId);
  }
}

void Catalog::initializeRequestLogsSystemTables() {
  auto [foreign_table, columns] =
      getSystemTableSchema(REQUEST_LOGS_SYS_TABLE_NAME,
                           LOGS_SERVER_NAME,
                           {{"log_timestamp", {kTIMESTAMP}},
                            {"severity", get_encoded_text_type()},
                            {"process_id", {kINT}},
                            {"query_id", {kINT}},
                            {"thread_id", {kINT}},
                            {"file_location", get_encoded_text_type()},
                            {"api_name", get_encoded_text_type()},
                            {"request_duration_ms", {kBIGINT}},
                            {"database_name", get_encoded_text_type()},
                            {"user_name", get_encoded_text_type()},
                            {"public_session_id", get_encoded_text_type()},
                            {"query_string", get_encoded_text_type()},
                            {"client", get_encoded_text_type()},
                            {"dashboard_id", {kINT}},
                            {"dashboard_name", get_encoded_text_type()},
                            {"chart_id", {kINT}},
                            {"execution_time_ms", {kBIGINT}},
                            {"total_time_ms", {kBIGINT}}},
                           false);
  set_common_db_log_system_table_options(foreign_table);
  using foreign_storage::RegexFileBufferParser;
  // Matches request logs like those seen in the "heavydb.INFO.20220518-210103.log" test
  // file (specifically, lines containing " stdlog ").
  foreign_table.options[RegexFileBufferParser::LINE_REGEX_KEY] =
      "^([^\\s]+)\\s(\\w)\\s(\\d+)\\s(\\d+)\\s(\\d+)\\s([^\\s]+)\\s(?:stdlog)\\s(\\w+)"
      "\\s(?:\\d+)\\s(\\d+)\\s(\\w+)\\s([^\\s]+)\\s([^\\s]+)\\s(\\{[^\\}]+\\})\\s(\\{[^"
      "\\}]+\\})$";
  if (recreateSystemTableIfUpdated(foreign_table, columns)) {
    // Clear table cache if the table schema is updated
    clear_cached_table_data(dataMgr_.get(), currentDB_.dbId, foreign_table.tableId);
  }
}

void Catalog::initializeWebServerLogsSystemTables() {
  auto [foreign_table, columns] =
      getSystemTableSchema(WS_SERVER_LOGS_SYS_TABLE_NAME,
                           LOGS_SERVER_NAME,
                           {{"log_timestamp", {kTIMESTAMP}},
                            {"severity", get_encoded_text_type()},
                            {"message", get_encoded_text_type()}},
                           false);
  set_common_log_system_table_options(foreign_table);
  using foreign_storage::AbstractFileStorageDataWrapper;
  foreign_table.options[AbstractFileStorageDataWrapper::REGEX_PATH_FILTER_KEY] =
      ".*heavy_web_server.*ALL\\..*";
  using foreign_storage::RegexFileBufferParser;
  // Matches web server logs like those seen in the
  // "heavy_web_server.test.log.ALL.20220518-210103.307016" test file.
  foreign_table.options[RegexFileBufferParser::LINE_REGEX_KEY] =
      "^time=\"([^\"]+)\"\\slevel=([^\\s]+)\\smsg=\"([^\"]+)\"$";
  if (recreateSystemTableIfUpdated(foreign_table, columns)) {
    // Clear table cache if the table schema is updated
    clear_cached_table_data(dataMgr_.get(), currentDB_.dbId, foreign_table.tableId);
  }
}

void Catalog::initializeWebServerAccessLogsSystemTables() {
  auto [foreign_table, columns] =
      getSystemTableSchema(WS_SERVER_ACCESS_LOGS_SYS_TABLE_NAME,
                           LOGS_SERVER_NAME,
                           {{"ip_address", get_encoded_text_type()},
                            {"log_timestamp", {kTIMESTAMP}},
                            {"http_method", get_encoded_text_type()},
                            {"endpoint", get_encoded_text_type()},
                            {"http_status", {kSMALLINT}},
                            {"response_size", {kBIGINT}}},
                           false);
  set_common_log_system_table_options(foreign_table);
  using foreign_storage::AbstractFileStorageDataWrapper;
  foreign_table.options[AbstractFileStorageDataWrapper::REGEX_PATH_FILTER_KEY] =
      ".*heavy_web_server.*ACCESS\\..*";
  using foreign_storage::RegexFileBufferParser;
  // Matches web server access logs like those seen in the
  // "heavy_web_server.test.log.ACCESS.20220518-210103.307016" test file.
  foreign_table.options[RegexFileBufferParser::LINE_REGEX_KEY] =
      "^(\\d+\\.\\d+\\.\\d+\\.\\d+)\\s+\\-\\s+\\-\\s+\\[([^\\]]+)\\]\\s+\"(\\w+)\\s+([^"
      "\\s]+)\\s+HTTP\\/1\\.1\"\\s+(\\d+)\\s+(\\d+)$";
  if (recreateSystemTableIfUpdated(foreign_table, columns)) {
    // Clear table cache if the table schema is updated
    clear_cached_table_data(dataMgr_.get(), currentDB_.dbId, foreign_table.tableId);
  }
}

namespace {
DashboardDescriptor get_dashboard_from_file(const std::string& dashboard_file_name) {
  const auto file_path = boost::filesystem::path(
      heavyai::get_root_abs_path() + "/Catalog/SystemDashboards/DashboardContent/" +
      dashboard_file_name);
  if (!boost::filesystem::exists(file_path)) {
    throw std::runtime_error{
        "Unable to load system dashboard. Dashboard file does not exist: " +
        file_path.string()};
  }
  // Dashboard file is expected to have the following format:
  // Line 1: Dashboard name
  // Line 2: Dashboard metadata JSON
  // Line 3: Base64 encoded dashboard payload
  std::ifstream file{file_path.string()};
  if (file.is_open()) {
    DashboardDescriptor dashboard;
    std::getline(file, dashboard.dashboardName);
    std::getline(file, dashboard.dashboardMetadata);
    std::getline(file, dashboard.dashboardState);
    if (!file.eof()) {
      throw std::runtime_error{
          "Unable to load system dashboard. Dashboard file has an unexpected format: " +
          file_path.string()};
    }
    return dashboard;
  } else {
    throw std::runtime_error{
        "Unable to load system dashboard. Dashboard file could not be opened: " +
        file_path.string()};
  }
}
}  // namespace

void Catalog::initializeSystemDashboards(const UserMetadata& root_user) {
  constexpr const char* logs_dashboard_file_name{"request_logs_and_monitoring.json"};
  constexpr std::array<const char*, 3> dashboard_json_files{
      "user_roles_and_permissions.json",
      "system_resources.json",
      logs_dashboard_file_name};
  for (const auto& file_name : dashboard_json_files) {
    auto dashboard = get_dashboard_from_file(file_name);
    dashboard.user = root_user.userName;
    dashboard.userId = root_user.userId;
    auto stored_dashboard = getMetadataForDashboard(std::to_string(dashboard.userId),
                                                    dashboard.dashboardName);
    if (file_name == logs_dashboard_file_name && !g_enable_logs_system_tables) {
      if (stored_dashboard) {
        deleteMetadataForDashboards({stored_dashboard->dashboardId}, root_user);
      }
      continue;
    }
    if (stored_dashboard &&
        stored_dashboard->dashboardMetadata != dashboard.dashboardMetadata) {
      LOG(INFO) << "Dropping existing \"" << stored_dashboard->dashboardName
                << "\" system dashboard.";
      deleteMetadataForDashboards({stored_dashboard->dashboardId}, root_user);
      stored_dashboard = nullptr;
    }
    if (!stored_dashboard) {
      LOG(INFO) << "Creating a new \"" << dashboard.dashboardName
                << "\" system dashboard.";
      createDashboard(dashboard);
    }
  }
}

void Catalog::createSystemTableServer(const std::string& server_name,
                                      const std::string& data_wrapper_type,
                                      const foreign_storage::OptionsMap& options) {
  auto server = std::make_unique<foreign_storage::ForeignServer>(
      server_name, data_wrapper_type, options, shared::kRootUserId);
  server->validate();
  auto stored_server = getForeignServer(server_name);
  if (stored_server && stored_server->options != server->options) {
    // Drop all tables for server before dropping server.
    auto tables = getAllForeignTablesForForeignServer(stored_server->id);
    for (const auto table : tables) {
      LOG(INFO) << "Dropping existing \"" << table->tableName << "\" system table for \""
                << server_name << "\" foreign server.";
      dropTable(table);
    }
    LOG(INFO) << "Dropping existing \"" << server_name
              << "\" system table foreign server.";
    dropForeignServer(server_name);
    stored_server = nullptr;
  }
  if (!stored_server) {
    LOG(INFO) << "Creating a new \"" << server_name << "\" system table foreign server.";
    createForeignServer(std::move(server), true);
  }
}

std::pair<foreign_storage::ForeignTable, std::list<ColumnDescriptor>>
Catalog::getSystemTableSchema(
    const std::string& table_name,
    const std::string& server_name,
    const std::vector<std::pair<std::string, SQLTypeInfo>>& column_type_by_name,
    bool is_in_memory_system_table) {
  foreign_storage::ForeignTable foreign_table;
  foreign_table.tableName = table_name;
  foreign_table.nColumns = column_type_by_name.size();
  foreign_table.isView = false;
  foreign_table.is_system_table = true;
  foreign_table.is_in_memory_system_table = is_in_memory_system_table;
  foreign_table.fragmenter = nullptr;
  foreign_table.fragType = Fragmenter_Namespace::FragmenterType::INSERT_ORDER;
  foreign_table.maxFragRows = DEFAULT_FRAGMENT_ROWS;
  foreign_table.maxChunkSize = DEFAULT_MAX_CHUNK_SIZE;
  foreign_table.fragPageSize = DEFAULT_PAGE_SIZE;
  foreign_table.maxRows = DEFAULT_MAX_ROWS;
  foreign_table.userId = shared::kRootUserId;
  foreign_table.storageType = StorageType::FOREIGN_TABLE;
  foreign_table.hasDeletedCol = false;
  foreign_table.keyMetainfo = "[]";
  foreign_table.fragments = "";
  foreign_table.partitions = "";
  foreign_table.foreign_server = getForeignServer(server_name);
  CHECK(foreign_table.foreign_server);

  list<ColumnDescriptor> columns;
  for (const auto& [column_name, column_type] : column_type_by_name) {
    columns.emplace_back();
    auto& cd = columns.back();
    cd.columnName = column_name;
    cd.columnType = column_type;
    cd.isSystemCol = false;
    cd.isVirtualCol = false;
  }
  return {foreign_table, columns};
}

bool Catalog::recreateSystemTableIfUpdated(foreign_storage::ForeignTable& foreign_table,
                                           const std::list<ColumnDescriptor>& columns) {
  auto stored_td = getMetadataForTable(foreign_table.tableName, false);
  bool should_recreate{false};
  if (stored_td) {
    auto stored_foreign_table =
        dynamic_cast<const foreign_storage::ForeignTable*>(stored_td);
    CHECK(stored_foreign_table);
    if (stored_foreign_table->foreign_server->name !=
            foreign_table.foreign_server->name ||
        stored_foreign_table->options != foreign_table.options) {
      should_recreate = true;
    } else {
      auto stored_columns =
          getAllColumnMetadataForTable(stored_td->tableId, false, false, false);
      if (stored_columns.size() != columns.size()) {
        should_recreate = true;
      } else {
        auto it_1 = stored_columns.begin();
        auto it_2 = columns.begin();
        for (; it_1 != stored_columns.end() && it_2 != columns.end(); it_1++, it_2++) {
          // Need a custom comparison here since we don't care if the dictionary comp
          // param has changed (comp can change because the column was assigned a
          // dictionary, whereas before it was just a compression number).
          if ((*it_1)->columnName != it_2->columnName ||
              (*it_1)->columnType.get_type() != it_2->columnType.get_type() ||
              (*it_1)->columnType.get_subtype() != it_2->columnType.get_subtype() ||
              (*it_1)->columnType.get_dimension() != it_2->columnType.get_dimension() ||
              (*it_1)->columnType.get_scale() != it_2->columnType.get_scale() ||
              (*it_1)->columnType.get_notnull() != it_2->columnType.get_notnull() ||
              (*it_1)->columnType.get_compression() !=
                  it_2->columnType.get_compression() ||
              (*it_1)->columnType.get_size() != it_2->columnType.get_size()) {
            should_recreate = true;
            break;
          }
        }
      }
    }
  } else {
    should_recreate = true;
  }
  if (should_recreate) {
    if (stored_td) {
      LOG(INFO) << "Dropping existing \"" << foreign_table.tableName
                << "\" system table.";
      deleteTableCatalogMetadata(stored_td, {stored_td});
    }
    LOG(INFO) << "Creating a new \"" << foreign_table.tableName << "\" system table.";
    createTable(foreign_table, columns, {}, true);
  }
  return should_recreate;
}

namespace {
std::string get_checked_table_name(const Catalog* catalog, const ColumnDescriptor* cd) {
  auto table_name_opt = catalog->getTableName(cd->tableId);
  CHECK(table_name_opt.has_value());
  return table_name_opt.value();
}
}  // namespace

void Catalog::updateInColumnMap(ColumnDescriptor* cd, ColumnDescriptor* old_cd) {
  shared::get_from_map(columnDescriptorMap_,
                       ColumnKey{cd->tableId, to_upper(cd->columnName)}) = cd;
  shared::get_from_map(columnDescriptorMapById_, ColumnIdKey{cd->tableId, cd->columnId}) =
      cd;
  auto dict_it = dict_columns_by_table_id_.find(cd->tableId);
  if (dict_it != dict_columns_by_table_id_.end()) {
    auto& set = dict_it->second;
    for (auto it = set.begin(); it != set.end(); ++it) {
      if ((*it)->columnId == cd->columnId) {
        set.erase(it);
        break;
      }
    }
  }
  if (cd->columnType.is_dict_encoded_type()) {
    dict_columns_by_table_id_[cd->tableId].emplace(cd);
  }

  removeColumnDescriptor(old_cd);
  addColumnDescriptor(cd);
  calciteMgr_->updateMetadata(currentDB_.dbName, get_checked_table_name(this, cd));
}

namespace {
void update_table_comment(SqliteConnector& connector,
                          const std::optional<std::string>& comment,
                          int table_id) {
  std::string comment_string = comment.has_value() ? comment.value() : "NULL";
  std::vector<SqliteConnector::BindType> bind_types(2, SqliteConnector::BindType::TEXT);
  if (!comment.has_value()) {
    bind_types[0] = SqliteConnector::BindType::NULL_TYPE;
  }
  connector.query_with_text_params(
      "UPDATE mapd_tables SET "
      "comment = ?"
      "WHERE tableid = ?",
      std::vector<std::string>{comment_string, std::to_string(table_id)},
      bind_types);
}

void update_column_comment(SqliteConnector& connector,
                           const std::optional<std::string>& comment,
                           int table_id,
                           int column_id) {
  std::string comment_string = comment.has_value() ? comment.value() : "NULL";
  std::vector<SqliteConnector::BindType> bind_types(3, SqliteConnector::BindType::TEXT);
  if (!comment.has_value()) {
    bind_types[0] = SqliteConnector::BindType::NULL_TYPE;
  }
  connector.query_with_text_params(
      "UPDATE mapd_columns SET "
      "comment = ?"
      "WHERE tableid = ? and columnid = ?",
      std::vector<std::string>{
          comment_string, std::to_string(table_id), std::to_string(column_id)},
      bind_types);
}

void set_table_comment(TableDescriptorMapById& table_map,
                       SqliteConnector& connector,
                       const std::optional<std::string>& comment,
                       const TableDescriptor* table_desc) {
  CHECK(table_desc);
  update_table_comment(connector, comment, table_desc->tableId);
  TableDescriptor* modifiable_table_desc =
      shared::get_from_map(table_map, table_desc->tableId);
  modifiable_table_desc->comment = comment;
}

void set_column_comment(ColumnDescriptorMap& column_map,
                        SqliteConnector& connector,
                        const std::optional<std::string>& comment,
                        int table_id,
                        const ColumnDescriptor* column_desc) {
  CHECK(column_desc);
  update_column_comment(connector, comment, table_id, column_desc->columnId);
  ColumnDescriptor* modifiable_column_desc = shared::get_from_map(
      column_map, ColumnKey{table_id, to_upper(column_desc->columnName)});
  modifiable_column_desc->comment = comment;
}

}  // namespace

void Catalog::setColumnComment(const ColumnDescriptor* column_desc,
                               const std::optional<std::string>& comment) {
  execInTransaction([&, this] {
    const auto physical_table_it =
        logicalToPhysicalTableMapById_.find(column_desc->tableId);
    if (physical_table_it != logicalToPhysicalTableMapById_.end()) {
      const auto physical_tables = physical_table_it->second;
      CHECK(!physical_tables.empty());
      for (const auto physical_tb_id : physical_tables) {
        set_column_comment(
            columnDescriptorMap_,
            sqliteConnector_,
            comment,
            physical_tb_id,
            shared::get_from_map(columnDescriptorMapById_,
                                 ColumnIdKey(physical_tb_id, column_desc->columnId)));
      }
    }
    set_column_comment(columnDescriptorMap_,
                       sqliteConnector_,
                       comment,
                       column_desc->tableId,
                       column_desc);
  });
}

void Catalog::setTableComment(const TableDescriptor* table_desc,
                              const std::optional<std::string>& comment) {
  execInTransaction([&, this] {
    const auto physical_table_it =
        logicalToPhysicalTableMapById_.find(table_desc->tableId);
    if (physical_table_it != logicalToPhysicalTableMapById_.end()) {
      const auto physical_tables = physical_table_it->second;
      CHECK(!physical_tables.empty());
      for (const auto physical_tb_id : physical_tables) {
        const TableDescriptor* phys_table_desc =
            getMutableMetadataForTableUnlocked(physical_tb_id);
        set_table_comment(
            tableDescriptorMapById_, sqliteConnector_, comment, phys_table_desc);
      }
    }
    set_table_comment(tableDescriptorMapById_, sqliteConnector_, comment, table_desc);
  });
}

void Catalog::addToColumnMap(ColumnDescriptor* cd) {
  columnDescriptorMap_[ColumnKey{cd->tableId, to_upper(cd->columnName)}] = cd;
  columnDescriptorMapById_[ColumnIdKey{cd->tableId, cd->columnId}] = cd;
  if (cd->columnType.is_dict_encoded_type()) {
    dict_columns_by_table_id_[cd->tableId].emplace(cd);
  }
}

void Catalog::removeFromColumnMap(ColumnDescriptor* cd) {
  if (cd->columnType.is_dict_encoded_type()) {
    dict_columns_by_table_id_[cd->tableId].erase(cd);
  }
  columnDescriptorMap_.erase(ColumnKey{cd->tableId, to_upper(cd->columnName)});
  columnDescriptorMapById_.erase(ColumnIdKey{cd->tableId, cd->columnId});
}

heavyai::DistributedSharedMutex& Catalog::getDistributedMutex() const {
  CHECK(mutex_desc_.dist_mutex);
  return *mutex_desc_.dist_mutex;
}

// TODO(Misiu): Replace most sqlite transactions with this idiom.
template <typename F, typename... Args>
void Catalog::execInTransaction(F&& f, Args&&... args) {
  cat_write_lock write_lock(this);
  cat_sqlite_lock sqlite_lock(this);
  sqliteConnector_.query("BEGIN TRANSACTION");
  try {
    f(std::forward<Args>(args)...);
  } catch (std::exception&) {
    sqliteConnector_.query("ROLLBACK TRANSACTION");
    throw;
  }
  sqliteConnector_.query("END TRANSACTION");
}

void Catalog::setFragmentSizeForTable(const int max_frag_rows, const int table_id) {
  cat_write_lock write_lock(this);
  TableDescriptor* td = getMutableMetadataForTableUnlocked(table_id);
  td->fragmenter = nullptr;
  CHECK(td);

  execInTransaction([&, this] {
    // Change value on disk.
    std::vector<SqliteConnector::BindType> bind_types(2, SqliteConnector::BindType::TEXT);
    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_tables SET "
        "max_frag_rows = ?"
        "WHERE tableid = ?",
        std::vector<std::string>{std::to_string(max_frag_rows), std::to_string(table_id)},
        bind_types);
    // Change value in memory.
    td->maxFragRows = max_frag_rows;
  });
}

void Catalog::setFragmenterTypeForTable(
    const Fragmenter_Namespace::FragmenterType frag_type,
    const int table_id) {
  cat_write_lock write_lock(this);
  TableDescriptor* td = getMutableMetadataForTableUnlocked(table_id);
  td->fragmenter = nullptr;
  CHECK(td);

  execInTransaction([&, this] {
    // Change value on disk.
    std::vector<SqliteConnector::BindType> bind_types(2, SqliteConnector::BindType::TEXT);
    sqliteConnector_.query_with_text_params(
        "UPDATE mapd_tables SET "
        "frag_type = ?"
        "WHERE tableid = ?",
        std::vector<std::string>{std::to_string(frag_type), std::to_string(table_id)},
        bind_types);
    // Change value in memory.
    td->fragType = frag_type;
  });
}

}  // namespace Catalog_Namespace
