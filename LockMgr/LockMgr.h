/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "LockMgr/LegacyLockMgr.h"
#include "LockMgr/LockMgrImpl.h"

#include <map>
#include <memory>
#include <string>

#include "Catalog/Catalog.h"
#include "Shared/heavyai_shared_mutex.h"
#include "Shared/types.h"

namespace lockmgr {

/**
 * @brief Locks protecting a physical table object returned from the catalog.
 * Table Metadata Locks prevent incompatible concurrent operations on table objects.
 * For example, before dropping or altering a table, a metadata write lock must be
 * acquired. This prevents concurrent read + drop, concurrent drops, etc.
 */
class TableSchemaLockMgr : public TableLockMgrImpl<TableSchemaLockMgr> {
 public:
  static TableSchemaLockMgr& instance() {
    static TableSchemaLockMgr table_lock_mgr;
    return table_lock_mgr;
  }

 private:
  friend class TableLockMgrImpl<TableSchemaLockMgr>;
  static inline constexpr std::string_view kind = "schema";
};

/**
 * @brief Prevents simultaneous inserts into the same table.
 * To allow concurrent Insert/Select queries, Insert queries only obtain a write lock on
 * table data when checkpointing (flushing chunks to disk). Inserts/Data load will take an
 * exclusive (write) lock to ensure only one insert proceeds on each table at a time.
 */
class InsertDataLockMgr : public TableLockMgrImpl<InsertDataLockMgr> {
 public:
  static InsertDataLockMgr& instance() {
    static InsertDataLockMgr insert_data_lock_mgr;
    return insert_data_lock_mgr;
  }

 protected:
  friend class TableLockMgrImpl<InsertDataLockMgr>;
  static inline constexpr std::string_view kind = "insert";
};

/**
 * @brief Locks protecting table data.
 * Read queries take a read lock, while write queries (update, delete) obtain a write
 * lock. Note that insert queries do not currently take a write lock (to allow concurrent
 * inserts). Instead, insert queries obtain a write lock on the table metadata to allow
 * existing read queries to finish (and block new ones) before flushing the inserted data
 * to disk.
 */
class TableDataLockMgr : public TableLockMgrImpl<TableDataLockMgr> {
 public:
  static TableDataLockMgr& instance() {
    static TableDataLockMgr data_lock_mgr;
    return data_lock_mgr;
  }

 protected:
  friend class TableLockMgrImpl<TableDataLockMgr>;
  static inline constexpr std::string_view kind = "data";
};

/**
 * @brief Locks protecting a dashboard descriptor returned from the catalog.
 * The catalog owns dashboard descriptors and destroys them on replace/delete, so a
 * `const DashboardDescriptor*` is only valid while one of these locks is held. Readers
 * take a read lock; replace/delete/reassign take a write lock. Keyed like the table
 * locks, by {db_id, dashboard_id} (a "table key" here identifies a dashboard).
 */
class DashboardLockMgr : public TableLockMgrImpl<DashboardLockMgr> {
 public:
  static DashboardLockMgr& instance() {
    static DashboardLockMgr dashboard_lock_mgr;
    return dashboard_lock_mgr;
  }

 private:
  friend class TableLockMgrImpl<DashboardLockMgr>;
  static inline constexpr std::string_view kind = "dashboard";
};

template <typename LOCK_TYPE>
class DashboardLockContainer
    : public LockContainerImpl<const DashboardDescriptor*, LOCK_TYPE> {
  static_assert(std::is_same<LOCK_TYPE, ReadLock>::value ||
                std::is_same<LOCK_TYPE, WriteLock>::value);

 public:
  DashboardLockContainer(const DashboardLockContainer&) = delete;  // non-copyable
};

namespace helpers {

// Throws if the dashboard does not exist. Used both before taking the lock (so ids that
// were never valid do not add a mutex to the lock manager) and after (it may have been
// deleted while waiting for the lock).
inline const DashboardDescriptor* get_existing_dashboard(
    const Catalog_Namespace::Catalog& cat,
    const int32_t dashboard_id) {
  const auto dash = cat.getMetadataForDashboard(dashboard_id);
  if (!dash) {
    throw Catalog_Namespace::DashboardNotFoundException(dashboard_id);
  }
  return dash;
}

}  // namespace helpers

template <>
class DashboardLockContainer<ReadLock>
    : public LockContainerImpl<const DashboardDescriptor*, ReadLock> {
 public:
  static auto acquireDashboard(const Catalog_Namespace::Catalog& cat,
                               const int32_t dashboard_id) {
    helpers::get_existing_dashboard(cat, dashboard_id);
    VLOG(1) << "Attempting to acquire Dashboard Read Lock for dashboard: "
            << dashboard_id;
    auto lock = DashboardLockMgr::getReadLockForTable(
        ChunkKey{cat.getDatabaseId(), dashboard_id});
    auto ret = DashboardLockContainer<ReadLock>(
        helpers::get_existing_dashboard(cat, dashboard_id), std::move(lock));
    VLOG(1) << "Acquired Dashboard Read Lock for dashboard: " << dashboard_id;
    return ret;
  }

 private:
  DashboardLockContainer(const DashboardDescriptor* obj, ReadLock&& lock)
      : LockContainerImpl<const DashboardDescriptor*, ReadLock>(obj, std::move(lock)) {}
};

template <>
class DashboardLockContainer<WriteLock>
    : public LockContainerImpl<const DashboardDescriptor*, WriteLock> {
 public:
  static auto acquireDashboard(const Catalog_Namespace::Catalog& cat,
                               const int32_t dashboard_id) {
    helpers::get_existing_dashboard(cat, dashboard_id);
    VLOG(1) << "Attempting to acquire Dashboard Write Lock for dashboard: "
            << dashboard_id;
    auto lock = DashboardLockMgr::getWriteLockForTable(
        ChunkKey{cat.getDatabaseId(), dashboard_id});
    auto ret = DashboardLockContainer<WriteLock>(
        helpers::get_existing_dashboard(cat, dashboard_id), std::move(lock));
    VLOG(1) << "Acquired Dashboard Write Lock for dashboard: " << dashboard_id;
    return ret;
  }

 private:
  DashboardLockContainer(const DashboardDescriptor* obj, WriteLock&& lock)
      : LockContainerImpl<const DashboardDescriptor*, WriteLock>(obj, std::move(lock)) {}
};

template <typename LOCK_TYPE>
class TableSchemaLockContainer
    : public LockContainerImpl<const TableDescriptor*, LOCK_TYPE> {
  static_assert(std::is_same<LOCK_TYPE, ReadLock>::value ||
                std::is_same<LOCK_TYPE, WriteLock>::value);

 public:
  TableSchemaLockContainer(const TableSchemaLockContainer&) = delete;  // non-copyable
};

inline void validate_table_descriptor_after_lock(const TableDescriptor* td_prelock,
                                                 const Catalog_Namespace::Catalog& cat,
                                                 const std::string& table_name,
                                                 const bool populate_fragmenter) {
  auto td_postlock = cat.getMetadataForTable(table_name, populate_fragmenter);
  if (td_prelock != td_postlock) {
    if (td_postlock == nullptr) {
      throw Catalog_Namespace::TableNotFoundException(table_name,
                                                      cat.getCurrentDB().dbName);
    } else {
      // This should be very unusual case where a table has moved
      // read DROP, CREATE kind of pattern
      // but kept same name
      // it is not safe to proceed here as the locking was based on the old
      // chunk attributes of the table, which could belong to a different table now
      throw Catalog_Namespace::TableNotFoundException(
          table_name,
          cat.getCurrentDB().dbName,
          " Changed whilst attempting to acquire table lock");
    }
  }
}

template <>
class TableSchemaLockContainer<ReadLock>
    : public LockContainerImpl<const TableDescriptor*, ReadLock> {
 public:
  static auto acquireTableDescriptor(Catalog_Namespace::Catalog& cat,
                                     const std::string& table_name,
                                     const bool populate_fragmenter = true) {
    VLOG(1) << "Attempting to acquire Table Schema Read Lock for table: " << table_name;
    auto lock = TableSchemaLockMgr::getReadLockForTable(cat, table_name);
    auto ret = TableSchemaLockContainer<ReadLock>(
        cat.getMetadataForTable(table_name, populate_fragmenter), std::move(lock));
    validate_table_descriptor_after_lock(ret(), cat, table_name, populate_fragmenter);
    VLOG(1) << "Acquired Table Schema Read Lock for table: " << table_name;
    return ret;
  }

  static auto acquireTableDescriptor(Catalog_Namespace::Catalog& cat,
                                     const int table_id) {
    const auto table_name = cat.getTableName(table_id);
    if (!table_name.has_value()) {
      throw Catalog_Namespace::TableNotFoundException(std::to_string(table_id),
                                                      cat.getCurrentDB().dbName,
                                                      " Cannot acquire read lock");
    }
    return acquireTableDescriptor(cat, table_name.value());
  }

 private:
  TableSchemaLockContainer(const TableDescriptor* obj, ReadLock&& lock)
      : LockContainerImpl<const TableDescriptor*, ReadLock>(obj, std::move(lock)) {}
};

template <>
class TableSchemaLockContainer<WriteLock>
    : public LockContainerImpl<const TableDescriptor*, WriteLock> {
 public:
  static auto acquireTableDescriptor(Catalog_Namespace::Catalog& cat,
                                     const std::string& table_name,
                                     const bool populate_fragmenter = true) {
    VLOG(1) << "Attempting to acquire Table Schema Write Lock for table: " << table_name;
    auto lock = TableSchemaLockMgr::getWriteLockForTable(cat, table_name);
    auto ret = TableSchemaLockContainer<WriteLock>(
        cat.getMetadataForTable(table_name, populate_fragmenter), std::move(lock));
    validate_table_descriptor_after_lock(ret(), cat, table_name, populate_fragmenter);
    VLOG(1) << "Acquired Table Schema Write Lock for table: " << table_name;
    return ret;
  }

  static auto acquireTableDescriptor(Catalog_Namespace::Catalog& cat,
                                     const int table_id) {
    const auto table_name = cat.getTableName(table_id);
    if (!table_name.has_value()) {
      throw Catalog_Namespace::TableNotFoundException(std::to_string(table_id),
                                                      cat.getCurrentDB().dbName,
                                                      " Cannot acquire write lock");
    }
    return acquireTableDescriptor(cat, table_name.value());
  }

 private:
  TableSchemaLockContainer(const TableDescriptor* obj, WriteLock&& lock)
      : LockContainerImpl<const TableDescriptor*, WriteLock>(obj, std::move(lock)) {}
};

template <typename LOCK_TYPE>
class TableDataLockContainer
    : public LockContainerImpl<const TableDescriptor*, LOCK_TYPE> {
  static_assert(std::is_same<LOCK_TYPE, ReadLock>::value ||
                std::is_same<LOCK_TYPE, WriteLock>::value);

 public:
  TableDataLockContainer(const TableDataLockContainer&) = delete;  // non-copyable
};

template <>
class TableDataLockContainer<WriteLock>
    : public LockContainerImpl<const TableDescriptor*, WriteLock> {
 public:
  static auto acquire(const int db_id, const TableDescriptor* td) {
    CHECK(td);
    ChunkKey chunk_key{db_id, td->tableId};
    VLOG(1) << "Attempting to acquire Table Data Write Lock for table: " << td->tableName;
    auto ret = TableDataLockContainer<WriteLock>(
        td, TableDataLockMgr::getWriteLockForTable(chunk_key));
    VLOG(1) << "Acquired Table Data Write Lock for table: " << td->tableName;
    return ret;
  }

 private:
  TableDataLockContainer(const TableDescriptor* obj, WriteLock&& lock)
      : LockContainerImpl<const TableDescriptor*, WriteLock>(obj, std::move(lock)) {}
};

template <>
class TableDataLockContainer<ReadLock>
    : public LockContainerImpl<const TableDescriptor*, ReadLock> {
 public:
  static auto acquire(const int db_id, const TableDescriptor* td) {
    CHECK(td);
    ChunkKey chunk_key{db_id, td->tableId};
    VLOG(1) << "Attempting to acquire Table Data Read Lock for table: " << td->tableName;
    auto ret = TableDataLockContainer<ReadLock>(
        td, TableDataLockMgr::getReadLockForTable(chunk_key));
    VLOG(1) << "Acquired Table Data Read Lock for table: " << td->tableName;
    return ret;
  }

 private:
  TableDataLockContainer(const TableDescriptor* obj, ReadLock&& lock)
      : LockContainerImpl<const TableDescriptor*, ReadLock>(obj, std::move(lock)) {}
};

template <typename LOCK_TYPE>
class TableInsertLockContainer
    : public LockContainerImpl<const TableDescriptor*, LOCK_TYPE> {
  static_assert(std::is_same<LOCK_TYPE, ReadLock>::value ||
                std::is_same<LOCK_TYPE, WriteLock>::value);

 public:
  TableInsertLockContainer(const TableInsertLockContainer&) = delete;  // non-copyable
};

template <>
class TableInsertLockContainer<WriteLock>
    : public LockContainerImpl<const TableDescriptor*, WriteLock> {
 public:
  static auto acquire(const int db_id, const TableDescriptor* td) {
    CHECK(td);
    ChunkKey chunk_key{db_id, td->tableId};
    VLOG(1) << "Attempting to acquire Table Insert Write Lock for table: "
            << td->tableName;
    auto ret = TableInsertLockContainer<WriteLock>(
        td, InsertDataLockMgr::getWriteLockForTable(chunk_key));
    VLOG(1) << "Acquired Table Insert Write Lock for table: " << td->tableName;
    return ret;
  }

 private:
  TableInsertLockContainer(const TableDescriptor* obj, WriteLock&& lock)
      : LockContainerImpl<const TableDescriptor*, WriteLock>(obj, std::move(lock)) {}
};

template <>
class TableInsertLockContainer<ReadLock>
    : public LockContainerImpl<const TableDescriptor*, ReadLock> {
 public:
  static auto acquire(const int db_id, const TableDescriptor* td) {
    CHECK(td);
    ChunkKey chunk_key{db_id, td->tableId};
    VLOG(1) << "Attempting to acquire Table Insert Read Lock for table: "
            << td->tableName;
    auto ret = TableInsertLockContainer<ReadLock>(
        td, InsertDataLockMgr::getReadLockForTable(chunk_key));
    VLOG(1) << "Acquired Table Insert Read Lock for table: " << td->tableName;
    return ret;
  }

 private:
  TableInsertLockContainer(const TableDescriptor* obj, ReadLock&& lock)
      : LockContainerImpl<const TableDescriptor*, ReadLock>(obj, std::move(lock)) {}
};

using LockedTableDescriptors =
    std::vector<std::unique_ptr<lockmgr::AbstractLockContainer<const TableDescriptor*>>>;

}  // namespace lockmgr
