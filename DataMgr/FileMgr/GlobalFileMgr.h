/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file        GlobalFileMgr.h
 * @brief
 *
 * This file includes the class specification for the FILE manager (FileMgr), and related
 * data structures and types.
 */

#pragma once

#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include "DataMgr/AbstractBuffer.h"
#include "DataMgr/AbstractBufferMgr.h"
#include "FileMgr.h"
#include "Shared/heavyai_shared_mutex.h"

using namespace Data_Namespace;

namespace File_Namespace {

struct FileMgrParams {
  FileMgrParams() : epoch(-1), max_rollback_epochs(-1) {}
  int32_t epoch;
  int32_t max_rollback_epochs;
};

/**
 * @class   GlobalFileMgr
 * @brief
 */
class GlobalFileMgr : public AbstractBufferMgr {  // implements

 public:
  /// Constructor
  GlobalFileMgr(const int32_t device_id,
                std::string base_path = ".",
                const size_t num_reader_threads = 0,
                const size_t page_size = DEFAULT_PAGE_SIZE,
                const size_t metadata_page_size = DEFAULT_METADATA_PAGE_SIZE);

  ~GlobalFileMgr() override {}

  /// Creates a chunk with the specified key and page size.
  AbstractBuffer* createBuffer(const ChunkKey& key,
                               size_t pageSize = 0,
                               const size_t numBytes = 0) override {
    return getFileMgr(key[0], key[1], OpenFor::Create)
        ->createBuffer(key, pageSize, numBytes);
  }

  bool isBufferOnDevice(const ChunkKey& key) override {
    return getFileMgr(key)->isBufferOnDevice(key);
  }

  /// Deletes the chunk with the specified key
  // Purge == true means delete the data chunks -
  // can't undelete and revert to previous
  // state - reclaims disk space for chunk
  void deleteBuffer(const ChunkKey& key, const bool purge = true) override {
    return getFileMgr(key)->deleteBuffer(key, purge);
  }

  void deleteBuffersWithPrefix(const ChunkKey& keyPrefix,
                               const bool purge = true) override;

  /// Returns the a pointer to the chunk with the specified key.
  AbstractBuffer* getBuffer(const ChunkKey& key, const size_t numBytes = 0) override {
    return getFileMgr(key)->getBuffer(key, numBytes);
  }
  AbstractBuffer* getBufferIfNativeStorage(const ChunkKey& key,
                                           const size_t numBytes = 0) override {
    return getBuffer(key, numBytes);
  }

  void fetchBuffer(const ChunkKey& key,
                   AbstractBuffer* destBuffer,
                   const size_t numBytes) override {
    return getFileMgr(key)->fetchBuffer(key, destBuffer, numBytes);
  }

  /**
   * @brief Puts the contents of d into the Chunk with the given key.
   * @param key - Unique identifier for a Chunk.
   * @param d - An object representing the source data for the Chunk.
   * @return AbstractBuffer*
   */
  AbstractBuffer* putBuffer(const ChunkKey& key,
                            AbstractBuffer* d,
                            const size_t numBytes = 0) override {
    return getFileMgr(key[0], key[1], OpenFor::Put)->putBuffer(key, d, numBytes);
  }

  // Buffer API
  AbstractBuffer* alloc(const size_t numBytes) override {
    LOG(FATAL) << "Operation not supported";
    return nullptr;  // satisfy return-type warning
  }

  void free(AbstractBuffer* buffer) override { LOG(FATAL) << "Operation not supported"; }

  inline MgrType getMgrType() override { return GLOBAL_FILE_MGR; };
  inline std::string getStringMgrType() override { return ToString(GLOBAL_FILE_MGR); }
  inline std::string printSlabs() override { return "Not Implemented"; }
  inline size_t getMaxSize() const override { return 0; }
  inline size_t getInUseSize() const override { return 0; }
  inline size_t getAllocated() const override { return 0; }
  inline bool isAllocationCapped() const override { return false; }

  void init();

  void getChunkMetadataVecForKeyPrefix(ChunkMetadataVector& chunkMetadataVec,
                                       const ChunkKey& keyPrefix) override {
    return getFileMgr(keyPrefix)->getChunkMetadataVecForKeyPrefix(chunkMetadataVec,
                                                                  keyPrefix);
  }

  /**
   * @brief Fsyncs data files, writes out epoch and
   * fsyncs that
   */
  void checkpoint() override;
  void checkpoint(const int32_t db_id, const int32_t tb_id) override;

  /**
   * @brief Returns number of threads defined by parameter num-reader-threads
   * which should be used during initial load and consequent read of data.
   */
  inline size_t getNumReaderThreads() { return num_reader_threads_; }

  size_t getNumChunks() override;

  void compactDataFiles(const int32_t db_id, const int32_t tb_id);
  void prepareTableStorageRewrite(const int32_t db_id,
                                  const int32_t table_id,
                                  const int32_t max_rollback_epochs);
  StorageRewriteStats rewriteStoragePayloadsWithPrefix(
      const ChunkKey& key_prefix,
      const NativeStorageCompressionConfig& compression_config);

  static constexpr int32_t db_version_{2};

 private:
  enum class OpenFor { Access, Create, Put };
  FileMgr* getFileMgr(int32_t db_id, int32_t tb_id, OpenFor purpose);
  FileMgr* findFileMgrUnlocked(const int32_t db_id, const int32_t tb_id);
  void applyTableStorageCompressionUnlocked(const TablePair& key, FileMgr& fm);
  void deleteFileMgr(const int32_t db_id, const int32_t tb_id);

 public:
  FileMgr* findFileMgr(const int32_t db_id, const int32_t tb_id) {
    heavyai::shared_lock<heavyai::shared_mutex> read_lock(fileMgrs_mutex_);
    return findFileMgrUnlocked(db_id, tb_id);
  }
  void setFileMgrParams(const int32_t db_id,
                        const int32_t tb_id,
                        const FileMgrParams& file_mgr_params);
  void setTableStorageCompression(int db_id, int table_id, const std::string& codec);
  void setTableMetadataPolicy(int db_id, int table_id, TableMetadataPolicy policy);
  // Single native table; caller holds the maintenance locks and supplied retention
  // through prepareTableStorageRewrite. Includes the layout checkpoint.
  void rewriteTableMetadata(int db_id, int table_id);
  // The caller holds the table schema write lock and is leaving zero retention.
  void validateTableStorageForRollback(int db_id,
                                       int table_id,
                                       int32_t current_max_rollback_epochs);
  FileMgr* getFileMgr(const int32_t db_id, const int32_t tb_id);
  FileMgr* getFileMgr(const ChunkKey& key) { return getFileMgr(key[0], key[1]); }

  std::string getBasePath() const { return basePath_; }
  size_t getPageSize() const { return page_size_; }
  size_t getMetadataPageSize() const { return metadata_page_size_; }

  void writeFileMgrData(FileMgr* fileMgr = 0);

  inline bool getDBConvert() const { return dbConvert_; }
  inline void setDBConvert(bool val) { dbConvert_ = val; }

  void removeTableRelatedDS(const int32_t db_id, const int32_t tb_id) override;
  void setTableEpoch(const int32_t db_id, const int32_t tb_id, const int32_t start_epoch);
  size_t getTableEpoch(const int32_t db_id, const int32_t tb_id);
  void resetTableEpochFloor(const int32_t db_id, const int32_t tb_id);
  StorageStats getStorageStats(const int32_t db_id, const int32_t tb_id);

  // For testing purposes only
  std::shared_ptr<FileMgr> getSharedFileMgr(const int db_id, const int table_id);

  // For testing purposes only
  void setFileMgr(const int db_id, const int table_id, std::shared_ptr<FileMgr> file_mgr);
  // Drop the live image without checkpointing. Next access reopens the table.
  void closeFileMgr(const int32_t db_id, const int32_t tb_id);

 private:
  bool existsDiffBetweenFileMgrParamsAndFileMgr(
      FileMgr* file_mgr,
      const FileMgrParams& file_mgr_params) const;
  std::string basePath_;       /// The OS file system path containing the files.
  size_t num_reader_threads_;  /// number of threads used when loading data
  int32_t
      epoch_; /* the current epoch (time of last checkpoint) will be used for all
               * tables except of the one for which the value of the epoch has been reset
               * using --start-epoch option at start up to rollback this table's updates.
               */
  const size_t page_size_;           /// used to set FileMgr page_size_
  const size_t metadata_page_size_;  /// used to set FileMgr metadta_page_size_
  bool dbConvert_;  /// true if conversion should be done between different
                    /// db_version

  std::map<TablePair, std::shared_ptr<FileMgr>> ownedFileMgrs_;
  std::map<TablePair, std::shared_ptr<const std::string>> table_storage_codecs_;
  TableMetadataPolicy metadataPolicyUnlocked(const TablePair& key) const;
  std::map<TablePair, TableMetadataPolicy> table_metadata_policies_;
  std::map<TablePair, int32_t> max_rollback_epochs_per_table_;
  std::map<TablePair, StorageStats> lazy_initialized_stats_;

  heavyai::shared_mutex fileMgrs_mutex_;
};

}  // namespace File_Namespace
