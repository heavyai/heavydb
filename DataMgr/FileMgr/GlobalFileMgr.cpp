/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file        GlobalFileMgr.cpp
 * @brief
 *
 */

#include "DataMgr/FileMgr/GlobalFileMgr.h"

#include <fcntl.h>
#include <algorithm>
#include <boost/filesystem.hpp>
#include <boost/lexical_cast.hpp>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "Shared/File.h"

extern bool g_read_only;
extern bool g_multi_instance;

using namespace std;

namespace File_Namespace {

GlobalFileMgr::GlobalFileMgr(const int32_t device_id,
                             std::string base_path,
                             const size_t num_reader_threads,
                             const size_t page_size,
                             const size_t metadata_page_size)
    : AbstractBufferMgr(device_id)
    , basePath_(base_path)
    , num_reader_threads_(num_reader_threads)
    , epoch_(-1)  // set the default epoch for all tables corresponding to the time of
                  // last checkpoint
    , page_size_(page_size)
    , metadata_page_size_(metadata_page_size) {
  // DS changes also triggered by individual FileMgr per table project (release 2.1.0)
  dbConvert_ = false;
  init();
}

void GlobalFileMgr::init() {
  // check if basePath_ already exists, and if not create one
  boost::filesystem::path path(basePath_);
  if (basePath_.size() > 0 && basePath_[basePath_.size() - 1] != '/') {
    basePath_.push_back('/');
  }
  if (boost::filesystem::exists(path)) {
    if (!boost::filesystem::is_directory(path)) {
      LOG(FATAL) << "Specified path is not a directory.";
    }
  } else {  // data directory does not exist
    if (!boost::filesystem::create_directory(path)) {
      LOG(FATAL) << "Could not create data directory";
    }
  }
}

void GlobalFileMgr::checkpoint() {
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(fileMgrs_mutex_);
  for (auto fileMgrsIt = ownedFileMgrs_.begin(); fileMgrsIt != ownedFileMgrs_.end();
       ++fileMgrsIt) {
    fileMgrsIt->second->checkpoint();
  }
}

void GlobalFileMgr::checkpoint(const int32_t db_id, const int32_t tb_id) {
  getFileMgr(db_id, tb_id)->checkpoint();
}

size_t GlobalFileMgr::getNumChunks() {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(fileMgrs_mutex_);
  size_t num_chunks = 0;
  for (auto fileMgrsIt = ownedFileMgrs_.begin(); fileMgrsIt != ownedFileMgrs_.end();
       ++fileMgrsIt) {
    num_chunks += fileMgrsIt->second->getNumChunks();
  }

  return num_chunks;
}

void GlobalFileMgr::prepareTableStorageRewrite(const int32_t db_id,
                                               const int32_t table_id,
                                               const int32_t max_rollback_epochs) {
  heavyai::unique_lock<heavyai::shared_mutex> lock(fileMgrs_mutex_);
  if (auto* fm = findFileMgrUnlocked(db_id, table_id)) {
    if (fm->maxRollbackEpochs() != max_rollback_epochs) {
      throw std::runtime_error(
          "Cannot rewrite native storage: the open file manager and catalog "
          "have different rollback retention settings.");
    }
  } else {
    // getFileMgr normally learns this from a populated fragmenter. Never
    // discard a live file manager just to apply the catalog's settings.
    max_rollback_epochs_per_table_[{db_id, table_id}] = max_rollback_epochs;
  }
}

StorageRewriteStats GlobalFileMgr::rewriteStoragePayloadsWithPrefix(
    const ChunkKey& key_prefix,
    const NativeStorageCompressionConfig& compression_config) {
  auto file_mgr = dynamic_cast<File_Namespace::FileMgr*>(getFileMgr(key_prefix));
  if (!file_mgr) {
    throw std::runtime_error(
        "Native storage rewrite is only supported for native tables.");
  }
  return file_mgr->rewriteStoragePayloadsWithPrefix(key_prefix, compression_config);
}

void GlobalFileMgr::deleteBuffersWithPrefix(const ChunkKey& keyPrefix, const bool purge) {
  /* keyPrefix[0] can be -1 only for gpu or cpu buffers but not for FileMgr.
   * There is no assert here, as GlobalFileMgr is being called with -1 value as well in
   * the same loop with other buffers. So the case of -1 will just be ignored, as nothing
   * needs to be done.
   */
  if (keyPrefix[0] != -1) {
    return getFileMgr(keyPrefix)->deleteBuffersWithPrefix(keyPrefix, purge);
  }
}

FileMgr* GlobalFileMgr::findFileMgrUnlocked(const int32_t db_id, const int32_t tb_id) {
  // NOTE: only call this private function after locking is already in place
  FileMgr* fm = nullptr;
  const auto file_mgr_key = std::make_pair(db_id, tb_id);
  if (auto it = ownedFileMgrs_.find(file_mgr_key); it != ownedFileMgrs_.end()) {
    fm = it->second.get();
  }
  return fm;
}

void GlobalFileMgr::deleteFileMgr(const int32_t db_id, const int32_t tb_id) {
  // NOTE: only call this private function after locking is already in place
  const auto file_mgr_key = std::make_pair(db_id, tb_id);
  if (auto it = ownedFileMgrs_.find(file_mgr_key); it != ownedFileMgrs_.end()) {
    ownedFileMgrs_.erase(it);
  }
}

void GlobalFileMgr::closeFileMgr(const int32_t db_id, const int32_t tb_id) {
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(fileMgrs_mutex_);
  deleteFileMgr(db_id, tb_id);
}

void GlobalFileMgr::setTableStorageCompression(int db_id,
                                               int table_id,
                                               const std::string& codec) {
  auto name = canonical_table_storage_compression_codec(codec);
  const auto policy =
      name == "none" ? nullptr : std::make_shared<const std::string>(std::move(name));
  const TablePair key{db_id, table_id};
  heavyai::unique_lock<heavyai::shared_mutex> lock(fileMgrs_mutex_);
  if (policy) {
    table_storage_codecs_.insert_or_assign(key, policy);
  } else {
    table_storage_codecs_.erase(key);
  }
  if (auto* fm = findFileMgrUnlocked(db_id, table_id)) {
    std::atomic_store(&fm->table_storage_codec_, policy);
  }
}

TableMetadataPolicy GlobalFileMgr::metadataPolicyUnlocked(const TablePair& key) const {
  const auto it = table_metadata_policies_.find(key);
  return it == table_metadata_policies_.end() ? TableMetadataPolicy::Pages : it->second;
}

void GlobalFileMgr::setTableMetadataPolicy(int db_id,
                                           int table_id,
                                           TableMetadataPolicy policy) {
  heavyai::unique_lock<heavyai::shared_mutex> lock(fileMgrs_mutex_);
  const TablePair key{db_id, table_id};
  if (policy == TableMetadataPolicy::Pages) {
    table_metadata_policies_.erase(key);
  } else {
    table_metadata_policies_.insert_or_assign(key, policy);
  }
  if (auto* fm = findFileMgrUnlocked(db_id, table_id)) {
    fm->table_metadata_policy_.store(policy);
  }
}

void GlobalFileMgr::rewriteTableMetadata(int db_id, int table_id) {
  if (g_read_only || g_multi_instance) {
    throw std::runtime_error(
        "Storage metadata rewrite requires writable single-instance native storage.");
  }
  auto* fm = getFileMgr(db_id, table_id);
  fm->checkpointMetadata(fm->table_metadata_policy_.load());
}

void GlobalFileMgr::applyTableStorageCompressionUnlocked(const TablePair& key,
                                                         FileMgr& fm) {
  const auto it = table_storage_codecs_.find(key);
  std::atomic_store(&fm.table_storage_codec_,
                    it == table_storage_codecs_.end() ? nullptr : it->second);
}

void GlobalFileMgr::validateTableStorageForRollback(int db_id,
                                                    int table_id,
                                                    int32_t current_max_rollback_epochs) {
  if (current_max_rollback_epochs != 0) {
    return;
  }
  const TablePair key{db_id, table_id};
  std::shared_ptr<FileMgr> fm;
  {
    heavyai::unique_lock<heavyai::shared_mutex> lock(fileMgrs_mutex_);
    const auto it = ownedFileMgrs_.find(key);
    if (it != ownedFileMgrs_.end()) {
      fm = it->second;
    } else {
      const auto dir = FileMgr::tableDirectory(*this, key);
      if (!boost::filesystem::exists(dir)) {
        return;
      }
      // A pristine store can have epoch/version files but no chunk metadata.
      const boost::filesystem::directory_iterator end;
      if (std::all_of(
              boost::filesystem::directory_iterator(dir), end, [](const auto& entry) {
                const auto name = entry.path().filename().string();
                return name == FileMgr::EPOCH_FILENAME ||
                       name == FileMgr::FILE_MGR_VERSION_FILENAME;
              })) {
        return;
      }
      // Use the still-current retention for normal recovery. Never install the
      // proposed retention or open a second manager on top of a live one.
      fm = std::make_shared<FileMgr>(0,
                                     this,
                                     key,
                                     current_max_rollback_epochs,
                                     num_reader_threads_,
                                     epoch_,
                                     metadataPolicyUnlocked(key));
      applyTableStorageCompressionUnlocked(key, *fm);
      max_rollback_epochs_per_table_[key] = current_max_rollback_epochs;
      ownedFileMgrs_.emplace(key, fm);
      lazy_initialized_stats_.erase(key);
    }
  }
  if (fm->hasGdeflateStorageForRollback()) {
    throw std::runtime_error(
        "Cannot enable rollback with stored or pending GDeflate chunks. Set the table "
        "STORAGE_COMPRESSION policy to NONE, then run OPTIMIZE TABLE <table> WITH "
        "(STORAGE_COMPRESSION='CURRENT') with the compression writer enabled before "
        "changing retention.");
  }
  if (fm->fileMgrVersion_ == FileMgr::SIDECAR_METADATA_FILE_MGR_VERSION ||
      fm->willUseSidecarOnlyFileBufferMetadata()) {
    throw std::runtime_error(
        "Cannot enable rollback while sidecar-only metadata is stored or pending. "
        "For an unsharded table, set STORAGE_METADATA='PAGES' and run OPTIMIZE TABLE "
        "with STORAGE_METADATA='CURRENT'. For a sharded table, export the rows and "
        "import them into a new sharded table before enabling rollback there.");
  }
}

bool GlobalFileMgr::existsDiffBetweenFileMgrParamsAndFileMgr(
    FileMgr* file_mgr,
    const FileMgrParams& file_mgr_params) const {
  if (file_mgr_params.epoch != -1 &&
      file_mgr_params.epoch != file_mgr->lastCheckpointedEpoch()) {
    return true;
  }
  if (file_mgr_params.max_rollback_epochs != -1 &&
      file_mgr_params.max_rollback_epochs != file_mgr->maxRollbackEpochs()) {
    return true;
  }
  return false;
}

void GlobalFileMgr::setFileMgrParams(const int32_t db_id,
                                     const int32_t tb_id,
                                     const FileMgrParams& file_mgr_params) {
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(fileMgrs_mutex_);
  if (findFileMgrUnlocked(db_id, tb_id)) {
    deleteFileMgr(db_id, tb_id);
  }
  const auto file_mgr_key = std::make_pair(db_id, tb_id);
  auto max_rollback_epochs =
      (file_mgr_params.max_rollback_epochs >= 0 ? file_mgr_params.max_rollback_epochs
                                                : -1);
  auto s = std::make_shared<FileMgr>(
      0,
      this,
      file_mgr_key,
      max_rollback_epochs,
      num_reader_threads_,
      file_mgr_params.epoch != -1 ? file_mgr_params.epoch : epoch_,
      metadataPolicyUnlocked(file_mgr_key));
  applyTableStorageCompressionUnlocked(file_mgr_key, *s);
  CHECK(ownedFileMgrs_.insert(std::make_pair(file_mgr_key, s)).second);
  max_rollback_epochs_per_table_[file_mgr_key] = max_rollback_epochs;
  lazy_initialized_stats_.erase(file_mgr_key);
  return;
}

FileMgr* GlobalFileMgr::getFileMgr(const int32_t db_id, const int32_t tb_id) {
  return getFileMgr(db_id, tb_id, OpenFor::Access);
}

FileMgr* GlobalFileMgr::getFileMgr(const int32_t db_id,
                                   const int32_t tb_id,
                                   const OpenFor purpose) {
  {  // check if FileMgr already exists for (db_id, tb_id)
    heavyai::shared_lock<heavyai::shared_mutex> read_lock(fileMgrs_mutex_);
    FileMgr* fm = findFileMgrUnlocked(db_id, tb_id);
    if (fm) {
      return fm;
    }
  }

  {  // create new FileMgr for (db_id, tb_id)
    heavyai::unique_lock<heavyai::shared_mutex> write_lock(fileMgrs_mutex_);
    FileMgr* fm = findFileMgrUnlocked(db_id, tb_id);
    if (fm) {
      return fm;  // mgr was added between the read lock and the write lock
    }
    const auto file_mgr_key = std::make_pair(db_id, tb_id);
    const auto retention = max_rollback_epochs_per_table_.find(file_mgr_key);
    const int32_t max_rollback_epochs =
        retention == max_rollback_epochs_per_table_.end() ? -1 : retention->second;
    if (purpose != OpenFor::Access) {
      // Opening a missing table directory creates its epoch and version files. For a
      // cold put, reopen existing storage first: it may be an update, not a new chunk.
      const auto it = table_storage_codecs_.find(file_mgr_key);
      const auto policy = metadataPolicyUnlocked(file_mgr_key);
      if ((it != table_storage_codecs_.end() ||
           policy == TableMetadataPolicy::SidecarOnly) &&
          (purpose == OpenFor::Create ||
           !boost::filesystem::exists(FileMgr::tableDirectory(*this, file_mgr_key)))) {
        FileMgr::validateNewMetadata(policy, max_rollback_epochs);
        if (it != table_storage_codecs_.end()) {
          FileMgr::storageCompressionForNewChunk(
              *it->second, max_rollback_epochs, policy);
        }
      }
    }
    auto s = std::make_shared<FileMgr>(0,
                                       this,
                                       file_mgr_key,
                                       max_rollback_epochs,
                                       num_reader_threads_,
                                       epoch_,
                                       metadataPolicyUnlocked(file_mgr_key));
    applyTableStorageCompressionUnlocked(file_mgr_key, *s);
    CHECK(ownedFileMgrs_.insert(std::make_pair(file_mgr_key, s)).second);
    lazy_initialized_stats_.erase(file_mgr_key);
    return s.get();
  }
}

// For testing purposes only
std::shared_ptr<FileMgr> GlobalFileMgr::getSharedFileMgr(const int db_id,
                                                         const int table_id) {
  heavyai::shared_lock<heavyai::shared_mutex> lock(fileMgrs_mutex_);
  const auto it = ownedFileMgrs_.find({db_id, table_id});
  return it == ownedFileMgrs_.end() ? nullptr : it->second;
}

// For testing purposes only
void GlobalFileMgr::setFileMgr(const int db_id,
                               const int table_id,
                               std::shared_ptr<FileMgr> file_mgr) {
  heavyai::unique_lock<heavyai::shared_mutex> lock(fileMgrs_mutex_);
  TablePair file_mgr_key{db_id, table_id};
  applyTableStorageCompressionUnlocked(file_mgr_key, *file_mgr);
  file_mgr->table_metadata_policy_.store(metadataPolicyUnlocked(file_mgr_key));
  ownedFileMgrs_[file_mgr_key] = file_mgr;
  lazy_initialized_stats_.erase(file_mgr_key);
}

void GlobalFileMgr::writeFileMgrData(
    FileMgr* fileMgr) {  // this function is not used, keep it for now for future needs
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(fileMgrs_mutex_);
  for (auto fileMgrIt = ownedFileMgrs_.begin(); fileMgrIt != ownedFileMgrs_.end();
       fileMgrIt++) {
    FileMgr* fm = fileMgrIt->second.get();
    if ((fileMgr != 0) && (fileMgr != fm)) {
      continue;
    }
    for (auto chunkIt = fm->chunkIndex_.begin(); chunkIt != fm->chunkIndex_.end();
         chunkIt++) {
      chunkIt->second->write((int8_t*)chunkIt->second, chunkIt->second->size(), 0);
    }
  }
}

void GlobalFileMgr::removeTableRelatedDS(const int32_t db_id, const int32_t tb_id) {
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(fileMgrs_mutex_);
  if (auto fm = findFileMgrUnlocked(db_id, tb_id)) {
    fm->closeRemovePhysical();
  } else {
    // fileMgr has not been initialized so there is no need to
    // spend the time initializing
    // initialize just enough to have to rename
    const auto file_mgr_key = std::make_pair(db_id, tb_id);
    auto u = std::make_unique<FileMgr>(0, this, file_mgr_key, true);
    u->closeRemovePhysical();
  }
  // remove table related in-memory DS only if directory was removed successfully

  deleteFileMgr(db_id, tb_id);
  max_rollback_epochs_per_table_.erase({db_id, tb_id});
  table_storage_codecs_.erase({db_id, tb_id});
  table_metadata_policies_.erase({db_id, tb_id});
  lazy_initialized_stats_.erase({db_id, tb_id});
}

void GlobalFileMgr::setTableEpoch(const int32_t db_id,
                                  const int32_t tb_id,
                                  const int32_t start_epoch) {
  heavyai::unique_lock<heavyai::shared_mutex> lock(fileMgrs_mutex_);
  deleteFileMgr(db_id, tb_id);
  const auto file_mgr_key = std::make_pair(db_id, tb_id);
  // this is where the real rollback of any data ahead of the currently set epoch is
  // performed
  // Will call set_epoch with start_epoch internally
  auto u = std::make_unique<FileMgr>(0,
                                     this,
                                     file_mgr_key,
                                     -1,
                                     num_reader_threads_,
                                     start_epoch,
                                     metadataPolicyUnlocked(file_mgr_key));
  // remove the dummy one we built
  u.reset();
}

size_t GlobalFileMgr::getTableEpoch(const int32_t db_id, const int32_t tb_id) {
  // UX change was made to this function Oct 2020 to return checkpointed epoch. In turn,
  // setTableEpoch was changed to set the epoch at the user's input, instead of input - 1
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(fileMgrs_mutex_);
  auto opened_fm = findFileMgrUnlocked(db_id, tb_id);
  if (opened_fm) {
    return opened_fm->lastCheckpointedEpoch();
  }
  // Do not do full init of table just to get table epoch, just check file instead
  const auto file_mgr_key = std::make_pair(db_id, tb_id);
  auto u = std::make_unique<FileMgr>(0, this, file_mgr_key, true);
  const auto epoch = u->lastCheckpointedEpoch();
  u.reset();
  return epoch;
}

void GlobalFileMgr::resetTableEpochFloor(const int32_t db_id, const int32_t tb_id) {
  auto fm = getFileMgr(db_id, tb_id);
  CHECK(fm);
  fm->resetEpochFloor();
}

StorageStats GlobalFileMgr::getStorageStats(const int32_t db_id, const int32_t tb_id) {
  TablePair file_mgr_key{db_id, tb_id};
  {
    heavyai::shared_lock<heavyai::shared_mutex> lock(fileMgrs_mutex_);
    if (auto* fm = findFileMgrUnlocked(db_id, tb_id)) {
      return fm->getStorageStats();
    }
    if (auto it = lazy_initialized_stats_.find(file_mgr_key);
        it != lazy_initialized_stats_.end()) {
      return it->second;
    }
  }
  heavyai::unique_lock<heavyai::shared_mutex> lock(fileMgrs_mutex_);
  if (auto* fm = findFileMgrUnlocked(db_id, tb_id)) {
    return fm->getStorageStats();
  }
  if (auto it = lazy_initialized_stats_.find(file_mgr_key);
      it != lazy_initialized_stats_.end()) {
    return it->second;
  }
  FileMgr disk_stats(0, this, file_mgr_key, true);
  return lazy_initialized_stats_.emplace(file_mgr_key, disk_stats.getStorageStats())
      .first->second;
}

void GlobalFileMgr::compactDataFiles(const int32_t db_id, const int32_t tb_id) {
  {
    heavyai::unique_lock<heavyai::shared_mutex> write_lock(fileMgrs_mutex_);
    if (auto* file_mgr = findFileMgrUnlocked(db_id, tb_id)) {
      if (!file_mgr->compactFiles()) {
        return;
      }
      deleteFileMgr(db_id, tb_id);
    }
  }

  // Re-initialize file manager
  getFileMgr(db_id, tb_id);
}
}  // namespace File_Namespace
