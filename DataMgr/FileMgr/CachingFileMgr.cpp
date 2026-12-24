/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file        CachingFileMgr.h
 * @brief
 *
 */

#include "DataMgr/FileMgr/CachingFileMgr.h"
#include <boost/filesystem.hpp>
#include <fstream>
#include <thread>
#include "Shared/misc.h"

namespace bf = boost::filesystem;

namespace {
size_t size_of_dir(const std::string& dir) {
  size_t space_used = 0;
  if (bf::exists(dir)) {
    for (const auto& file : bf::recursive_directory_iterator(dir)) {
      if (bf::is_regular_file(file.path())) {
        space_used += bf::file_size(file.path());
      }
    }
  }
  return space_used;
}

ChunkKey evict_chunk_or_fail(LRUEvictionAlgorithm& alg) {
  // NoEntryFoundException is propagated to the caller: an empty eviction queue
  // is a capacity signal (everything in use or nothing cached), not a process
  // invariant — callers like writeWrapperFile handle it as an ordinary error.
  return alg.evictNextChunk();
}

}  // namespace

namespace File_Namespace {

std::string CachingFileMgr::dump() const {
  std::optional<heavyai::shared_lock<heavyai::TrackedSharedMutex>> read_lock;
  if (!chunkIndexMutex_.thread_holds()) {
    read_lock.emplace(chunkIndexMutex_);
  }
  std::stringstream ss;
  ss << "Dump Cache:\n";
  for (const auto& [key, buf] : chunkIndex_) {
    ss << "  " << show_chunk(key) << " num_pages: " << buf->pageCount()
       << ", is dirty: " << buf->isDirty() << "\n";
  }
  ss << "Data Eviction Queue:\n" << chunk_evict_alg_.dumpEvictionQueue();
  ss << "Metadata Eviction Queue:\n" << table_evict_alg_.dumpEvictionQueue();
  ss << "\n";
  return ss.str();
}

CachingFileMgr::CachingFileMgr(const DiskCacheConfig& config)
    : FileMgr(config.page_size, config.meta_page_size) {
  fileMgrBasePath_ = config.path;
  maxRollbackEpochs_ = 0;
  nextFileId_ = 0;
  max_size_ = config.size_limit;
  init(config.num_reader_threads);
  setMaxSizes();
}

CachingFileMgr::~CachingFileMgr() {}

void CachingFileMgr::init(const size_t num_reader_threads) {
  deleteCacheIfTooLarge();
  readTableFileMgrs();
  auto open_files_result = openFiles();
  /* Sort headerVec so that all HeaderInfos
   * from a chunk will be grouped together
   * and in order of increasing PageId
   * - Version Epoch */
  auto& header_vec = open_files_result.header_infos;
  std::sort(header_vec.begin(), header_vec.end());

  /* Goal of next section is to find sequences in the
   * sorted headerVec of the same ChunkId, which we
   * can then initiate a FileBuffer with */
  VLOG(3) << "Number of Headers in Vector: " << header_vec.size();
  if (header_vec.size() > 0) {
    auto startIt = header_vec.begin();
    ChunkKey lastChunkKey = startIt->chunkKey;
    for (auto it = header_vec.begin() + 1; it != header_vec.end(); ++it) {
      if (it->chunkKey != lastChunkKey) {
        createBufferFromHeaders(lastChunkKey, startIt, it);
        lastChunkKey = it->chunkKey;
        startIt = it;
      }
    }
    createBufferFromHeaders(lastChunkKey, startIt, header_vec.end());
  }
  nextFileId_ = open_files_result.max_file_id + 1;
  incrementAllEpochs();
  freePages();
  initializeNumThreads(num_reader_threads);
  isFullyInitted_ = true;
}

void CachingFileMgr::readTableFileMgrs() {
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(table_dirs_mutex_);
  bf::path path(fileMgrBasePath_);
  CHECK(bf::exists(path)) << "Cache path: " << fileMgrBasePath_ << " does not exit.";
  CHECK(bf::is_directory(path))
      << "Specified path '" << fileMgrBasePath_ << "' for disk cache is not a directory.";

  // Look for directories with table-specific names.
  boost::regex table_filter("table_([0-9]+)_([0-9]+)");
  for (const auto& file : bf::directory_iterator(path)) {
    boost::smatch match;
    auto file_name = file.path().filename().string();
    if (boost::regex_match(file_name, match, table_filter)) {
      int32_t db_id = std::stoi(match[1]);
      int32_t tb_id = std::stoi(match[2]);
      TablePair table_pair{db_id, tb_id};
      CHECK(table_dirs_.find(table_pair) == table_dirs_.end())
          << "Trying to read data for existing table";
      table_dirs_.emplace(table_pair,
                          std::make_unique<TableFileMgr>(file.path().string()));
    }
  }
}

int32_t CachingFileMgr::epoch(int32_t db_id, int32_t tb_id) const {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
  auto tables_it = table_dirs_.find({db_id, tb_id});
  if (tables_it == table_dirs_.end()) {
    // If there is no directory for this table, that means the cache does not recognize
    // the table that is requested.  This can happen if a table was dropped, and it's
    // pages were invalidated but not yet freed and then the server crashed before they
    // were freed.  Upon re-starting the FileMgr will find these pages and attempt to
    // compare their epoch to know if they are valid or not.  In this case we should
    // return an invalid epoch to indicate that any page for this table is not valid and
    // should be freed.
    return Epoch::min_allowable_epoch();
  }
  auto& [pair, table_dir] = *tables_it;
  return table_dir->getEpoch();
}

void CachingFileMgr::incrementEpoch(int32_t db_id, int32_t tb_id) {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
  auto tables_it = table_dirs_.find({db_id, tb_id});
  CHECK(tables_it != table_dirs_.end());
  auto& [pair, table_dir] = *tables_it;
  table_dir->incrementEpoch();
}

void CachingFileMgr::writeAndSyncEpochToDisk(int32_t db_id, int32_t tb_id) {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
  auto table_it = table_dirs_.find({db_id, tb_id});
  CHECK(table_it != table_dirs_.end());
  table_it->second->writeAndSyncEpochToDisk();
}

void CachingFileMgr::clearForTable(int32_t db_id, int32_t tb_id) {
  removeTableBuffers(db_id, tb_id);
  removeTableFileMgr(db_id, tb_id);
  freePages();
}

std::string CachingFileMgr::getTableFileMgrPath(int32_t db_id, int32_t tb_id) const {
  return getFileMgrBasePath() + "/" + get_dir_name_for_table(db_id, tb_id);
}

void CachingFileMgr::closeRemovePhysical() {
  {
    // Detach pinned buffers before closing files: their retained FileInfo handles
    // keep the files they need open past removal. Lock order is chunk index
    // before files (same as deleteBufferUnlocked). pin_mutex_ is try-locked
    // while the index lock is held; busy buffers are retried after the index
    // lock is dropped so their pin holders can finish.
    bool warned = false;
    while (true) {
      bool all_detached = true;
      {
        heavyai::unique_lock<heavyai::TrackedSharedMutex> chunk_write_lock(
            chunkIndexMutex_);
        if (!warned) {
          for (const auto& [key, buffer] : chunkIndex_) {
            if (buffer->getPinCount() > 0) {
              // A leaked pin blocks eviction, rolloff, and sidecar conversion
              // of its buffer for as long as it lives — surface it loudly.
              LOG(WARNING) << "CachingFileMgr closing with pinned buffer (leaked pin): "
                           << show_chunk(key);
            }
          }
          warned = true;
        }
        heavyai::shared_lock<heavyai::shared_mutex> files_read_lock(files_rw_mutex_);
        for (auto it = chunkIndex_.begin(); it != chunkIndex_.end();) {
          auto* buffer = it->second;
          auto pin_lock = buffer->tryLockPinMutex();
          if (!pin_lock.owns_lock()) {
            all_detached = false;
            ++it;
            continue;
          }
          auto [db_id, tb_id] = get_table_prefix(it->first);
          if (buffer->detachForDelete(
                  files_, num_reader_threads_, epoch(db_id, tb_id), false)) {
            it = chunkIndex_.erase(it);
          } else {
            ++it;
          }
        }
      }
      if (all_detached) {
        break;
      }
      std::this_thread::yield();
    }
  }
  {
    heavyai::unique_lock<heavyai::shared_mutex> write_lock(files_rw_mutex_);
    closePhysicalUnlocked();
  }
  {
    heavyai::unique_lock<heavyai::shared_mutex> tables_lock(table_dirs_mutex_);
    table_dirs_.clear();
  }
  bf::remove_all(getFileMgrBasePath());
}

size_t CachingFileMgr::getChunkSpaceReservedByTable(int32_t db_id, int32_t tb_id) const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  size_t space_used = 0;
  ChunkKey min_table_key{db_id, tb_id};
  ChunkKey max_table_key{db_id, tb_id, std::numeric_limits<int32_t>::max()};
  for (auto it = chunkIndex_.lower_bound(min_table_key);
       it != chunkIndex_.upper_bound(max_table_key);
       ++it) {
    auto& [key, buffer] = *it;
    space_used += (buffer->numChunkPages() * page_size_);
  }
  return space_used;
}

size_t CachingFileMgr::getMetadataSpaceReservedByTable(int32_t db_id,
                                                       int32_t tb_id) const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  size_t space_used = 0;
  ChunkKey min_table_key{db_id, tb_id};
  ChunkKey max_table_key{db_id, tb_id, std::numeric_limits<int32_t>::max()};
  for (auto it = chunkIndex_.lower_bound(min_table_key);
       it != chunkIndex_.upper_bound(max_table_key);
       ++it) {
    auto& [key, buffer] = *it;
    space_used += (buffer->numMetadataPages() * metadata_page_size_);
  }
  return space_used;
}

size_t CachingFileMgr::getTableFileMgrSpaceReserved(int32_t db_id, int32_t tb_id) const {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
  size_t space = 0;
  auto table_it = table_dirs_.find({db_id, tb_id});
  if (table_it != table_dirs_.end()) {
    space += table_it->second->getReservedSpace();
  }
  return space;
}

size_t CachingFileMgr::getSpaceReservedByTable(int32_t db_id, int32_t tb_id) const {
  auto chunk_space = getChunkSpaceReservedByTable(db_id, tb_id);
  auto meta_space = getMetadataSpaceReservedByTable(db_id, tb_id);
  auto subdir_space = getTableFileMgrSpaceReserved(db_id, tb_id);
  return chunk_space + meta_space + subdir_space;
}

std::string CachingFileMgr::describeSelf() const {
  return "cache";
}

// Similar to FileMgr::checkpoint() but only writes a subset of buffers.
void CachingFileMgr::checkpoint(const int32_t db_id, const int32_t tb_id) {
  std::lock_guard<std::mutex> checkpoint_lock(checkpoint_mutex_);
  {
    heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
    CHECK(table_dirs_.find({db_id, tb_id}) != table_dirs_.end()) << "No data for table";
  }
  VLOG(2) << "Checkpointing " << describeSelf() << " (" << db_id << ", " << tb_id
          << ") epoch: " << epoch(db_id, tb_id);
  writeDirtyBuffers(db_id, tb_id);
  syncFilesToDisk();
  writeAndSyncEpochToDisk(db_id, tb_id);
  incrementEpoch(db_id, tb_id);
  freePages();
}

void CachingFileMgr::createTableFileMgrIfNoneExists(const int32_t db_id,
                                                    const int32_t tb_id) {
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(table_dirs_mutex_);
  TablePair table_pair{db_id, tb_id};
  if (table_dirs_.find(table_pair) == table_dirs_.end()) {
    table_dirs_.emplace(
        table_pair, std::make_unique<TableFileMgr>(getTableFileMgrPath(db_id, tb_id)));
  }
}

FileBuffer* CachingFileMgr::createBufferUnlocked(const ChunkKey& key,
                                                 const size_t page_size,
                                                 const size_t num_bytes) {
  touchKey(key);
  auto [db_id, tb_id] = get_table_prefix(key);
  createTableFileMgrIfNoneExists(db_id, tb_id);
  return FileMgr::createBufferUnlocked(key, page_size, num_bytes);
}

FileBuffer* CachingFileMgr::createBufferFromHeaders(
    const ChunkKey& key,
    const std::vector<HeaderInfo>::const_iterator& startIt,
    const std::vector<HeaderInfo>::const_iterator& endIt,
    const std::vector<int8_t>* metadataPayload) {
  if (startIt->pageId != -1) {
    // If the first pageId is not -1 then there is no metadata page for the
    // current key (which means it was never checkpointed), so we should skip.
    return nullptr;
  }
  touchKey(key);
  auto [db_id, tb_id] = get_table_prefix(key);
  createTableFileMgrIfNoneExists(db_id, tb_id);
  auto buffer = FileMgr::createBufferFromHeaders(key, startIt, endIt, metadataPayload);
  if (buffer->isMissingPages()) {
    // Detect the case where a page is missing by comparing the amount of pages read
    // with the metadata size.  If data are missing, discard the chunk.
    buffer->freeChunkPages();
  }
  return buffer;
}

/**
 * putBuffer() needs to behave differently than it does in FileMgr. Specifically, it needs
 * to delete the buffer beforehand and then append, rather than overwrite the existing
 * buffer. This way we only store a single version of the buffer rather than accumulating
 * versions that need to be rolled off.
 **/
FileBuffer* CachingFileMgr::putBuffer(const ChunkKey& key,
                                      AbstractBuffer* src_buffer,
                                      const size_t num_bytes) {
  CHECK(!src_buffer->isDirty()) << "Cannot cache dirty buffers.";
  deleteBufferIfExists(key);
  // Since the buffer is not dirty we mark it as dirty if we are only writing metadata and
  // appended if we are writing chunk data.  We delete + append rather than write to make
  // sure we don't write multiple page versions.
  (src_buffer->size() == 0) ? src_buffer->setDirty() : src_buffer->setAppended();
  return FileMgr::putBuffer(key, src_buffer, num_bytes);
}

void CachingFileMgr::incrementAllEpochs() {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
  for (auto& table_dir : table_dirs_) {
    table_dir.second->incrementEpoch();
  }
}

void CachingFileMgr::removeTableFileMgr(int32_t db_id, int32_t tb_id) {
  // Delete table-specific directory (stores table epoch data and serialized data wrapper)
  heavyai::unique_lock<heavyai::shared_mutex> write_lock(table_dirs_mutex_);
  auto it = table_dirs_.find({db_id, tb_id});
  if (it != table_dirs_.end()) {
    it->second->removeDiskContent();
    table_dirs_.erase(it);
  }
}

void CachingFileMgr::removeTableBuffers(int32_t db_id, int32_t tb_id) {
  // Free associated FileBuffers and clear buffer entries. Entries whose pin
  // scope is busy are retried after dropping the index lock (pin holders may
  // be waiting on the index, so it must not block on pin_mutex_).
  ChunkKey next_key{db_id, tb_id};
  ChunkKey max_table_key{db_id, tb_id, std::numeric_limits<int32_t>::max()};
  while (true) {
    {
      heavyai::unique_lock<heavyai::TrackedSharedMutex> write_lock(chunkIndexMutex_);
      bool all_done = true;
      for (auto it = chunkIndex_.lower_bound(next_key);
           it != chunkIndex_.upper_bound(max_table_key);) {
        if (auto erased_it = deleteBufferUnlocked(it)) {
          it = *erased_it;
        } else {
          if (all_done) {
            next_key = it->first;  // resume at the first busy entry
          }
          all_done = false;
          ++it;
        }
      }
      if (all_done) {
        return;
      }
    }
    std::this_thread::yield();
  }
}

CachingFileBuffer* CachingFileMgr::allocateBuffer(const size_t page_size,
                                                  const ChunkKey& key,
                                                  const size_t num_bytes) {
  return new CachingFileBuffer(this, page_size, key, num_bytes);
}

CachingFileBuffer* CachingFileMgr::allocateBuffer(
    const ChunkKey& key,
    const std::vector<HeaderInfo>::const_iterator& headerStartIt,
    const std::vector<HeaderInfo>::const_iterator& headerEndIt,
    const std::vector<int8_t>* metadataPayload) {
  return new CachingFileBuffer(this, key, headerStartIt, headerEndIt, metadataPayload);
}

// Checks if a page should be deleted or recovered.  Returns true if page was deleted.
bool CachingFileMgr::updatePageIfDeleted(FileInfo* file_info,
                                         ChunkKey& chunk_key,
                                         int32_t contingent,
                                         int32_t page_epoch,
                                         int32_t page_num) {
  // These contingents are stored by overwriting the bytes used for chunkKeys.  If
  // we run into a key marked for deletion in a fileMgr with no fileMgrKey (i.e.
  // CachingFileMgr) then we can't know if the epoch is valid because we don't know
  // the key.  At this point our only option is to free the page as though it was
  // checkpointed (which should be fine since we only maintain one version of each
  // page).
  if (contingent == DELETE_CONTINGENT || contingent == ROLLOFF_CONTINGENT) {
    file_info->freePage(page_num, false, page_epoch);
    return true;
  }
  return false;
}

void CachingFileMgr::writeDirtyBuffers(int32_t db_id, int32_t tb_id) {
  // Same snapshot pattern as FileMgr::writeDirtyBuffers: the index lock is
  // dropped before metadata writes because writeMetadata takes pin_mutex_ and
  // requestFreePage inside it needs the index lock.
  // pin_mutex_ (not a pin) guards each buffer's lifetime across the index-lock
  // release — see FileMgr::writeDirtyBuffers.
  struct DirtyBuf {
    ChunkKey key;
    FileBuffer* buf;
    std::unique_lock<std::recursive_mutex> pin_lock;
  };
  std::vector<DirtyBuf> dirty_bufs;
  ChunkKey min_table_key{db_id, tb_id};
  ChunkKey max_table_key{db_id, tb_id, std::numeric_limits<int32_t>::max()};
  {
    heavyai::unique_lock<heavyai::TrackedSharedMutex> chunk_index_write_lock(
        chunkIndexMutex_);
    for (auto chunk_it = chunkIndex_.lower_bound(min_table_key);
         chunk_it != chunkIndex_.upper_bound(max_table_key);
         ++chunk_it) {
      if (auto [key, buf] = *chunk_it; buf->isDirty()) {
        auto pin_lock = buf->tryLockPinMutex();
        if (pin_lock.owns_lock()) {
          dirty_bufs.push_back(DirtyBuf{key, buf, std::move(pin_lock)});
        }
      }
    }
  }
  for (auto& dirty : dirty_bufs) {
    // Re-check inside the pin scope: a concurrent checkpoint may have already
    // written this buffer's metadata at the same epoch.
    if (dirty.buf->isDirty()) {
      // Free previous versions first so we only have one metadata version.
      dirty.buf->freeMetadataPages();
      dirty.buf->writeMetadata(epoch(db_id, tb_id));
      dirty.buf->clearDirtyBits();
    }
    dirty.pin_lock.unlock();
    {
      heavyai::unique_lock<heavyai::TrackedSharedMutex> chunk_index_write_lock(
          chunkIndexMutex_);
      touchKey(dirty.key);
    }
  }
}

void CachingFileMgr::deleteBufferIfExists(const ChunkKey& key) {
  while (true) {
    {
      heavyai::unique_lock<heavyai::TrackedSharedMutex> chunk_index_write_lock(
          chunkIndexMutex_);
      auto chunk_it = chunkIndex_.find(key);
      if (chunk_it == chunkIndex_.end() || deleteBufferUnlocked(chunk_it)) {
        return;
      }
    }
    std::this_thread::yield();
  }
}

size_t CachingFileMgr::getNumDataChunks() const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  size_t num_chunks = 0;
  for (auto [key, buf] : chunkIndex_) {
    if (buf->hasDataPages()) {
      num_chunks++;
    }
  }
  return num_chunks;
}

void CachingFileMgr::deleteCacheIfTooLarge() {
  if (size_of_dir(fileMgrBasePath_) > max_size_) {
    closeRemovePhysical();
    bf::create_directory(fileMgrBasePath_);
    LOG(INFO) << "Cache path over limit.  Existing cache deleted.";
  }
}

Page CachingFileMgr::requestFreePage(size_t pageSize, const bool isMetadata) {
  while (true) {
    {
      std::lock_guard<std::mutex> lock(getPageMutex_);
      int32_t pageNum = -1;
      // Splits files into metadata and regular data by size.
      auto candidateFiles = fileIndex_.equal_range(pageSize);
      // Check if there is a free page in an existing file.
      for (auto fileIt = candidateFiles.first; fileIt != candidateFiles.second;
           ++fileIt) {
        FileInfo* fileInfo = getFileInfoForFileId(fileIt->second);
        pageNum = fileInfo->getFreePage();
        if (pageNum != -1) {
          return (Page(fileInfo->fileId, pageNum));
        }
      }

      // Try to add a new file if there is free space available.
      FileInfo* fileInfo = nullptr;
      if (isMetadata) {
        if (getMaxMetaFiles() > getNumMetaFiles()) {
          fileInfo = createFileInfo(pageSize, num_pages_per_metadata_file_);
        }
      } else {
        if (getMaxDataFiles() > getNumDataFiles()) {
          fileInfo = createFileInfo(pageSize, num_pages_per_data_file_);
        }
      }

      if (fileInfo) {
        pageNum = fileInfo->getFreePage();
        CHECK(pageNum != -1);
        return (Page(fileInfo->fileId, pageNum));
      }
    }

    // No page could be allocated, so evict one. Eviction mutates chunkIndex_ and
    // must be serialized under chunkIndexMutex_, which this code previously did
    // not hold at all (racing concurrent lookups' find/pin on the erased
    // entries). getPageMutex_ was released above so the index lock can be taken
    // in the chunkIndexMutex_ -> getPageMutex_ order used by writeDirtyBuffers
    // -> writeMetadata -> requestFreePage. When the calling thread already
    // holds the index lock (that path), the eviction runs under the caller's
    // lock and is already serialized.
    CHECK(!chunkIndexMutex_.thread_holds_shared())
        << "Eviction mutates the chunk index and cannot run under a shared hold";
    const bool caller_holds_index = chunkIndexMutex_.thread_holds_unique();
    std::optional<heavyai::unique_lock<heavyai::TrackedSharedMutex>> index_lock;
    if (!caller_holds_index) {
      // The calling thread may hold pin_mutex_ (reserve/write/writeMetadata
      // call requestFreePage inside the pin scope) while eviction under the
      // index lock waits on getPageMutex_ — which this thread also holds on
      // the re-acquire below. A blocking index acquire would close a
      // pin -> index vs index -> getPage cycle, so only try_lock is used:
      // index holders never block on pin_mutex_, so it always drains.
      heavyai::unique_lock<heavyai::TrackedSharedMutex> index_try_lock(
          chunkIndexMutex_, std::defer_lock);
      while (!index_try_lock.try_lock()) {
        std::this_thread::yield();
      }
      index_lock.emplace(std::move(index_try_lock));
    }
    std::lock_guard<std::mutex> page_lock(getPageMutex_);
    if (isMetadata) {
      evictMetadataPages();
    } else {
      evictPages();
    }
    // A freed page now exists. The loop's next pass claims it (or evicts again
    // if a concurrent requester claimed it first).
  }
}

std::vector<ChunkKey> CachingFileMgr::getKeysForTable(int32_t db_id,
                                                      int32_t tb_id) const {
  // Only called from evictMetadataPages, which always runs with
  // chunkIndexMutex_ held uniquely (its own or a caller's).
  CHECK(chunkIndexMutex_.thread_holds_unique());
  std::vector<ChunkKey> keys;
  ChunkKey min_table_key{db_id, tb_id};
  ChunkKey max_table_key{db_id, tb_id, std::numeric_limits<int32_t>::max()};
  for (auto it = chunkIndex_.lower_bound(min_table_key);
       it != chunkIndex_.upper_bound(max_table_key);
       ++it) {
    keys.emplace_back(it->first);
  }
  return keys;
}

FileInfo* CachingFileMgr::evictMetadataPages() {
  // Requires chunkIndexMutex_ held uniquely (own or a caller's — callers that
  // lack it go through the evict branch of requestFreePage, which takes it) and
  // getPageMutex_ held.
  CHECK(chunkIndexMutex_.thread_holds_unique());
  FileInfo* file_info{nullptr};
  std::set<ChunkKey> skipped_table_keys;
  while (!file_info) {
    auto key_to_evict = evict_chunk_or_fail(table_evict_alg_);
    auto [db_id, tb_id] = get_table_prefix(key_to_evict);
    // Chunks that stay cached (pin-busy) or stay alive holding pages (detached
    // while pinned) leave the table partially resident: its key must go back
    // on the eviction queue and its serialized wrapper must be kept.
    bool table_has_survivors = false;
    {
      const auto keys = getKeysForTable(db_id, tb_id);
      for (const auto& key : keys) {
        auto chunk_it = chunkIndex_.find(key);
        if (chunk_it == chunkIndex_.end()) {
          // Removed by a concurrent delete between getKeysForTable and lookup.
          continue;
        }
        auto& buf = chunk_it->second;
        // pin_mutex_ is try-locked because the index lock is held: a blocking
        // acquire would invert the pin -> index order. A busy entry is left in
        // place; the rest of the table still evicts.
        auto pin_lock = buf->tryLockPinMutex();
        if (!pin_lock.owns_lock()) {
          table_has_survivors = true;
          continue;
        }
        if (buf->getPinCount() > 0) {
          // Buffer in use: detach still drops the index entry, but its pages are
          // reclaimed asynchronously at unPin and cannot back this eviction.
          deleteBufferUnlocked(chunk_it);
          table_has_survivors = true;
          continue;
        }
        if (!file_info) {
          // Return the FileInfo for the first file we are freeing a page from so that
          // the caller does not have to search for a FileInfo guaranteed to have at
          // least one free page.
          CHECK(buf->getMetadataPage().pageVersions.size() > 0);
          file_info = getFileInfoForFileId(
              buf->getMetadataPage().pageVersions.front().page.fileId);
        }
        // We erase all pages and entries for the chunk, as without metadata all other
        // entries are useless.
        deleteBufferUnlocked(chunk_it);
      }
    }
    if (!file_info) {
      // Every buffer for this table is in use; requeue it and try another table.
      if (!skipped_table_keys.insert(key_to_evict).second) {
        // The queue wrapped back to an already-attempted table: every
        // candidate's buffers are pinned or pin-busy. Report exhaustion the
        // same way evict_chunk_or_fail does for an empty queue.
        throw std::runtime_error(
            "Disk cache could not evict a metadata page: all eviction candidates "
            "are in use.");
      }
      table_evict_alg_.touchChunk(key_to_evict);
      continue;
    }
    if (table_has_survivors) {
      // Surviving chunks still hold live page mappings described by the
      // table's serialized wrapper; requeue the key so they remain reachable
      // by future evictions and keep the wrapper file.
      table_evict_alg_.touchChunk(key_to_evict);
    } else {
      // Serialized datawrappers require metadata to be in the cache.
      deleteWrapperFile(db_id, tb_id);
    }
  }
  CHECK(file_info) << "FileInfo with freed page not found";
  return file_info;
}

FileInfo* CachingFileMgr::evictPages() {
  // Same locking contract as evictMetadataPages: chunkIndexMutex_ uniquely held
  // (own or a caller's) and getPageMutex_ held.
  CHECK(chunkIndexMutex_.thread_holds_unique());
  FileInfo* file_info{nullptr};
  std::set<ChunkKey> skipped_keys;
  while (!file_info) {
    auto key_to_evict = evict_chunk_or_fail(chunk_evict_alg_);
    auto chunk_it = chunkIndex_.find(key_to_evict);
    if (chunk_it == chunkIndex_.end()) {
      // Already removed from the index by a concurrent delete.
      continue;
    }
    auto* buf = chunk_it->second;
    CHECK(buf);
    if (!buf->hasDataPages()) {
      // This buffer contains no chunk data (metadata only, uninitialized, size == 0,
      // etc...) so we won't recover any space by evicting it.  In this case it gets
      // removed from the eviction queue (it will get re-added if it gets populated with
      // data) and we look at the next chunk in queue until we find a buffer with page
      // data.
      continue;
    }
    // Return the FileInfo for the first file we are freeing a page from so that the
    // caller does not have to search for a FileInfo guaranteed to have at least one free
    // page.
    CHECK(buf->getMultiPage().front().pageVersions.size() > 0);
    auto* candidate_file_info = getFileInfoForFileId(
        buf->getMultiPage().front().pageVersions.front().page.fileId);
    // pin_mutex_ is try-locked because the index lock is held: a blocking
    // acquire would invert the pin -> index order used by requestFreePage's
    // callers. A busy or pinned buffer keeps its entry and is requeued.
    auto pin_lock = buf->tryLockPinMutex();
    if (!pin_lock.owns_lock() || buf->freeChunkPages() == 0) {
      // The buffer is pinned or its pin scope is busy: its pages cannot be
      // reclaimed. Requeue it and try the next candidate; fail only when every
      // candidate is in use (the queue wrapped back to a skipped key).
      if (!skipped_keys.insert(key_to_evict).second) {
        // Same exhaustion contract as evict_chunk_or_fail.
        throw NoEntryFoundException();
      }
      touchKey(key_to_evict);
      continue;
    }
    file_info = candidate_file_info;
  }
  return file_info;
}

void CachingFileMgr::touchKey(const ChunkKey& key) const {
  chunk_evict_alg_.touchChunk(key);
  table_evict_alg_.touchChunk(get_table_key(key));
}

void CachingFileMgr::removeKey(const ChunkKey& key) const {
  // Callers must hold chunkIndexMutex_ uniquely (directly or via a caller's
  // lock — e.g. evict paths invoked from requestFreePage's evict branch).
  CHECK(chunkIndexMutex_.thread_holds_unique());
  chunk_evict_alg_.removeChunk(key);
  auto [db_id, tb_id] = get_table_prefix(key);
  ChunkKey table_key{db_id, tb_id};
  ChunkKey max_table_key{db_id, tb_id, std::numeric_limits<int32_t>::max()};
  for (auto it = chunkIndex_.lower_bound(table_key);
       it != chunkIndex_.upper_bound(max_table_key);
       ++it) {
    if (it->first != key) {
      // If there are any keys in this table other than that one we are removing, then
      // keep the table in the eviction queue.
      return;
    }
  }
  // No other keys exist for this table, so remove it from the queue.
  table_evict_alg_.removeChunk(table_key);
}

size_t CachingFileMgr::getFilesSize() const {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(files_rw_mutex_);
  size_t sum = 0;
  for (const auto& [id, file] : files_) {
    sum += file->size();
  }
  return sum;
}

size_t CachingFileMgr::getTableFileMgrsSize() const {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
  size_t space_used = 0;
  for (const auto& [pair, table_dir] : table_dirs_) {
    space_used += table_dir->getReservedSpace();
  }
  return space_used;
}

size_t CachingFileMgr::getNumDataFiles() const {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(files_rw_mutex_);
  return fileIndex_.count(page_size_);
}

size_t CachingFileMgr::getNumMetaFiles() const {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(files_rw_mutex_);
  return fileIndex_.count(metadata_page_size_);
}

std::vector<ChunkKey> CachingFileMgr::getChunkKeysForPrefix(
    const ChunkKey& prefix) const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  std::vector<ChunkKey> chunks;
  for (auto [key, buf] : chunkIndex_) {
    if (in_same_table(key, prefix)) {
      if (buf->hasDataPages()) {
        chunks.emplace_back(key);
        touchKey(key);
      }
    }
  }
  return chunks;
}

void CachingFileMgr::removeChunkKeepMetadata(const ChunkKey& key) {
  // Mutates the buffer under the index entry, so the index lock must be held
  // uniquely. A shared hold cannot be upgraded (self-deadlock), so a caller
  // holding the index read-locked violates the contract.
  CHECK(!chunkIndexMutex_.thread_holds_shared())
      << "removeChunkKeepMetadata mutates the chunk index and cannot run under "
         "a shared hold";
  std::optional<heavyai::unique_lock<heavyai::TrackedSharedMutex>> index_lock;
  if (!chunkIndexMutex_.thread_holds_unique()) {
    index_lock.emplace(chunkIndexMutex_);
  }
  auto chunkIt = chunkIndex_.find(key);
  if (chunkIt != chunkIndex_.end()) {
    auto& buf = chunkIt->second;
    if (buf->hasDataPages()) {
      // Try-lock only: the index lock is held, so a blocking pin_mutex_
      // acquire would invert the pin -> index order. A buffer whose pin scope
      // is busy is left alone — a writer is actively mutating it, so its data
      // is current anyway and it remains evictable later.
      auto pin_lock = buf->tryLockPinMutex();
      if (pin_lock.owns_lock()) {
        buf->freeChunkPages();
        chunk_evict_alg_.removeChunk(key);
      }
    }
  }
}

size_t CachingFileMgr::getNumChunksWithMetadata() const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  size_t sum = 0;
  for (const auto& [key, buf] : chunkIndex_) {
    if (buf->hasEncoder()) {
      sum++;
    }
  }
  return sum;
}

std::string CachingFileMgr::dumpKeysWithMetadata() const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  std::string ret_string = "CFM keys with metadata:\n";
  for (const auto& [key, buf] : chunkIndex_) {
    if (buf->hasEncoder()) {
      ret_string += "  " + show_chunk(key) + "\n";
    }
  }
  return ret_string;
}

std::string CachingFileMgr::dumpKeysWithChunkData() const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  std::string ret_string = "CFM keys with chunk data:\n";
  for (const auto& [key, buf] : chunkIndex_) {
    if (buf->hasDataPages()) {
      ret_string += "  " + show_chunk(key) + "\n";
    }
  }
  return ret_string;
}

std::unique_ptr<CachingFileMgr> CachingFileMgr::reconstruct() const {
  DiskCacheConfig config{fileMgrBasePath_,
                         DiskCacheLevel::none,
                         num_reader_threads_,
                         max_size_,
                         page_size_,
                         metadata_page_size_};
  return std::make_unique<CachingFileMgr>(config);
}

void CachingFileMgr::deleteWrapperFile(int32_t db, int32_t tb) {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
  auto it = table_dirs_.find({db, tb});
  CHECK(it != table_dirs_.end()) << "Wrapper does not exist.";
  it->second->deleteWrapperFile();
}

void CachingFileMgr::writeWrapperFile(const std::string& doc, int32_t db, int32_t tb) {
  createTableFileMgrIfNoneExists(db, tb);
  auto wrapper_size = doc.size();
  CHECK_LE(wrapper_size, getMaxWrapperSize())
      << "Wrapper is too big to fit into the cache";
  while (wrapper_size > getAvailableWrapperSpace()) {
    heavyai::unique_lock<heavyai::TrackedSharedMutex> index_lock(chunkIndexMutex_);
    std::lock_guard<std::mutex> page_lock(getPageMutex_);
    try {
      evictMetadataPages();
    } catch (const NoEntryFoundException&) {
      // Evicting a table that has no wrapper file frees no wrapper space, so
      // the loop can drain the eviction queue entirely. Fail the write instead
      // of aborting.
      throw std::runtime_error(
          "Could not evict enough table metadata to make space for the wrapper file.");
    }
  }
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
  table_dirs_.at({db, tb})->writeWrapperFile(doc);
}

bool CachingFileMgr::hasWrapperFile(int32_t db_id, int32_t table_id) const {
  heavyai::shared_lock<heavyai::shared_mutex> read_lock(table_dirs_mutex_);
  auto it = table_dirs_.find({db_id, table_id});
  if (it != table_dirs_.end()) {
    return it->second->hasWrapperFile();
  }
  return false;
}

/*
 * While the CFM allows for multiple tables to share the same allocated files for chunk
 * data and metadata, space cannot be reallocated between metadata files and data files
 * (once the space has been reserve for a data file the file won't be deleted unless the
 * cache is deleted).  To prevent a case where we have allocated too many files of one
 * type to the detrement of the other, we have a minimum portion of the cache that is
 * reserved for each type.  This default ratio gives %9 of space to data wrappers, %1 to
 * metadata files, and %90 to data files.
 */
void CachingFileMgr::setMaxSizes() {
  size_t max_meta_space = std::floor(max_size_ * METADATA_SPACE_PERCENTAGE);
  size_t max_meta_file_space = std::floor(max_size_ * METADATA_FILE_SPACE_PERCENTAGE);
  max_wrapper_space_ = max_meta_space - max_meta_file_space;
  auto max_data_space = max_size_ - max_meta_space;
  auto meta_file_size = metadata_page_size_ * num_pages_per_metadata_file_;
  auto data_file_size = page_size_ * num_pages_per_data_file_;
  max_num_data_files_ = max_data_space / data_file_size;
  max_num_meta_files_ = max_meta_file_space / meta_file_size;
  CHECK_GT(max_num_data_files_, 0U) << "Cannot create a cache of size " << max_size_
                                    << ".  Not enough space to create a data file.";
  CHECK_GT(max_num_meta_files_, 0U) << "Cannot create a cache of size " << max_size_
                                    << ".  Not enough space to create a metadata file.";
}

std::optional<FileBuffer*> CachingFileMgr::getBufferIfExists(const ChunkKey& key) {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> chunk_index_read_lock(chunkIndexMutex_);
  auto chunk_it = chunkIndex_.find(key);
  if (chunk_it == chunkIndex_.end()) {
    return {};
  }
  auto* buffer = getBufferUnlocked(key);
  buffer->pin();
  return buffer;
}

std::optional<ChunkKeyToChunkMap::iterator> CachingFileMgr::deleteBufferUnlocked(
    const ChunkKeyToChunkMap::iterator chunk_it,
    const bool purge) {
  const auto key = chunk_it->first;
  auto result = FileMgr::deleteBufferUnlocked(chunk_it, purge);
  if (result) {
    removeKey(key);
  }
  return result;
}

void CachingFileMgr::getChunkMetadataVecForKeyPrefix(
    ChunkMetadataVector& chunkMetadataVec,
    const ChunkKey& keyPrefix) {
  FileMgr::getChunkMetadataVecForKeyPrefix(chunkMetadataVec, keyPrefix);
  for (const auto& [key, meta] : chunkMetadataVec) {
    touchKey(key);
  }
}

FileBuffer* CachingFileMgr::getBufferUnlocked(const ChunkKey& key,
                                              const size_t num_bytes) const {
  touchKey(key);
  return FileMgr::getBufferUnlocked(key, num_bytes);
}

void CachingFileMgr::free_page(std::pair<FileInfo*, int32_t>&& page) {
  page.first->freePageDeferred(page.second);
}

std::set<ChunkKey> CachingFileMgr::getKeysWithMetadata() const {
  heavyai::shared_lock<heavyai::TrackedSharedMutex> read_lock(chunkIndexMutex_);
  std::set<ChunkKey> ret;
  for (const auto& [key, buf] : chunkIndex_) {
    if (buf->hasEncoder()) {
      ret.emplace(key);
    }
  }
  return ret;
}

size_t CachingFileMgr::getMaxDataFilesSize() const {
  if (limit_data_size_) {
    return *limit_data_size_;
  }
  return getMaxDataFiles() * getDataFileSize();
}

TableFileMgr::TableFileMgr(const std::string& table_path)
    : table_path_(table_path)
    , epoch_file_path_(table_path_ + "/" + FileMgr::EPOCH_FILENAME)
    , wrapper_file_path_(table_path_ + "/" + CachingFileMgr::WRAPPER_FILE_NAME)
    , epoch_(Epoch())
    , is_checkpointed_(true) {
  if (!bf::exists(table_path_)) {
    bf::create_directory(table_path_);
  } else {
    CHECK(bf::is_directory(table_path_)) << "Specified path '" << table_path_
                                         << "' for cache table data is not a directory.";
  }
  if (bf::exists(epoch_file_path_)) {
    CHECK(bf::is_regular_file(epoch_file_path_))
        << "Found epoch file '" << epoch_file_path_ << "' which is not a regular file";
    CHECK(bf::file_size(epoch_file_path_) == Epoch::byte_size())
        << "Found epoch file '" << epoch_file_path_ << "' which is not of expected size";
    epoch_file_ = open(epoch_file_path_);
    read(epoch_file_, 0, Epoch::byte_size(), epoch_.storage_ptr(), epoch_file_path_);
  } else {
    epoch_file_ = create(epoch_file_path_, sizeof(Epoch::byte_size()));
    writeAndSyncEpochToDisk();
    incrementEpoch();
  }
}

void TableFileMgr::incrementEpoch() {
  heavyai::unique_lock<heavyai::shared_mutex> w_lock(table_mutex_);
  epoch_.increment();
  is_checkpointed_ = false;
  CHECK(epoch_.ceiling() <= Epoch::max_allowable_epoch())
      << "Epoch greater than maximum allowed value (" << epoch_.ceiling() << " > "
      << Epoch::max_allowable_epoch() << ").";
}

int32_t TableFileMgr::getEpoch() const {
  heavyai::shared_lock<heavyai::shared_mutex> r_lock(table_mutex_);
  return static_cast<int32_t>(epoch_.ceiling());
}

void TableFileMgr::writeAndSyncEpochToDisk() {
  heavyai::unique_lock<heavyai::shared_mutex> w_lock(table_mutex_);
  write(epoch_file_, 0, Epoch::byte_size(), epoch_.storage_ptr());
  int32_t status = fflush(epoch_file_);
  CHECK(status == 0) << "Could not flush epoch file to disk";
  status = heavyai::fsync(fileno(epoch_file_));
  CHECK(status == 0) << "Could not sync epoch file to disk";
  is_checkpointed_ = true;
}

void TableFileMgr::removeDiskContent() const {
  heavyai::unique_lock<heavyai::shared_mutex> w_lock(table_mutex_);
  bf::remove_all(table_path_);
}

size_t TableFileMgr::getReservedSpace() const {
  heavyai::shared_lock<heavyai::shared_mutex> r_lock(table_mutex_);
  size_t space = 0;
  for (const auto& file : bf::recursive_directory_iterator(table_path_)) {
    if (bf::is_regular_file(file.path())) {
      space += bf::file_size(file.path());
    }
  }
  return space;
}

void TableFileMgr::deleteWrapperFile() const {
  heavyai::unique_lock<heavyai::shared_mutex> w_lock(table_mutex_);
  bf::remove_all(wrapper_file_path_);
}

void TableFileMgr::writeWrapperFile(const std::string& doc) const {
  heavyai::unique_lock<heavyai::shared_mutex> w_lock(table_mutex_);
  std::ofstream ofs(wrapper_file_path_);
  if (!ofs) {
    throw std::runtime_error{"Error trying to create file \"" + wrapper_file_path_ +
                             "\". The error was: " + std::strerror(errno)};
  }
  ofs << doc;
}

bool TableFileMgr::hasWrapperFile() const {
  heavyai::shared_lock<heavyai::shared_mutex> r_lock(table_mutex_);
  return bf::exists(wrapper_file_path_);
}

std::ostream& operator<<(std::ostream& os, DiskCacheLevel disk_cache_level) {
  if (disk_cache_level == DiskCacheLevel::none) {
    os << "None";
  } else if (disk_cache_level == DiskCacheLevel::fsi) {
    os << "ForeignTables";
  } else if (disk_cache_level == DiskCacheLevel::non_fsi) {
    os << "LocalTables";
  } else if (disk_cache_level == DiskCacheLevel::all) {
    os << "All";
  } else {
    UNREACHABLE() << "Unexpected disk cache level: "
                  << static_cast<int32_t>(disk_cache_level);
  }
  return os;
}
}  // namespace File_Namespace
