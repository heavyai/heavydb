/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
  TODO(Misiu): A lot of methods here can be made asyncronous.  It may be worth an
  investigation to determine if it's worth adding async versions of them for performance
  reasons.
*/

#include "ForeignStorageCache.h"
#include <boost/filesystem.hpp>
#include "Shared/File.h"
#include "Shared/measure.h"

namespace foreign_storage {
namespace {
template <typename Func, typename T>
void iterate_over_matching_prefix(Func func,
                                  T& chunk_collection,
                                  const ChunkKey& chunk_prefix) {
  ChunkKey upper_prefix(chunk_prefix);
  upper_prefix.push_back(std::numeric_limits<int>::max());
  auto end_it = chunk_collection.upper_bound(static_cast<const ChunkKey>(upper_prefix));
  for (auto chunk_it = chunk_collection.lower_bound(chunk_prefix); chunk_it != end_it;
       ++chunk_it) {
    func(*chunk_it);
  }
}
}  // namespace

ForeignStorageCache::ForeignStorageCache(const File_Namespace::DiskCacheConfig& config) {
  validatePath(config.path);
  caching_file_mgr_ = std::make_unique<File_Namespace::CachingFileMgr>(config);
}

void ForeignStorageCache::deleteBufferIfExists(const ChunkKey& chunk_key) {
  caching_file_mgr_->deleteBufferIfExists(chunk_key);
}

void ForeignStorageCache::putBuffer(const ChunkKey& key,
                                    AbstractBuffer* buf,
                                    const size_t num_bytes) {
  caching_file_mgr_->putBuffer(key, buf, num_bytes);
  CHECK(!buf->isDirty());
}

void ForeignStorageCache::checkpoint(const int32_t db_id, const int32_t tb_id) {
  caching_file_mgr_->checkpoint(db_id, tb_id);
}

File_Namespace::FileBuffer* ForeignStorageCache::getCachedChunkIfExists(
    const ChunkKey& chunk_key) {
  // Buffers returned by getBufferIfExists are pinned; the pin on a returned
  // buffer transfers to the caller, all other pins are released here.
  auto buf = caching_file_mgr_->getBufferIfExists(chunk_key);

  if (buf) {
    if ((*buf)->hasDataPages()) {
      // 1. If the buffer has data pages then must be in the cache.
      return *buf;
    }
    if (is_varlen_data_key(chunk_key)) {
      // 2. If the buffer is a varlen data buffer and the
      // corresponding chunk contains only nulls, then even
      // without data pages it will still have been cached
      // if it has a corresponding index buffer which does
      // have dataPages
      // Note the empty buffer proviso that the size be 0,
      // corresponding to  all nulls in the chunk
      auto index_chunk_key = chunk_key;
      index_chunk_key[CHUNK_KEY_VARLEN_IDX] = 2;
      auto index_buffer = caching_file_mgr_->getBufferIfExists(index_chunk_key);
      if (index_buffer) {
        const bool varlen_cached =
            (*index_buffer)->hasDataPages() && (*buf)->size() == 0;
        (*index_buffer)->unPin();
        if (varlen_cached) {
          return *buf;
        }
      }
    }
    (*buf)->unPin();
  }
  // 3. Otherwise this chunk hasn't been cached.
  return nullptr;
}

bool ForeignStorageCache::isMetadataCached(const ChunkKey& chunk_key) const {
  auto buf = caching_file_mgr_->getBufferIfExists(chunk_key);
  if (buf) {
    const bool is_cached = (*buf)->hasEncoder();
    (*buf)->unPin();
    return is_cached;
  }
  return false;
}

void ForeignStorageCache::cacheMetadataVec(const ChunkMetadataVector& metadata_vec) {
  auto timer = DEBUG_TIMER(__func__);
  if (metadata_vec.empty()) {
    return;
  }
  auto first_chunk_key = metadata_vec.begin()->first;
  for (auto& [chunk_key, metadata] : metadata_vec) {
    CHECK(in_same_table(chunk_key, first_chunk_key));
    // getBuffer returns pinned buffers (createBuffer does not); release the pins
    // once the per-key work is done.
    bool buf_pinned{false};
    bool index_buffer_pinned{false};
    AbstractBuffer* buf;
    AbstractBuffer* index_buffer = nullptr;
    ChunkKey index_chunk_key;
    if (is_varlen_key(chunk_key)) {
      // For variable length chunks, metadata is associated with the data chunk.
      CHECK(is_varlen_data_key(chunk_key));
      index_chunk_key = {chunk_key[CHUNK_KEY_DB_IDX],
                         chunk_key[CHUNK_KEY_TABLE_IDX],
                         chunk_key[CHUNK_KEY_COLUMN_IDX],
                         chunk_key[CHUNK_KEY_FRAGMENT_IDX],
                         2};
    }
    bool chunk_in_cache = false;
    if (!caching_file_mgr_->isBufferOnDevice(chunk_key)) {
      buf = caching_file_mgr_->createBuffer(chunk_key);

      if (!index_chunk_key.empty()) {
        CHECK(!caching_file_mgr_->isBufferOnDevice(index_chunk_key));
        index_buffer = caching_file_mgr_->createBuffer(index_chunk_key);
        CHECK(index_buffer);
      }
    } else {
      buf = caching_file_mgr_->getBuffer(chunk_key);
      buf_pinned = true;

      if (!index_chunk_key.empty()) {
        CHECK(caching_file_mgr_->isBufferOnDevice(index_chunk_key));
        index_buffer = caching_file_mgr_->getBuffer(index_chunk_key);
        index_buffer_pinned = true;
        CHECK(index_buffer);
      }

      // We should have already cleared the data unless we are appending
      // If the buffer metadata has changed, we need to remove this chunk
      if (auto encoder_ptr = buf->getEncoder(); encoder_ptr != nullptr) {
        const auto buf_metadata = encoder_ptr->getMetadata();
        chunk_in_cache = *metadata.get() == buf_metadata;
      }
    }

    if (!chunk_in_cache) {
      buf->setMetadata(*metadata);
      // A pinned buffer's pages cannot be reclaimed, so the pins we hold must be
      // released before eraseChunk can free the chunk's data pages.
      if (buf_pinned) {
        buf->unPin();
        buf_pinned = false;
      }
      if (index_buffer_pinned) {
        index_buffer->unPin();
        index_buffer_pinned = false;
      }
      eraseChunk(chunk_key);

      if (!index_chunk_key.empty()) {
        CHECK(index_buffer);
        index_buffer->setUpdated();
        eraseChunk(index_chunk_key);
      }
    }
    if (buf_pinned) {
      buf->unPin();
    }
    if (index_buffer_pinned) {
      index_buffer->unPin();
    }
  }
  caching_file_mgr_->checkpoint(first_chunk_key[CHUNK_KEY_DB_IDX],
                                first_chunk_key[CHUNK_KEY_TABLE_IDX]);
}

void ForeignStorageCache::getCachedMetadataVecForKeyPrefix(
    ChunkMetadataVector& metadata_vec,
    const ChunkKey& chunk_prefix) const {
  caching_file_mgr_->getChunkMetadataVecForKeyPrefix(metadata_vec, chunk_prefix);
}

bool ForeignStorageCache::hasCachedMetadataForKeyPrefix(
    const ChunkKey& chunk_prefix) const {
  return caching_file_mgr_->hasChunkMetadataForKeyPrefix(chunk_prefix);
}

void ForeignStorageCache::clearForTablePrefix(const ChunkKey& chunk_prefix) {
  CHECK(is_table_key(chunk_prefix));
  auto timer = DEBUG_TIMER(__func__);
  caching_file_mgr_->clearForTable(chunk_prefix[CHUNK_KEY_DB_IDX],
                                   chunk_prefix[CHUNK_KEY_TABLE_IDX]);
}

void ForeignStorageCache::clear() {
  auto timer = DEBUG_TIMER(__func__);
  // FileMgrs do not clean up after themselves nicely, so we need to close all their disk
  // resources and then re-create the CachingFileMgr to reset it.
  caching_file_mgr_->closeRemovePhysical();
  boost::filesystem::create_directory(caching_file_mgr_->getFileMgrBasePath());
  caching_file_mgr_ = caching_file_mgr_->reconstruct();
}

std::vector<ChunkKey> ForeignStorageCache::getCachedChunksForKeyPrefix(
    const ChunkKey& chunk_prefix) const {
  return caching_file_mgr_->getChunkKeysForPrefix(chunk_prefix);
}

void ForeignStorageCache::eraseChunk(const ChunkKey& chunk_key) {
  caching_file_mgr_->removeChunkKeepMetadata(chunk_key);
}

std::string ForeignStorageCache::dumpCachedChunkEntries() const {
  return caching_file_mgr_->dumpKeysWithChunkData();
}

std::string ForeignStorageCache::dumpCachedMetadataEntries() const {
  return caching_file_mgr_->dumpKeysWithMetadata();
}

std::string ForeignStorageCache::dumpEvictionQueue() const {
  return caching_file_mgr_->dumpEvictionQueue();
}

void ForeignStorageCache::validatePath(const std::string& base_path) const {
  // check if base_path already exists, and if not create one
  boost::filesystem::path path(base_path);
  if (boost::filesystem::exists(path)) {
    if (!boost::filesystem::is_directory(path)) {
      throw std::runtime_error{
          "cache path \"" + base_path +
          "\" is not a directory.  Please specify a valid directory "
          "with --disk_cache_path=<path>, or use the default location."};
    }
  } else {  // data directory does not exist
    if (!boost::filesystem::create_directory(path)) {
      throw std::runtime_error{
          "could not create directory at cache path \"" + base_path +
          "\".  Please specify a valid directory location "
          "with --disk_cache_path=<path> or use the default location."};
    }
  }
}

ChunkToBufferMap ForeignStorageCache::getChunkBuffersForCaching(
    const std::set<ChunkKey>& keys) const {
  // The returned buffers are pinned; callers must unPin each once population
  // has finished.
  ChunkToBufferMap chunk_buffer_map;
  for (const auto& key : keys) {
    CHECK(caching_file_mgr_->isBufferOnDevice(key));
    chunk_buffer_map[key] = caching_file_mgr_->getBuffer(key);
    auto file_buf = dynamic_cast<File_Namespace::FileBuffer*>(chunk_buffer_map[key]);
    CHECK(file_buf);
    CHECK(!file_buf->hasDataPages());

    // Clear all buffer metadata
    file_buf->resetToEmpty();
  }
  return chunk_buffer_map;
}

AbstractBuffer* ForeignStorageCache::getChunkBufferForPrecaching(
    const ChunkKey& chunk_key,
    bool is_new_buffer) {
  if (!is_new_buffer) {
    // Returned buffer is pinned; the caller releases the pin when the precache
    // scan's chunk objects are reset.
    CHECK(caching_file_mgr_->isBufferOnDevice(chunk_key));
    return caching_file_mgr_->getBuffer(chunk_key);
  } else {
    CHECK(!caching_file_mgr_->isBufferOnDevice(chunk_key));
    auto* buffer = caching_file_mgr_->createBuffer(chunk_key);
    buffer->pin();
    return buffer;
  }
}

void ForeignStorageCache::storeDataWrapper(const std::string& doc,
                                           int32_t db_id,
                                           int32_t tb_id) {
  caching_file_mgr_->writeWrapperFile(doc, db_id, tb_id);
}

bool ForeignStorageCache::hasStoredDataWrapperMetadata(int32_t db_id,
                                                       int32_t table_id) const {
  return caching_file_mgr_->hasWrapperFile(db_id, table_id);
}
}  // namespace foreign_storage
