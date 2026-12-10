/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file CachingFileMgrTest.cpp
 * @brief Unit tests for CachingFileMgr class.
 *
 */

#include <gtest/gtest.h>
#include <atomic>
#include <boost/filesystem.hpp>
#include <fstream>
#include <iostream>
#include <thread>

#include "DataMgr/FileMgr/CachingFileMgr.h"
#include "DataMgrTestHelpers.h"
#include "Shared/scope.h"

constexpr char test_path[] = "./CacheTest";
namespace bf = boost::filesystem;
namespace fn = File_Namespace;

namespace {
void assert_dir_contains(const std::string& dir, const std::set<std::string>& files) {
  std::set<std::string> expected_files(files);
  for (const auto& file : bf::directory_iterator(dir)) {
    ASSERT_FALSE(files.find(file.path().filename().string()) == files.end())
        << "Unexpected file (" << file.path() << ") found in dir (" << dir << ")";
    expected_files.erase(file.path().filename().string());
  }
  if (!expected_files.empty()) {
    std::stringstream files_left;
    for (auto file : expected_files) {
      files_left << file << ", ";
    }
    FAIL() << "Could not find expected files: " << files_left.str();
  }
}
}  // namespace

class CachingFileMgrTest : public testing::Test {
 protected:
  // Keep page size small for these tests so we can hit limits more easily.
  static constexpr size_t page_size_ = 64;
  static constexpr size_t page_data_size_ =
      page_size_ - fn::FileBuffer::kHeaderBufferOffset;
  static constexpr size_t data_file_size_ =
      page_size_ * fn::CachingFileMgr::DEFAULT_NUM_PAGES_PER_DATA_FILE;
  static constexpr size_t meta_file_size_ =
      DEFAULT_METADATA_PAGE_SIZE *
      fn::CachingFileMgr::DEFAULT_NUM_PAGES_PER_METADATA_FILE;
  static constexpr size_t cache_size_ = fn::DiskCacheConfig::DEFAULT_MAX_SIZE;
  static constexpr int32_t db_ = 1, tb_ = 1;
  const ChunkKey key_{db_, tb_, 1, 1};
  static constexpr size_t small_buffer_size_ = 4;
  std::vector<int8_t> small_buffer_ = std::vector<int8_t>(small_buffer_size_, -1);
  std::vector<int8_t> full_page_buffer_ = std::vector<int8_t>(page_data_size_, -1);
  fn::DiskCacheConfig disk_cache_config{test_path,
                                        fn::DiskCacheLevel::all,
                                        0,
                                        cache_size_,
                                        page_size_};
  std::string doc = std::string(1000, 'a');

  void SetUp() override {
    bf::remove_all(test_path);
    bf::create_directory(test_path);
  }
  void TearDown() override { bf::remove_all(test_path); }

  std::unique_ptr<fn::CachingFileMgr> initializeCFM(const size_t num_pages = 0) {
    auto cfm = std::make_unique<fn::CachingFileMgr>(disk_cache_config);
    // Override these defaults to hit limits more easily.
    cfm->setMaxNumDataFiles(1);
    cfm->setMaxNumMetadataFiles(1);
    cfm->setMaxWrapperSpace(1500);
    if (num_pages > 0) {
      writePages(*cfm, key_, num_pages);
    }
    return cfm;
  }

  // getBuffer returns a pinned buffer; this helper reads its page count and
  // releases the pin so the buffer stays evictable.
  size_t getPageCount(fn::CachingFileMgr& cfm, const ChunkKey& key) {
    auto* buf = cfm.getBuffer(key);
    auto count = buf->pageCount();
    buf->unPin();
    return count;
  }

  void validatePageInfo(const fn::FileBuffer* buf,
                        const size_t num_pages,
                        const size_t num_page_versions,
                        const size_t num_meta_versions) {
    ASSERT_EQ(buf->getMultiPage().size(), num_pages);
    for (auto multi_page : buf->getMultiPage()) {
      ASSERT_EQ(multi_page.pageVersions.size(), num_page_versions);
    }
    ASSERT_EQ(buf->getMetadataPage().pageVersions.size(), num_meta_versions);
  }

  void writePages(fn::CachingFileMgr& cfm,
                  const ChunkKey& key,
                  size_t num_pages,
                  int8_t value = -1) {
    auto [db, tb] = get_table_prefix(key);
    TestHelpers::TestBuffer test_buf{
        std::vector<int8_t>(page_data_size_ * num_pages, value)};
    test_buf.clearDirtyBits();
    cfm.putBuffer(key, &test_buf);
    cfm.checkpoint(db, tb);
  }

  void writeMetaPages(fn::CachingFileMgr& cfm,
                      int32_t db,
                      int32_t tb,
                      int32_t num_pages) {
    for (int32_t i = 0; i < num_pages; ++i) {
      ChunkKey key{db, tb, 1, i};
      TestHelpers::TestBuffer test_buf{small_buffer_};
      test_buf.clearDirtyBits();
      cfm.putBuffer(key, &test_buf);
    }
    cfm.checkpoint(db, tb);
  }

  void writeWrapperFile(fn::CachingFileMgr& cfm,
                        const std::string& doc,
                        int32_t db,
                        int32_t tb) {
    cfm.writeWrapperFile(doc, db, tb);
  }

  void assertCachedMetadataEquals(
      const fn::CachingFileMgr& cfm,
      const std::vector<std::tuple<int32_t, int32_t, int32_t>>& metadata) {
    std::set<ChunkKey> expected_keys;
    for (auto [db, tb, num_keys] : metadata) {
      for (auto i = 0; i < num_keys; ++i) {
        expected_keys.emplace(ChunkKey{db, tb, 1, i});
      }
    }

    auto keys_with_metadata = cfm.getKeysWithMetadata();
    ASSERT_EQ(keys_with_metadata, expected_keys);
  }
};

TEST_F(CachingFileMgrTest, InitializeEmpty) {
  auto cfm = initializeCFM();
  assert_dir_contains(test_path, {});
}

// Epoch tests
TEST_F(CachingFileMgrTest, EpochSingleTable) {
  auto cfm = initializeCFM();
  // Create a buffer and add some values
  auto buf = cfm->createBuffer(key_);
  assert_dir_contains(std::string(test_path) + "/table_1_1", {"epoch_metadata"});
  ASSERT_EQ(cfm->epoch(1, 1), 1);
  buf->append(small_buffer_.data(), small_buffer_size_);
  cfm->checkpoint(1, 1);
  // Confirm epoch file exists
  ASSERT_EQ(cfm->epoch(1, 1), 2);
}

TEST_F(CachingFileMgrTest, EpochMultiTable) {
  auto cfm = initializeCFM();
  // Create a buffer and add some values
  auto buf1 = cfm->createBuffer(key_);
  auto buf2 = cfm->createBuffer({1, 2, 1, 1});
  buf1->append(small_buffer_.data(), small_buffer_size_);
  buf2->append(small_buffer_.data(), small_buffer_size_);
  cfm->checkpoint(1, 1);
  ASSERT_EQ(cfm->epoch(1, 1), 2);
  ASSERT_EQ(cfm->epoch(1, 2), 1);
  cfm->checkpoint(1, 2);
  ASSERT_EQ(cfm->epoch(1, 1), 2);
  ASSERT_EQ(cfm->epoch(1, 2), 2);
  cfm->checkpoint(1, 1);
  ASSERT_EQ(cfm->epoch(1, 1), 3);
  ASSERT_EQ(cfm->epoch(1, 2), 2);
}

// Initialization tests
TEST_F(CachingFileMgrTest, InitializeFromCheckpointedData) {
  std::vector<int8_t> read_buffer(4);
  {
    auto cfm = initializeCFM();
    auto buf = cfm->createBuffer(key_);
    buf->append(small_buffer_.data(), small_buffer_size_);
    cfm->checkpoint(1, 1);
  }
  auto cfm = initializeCFM();
  ASSERT_EQ(cfm->epoch(1, 1), 2);
  auto buffer = cfm->getBuffer(key_);
  ASSERT_EQ(buffer->pageCount(), 1U);
  ASSERT_EQ(buffer->numMetadataPages(), 1U);
  ASSERT_EQ(buffer->size(), 4U);
  buffer->read(read_buffer.data(), 4);
  ASSERT_EQ(read_buffer, small_buffer_);
  buffer->unPin();
}

TEST_F(CachingFileMgrTest, ReopenUsesDiskCachePagesWithTableManifestsOnOrOff) {
  const bool saved = fn::g_enable_file_mgr_manifests;
  ScopeGuard restore = [&] { fn::g_enable_file_mgr_manifests = saved; };
  fn::g_enable_file_mgr_manifests = true;
  {
    auto cfm = initializeCFM(1);
    ASSERT_EQ(cfm->getBuffer(key_)->pageCount(), 1U);
  }
  for (const bool enabled : {true, false}) {
    SCOPED_TRACE(enabled);
    fn::g_enable_file_mgr_manifests = enabled;
    auto cfm = initializeCFM();
    auto* buffer = cfm->getBuffer(key_);
    ASSERT_EQ(buffer->size(), page_data_size_);
    std::vector<int8_t> actual(page_data_size_);
    buffer->read(actual.data(), actual.size());
    EXPECT_EQ(actual, full_page_buffer_);
    EXPECT_FALSE(bf::exists(bf::path(test_path) / "file_buffer_metadata_manifest_v1"));
  }
}

TEST_F(CachingFileMgrTest, InitializeFromUncheckpointedData) {
  std::vector<int8_t> read_buffer(4);
  {
    auto cfm = initializeCFM();
    auto buf = cfm->createBuffer(key_);
    buf->append(small_buffer_.data(), small_buffer_size_);
  }
  auto cfm = initializeCFM();
  // When creating a new CFM, if we find an existing epoch for a table (even if there is
  // no table data) we will increment the epoch after reading it, so we will always be on
  // a new epoch (hence epoch = 1 despite never having checkpointed any data).
  ASSERT_EQ(cfm->epoch(1, 1), 1);
  ASSERT_FALSE(cfm->isBufferOnDevice(key_));
}

TEST_F(CachingFileMgrTest, InitializeFromPartiallyCheckpointedData) {
  std::vector<int8_t> overwrite_buffer{5, 6, 7, 8};
  std::vector<int8_t> read_buffer(4);
  {
    auto cfm = initializeCFM();
    auto buf = cfm->createBuffer(key_);
    buf->append(small_buffer_.data(), small_buffer_size_);
    cfm->checkpoint(1, 1);
    buf->append(overwrite_buffer.data(), 4);
  }
  auto cfm = initializeCFM();
  ASSERT_EQ(cfm->epoch(1, 1), 2);
  auto buffer = cfm->getBuffer(key_);
  ASSERT_EQ(buffer->pageCount(), 1U);
  ASSERT_EQ(buffer->numMetadataPages(), 1U);
  ASSERT_EQ(buffer->size(), 4U);
  buffer->read(read_buffer.data(), small_buffer_size_);
  ASSERT_EQ(read_buffer, small_buffer_);
  buffer->unPin();
}

TEST_F(CachingFileMgrTest, InitializeFromPartiallyFreedDataLastPage) {
  {
    auto temp_cfm = initializeCFM(2);
    auto buffer = temp_cfm->getBuffer(key_);
    buffer->freePage(buffer->getMultiPage().back().current().page);
    buffer->unPin();
  }
  auto cfm = initializeCFM();
  auto buffer = cfm->getBuffer(key_);
  ASSERT_EQ(buffer->size(), (page_data_size_)*2);
  ASSERT_EQ(buffer->pageCount(), 0U);
  ASSERT_EQ(buffer->numMetadataPages(), 1U);
  buffer->unPin();
}

TEST_F(CachingFileMgrTest, InitializeFromPartiallyFreedDataFirstPage) {
  {
    auto temp_cfm = initializeCFM(2);
    auto buffer = temp_cfm->getBuffer(key_);
    buffer->freePage(buffer->getMultiPage().front().current().page);
    buffer->unPin();
  }
  auto cfm = initializeCFM();
  auto buffer = cfm->getBuffer(key_);
  ASSERT_EQ(buffer->size(), (page_data_size_)*2);
  ASSERT_EQ(buffer->pageCount(), 0U);
  ASSERT_EQ(buffer->numMetadataPages(), 1U);
  buffer->unPin();
}

TEST_F(CachingFileMgrTest, InitializeDiscardsCompressedChunkWithInteriorHole) {
  const auto saved = fn::configured_native_storage_compression();
  ScopeGuard restore = [&] {
    fn::g_enable_native_storage_compression = saved.enabled;
    fn::g_native_storage_compression_codec = saved.codec;
    fn::g_native_storage_compression_frame_size = saved.frame_size;
  };
  fn::g_enable_native_storage_compression = true;
  fn::g_native_storage_compression_codec = "snappy";
  fn::g_native_storage_compression_frame_size = 128;
  {
    auto cfm = initializeCFM(64);
    auto* buf = cfm->getBuffer(key_);
    ASSERT_TRUE(buf->isSnappyStorageCompressed());
    const auto pages = buf->getMultiPage();
    ASSERT_GE(pages.size(), size_t{3});
    buf->freePage(pages[1].current().page);
  }
  fn::g_enable_native_storage_compression = false;
  auto cfm = initializeCFM();
  auto* buf = cfm->getBuffer(key_);
  EXPECT_EQ(buf->size(), page_data_size_ * 64);
  EXPECT_EQ(buf->pageCount(), size_t{0});
}

TEST_F(CachingFileMgrTest, InitializeDiscardsTrailingDataPages) {
  {
    auto cfm = initializeCFM(2);
    auto* buffer = cfm->getBuffer(key_);
    buffer->setSize(page_data_size_);
    buffer->setDirty();
    cfm->checkpoint(1, 1);
  }
  auto cfm = initializeCFM();
  auto* buffer = cfm->getBuffer(key_);
  EXPECT_EQ(buffer->size(), page_data_size_);
  EXPECT_EQ(buffer->pageCount(), size_t{0});
}

TEST_F(CachingFileMgrTest, InitializeFromFreedMetadata) {
  {
    auto temp_cfm = initializeCFM(2);
    auto buffer = temp_cfm->getBuffer(key_);
    buffer->freePage(buffer->getMetadataPage().current().page);
    buffer->unPin();
  }
  auto cfm = initializeCFM();
  ASSERT_FALSE(cfm->isBufferOnDevice(key_));
  ASSERT_EQ(cfm->getNumChunks(), 0U);
}

// Tests to make sure we only have one version of data in the CFM
TEST_F(CachingFileMgrTest, SingleVersion_SinglePage) {
  auto cfm = initializeCFM();
  auto buf = cfm->createBuffer(key_);
  buf->append(full_page_buffer_.data(), page_data_size_);
  cfm->checkpoint(db_, tb_);
  validatePageInfo(buf, 1, 1, 1);
}

TEST_F(CachingFileMgrTest, SingleVersion_TwoPages_SingleCheckpoint) {
  auto cfm = initializeCFM();
  auto buf = cfm->createBuffer(key_);
  buf->append(full_page_buffer_.data(), page_data_size_);
  buf->append(full_page_buffer_.data(), page_data_size_);
  cfm->checkpoint(db_, tb_);
  validatePageInfo(buf, 2, 1, 1);
}

TEST_F(CachingFileMgrTest, SingleVersion_TwoPages_TwoCheckpoints) {
  auto cfm = initializeCFM();
  auto buf = cfm->createBuffer(key_);
  buf->append(full_page_buffer_.data(), page_data_size_);
  cfm->checkpoint(db_, tb_);
  buf->append(full_page_buffer_.data(), page_data_size_);
  cfm->checkpoint(db_, tb_);
  validatePageInfo(buf, 2, 1, 1);
}

// Test how chunks are evicted - data is evicted on the chunk-level.
class ChunkEvictionTest : public CachingFileMgrTest {};

TEST_F(ChunkEvictionTest, SameTable) {
  auto cfm = initializeCFM();
  writePages(*cfm, {1, 1, 1, 1}, 128);
  writePages(*cfm, {1, 1, 1, 2}, 128);
  writePages(*cfm, {1, 1, 1, 3}, 128);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 1}), 0U);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 2}), 128U);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 3}), 128U);
}

TEST_F(ChunkEvictionTest, LargeChunk) {
  auto cfm = initializeCFM();
  writePages(*cfm, {1, 1, 1, 1}, 128);
  writePages(*cfm, {1, 1, 1, 2}, 128);
  writePages(*cfm, {1, 1, 1, 3}, 256);
  writePages(*cfm, {1, 1, 1, 1}, 64);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 1}), 64U);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 2}), 0U);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 3}), 0U);
}

TEST_F(ChunkEvictionTest, ChunkReusesPagesIfOverwritten) {
  auto cfm = initializeCFM();
  writePages(*cfm, {1, 1, 1, 1}, 256);
  writePages(*cfm, {1, 1, 1, 1}, 256, 64);
  auto buf = cfm->getBuffer({1, 1, 1, 1});
  ASSERT_EQ(buf->pageCount(), 256U);
  std::vector<int8_t> vec(4);
  buf->read(vec.data(), 4);
  ASSERT_EQ(vec, std::vector<int8_t>(4, 64));
  buf->unPin();
}

TEST_F(ChunkEvictionTest, MultipleTables) {
  auto cfm = initializeCFM();
  writePages(*cfm, {1, 1, 1, 1}, 128);
  writePages(*cfm, {1, 2, 1, 1}, 128);
  writePages(*cfm, {1, 1, 1, 2}, 128);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 1}), 0U);
  ASSERT_EQ(getPageCount(*cfm, {1, 2, 1, 1}), 128U);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 2}), 128U);
}

TEST_F(ChunkEvictionTest, MetadataOnlyChunkInQueue) {
  auto cfm = initializeCFM();
  cfm->createBuffer({1, 1, 1, 1});  // No chunk data
  writePages(*cfm, {1, 1, 1, 2}, 256);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 1}), 0U);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 2}), 256U);
  // If we don't handle empty chunks correctly, i.e. skip them, then we will crash on this
  // line as the cache tries to evict a chunk with no data.
  writePages(*cfm, {1, 1, 1, 3}, 1);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 1}), 0U);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 2}), 0U);
  ASSERT_EQ(getPageCount(*cfm, {1, 1, 1, 3}), 1U);
}

// Test how metadata is evicted - metadata is evicted on the table-level.
class MetadataEvictionTest : public CachingFileMgrTest {};

TEST_F(MetadataEvictionTest, WholeTable) {
  auto cfm = initializeCFM();
  writeMetaPages(*cfm, 1, 1, fn::CachingFileMgr::DEFAULT_NUM_PAGES_PER_METADATA_FILE);
  assertCachedMetadataEquals(
      *cfm, {{1, 1, fn::CachingFileMgr::DEFAULT_NUM_PAGES_PER_METADATA_FILE}});
  writeMetaPages(*cfm, 1, 2, 1);
  assertCachedMetadataEquals(*cfm, {{1, 2, 1}});  // Other table has been evicted
}

TEST_F(MetadataEvictionTest, MultipleTable) {
  auto cfm = initializeCFM();
  writeMetaPages(*cfm, 1, 1, 1024);  // Will get evicted
  writeMetaPages(*cfm, 1, 2, 1024);
  writeMetaPages(*cfm, 1, 3, 1024);
  writeMetaPages(*cfm, 1, 4, 1024);
  writeMetaPages(*cfm, 1, 5, 1);
  assertCachedMetadataEquals(*cfm, {{1, 2, 1024}, {1, 3, 1024}, {1, 4, 1024}, {1, 5, 1}});
}

// Verifies that deleting a buffer does not remove the table from the eviction queue if
// there are additional chunks in the table.
TEST_F(MetadataEvictionTest, ChunkDeletedFromLargeTable) {
  auto cfm = initializeCFM();
  writeMetaPages(*cfm, 1, 1, 1024);
  cfm->deleteBufferIfExists({1, 1, 1, 1023});
  writeMetaPages(*cfm, 1, 2, 512);
  writeMetaPages(*cfm, 1, 3, 512);
  writeMetaPages(*cfm, 1, 4, 1024);
  writeMetaPages(*cfm, 1, 5, 1024);
  writeMetaPages(*cfm, 1, 6, 1);
  // Deletion should have made space for an extra chunk without evicting a table
  assertCachedMetadataEquals(
      *cfm,
      {{1, 1, 1023}, {1, 2, 512}, {1, 3, 512}, {1, 4, 1024}, {1, 5, 1024}, {1, 6, 1}});
  writeMetaPages(*cfm, 1, 7, 1);  // table {1,1} should now be evicted.
  assertCachedMetadataEquals(
      *cfm, {{1, 2, 512}, {1, 3, 512}, {1, 4, 1024}, {1, 5, 1024}, {1, 6, 1}, {1, 7, 1}});
}

TEST_F(MetadataEvictionTest, ChunkDeletedFromSmallTable) {
  auto cfm = initializeCFM();
  writeMetaPages(*cfm, 1, 1, 1);
  // deleting this chunk should remove the table from the eviction queue
  cfm->deleteBufferIfExists({1, 1, 1, 0});
  writeMetaPages(*cfm, 1, 2, 1024);
  writeMetaPages(*cfm, 1, 3, 1024);
  writeMetaPages(*cfm, 1, 4, 1024);
  writeMetaPages(*cfm, 1, 5, 1024);
  assertCachedMetadataEquals(*cfm,
                             {{1, 2, 1024}, {1, 3, 1024}, {1, 4, 1024}, {1, 5, 1024}});
  // Deletion should have made space for an extra chunk without evicting a table
  writeMetaPages(*cfm, 1, 6, 1);
  assertCachedMetadataEquals(*cfm, {{1, 3, 1024}, {1, 4, 1024}, {1, 5, 1024}, {1, 6, 1}});
}

class WrapperEvictionTest : public CachingFileMgrTest {};

TEST_F(WrapperEvictionTest, WrapperWritten) {
  auto cfm = initializeCFM();
  writeWrapperFile(*cfm, doc, 1, 1);
  ASSERT_TRUE(boost::filesystem::exists(cfm->getFileMgrBasePath() +
                                        "/table_1_1/wrapper_metadata.json"));
}

TEST_F(WrapperEvictionTest, WrapperWrittenAfterEvictingAnother) {
  auto cfm = initializeCFM();
  writeMetaPages(*cfm, 1, 1, 1);  // Force allocation of a meta file and data file.
  writeMetaPages(*cfm, 1, 2, 1);
  writeWrapperFile(*cfm, doc, 1, 1);
  writeWrapperFile(*cfm, doc, 1, 2);
  ASSERT_FALSE(boost::filesystem::exists(cfm->getFileMgrBasePath() +
                                         "/table_1_1/wrapper_metadata.json"));
  ASSERT_TRUE(boost::filesystem::exists(cfm->getFileMgrBasePath() +
                                        "/table_1_2/wrapper_metadata.json"));
  assertCachedMetadataEquals(*cfm, {{1, 2, 1}});
}

TEST_F(WrapperEvictionTest, WrapperWrittenAfterEvictingMultiples) {
  auto cfm = initializeCFM();
  writeMetaPages(*cfm, 1, 1, 1);  // Force allocation of a meta file and data file.
  writeMetaPages(*cfm, 1, 2, 1);
  writeMetaPages(*cfm, 1, 3, 1);
  writeWrapperFile(*cfm, doc, 1, 1);
  writeWrapperFile(*cfm, doc, 1, 2);
  writeWrapperFile(*cfm, doc, 1, 3);
  ASSERT_FALSE(boost::filesystem::exists(cfm->getFileMgrBasePath() +
                                         "/table_1_1/wrapper_metadata.json"));
  ASSERT_FALSE(boost::filesystem::exists(cfm->getFileMgrBasePath() +
                                         "/table_1_2/wrapper_metadata.json"));
  ASSERT_TRUE(boost::filesystem::exists(cfm->getFileMgrBasePath() +
                                        "/table_1_3/wrapper_metadata.json"));
  assertCachedMetadataEquals(*cfm, {{1, 3, 1}});
}

TEST_F(CachingFileMgrTest, PinnedBufferTracking) {
  auto cfm = initializeCFM();
  writePages(*cfm, key_, 1);
  ASSERT_TRUE(cfm->getPinnedBufferKeys().empty());
  auto* buf = cfm->getBuffer(key_);
  ASSERT_EQ(cfm->getPinnedBufferKeys(), std::vector<ChunkKey>({key_}));
  buf->unPin();
  ASSERT_TRUE(cfm->getPinnedBufferKeys().empty());
}

// Regression test for the eviction-vs-lookup race: evictPages,
// evictMetadataPages, getKeysForTable, and removeChunkKeepMetadata used to
// access chunkIndex_ without holding chunkIndexMutex_ (they skipped it because
// the caller held getPageMutex_ and taking the index lock would have inverted
// the chunkIndex -> getPage order used by writeDirtyBuffers). A concurrent
// lookup could therefore find an index entry that an in-flight eviction was
// detaching and erasing. The fix serializes all chunkIndex_ access under
// chunkIndexMutex_; requestFreePage drops getPageMutex_ and takes the index
// lock in the correct order when the caller doesn't already hold it.
class EvictionConcurrencyTest : public CachingFileMgrTest {};

TEST_F(EvictionConcurrencyTest, GetBufferRacesDataEviction) {
  auto cfm = initializeCFM();
  constexpr int32_t num_keys = 16;
  constexpr int iterations = 40;
  std::atomic<bool> stop{false};
  std::atomic<int64_t> lookups{0};

  // Readers: resolve and pin/unpin keys as fast as possible, yielding between
  // sweeps so writers get scheduling gaps.
  std::vector<std::thread> readers;
  for (int i = 0; i < 3; ++i) {
    readers.emplace_back([&]() {
      while (!stop.load(std::memory_order_relaxed)) {
        for (int32_t k = 0; k < 2 * num_keys; ++k) {
          if (auto buf = cfm->getBufferIfExists({1, 1, 1, k})) {
            (void)(*buf)->pageCount();
            (*buf)->unPin();
          }
          lookups.fetch_add(1, std::memory_order_relaxed);
          std::this_thread::yield();
        }
      }
    });
  }

  // A diagnostic reader exercising the map-iteration paths.
  readers.emplace_back([&]() {
    while (!stop.load(std::memory_order_relaxed)) {
      (void)cfm->getKeysWithMetadata();
      std::this_thread::yield();
    }
  });

  // Writers: churn data pages across rotating keys so evictPages runs
  // constantly (single data file capacity forces eviction every few writes).
  // Each writer owns a disjoint key range — putBuffer's delete+recreate+append
  // is not atomic against another putBuffer on the same key, which is a
  // separate pre-existing hazard this test does not target.
  std::vector<std::thread> writers;
  for (int w = 0; w < 2; ++w) {
    writers.emplace_back([&, w]() {
      for (int i = 0; i < iterations; ++i) {
        writePages(*cfm,
                   {1, 1, 1, static_cast<int32_t>(w * num_keys + (i % num_keys))},
                   4,
                   w);
      }
    });
  }
  for (auto& t : writers) {
    t.join();
  }
  stop.store(true);
  for (auto& t : readers) {
    t.join();
  }
  ASSERT_GT(lookups.load(), 0);
}

TEST_F(EvictionConcurrencyTest, LookupRacesMetadataEviction) {
  auto cfm = initializeCFM();
  // More headroom than the default 1 data file / 1 meta file: under concurrent
  // pin pressure, buffers detached mid-eviction keep their pages until the last
  // unPin, so a too-small cache legitimately exhausts eviction candidates.
  cfm->setMaxNumDataFiles(4);
  cfm->setMaxNumMetadataFiles(4);
  constexpr int32_t num_tables = 6;
  constexpr int32_t num_reader_tables = 3;
  constexpr int iterations = 15;
  std::atomic<bool> stop{false};

  // Buffers the readers pin live in dedicated tables the writer never touches,
  // so pin-vs-evict contention is exercised without the workload becoming
  // unsatisfiable (a table whose every buffer is pinned simply can't evict).
  for (int32_t t = 1; t <= num_reader_tables; ++t) {
    writePages(*cfm, {1, 100 + t, 1, 0}, 1);
  }

  std::vector<std::thread> readers;
  for (int i = 0; i < 3; ++i) {
    readers.emplace_back([&]() {
      while (!stop.load(std::memory_order_relaxed)) {
        for (int32_t t = 1; t <= num_tables; ++t) {
          if (auto buf = cfm->getBufferIfExists({1, t, 1, 0})) {
            (*buf)->unPin();
          }
          if (auto buf = cfm->getBufferIfExists({1, 100 + t, 1, 0})) {
            (*buf)->unPin();
          }
          (void)cfm->getKeysWithMetadata();
          std::this_thread::yield();
        }
      }
    });
  }

  // Writers: metadata evictions are table-granular, so rotate tables.
  std::thread writer([&]() {
    for (int i = 0; i < iterations; ++i) {
      try {
        writeMetaPages(*cfm, 1, 1 + (i % num_tables), 4);
        writeWrapperFile(*cfm, doc, 1, 1 + (i % num_tables));
      } catch (const std::runtime_error&) {
        // Cache space exhausted with nothing left to evict is a legitimate
        // outcome under this workload — it must not abort the process.
      }
    }
  });
  writer.join();
  stop.store(true);
  for (auto& t : readers) {
    t.join();
  }
}

// Checkpoint-triggered eviction must not deadlock: writeDirtyBuffers holds
// chunkIndexMutex_ across writeMetadata -> requestFreePage, so the evict path
// has to detect the already-held index lock and run under it (rather than
// re-locking or inverting the order).
TEST_F(EvictionConcurrencyTest, CheckpointTriggersEvictionWithoutDeadlock) {
  auto cfm = initializeCFM();
  // Fill the data file, then dirty a buffer and checkpoint — the metadata
  // write inside the checkpoint needs a page, forcing evictMetadataPages under
  // the index lock writeDirtyBuffers already holds.
  writePages(*cfm, {1, 1, 1, 1}, 128);
  writePages(*cfm, {1, 1, 1, 2}, 128);
  auto* buf = cfm->getBuffer({1, 1, 1, 2});
  buf->append(small_buffer_.data(), small_buffer_size_);
  buf->unPin();
  cfm->checkpoint(1, 1);
  ASSERT_TRUE(cfm->isBufferOnDevice({1, 1, 1, 2}));
}

class SizeTest : public CachingFileMgrTest {};

// Currently the minimum size is deteremined by the minimum metadata size requirements.
TEST_F(SizeTest, MinMetadataSize) {
  // The cache needs to be at least big enough to create one metadata file within the
  // assigned percentage, so this is the smallest cache we can reasonably make.  Based on
  // the current file size ratios, the smallest usable cache size is based on the metadata
  // file.
  size_t min_cache_size =
      meta_file_size_ / fn::CachingFileMgr::METADATA_FILE_SPACE_PERCENTAGE;
  fn::DiskCacheConfig config{
      test_path, fn::DiskCacheLevel::all, 0, min_cache_size, page_size_};
  auto cfm = fn::CachingFileMgr(config);

  ASSERT_EQ(cfm.getMaxWrapperSize(),
            (min_cache_size * fn::CachingFileMgr::METADATA_SPACE_PERCENTAGE) -
                (min_cache_size * fn::CachingFileMgr::METADATA_FILE_SPACE_PERCENTAGE));
  ASSERT_EQ(cfm.getMaxMetaFiles(), 1U);
}

TEST_F(SizeTest, DefaultSize) {
  fn::DiskCacheConfig config{
      test_path, fn::DiskCacheLevel::all, 0, cache_size_, DEFAULT_PAGE_SIZE};
  auto cfm = fn::CachingFileMgr(config);
  ASSERT_EQ(cfm.getMaxWrapperSize(),
            (cache_size_ * fn::CachingFileMgr::METADATA_SPACE_PERCENTAGE) -
                (cache_size_ * fn::CachingFileMgr::METADATA_FILE_SPACE_PERCENTAGE));
  auto meta_space = fn::DiskCacheConfig::DEFAULT_MAX_SIZE *
                    fn::CachingFileMgr::METADATA_SPACE_PERCENTAGE;
  auto data_file_space = fn::DiskCacheConfig::DEFAULT_MAX_SIZE - meta_space;
  auto meta_file_space = fn::DiskCacheConfig::DEFAULT_MAX_SIZE *
                         fn::CachingFileMgr::METADATA_FILE_SPACE_PERCENTAGE;
  ASSERT_EQ(cfm.getMaxDataFiles(), data_file_space / cfm.getDataFileSize());
  ASSERT_EQ(cfm.getMaxMetaFiles(), meta_file_space / cfm.getMetadataFileSize());
}

TEST_F(SizeTest, ChunkSpace) {
  auto cfm = initializeCFM();
  ASSERT_EQ(cfm->getChunkSpaceReservedByTable(1, 1), 0U);
  writePages(*cfm, {1, 1, 1, 1}, 2);
  ASSERT_EQ(cfm->getChunkSpaceReservedByTable(1, 1), page_size_ * 2);
}

TEST_F(SizeTest, MetaSpace) {
  auto cfm = initializeCFM();
  ASSERT_EQ(cfm->getMetadataSpaceReservedByTable(1, 1), 0U);
  writeMetaPages(*cfm, 1, 1, 2);
  ASSERT_EQ(cfm->getMetadataSpaceReservedByTable(1, 1), DEFAULT_METADATA_PAGE_SIZE * 2U);
}

TEST_F(SizeTest, WrapperSpace) {
  auto cfm = initializeCFM();
  ASSERT_EQ(cfm->getTableFileMgrSpaceReserved(1, 1), 0U);
  writeWrapperFile(*cfm, doc, 1, 1);
  ASSERT_EQ(cfm->getTableFileMgrSpaceReserved(1, 1),
            boost::filesystem::file_size(cfm->getFileMgrBasePath() +
                                         "/table_1_1/wrapper_metadata.json") +
                Epoch::byte_size());
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  return err;
}
