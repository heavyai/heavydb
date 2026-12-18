/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <cstring>
#include <future>
#include <thread>

#include <boost/crc.hpp>
#include <boost/filesystem.hpp>
#include "DataMgr/FileMgr/FileInfo.h"
#include "DataMgr/FileMgr/GlobalFileMgr.h"
#include "DataMgr/PersistentStorageMgr/PersistentStorageMgr.h"
#include "DataMgrTestHelpers.h"
#include "Shared/scope.h"
#include "TestHelpers.h"

#include <gtest/gtest.h>

#include "Catalog/Catalog.h"

const std::string data_path = "./tmp/" + shared::kDataDirectoryName;
extern bool g_enable_fsi;
extern bool g_enable_gpu_input_cpu_buffer_bypass;
extern std::string g_gpu_input_cpu_buffer_bypass_mode;

namespace File_Namespace {
extern bool g_enable_native_storage_compression;
extern size_t g_native_storage_compression_frame_size;
}  // namespace File_Namespace

using namespace foreign_storage;
using namespace File_Namespace;
using namespace TestHelpers;

class PersistentStorageMgrTest : public testing::Test {
 protected:
  inline static const std::string cache_path_ = "./test_foreign_data_cache";
  void TearDown() override { boost::filesystem::remove_all(cache_path_); }
};

TEST_F(PersistentStorageMgrTest, DiskCache_CustomPath) {
  PersistentStorageMgr psm(data_path, 0, {cache_path_, DiskCacheLevel::fsi});
  ASSERT_EQ(psm.getDiskCache()->getCacheDirectory(), cache_path_);
}

TEST_F(PersistentStorageMgrTest, DiskCache_InitializeWithoutCache) {
  PersistentStorageMgr psm(data_path, 0, {});
  ASSERT_EQ(psm.getDiskCache(), nullptr);
}

TEST_F(PersistentStorageMgrTest, ConcurrentCompressedNativeFetchesAreIndependent) {
  const std::string test_data_path{"./persistent_storage_concurrent_read_test"};
  boost::filesystem::remove_all(test_data_path);
  ScopeGuard cleanup = [&] { boost::filesystem::remove_all(test_data_path); };

  const auto saved_compression_enabled = g_enable_native_storage_compression;
  const auto saved_compression_frame_size = g_native_storage_compression_frame_size;
  const auto saved_cpu_buffer_bypass = g_enable_gpu_input_cpu_buffer_bypass;
  ScopeGuard restore_flags = [&] {
    g_enable_native_storage_compression = saved_compression_enabled;
    g_native_storage_compression_frame_size = saved_compression_frame_size;
    g_enable_gpu_input_cpu_buffer_bypass = saved_cpu_buffer_bypass;
  };

  g_enable_native_storage_compression = true;
  g_native_storage_compression_frame_size = 64 * 1024;
  g_enable_gpu_input_cpu_buffer_bypass = true;

  PersistentStorageMgr psm(test_data_path, 4, {});
  const ChunkKey chunk_key{7, 11, 13, 0};
  psm.getGlobalFileMgr()->setTableStorageCompression(
      chunk_key[CHUNK_KEY_DB_IDX], chunk_key[CHUNK_KEY_TABLE_IDX], "snappy");
  std::vector<int32_t> expected_values(256 * 1024);
  for (size_t i = 0; i < expected_values.size(); ++i) {
    expected_values[i] = static_cast<int32_t>(i % 251);
  }
  TestBuffer source_buffer{expected_values};
  auto* native_buffer = dynamic_cast<FileBuffer*>(
      psm.putBuffer(chunk_key, &source_buffer, source_buffer.size()));
  ASSERT_NE(native_buffer, nullptr);
  ASSERT_TRUE(native_buffer->isSnappyStorageCompressed());
  psm.checkpoint(chunk_key[CHUNK_KEY_DB_IDX], chunk_key[CHUNK_KEY_TABLE_IDX]);

  constexpr size_t reader_count = 8;
  std::atomic<size_t> ready_count{0};
  std::atomic<bool> start{false};
  std::vector<std::future<bool>> readers;
  readers.reserve(reader_count);
  for (size_t reader_idx = 0; reader_idx < reader_count; ++reader_idx) {
    readers.emplace_back(std::async(std::launch::async, [&] {
      TestBuffer destination_buffer{SQLTypeInfo{kINT}};
      ready_count.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      psm.fetchBuffer(chunk_key, &destination_buffer, source_buffer.size());
      return destination_buffer.size() == source_buffer.size() &&
             source_buffer.compare(&destination_buffer, source_buffer.size());
    }));
  }
  while (ready_count.load(std::memory_order_acquire) != reader_count) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);

  for (size_t reader_idx = 0; reader_idx < readers.size(); ++reader_idx) {
    EXPECT_TRUE(readers[reader_idx].get()) << "reader " << reader_idx;
  }
}

class GpuInputCpuBufferBypassTest : public testing::TestWithParam<std::string> {
 protected:
  inline static const std::string test_data_path_{"./gpu_input_bypass_test"};

  void SetUp() override {
    std::unique_ptr<CudaMgr_Namespace::CudaMgr> cuda_mgr;
#ifdef HAVE_CUDA
    try {
      cuda_mgr = std::make_unique<CudaMgr_Namespace::CudaMgr>(1);
    } catch (const std::exception& e) {
      GTEST_SKIP() << e.what();
    }
#endif
    if (!cuda_mgr || !cuda_mgr->getDeviceCount()) {
      GTEST_SKIP() << "GPU input bypass tests require a GPU";
    }
    boost::filesystem::remove_all(test_data_path_);
    saved_compression_enabled_ = g_enable_native_storage_compression;
    saved_compression_frame_size_ = g_native_storage_compression_frame_size;
    saved_cpu_buffer_bypass_ = g_enable_gpu_input_cpu_buffer_bypass;
    saved_bypass_mode_ = g_gpu_input_cpu_buffer_bypass_mode;
    flags_saved_ = true;
    g_native_storage_compression_frame_size = 64 * 1024;
    g_gpu_input_cpu_buffer_bypass_mode = GetParam();

    constexpr size_t slab_size = 8 * 1024 * 1024;
    SystemParameters sys_params;
    sys_params.cpu_buffer_mem_bytes = 4 * slab_size;
    sys_params.min_cpu_slab_size = slab_size;
    sys_params.default_cpu_slab_size = slab_size;
    sys_params.max_cpu_slab_size = slab_size;
    sys_params.gpu_buffer_mem_bytes = 4 * slab_size;
    sys_params.min_gpu_slab_size = slab_size;
    sys_params.default_gpu_slab_size = slab_size;
    sys_params.max_gpu_slab_size = slab_size;
    data_mgr_ = std::make_unique<Data_Namespace::DataMgr>(
        test_data_path_, sys_params, std::move(cuda_mgr), true, 0, 4);
  }

  void TearDown() override {
    if (!flags_saved_) {
      return;
    }
    data_mgr_.reset();
    g_enable_native_storage_compression = saved_compression_enabled_;
    g_native_storage_compression_frame_size = saved_compression_frame_size_;
    g_enable_gpu_input_cpu_buffer_bypass = saved_cpu_buffer_bypass_;
    g_gpu_input_cpu_buffer_bypass_mode = saved_bypass_mode_;
    boost::filesystem::remove_all(test_data_path_);
  }

  // Writes a checkpointed native chunk. A codec of "none" leaves compression disabled.
  std::vector<int32_t> writeChunk(const ChunkKey& key,
                                  const std::string& codec,
                                  const size_t num_values) {
    g_enable_native_storage_compression = true;
    data_mgr_->getGlobalFileMgr()->setTableStorageCompression(
        key[CHUNK_KEY_DB_IDX], key[CHUNK_KEY_TABLE_IDX], codec);
    std::vector<int32_t> values(num_values);
    for (size_t i = 0; i < values.size(); ++i) {
      values[i] = static_cast<int32_t>((i * (key[CHUNK_KEY_FRAGMENT_IDX] + 1)) % 251);
    }
    TestBuffer source_buffer{values};
    auto* native_buffer =
        dynamic_cast<FileBuffer*>(data_mgr_->getPersistentStorageMgr()->putBuffer(
            key, &source_buffer, source_buffer.size()));
    if (!native_buffer) {
      throw std::runtime_error("Expected a checkpointable native FileBuffer");
    }
    EXPECT_EQ(native_buffer->isStorageCompressed(), codec != "none") << codec;
    data_mgr_->getPersistentStorageMgr()->checkpoint(key[CHUNK_KEY_DB_IDX],
                                                     key[CHUNK_KEY_TABLE_IDX]);
    return values;
  }

  void checkAndUnpin(AbstractBuffer* gpu_buffer,
                     const std::vector<int32_t>& expected_values) {
    ASSERT_NE(gpu_buffer, nullptr);
    ScopeGuard unpin = [&] { gpu_buffer->unPin(); };
    ASSERT_EQ(gpu_buffer->getType(), Data_Namespace::GPU_LEVEL);
    ASSERT_EQ(gpu_buffer->size(), expected_values.size() * sizeof(int32_t));
    std::vector<int32_t> actual_values(expected_values.size());
    gpu_buffer->read(reinterpret_cast<int8_t*>(actual_values.data()),
                     gpu_buffer->size(),
                     0,
                     Data_Namespace::CPU_LEVEL);
    EXPECT_EQ(actual_values, expected_values);
  }

  std::unique_ptr<Data_Namespace::DataMgr> data_mgr_;
  bool flags_saved_{false};
  bool saved_compression_enabled_{false};
  size_t saved_compression_frame_size_{0};
  bool saved_cpu_buffer_bypass_{false};
  std::string saved_bypass_mode_;
};

TEST_P(GpuInputCpuBufferBypassTest, UncompressedChunkSkipsCpuBufferPool) {
  const ChunkKey key{7, 11, 13, 0};
  const auto expected_values = writeChunk(key, "none", 512 * 1024);

  g_enable_gpu_input_cpu_buffer_bypass = true;
  auto* gpu_buffer = data_mgr_->getChunkBuffer(
      key, Data_Namespace::GPU_LEVEL, 0, expected_values.size() * sizeof(int32_t));
  checkAndUnpin(gpu_buffer, expected_values);
  EXPECT_FALSE(data_mgr_->isBufferOnDevice(key, Data_Namespace::CPU_LEVEL, 0));
}

TEST_P(GpuInputCpuBufferBypassTest, DisabledBypassStagesThroughCpuBufferPool) {
  const ChunkKey key{7, 11, 13, 0};
  const auto expected_values = writeChunk(key, "none", 512 * 1024);

  g_enable_gpu_input_cpu_buffer_bypass = false;
  auto* gpu_buffer = data_mgr_->getChunkBuffer(
      key, Data_Namespace::GPU_LEVEL, 0, expected_values.size() * sizeof(int32_t));
  checkAndUnpin(gpu_buffer, expected_values);
  EXPECT_TRUE(data_mgr_->isBufferOnDevice(key, Data_Namespace::CPU_LEVEL, 0));
}

TEST_P(GpuInputCpuBufferBypassTest, CompressedChunksMatchStoredValues) {
  g_enable_gpu_input_cpu_buffer_bypass = true;
  int32_t column_id = 0;
  std::vector<std::string> codecs{"lz4", "snappy"};
#ifdef HAVE_NVCOMP_BITCOMP
  codecs.emplace_back("bitcomp-default");
  codecs.emplace_back("bitcomp-sparse");
#endif
  for (const auto& codec : codecs) {
    SCOPED_TRACE(codec);
    const ChunkKey key{7, 11, 13, column_id++};
    const auto expected_values = writeChunk(key, codec, 512 * 1024 + 17);
    auto* gpu_buffer = data_mgr_->getChunkBuffer(
        key, Data_Namespace::GPU_LEVEL, 0, expected_values.size() * sizeof(int32_t));
    checkAndUnpin(gpu_buffer, expected_values);
  }
}

#ifdef HAVE_NVCOMP_BITCOMP
TEST_P(GpuInputCpuBufferBypassTest, BitcompRejectsMismatchedFrameBeforeDecode) {
  g_enable_gpu_input_cpu_buffer_bypass = true;
  g_enable_native_storage_compression = true;
  const ChunkKey a{7, 11, 70, 0}, b{7, 11, 71, 0};
  data_mgr_->getGlobalFileMgr()->setTableStorageCompression(
      a[CHUNK_KEY_DB_IDX], a[CHUNK_KEY_TABLE_IDX], "bitcomp-default");
  // Corrupt just the short final frame, including in the second chunk of a batch.
  const auto prefix = 2 * g_native_storage_compression_frame_size / sizeof(int32_t);
  std::vector<int32_t> expected_a(prefix, 1), expected_b(prefix, 2);
  expected_a.resize(prefix + 2048, 41);
  expected_b.resize(prefix + 2048, 42);
  const size_t nbytes = expected_a.size() * sizeof(int32_t);
  TestBuffer src_a{expected_a}, src_b{expected_b};
  auto* storage = data_mgr_->getPersistentStorageMgr();
  auto* first = dynamic_cast<FileBuffer*>(storage->putBuffer(a, &src_a, nbytes));
  auto* second = dynamic_cast<FileBuffer*>(storage->putBuffer(b, &src_b, nbytes));
  ASSERT_TRUE(first && second);
  ASSERT_TRUE(first->isBitcompStorageCompressed() &&
              second->isBitcompStorageCompressed());
  storage->checkpoint(a[CHUNK_KEY_DB_IDX], a[CHUNK_KEY_TABLE_IDX]);
  ASSERT_EQ(first->storageCompressedFrameSizes().size(), size_t{3});
  ASSERT_EQ(second->storageCompressedFrameSizes().size(), size_t{3});
  const auto frame_bytes = first->storageCompressedFrameSizes().back();
  ASSERT_EQ(frame_bytes, second->storageCompressedFrameSizes().back());
  const auto spans = first->getCompressedReadSpans();
  ASSERT_EQ(spans.size(), size_t{1});
  ASSERT_EQ(spans.front().height, size_t{1});
  const auto& span = spans.front();
  ASSERT_EQ(span.width_bytes, first->storageCompressedSize());
  std::vector<int8_t> original(span.width_bytes),
      replacement(second->storageCompressedSize());
  first->readCompressedPayloadWithReaderThreads(original.data(), 1);
  second->readCompressedPayloadWithReaderThreads(replacement.data(), 1);
  const auto offset = span.file_offset + original.size() - frame_bytes;
  auto* const old_frame = original.data() + original.size() - frame_bytes;
  auto* const new_frame = replacement.data() + replacement.size() - frame_bytes;
  ASSERT_NE(std::memcmp(old_frame, new_frame, frame_bytes), 0);
  ASSERT_EQ(span.file_info->write(offset, frame_bytes, new_frame), frame_bytes);
  ASSERT_EQ(span.file_info->syncToDisk(), 0);
  const std::vector<Data_Namespace::BufferFetchRequest> requests{{b, nbytes},
                                                                 {a, nbytes}};
  EXPECT_THROW(data_mgr_->getChunkBuffer(a, Data_Namespace::CPU_LEVEL, 0, nbytes),
               FileBufferIntegrityError);
  const auto expect_corruption = [&](auto fetch) {
    try {
      fetch();
      FAIL() << "Accepted a substituted Bitcomp frame";
    } catch (const FileBufferIntegrityError& error) {
      std::string expected = "frame 2";
#ifdef HAVE_NVCOMP_BATCHED_CRC32
      // A staged CPU rejection or a CRC32C result must not pass this check.
      boost::crc_32_type before, after;
      before.process_bytes(old_frame, frame_bytes);
      after.process_bytes(new_frame, frame_bytes);
      expected += " on GPU 0: expected " + std::to_string(before.checksum()) + ", got " +
                  std::to_string(after.checksum());
#endif
      EXPECT_NE(std::string(error.what()).find(expected), std::string::npos)
          << error.what();
    }
  };
  expect_corruption(
      [&] { data_mgr_->getChunkBuffer(a, Data_Namespace::GPU_LEVEL, 0, nbytes); });
  expect_corruption(
      [&] { data_mgr_->getChunkBuffers(requests, Data_Namespace::GPU_LEVEL, 0); });
  ASSERT_FALSE(data_mgr_->isBufferOnDevice(a, Data_Namespace::CPU_LEVEL, 0));
  ASSERT_FALSE(data_mgr_->isBufferOnDevice(a, Data_Namespace::GPU_LEVEL, 0));
  ASSERT_FALSE(data_mgr_->isBufferOnDevice(b, Data_Namespace::GPU_LEVEL, 0));
  ASSERT_EQ(span.file_info->write(offset, frame_bytes, old_frame), frame_bytes);
  ASSERT_EQ(span.file_info->syncToDisk(), 0);
  const auto buffers = data_mgr_->getChunkBuffers(requests, Data_Namespace::GPU_LEVEL, 0);
  ASSERT_EQ(buffers.size(), size_t{2});
  checkAndUnpin(buffers[0], expected_b);
  checkAndUnpin(buffers[1], expected_a);
  EXPECT_FALSE(data_mgr_->isBufferOnDevice(a, Data_Namespace::CPU_LEVEL, 0));
}
#endif

TEST_P(GpuInputCpuBufferBypassTest, BatchedFetchMatchesStoredValuesForMixedCodecs) {
  const std::vector<std::pair<std::string, size_t>> chunk_specs{
      {"none", 300 * 1024},
      {"snappy", 700 * 1024 + 3},
      {"lz4", 200 * 1024},
      {"snappy", 100 * 1024},
      {"none", 1024},
      {"lz4", 400 * 1024 + 5}};
  std::vector<std::vector<int32_t>> expected_values;
  std::vector<Data_Namespace::BufferFetchRequest> requests;
  for (size_t i = 0; i < chunk_specs.size(); ++i) {
    const ChunkKey key{7, 11, 13, static_cast<int32_t>(i)};
    expected_values.push_back(
        writeChunk(key, chunk_specs[i].first, chunk_specs[i].second));
    requests.push_back({key, expected_values.back().size() * sizeof(int32_t)});
  }

  g_enable_gpu_input_cpu_buffer_bypass = true;
  const auto gpu_buffers =
      data_mgr_->getChunkBuffers(requests, Data_Namespace::GPU_LEVEL, 0);
  ASSERT_EQ(gpu_buffers.size(), chunk_specs.size());
  for (size_t i = 0; i < gpu_buffers.size(); ++i) {
    SCOPED_TRACE(chunk_specs[i].first);
    checkAndUnpin(gpu_buffers[i], expected_values[i]);
  }
  // Uncompressed chunks never need a CPU copy when they are batched.
  EXPECT_FALSE(
      data_mgr_->isBufferOnDevice(requests[0].key, Data_Namespace::CPU_LEVEL, 0));
  EXPECT_FALSE(
      data_mgr_->isBufferOnDevice(requests[4].key, Data_Namespace::CPU_LEVEL, 0));
}

TEST_P(GpuInputCpuBufferBypassTest, ChunkAlreadyInCpuPoolIsUsedAsSource) {
  const ChunkKey key{7, 11, 13, 0};
  const auto expected_values = writeChunk(key, "snappy", 256 * 1024);
  const auto num_bytes = expected_values.size() * sizeof(int32_t);

  g_enable_gpu_input_cpu_buffer_bypass = true;
  auto* cpu_buffer =
      data_mgr_->getChunkBuffer(key, Data_Namespace::CPU_LEVEL, 0, num_bytes);
  ASSERT_NE(cpu_buffer, nullptr);
  ScopeGuard unpin = [&] { cpu_buffer->unPin(); };
  ASSERT_TRUE(data_mgr_->isBufferOnDevice(key, Data_Namespace::CPU_LEVEL, 0));
  auto cached_values = expected_values;
  cached_values.front() = -1;
  cpu_buffer->write(reinterpret_cast<int8_t*>(cached_values.data()), sizeof(int32_t));
  auto* gpu_buffer =
      data_mgr_->getChunkBuffer(key, Data_Namespace::GPU_LEVEL, 0, num_bytes);
  checkAndUnpin(gpu_buffer, cached_values);
}

TEST_P(GpuInputCpuBufferBypassTest, DisabledBatchStagesBothChunksThroughCpuPool) {
  g_enable_gpu_input_cpu_buffer_bypass = false;
  const ChunkKey first{7, 11, 13, 0}, second{7, 11, 13, 1};
  const auto a = writeChunk(first, "none", 4096);
  const auto b = writeChunk(second, "none", 8193);
  ASSERT_FALSE(data_mgr_->isBufferOnDevice(first, Data_Namespace::CPU_LEVEL, 0));
  ASSERT_FALSE(data_mgr_->isBufferOnDevice(second, Data_Namespace::CPU_LEVEL, 0));
  const auto buffers = data_mgr_->getChunkBuffers(
      {{first, a.size() * sizeof(int32_t)}, {second, b.size() * sizeof(int32_t)}},
      Data_Namespace::GPU_LEVEL,
      0);
  ASSERT_EQ(buffers.size(), size_t{2});
  checkAndUnpin(buffers[0], a);
  checkAndUnpin(buffers[1], b);
  EXPECT_TRUE(data_mgr_->isBufferOnDevice(first, Data_Namespace::CPU_LEVEL, 0));
  EXPECT_TRUE(data_mgr_->isBufferOnDevice(second, Data_Namespace::CPU_LEVEL, 0));
}

INSTANTIATE_TEST_SUITE_P(BypassModes,
                         GpuInputCpuBufferBypassTest,
                         testing::Values("staged", "mmap"));

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);
  g_enable_fsi = true;
  int err{0};

  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }

  g_enable_fsi = false;
  return err;
}
