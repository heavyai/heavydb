/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cstdlib>
#include <future>
#include <limits>
#include <numeric>

#include <gtest/gtest.h>

#include "CudaMgr/CudaMgr.h"
#include "Shared/scope.h"
#include "TestHelpers.h"

extern size_t g_jump_buffer_size;
extern size_t g_jump_buffer_min_h2d_transfer_threshold;
extern size_t g_jump_buffer_min_d2h_transfer_threshold;
extern size_t g_jump_buffer_slots_per_device;
extern bool g_enable_lazy_jump_buffer_allocation;

namespace {
struct TransferSettings {
  const size_t size = g_jump_buffer_size;
  const size_t h2d = g_jump_buffer_min_h2d_transfer_threshold;
  const size_t d2h = g_jump_buffer_min_d2h_transfer_threshold;
  const size_t slots = g_jump_buffer_slots_per_device;
  const bool lazy = g_enable_lazy_jump_buffer_allocation;
  const int mode = g_peer_copy_mode;
  const size_t staging = g_peer_copy_staging_buffer_size;
  const size_t landing = g_peer_copy_landing_buffer_size;
  ~TransferSettings() {
    g_jump_buffer_size = size;
    g_jump_buffer_min_h2d_transfer_threshold = h2d;
    g_jump_buffer_min_d2h_transfer_threshold = d2h;
    g_jump_buffer_slots_per_device = slots;
    g_enable_lazy_jump_buffer_allocation = lazy;
    g_peer_copy_mode = mode;
    g_peer_copy_staging_buffer_size = staging;
    g_peer_copy_landing_buffer_size = landing;
  }
};
}  // namespace

TEST(DeviceAllocationRanges, IdentifiesCompletePayloadOnOwningDevice) {
  CudaMgr_Namespace::DeviceMemoryAllocationMap allocations;
  allocations.addAllocation(1000, 24, 0, {}, 0, false);
  allocations.addAllocation(2000, 32, 0, {}, 1, false);
  const auto first = allocations.findAllocationExtent(1008);
  const auto second = allocations.findAllocationExtent(2020);
  const auto end = allocations.findAllocationExtent(1024);
  ASSERT_TRUE(first && second && end);
  EXPECT_EQ(first->remaining_bytes, 16u);
  EXPECT_EQ(first->checkedDevice(16), 0);
  EXPECT_EQ(second->remaining_bytes, 12u);
  EXPECT_EQ(second->checkedDevice(12), 1);
  EXPECT_THROW(second->checkedDevice(13), std::out_of_range);
  EXPECT_EQ(end->remaining_bytes, 0u);
  EXPECT_EQ(end->checkedDevice(0), 0);
  EXPECT_FALSE(allocations.findAllocationExtent(1050));
}

class DataTransferTest : public testing::Test {
 protected:
  TransferSettings settings_;
  void SetUp() override {
    g_jump_buffer_min_h2d_transfer_threshold = 0;
    g_jump_buffer_min_d2h_transfer_threshold = 0;

    host_buffer_ = std::vector<int8_t>(num_allocated_bytes_);
    std::iota(host_buffer_.begin(), host_buffer_.end(), 1);
  }

  void TearDown() override {
    if (device_buffer_) {
      cuda_mgr_->freeDeviceMem(device_buffer_);
    }
  }

  void copyDataToDeviceAndBackAndAssertExpectedContent() {
    cuda_mgr_ = std::make_unique<CudaMgr_Namespace::CudaMgr>(1);
    device_buffer_ = cuda_mgr_->allocateDeviceMem(num_allocated_bytes_, 0);
    cuda_mgr_->copyHostToDevice(device_buffer_,
                                host_buffer_.data(),
                                num_transfer_bytes_,
                                test_device_id_,
                                "CudaMgrTest",
                                cuda_stream_);

    std::vector<int8_t> smaller_host_buffer(num_transfer_bytes_);
    cuda_mgr_->copyDeviceToHost(smaller_host_buffer.data(),
                                device_buffer_,
                                num_transfer_bytes_,
                                "CudaMgrTest",
                                cuda_stream_);

    EXPECT_EQ(smaller_host_buffer,
              std::vector<int8_t>(host_buffer_.begin(),
                                  host_buffer_.begin() + num_transfer_bytes_));
  }

  std::vector<int8_t> host_buffer_;
  int8_t* device_buffer_{nullptr};
  std::unique_ptr<CudaMgr_Namespace::CudaMgr> cuda_mgr_;

  static constexpr size_t num_allocated_bytes_{100};
  static constexpr size_t num_transfer_bytes_{11};
  static constexpr CUstream cuda_stream_{0};
  static constexpr int32_t test_device_id_{0};
};

TEST_F(DataTransferTest, WithoutJumpBuffers) {
  g_jump_buffer_size = 0;
  copyDataToDeviceAndBackAndAssertExpectedContent();
}

TEST_F(DataTransferTest, WithJumpBuffers) {
  g_jump_buffer_size = 5;
  copyDataToDeviceAndBackAndAssertExpectedContent();
}

TEST(DeviceTransferTest, DeviceToDeviceCopy) {
  TransferSettings settings;
  g_jump_buffer_size = 0;
  auto cuda_mgr = std::make_unique<CudaMgr_Namespace::CudaMgr>(2);
  if (cuda_mgr->getDeviceCount() < 2) {
    GTEST_SKIP() << "Device-to-device transfer test requires at least two GPUs";
  }

  constexpr int32_t src_device_id{0};
  constexpr int32_t dest_device_id{1};
  if (!cuda_mgr->canAccessPeer(dest_device_id, src_device_id)) {
    GTEST_SKIP() << "CUDA reports no peer access from device " << src_device_id
                 << " to device " << dest_device_id;
  }

  constexpr size_t num_transfer_bytes{4096};
  std::vector<int8_t> host_src(num_transfer_bytes);
  std::iota(host_src.begin(), host_src.end(), 1);
  std::vector<int8_t> host_dest(num_transfer_bytes);

  auto src_device_buffer = cuda_mgr->allocateDeviceMem(num_transfer_bytes, src_device_id);
  ScopeGuard free_src_device_buffer = [&] { cuda_mgr->freeDeviceMem(src_device_buffer); };
  auto dest_device_buffer =
      cuda_mgr->allocateDeviceMem(num_transfer_bytes, dest_device_id);
  ScopeGuard free_dest_device_buffer = [&] {
    cuda_mgr->freeDeviceMem(dest_device_buffer);
  };

  cuda_mgr->copyHostToDevice(src_device_buffer,
                             host_src.data(),
                             num_transfer_bytes,
                             src_device_id,
                             "CudaMgrTest");
  cuda_mgr->copyDeviceToDevice(dest_device_buffer,
                               src_device_buffer,
                               num_transfer_bytes,
                               dest_device_id,
                               src_device_id,
                               "CudaMgrTest");
  cuda_mgr->copyDeviceToHost(
      host_dest.data(), dest_device_buffer, num_transfer_bytes, "CudaMgrTest");

  EXPECT_EQ(host_dest, host_src);
}

TEST(DeviceTransferTest, LegacyCopyIsTheDefault) {
  EXPECT_EQ(g_peer_copy_mode, CudaMgr_Namespace::kPeerCopyModeLegacy);
  EXPECT_EQ(g_peer_copy_mode_name, "legacy");
  EXPECT_EQ(g_peer_copy_landing_buffer_size, size_t(0));
}

TEST(DeviceTransferTest, PeerCopyableDeviceToDeviceCopy) {
  TransferSettings settings;
  g_jump_buffer_size = 0;
  auto cuda_mgr = std::make_unique<CudaMgr_Namespace::CudaMgr>(2);
  if (cuda_mgr->getDeviceCount() < 2) {
    GTEST_SKIP() << "Peer-copyable device transfer test requires at least two GPUs";
  }

  constexpr int32_t src_device_id{0};
  constexpr int32_t dest_device_id{1};
  if (!cuda_mgr->canAccessPeer(dest_device_id, src_device_id)) {
    GTEST_SKIP() << "CUDA reports no peer access from device " << src_device_id
                 << " to device " << dest_device_id;
  }

  constexpr size_t num_transfer_bytes{4096};
  std::vector<int8_t> host_src(num_transfer_bytes);
  std::iota(host_src.begin(), host_src.end(), 1);
  std::vector<int8_t> host_dest(num_transfer_bytes);

  auto src_device_buffer =
      cuda_mgr->allocatePeerCopyableDeviceMem(num_transfer_bytes, src_device_id);
  ScopeGuard free_src_device_buffer = [&] {
    cuda_mgr->freePeerCopyableDeviceMem(src_device_buffer, src_device_id);
  };
  auto dest_device_buffer =
      cuda_mgr->allocatePeerCopyableDeviceMem(num_transfer_bytes, dest_device_id);
  ScopeGuard free_dest_device_buffer = [&] {
    cuda_mgr->freePeerCopyableDeviceMem(dest_device_buffer, dest_device_id);
  };

  cuda_mgr->copyHostToDevice(src_device_buffer,
                             host_src.data(),
                             num_transfer_bytes,
                             src_device_id,
                             "CudaMgrTest");
  cuda_mgr->copyPeerToPeer(dest_device_buffer,
                           src_device_buffer,
                           num_transfer_bytes,
                           dest_device_id,
                           src_device_id,
                           "CudaMgrTest");
  cuda_mgr->copyDeviceToHost(host_dest.data(),
                             dest_device_buffer,
                             num_transfer_bytes,
                             dest_device_id,
                             "CudaMgrTest");

  EXPECT_EQ(host_dest, host_src);
}

namespace {
void fill_pattern(int8_t* dest, const size_t num_bytes, const size_t offset) {
  for (size_t i = 0; i < num_bytes; ++i) {
    const auto n = offset + i;
    dest[i] = static_cast<int8_t>((n * 31 + (n >> 8) + (n >> 16) + (n >> 24)) & 0xff);
  }
}

std::vector<int8_t> make_pattern(const size_t num_bytes) {
  std::vector<int8_t> pattern(num_bytes);
  fill_pattern(pattern.data(), num_bytes, 0);
  return pattern;
}

class LandingTestMgr : public CudaMgr_Namespace::CudaMgr {
 public:
  LandingTestMgr() : CudaMgr(2) {}

  int8_t* allocateDeviceMem(size_t bytes, int device, bool slab) override {
    if (!slab) {
      ++attempts;
      if (fail_allocation) {
        throw CudaMgr_Namespace::CudaErrorException(CUDA_ERROR_OUT_OF_MEMORY);
      }
    }
    return CudaMgr::allocateDeviceMem(bytes, device, slab);
  }

  bool fail_allocation{false};
  int attempts{0};
};
}  // namespace

TEST(DeviceTransferTest, LandingBufferReuseAndAllocationFallback) {
  TransferSettings settings;
  g_jump_buffer_size = 0;
  g_peer_copy_mode = CudaMgr_Namespace::kPeerCopyModeDirect;
  constexpr size_t requested = 64 * 1024 + 3;
  g_peer_copy_landing_buffer_size = requested;
  LandingTestMgr mgr;
  if (mgr.getDeviceCount() < 2) {
    GTEST_SKIP() << "Requires at least two GPUs";
  }
  const bool peers = mgr.canAccessPeer(0, 1) && mgr.canAccessPeer(1, 0);
  bool local = false;
#if defined(__linux__) && CUDA_VERSION >= 12090
  int node0{-1}, node1{-1};
  local = cuDeviceGetAttribute(&node0,
                               CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
                               mgr.getDeviceProperties(0)->device) == CUDA_SUCCESS &&
          cuDeviceGetAttribute(&node1,
                               CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
                               mgr.getDeviceProperties(1)->device) == CUDA_SUCCESS &&
          node0 >= 0 && node0 == node1;
#endif
  for (int dst : {0, 1}) {
    const bool eligible =
        peers && (local || mgr.canAccessPeerMemoryFromKernel(1 - dst, dst));
    const auto granularity = mgr.getDeviceProperties(dst)->allocationGranularity;
    ASSERT_EQ(mgr.peerLandingReservedBytes(dst),
              eligible ? mgr.computePaddedBufferSize(requested, granularity) : 0u);
  }
  if (!mgr.peerLandingReservedBytes(1) || !mgr.peerLandingReservedBytes(0)) {
    return;
  }
  EXPECT_TRUE(mgr.getDeviceMemoryAllocationMap().mapEmpty());
  const auto bytes = 3 * mgr.peerLandingReservedBytes(1) + 7;
  const auto input = make_pattern(2 * bytes + 2);
  std::vector<int8_t> output(input.size());
  for (int dst : {1, 0}) {
    const int src = 1 - dst;
    auto* from = mgr.allocateDeviceMem(input.size(), src, true);
    ScopeGuard free_src = [&] { mgr.freeDeviceMem(from); };
    auto* to = mgr.allocateDeviceMem(output.size(), dst, true);
    ScopeGuard free_dst = [&] { mgr.freeDeviceMem(to); };
    mgr.copyHostToDevice(from, input.data(), input.size(), src, "source");
    mgr.synchronizeDevice(src);
    if (dst == 1) {
      mgr.copyPeerToPeer(to,
                         from,
                         input.size(),
                         dst,
                         src,
                         "source stream",
                         mgr.getDeviceTransferStream(src));
      mgr.copyDeviceToHost(output.data(), to, output.size(), dst, "readback");
      EXPECT_EQ(input, output);
      EXPECT_EQ(mgr.attempts, 0);
    }
    mgr.setContext(dst);
    const auto stream = mgr.getDeviceTransferStream(dst);
    CUstream other{};
    ASSERT_EQ(cuStreamCreate(&other, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    ScopeGuard destroy = [&] { EXPECT_EQ(cuStreamDestroy(other), CUDA_SUCCESS); };

    // The first direction reuses one buffer across streams and entry points.
    // The reverse direction must fall back once and stay on the CUDA path.
    mgr.fail_allocation = dst == 0;
    const int before = mgr.attempts;
    mgr.zeroDeviceMem(to, output.size(), dst);
    mgr.synchronizeDevice(dst);
    for (int i = 0; i < 8; ++i) {
      mgr.copyDeviceToDevice(to + 1, from + 1, bytes, dst, src, "first", stream, false);
      mgr.copyPeerToPeer(
          to + 1 + bytes, from + 1 + bytes, bytes, dst, src, "second", other, false);
    }
    mgr.synchronizeStream(other);
    mgr.synchronizeStream(stream);
    mgr.copyDeviceToHost(output.data(), to, output.size(), dst, "readback");
    EXPECT_EQ(output.front(), 0);
    EXPECT_EQ(output.back(), 0);
    EXPECT_TRUE(std::equal(input.begin() + 1, input.end() - 1, output.begin() + 1));
    mgr.copyDeviceToDevice(to, from, input.size(), dst, src, "streamless");
    mgr.copyDeviceToHost(output.data(), to, output.size(), dst, "readback");
    EXPECT_EQ(input, output);
    EXPECT_EQ(mgr.attempts, before + 1);

    const auto expect_private = [&](const int8_t* ptr, int peer) {
      CUmemLocation loc{CU_MEM_LOCATION_TYPE_DEVICE,
                        mgr.getDeviceProperties(peer)->device};
      unsigned long long access{};
      ASSERT_EQ(cuMemGetAccess(&access, &loc, reinterpret_cast<CUdeviceptr>(ptr)),
                CUDA_SUCCESS);
      EXPECT_EQ(access, static_cast<unsigned long long>(CU_MEM_ACCESS_FLAGS_PROT_NONE));
    };
    expect_private(from, dst);
    expect_private(to, src);
  }
  // The successful direction must not have silently fallen back to CUDA.
  const auto& allocations = mgr.getDeviceMemoryAllocationMap().getMap();
  ASSERT_EQ(allocations.size(), size_t(1));
  const auto& [ptr, allocation] = *allocations.begin();
  EXPECT_FALSE(allocation.is_slab);
  EXPECT_EQ(allocation.device_num, 1);
  EXPECT_EQ(allocation.size, mgr.peerLandingReservedBytes(1));
  CUmemLocation source{CU_MEM_LOCATION_TYPE_DEVICE, mgr.getDeviceProperties(0)->device};
  unsigned long long access{};
  ASSERT_EQ(cuMemGetAccess(&access, &source, ptr), CUDA_SUCCESS);
  EXPECT_EQ(access, static_cast<unsigned long long>(CU_MEM_ACCESS_FLAGS_PROT_READWRITE));
}

class PeerCopyModeTest : public testing::TestWithParam<int> {
 protected:
  void SetUp() override {
    g_jump_buffer_size = 0;
    g_peer_copy_mode = GetParam();
    // A small staging buffer forces the chunked paths to run more than once.
    g_peer_copy_staging_buffer_size = 64 * 1024;
  }

  TransferSettings settings_;

  static constexpr size_t num_bytes_{3 * 64 * 1024 + 7};
};

TEST_P(PeerCopyModeTest, SameDeviceCopyIgnoresPeerCopyMode) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  const auto host_src = make_pattern(num_bytes_);
  std::vector<int8_t> host_dest(num_bytes_);
  auto src = cuda_mgr.allocateDeviceMem(num_bytes_, 0);
  ScopeGuard free_src = [&] { cuda_mgr.freeDeviceMem(src); };
  auto dest = cuda_mgr.allocateDeviceMem(num_bytes_, 0);
  ScopeGuard free_dest = [&] { cuda_mgr.freeDeviceMem(dest); };
  cuda_mgr.copyHostToDevice(src, host_src.data(), num_bytes_, 0, "CudaMgrTest");
  cuda_mgr.copyDeviceToDevice(dest, src, num_bytes_, 0, 0, "CudaMgrTest");
  cuda_mgr.copyDeviceToHost(host_dest.data(), dest, num_bytes_, "CudaMgrTest");
  EXPECT_EQ(host_dest, host_src);
  EXPECT_NO_THROW(cuda_mgr.copyDeviceToDevice(dest, src, 0, 0, 0, "CudaMgrTest"));
  if (GetParam() == CudaMgr_Namespace::kPeerCopyModeLegacy) {
    const auto stream = cuda_mgr.getDeviceTransferStream(0);
    for (size_t n : {num_bytes_, size_t(0)}) {
      ASSERT_EQ(
          cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(dest), 1, num_bytes_, stream),
          CUDA_SUCCESS);
      cuda_mgr.copyDeviceToDevice(dest, src, n, 0, 0, "CudaMgrTest", stream, false);
      EXPECT_EQ(cuStreamQuery(stream), CUDA_SUCCESS);
    }
  }
}

TEST(DeviceTransferTest, HostBridgeCopiesEveryStagingChunk) {
  TransferSettings settings;
  g_jump_buffer_size = 0;
  g_peer_copy_staging_buffer_size = 64 * 1024;
  constexpr size_t num_bytes_{3 * 64 * 1024 + 7};
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  const auto host_src = make_pattern(num_bytes_);
  auto src = cuda_mgr.allocateDeviceMem(num_bytes_, 0);
  ScopeGuard free_src = [&] { cuda_mgr.freeDeviceMem(src); };
  auto dest = cuda_mgr.allocateDeviceMem(num_bytes_, 0);
  ScopeGuard free_dest = [&] { cuda_mgr.freeDeviceMem(dest); };
  cuda_mgr.copyHostToDevice(src, host_src.data(), num_bytes_, 0, "CudaMgrTest");

  // With a single GPU both legs use device 0, which still exercises the chunk loop.
  for (const auto stream : {CUstream(0), cuda_mgr.getDeviceTransferStream(0)}) {
    std::vector<int8_t> zeros(num_bytes_, 0);
    cuda_mgr.copyHostToDevice(dest, zeros.data(), num_bytes_, 0, "CudaMgrTest");
    cuda_mgr.copyDeviceToDeviceViaHost(
        dest, src, num_bytes_, 0, 0, "CudaMgrTest", stream);
    std::vector<int8_t> host_dest(num_bytes_);
    cuda_mgr.copyDeviceToHost(host_dest.data(), dest, num_bytes_, "CudaMgrTest");
    EXPECT_EQ(host_dest, host_src);
  }

  // A zero staging size falls back to the built-in host staging size.
  g_peer_copy_staging_buffer_size = 0;
  cuda_mgr.zeroDeviceMem(dest, 4096, 0);
  cuda_mgr.copyDeviceToDeviceViaHost(dest, src, 4096, 0, 0, "CudaMgrTest", 0);
  std::vector<int8_t> prefix(4096);
  cuda_mgr.copyDeviceToHost(prefix.data(), dest, prefix.size(), "CudaMgrTest");
  EXPECT_EQ(prefix, make_pattern(prefix.size()));
}

TEST_P(PeerCopyModeTest, DeviceToDeviceCopyAcrossDevices) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(2);
  if (cuda_mgr.getDeviceCount() < 2) {
    GTEST_SKIP() << "Requires at least two GPUs";
  }
  const auto host_src = make_pattern(num_bytes_);
  for (const auto& [src_device, dest_device] :
       std::vector<std::pair<int, int>>{{0, 1}, {1, 0}}) {
    auto src = cuda_mgr.allocateDeviceMem(num_bytes_, src_device);
    ScopeGuard free_src = [&] { cuda_mgr.freeDeviceMem(src); };
    auto dest = cuda_mgr.allocateDeviceMem(num_bytes_, dest_device);
    ScopeGuard free_dest = [&] { cuda_mgr.freeDeviceMem(dest); };
    cuda_mgr.copyHostToDevice(
        src, host_src.data(), num_bytes_, src_device, "CudaMgrTest");
    const auto stream = cuda_mgr.getDeviceTransferStream(dest_device);
    cuda_mgr.setContext(dest_device);
    CUstream readback{};
    ASSERT_EQ(cuStreamCreate(&readback, CU_STREAM_NON_BLOCKING), CUDA_SUCCESS);
    ScopeGuard free_readback = [&] {
      cuda_mgr.setContext(dest_device);
      EXPECT_EQ(cuStreamDestroy(readback), CUDA_SUCCESS);
    };
    void* pinned_result{};
    ASSERT_EQ(cuMemHostAlloc(&pinned_result, num_bytes_, CU_MEMHOSTALLOC_PORTABLE),
              CUDA_SUCCESS);
    ScopeGuard free_result = [&] {
      EXPECT_EQ(cuMemFreeHost(pinned_result), CUDA_SUCCESS);
    };
    auto host_dest = static_cast<int8_t*>(pinned_result);
    for (const auto copy_stream : {CUstream(0), stream}) {
      std::fill_n(host_dest, num_bytes_, 0);
      cuda_mgr.zeroDeviceMem(dest, num_bytes_, dest_device);
      cuda_mgr.copyDeviceToDevice(
          dest, src, num_bytes_, dest_device, src_device, "CudaMgrTest", copy_stream);
      // #921's streamless cuMemcpyPeer need not finish before the host returns.
      // Its consumer must be ordered on the default stream. All other paths here
      // wait for completion and can be checked from an independent stream.
      const auto consumer =
          !copy_stream && GetParam() == CudaMgr_Namespace::kPeerCopyModeLegacy
              ? CUstream(0)
              : readback;
      cuda_mgr.copyDeviceToHost(host_dest, dest, num_bytes_, "CudaMgrTest", consumer);
      EXPECT_TRUE(std::equal(host_src.begin(), host_src.end(), host_dest))
          << "src " << src_device << " dest " << dest_device << " supplied stream "
          << static_cast<bool>(copy_stream);
      if (g_peer_copy_mode == CudaMgr_Namespace::kPeerCopyModeLegacy) {
        if (copy_stream) {
          ASSERT_EQ(cuMemsetD8Async(
                        reinterpret_cast<CUdeviceptr>(dest), 1, num_bytes_, copy_stream),
                    CUDA_SUCCESS);
        }
        EXPECT_NO_THROW(cuda_mgr.copyDeviceToDevice(
            dest, src, 0, dest_device, src_device, "CudaMgrTest", copy_stream, false));
        if (copy_stream) {
          EXPECT_EQ(cuStreamQuery(copy_stream), CUDA_SUCCESS);
        }
      }
    }
    if (g_peer_copy_mode == CudaMgr_Namespace::kPeerCopyModeStaged) {
      const auto size = g_peer_copy_staging_buffer_size;
      g_peer_copy_staging_buffer_size = 0;
      cuda_mgr.zeroDeviceMem(dest, num_bytes_, dest_device);
      cuda_mgr.copyDeviceToDevice(
          dest, src, num_bytes_, dest_device, src_device, "CudaMgrTest", stream);
      g_peer_copy_staging_buffer_size = size;
      std::vector<int8_t> result(num_bytes_);
      cuda_mgr.copyDeviceToHost(result.data(), dest, num_bytes_, "CudaMgrTest");
      EXPECT_EQ(result, host_src);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    AllPeerCopyModes,
    PeerCopyModeTest,
    testing::Values(static_cast<int>(CudaMgr_Namespace::kPeerCopyModeLegacy),
                    static_cast<int>(CudaMgr_Namespace::kPeerCopyModeDirect),
                    static_cast<int>(CudaMgr_Namespace::kPeerCopyModeStaged),
                    static_cast<int>(CudaMgr_Namespace::kPeerCopyModeHost)));

class TransferSubstrateTest : public testing::Test {
 protected:
  void SetUp() override {
    g_jump_buffer_size = 64 * 1024;
    g_jump_buffer_min_h2d_transfer_threshold = 0;
    g_jump_buffer_min_d2h_transfer_threshold = 0;
  }

  TransferSettings settings_;

  static constexpr int32_t device_id_{0};
};

TEST_F(TransferSubstrateTest, TransferStreamRoundTrip) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  const auto stream = cuda_mgr.getDeviceTransferStream(device_id_);
  ASSERT_NE(stream, nullptr);
  unsigned int flags{};
  ASSERT_EQ(cuStreamGetFlags(stream, &flags), CUDA_SUCCESS);
  EXPECT_EQ(flags, unsigned(CU_STREAM_DEFAULT));

  const auto host_src = make_pattern(4096);
  std::vector<int8_t> host_dest(host_src.size());
  auto device_buffer = cuda_mgr.allocateDeviceMem(host_src.size(), device_id_);
  ScopeGuard free_device_buffer = [&] { cuda_mgr.freeDeviceMem(device_buffer); };
  cuda_mgr.copyHostToDevice(
      device_buffer, host_src.data(), host_src.size(), device_id_, "CudaMgrTest", stream);
  cuda_mgr.copyDeviceToHost(
      host_dest.data(), device_buffer, host_src.size(), "CudaMgrTest", stream);
  cuda_mgr.synchronizeStream(stream);
  EXPECT_EQ(host_dest, host_src);
}

TEST_F(TransferSubstrateTest, SameDeviceCopyHonorsStreamAndSynchronizeFlag) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  const auto stream = cuda_mgr.getDeviceTransferStream(device_id_);
  g_peer_copy_mode = CudaMgr_Namespace::kPeerCopyModeDirect;
  const auto host_src = make_pattern(8192);
  auto src_buffer = cuda_mgr.allocateDeviceMem(host_src.size(), device_id_);
  ScopeGuard free_src = [&] { cuda_mgr.freeDeviceMem(src_buffer); };
  auto dest_buffer = cuda_mgr.allocateDeviceMem(host_src.size(), device_id_);
  ScopeGuard free_dest = [&] { cuda_mgr.freeDeviceMem(dest_buffer); };
  cuda_mgr.copyHostToDevice(
      src_buffer, host_src.data(), host_src.size(), device_id_, "CudaMgrTest");

  // Without waiting inside the call, the caller must be able to order on the stream.
  cuda_mgr.copyDeviceToDevice(dest_buffer,
                              src_buffer,
                              host_src.size(),
                              device_id_,
                              device_id_,
                              "CudaMgrTest",
                              stream,
                              /*synchronize=*/false);
  cuda_mgr.synchronizeStream(stream);
  std::vector<int8_t> host_dest(host_src.size());
  cuda_mgr.copyDeviceToHost(
      host_dest.data(), dest_buffer, host_src.size(), "CudaMgrTest");
  EXPECT_EQ(host_dest, host_src);

  // A zero-byte copy is a no-op.
  EXPECT_NO_THROW(cuda_mgr.copyDeviceToDevice(
      dest_buffer, src_buffer, 0, device_id_, device_id_, "CudaMgrTest"));
}

TEST_F(TransferSubstrateTest, PitchedHostToDeviceCopyKeepsRowLayout) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  constexpr size_t width{10}, height{4}, source_pitch{16}, destination_pitch{32};
  std::vector<int8_t> host_src(source_pitch * height);
  fill_pattern(host_src.data(), host_src.size(), 0);
  const std::vector<int8_t> zeros(destination_pitch * height, 0);
  auto device_buffer = cuda_mgr.allocateDeviceMem(zeros.size(), device_id_);
  ScopeGuard free_device_buffer = [&] { cuda_mgr.freeDeviceMem(device_buffer); };
  cuda_mgr.copyHostToDeviceDirect(
      device_buffer, zeros.data(), zeros.size(), device_id_, "CudaMgrTest");

  cuda_mgr.copyHostToDevice2DDirect(device_buffer,
                                    destination_pitch,
                                    host_src.data(),
                                    source_pitch,
                                    width,
                                    height,
                                    device_id_,
                                    "CudaMgrTest",
                                    cuda_mgr.getDeviceTransferStream(device_id_));
  std::vector<int8_t> host_dest(zeros.size());
  cuda_mgr.copyDeviceToHost(host_dest.data(), device_buffer, zeros.size(), "CudaMgrTest");
  for (size_t row = 0; row < height; ++row) {
    for (size_t col = 0; col < destination_pitch; ++col) {
      const auto expected = col < width ? host_src[row * source_pitch + col] : int8_t(0);
      ASSERT_EQ(host_dest[row * destination_pitch + col], expected)
          << "row " << row << " col " << col;
    }
  }
}

TEST_F(TransferSubstrateTest, PinnedProducerTransferAcrossPipelineThresholds) {
  g_jump_buffer_size = 32 * 1024 * 1024;
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  // Small (single copy), pipelined and larger than the jump buffer itself.
  for (const size_t num_bytes :
       {size_t(4096), size_t(20 * 1024 * 1024), size_t(32 * 1024 * 1024 + 123)}) {
    auto device_buffer = cuda_mgr.allocateDeviceMem(num_bytes, device_id_);
    ScopeGuard free_device_buffer = [&] { cuda_mgr.freeDeviceMem(device_buffer); };
    const auto transferred = cuda_mgr.copyHostToDeviceFromPinnedProducer(
        device_buffer,
        num_bytes,
        device_id_,
        "CudaMgrTest",
        [](int8_t* host_ptr, size_t size, size_t offset) {
          fill_pattern(host_ptr, size, offset);
        });
    EXPECT_TRUE(transferred) << num_bytes;
    std::vector<int8_t> host_dest(num_bytes);
    cuda_mgr.copyDeviceToHost(host_dest.data(), device_buffer, num_bytes, "CudaMgrTest");
    EXPECT_EQ(host_dest, make_pattern(num_bytes)) << num_bytes;
  }
}

TEST_F(TransferSubstrateTest, ProducerExceptionIsPropagatedAndLeavesBufferUsable) {
  g_jump_buffer_size = 32 * 1024 * 1024;
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  constexpr size_t num_bytes{40 * 1024 * 1024};
  auto device_buffer = cuda_mgr.allocateDeviceMem(num_bytes, device_id_);
  ScopeGuard free_device_buffer = [&] { cuda_mgr.freeDeviceMem(device_buffer); };
  EXPECT_THROW(cuda_mgr.copyHostToDeviceFromPinnedProducer(
                   device_buffer,
                   num_bytes,
                   device_id_,
                   "CudaMgrTest",
                   [](int8_t* ptr, size_t size, size_t offset) {
                     if (offset > 0) {
                       throw std::runtime_error("producer failed");
                     }
                     fill_pattern(ptr, size, offset);
                   }),
               std::runtime_error);

  // The same jump buffer must still work for the next transfer.
  const auto transferred = cuda_mgr.copyHostToDeviceFromPinnedProducer(
      device_buffer,
      num_bytes,
      device_id_,
      "CudaMgrTest",
      [](int8_t* host_ptr, size_t size, size_t offset) {
        fill_pattern(host_ptr, size, offset);
      });
  EXPECT_TRUE(transferred);
  std::vector<int8_t> host_dest(num_bytes);
  cuda_mgr.copyDeviceToHost(host_dest.data(), device_buffer, num_bytes, "CudaMgrTest");
  EXPECT_EQ(host_dest, make_pattern(num_bytes));
}

TEST_F(TransferSubstrateTest, LazyJumpBuffersWithMultipleSlotsServeConcurrentTransfers) {
  g_jump_buffer_slots_per_device = 2;
  g_enable_lazy_jump_buffer_allocation = true;
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  const auto pattern = make_pattern(4096);
  auto first = cuda_mgr.allocateDeviceMem(pattern.size(), 0);
  ScopeGuard free_first = [&] { cuda_mgr.freeDeviceMem(first); };
  auto second = cuda_mgr.allocateDeviceMem(pattern.size(), 0);
  ScopeGuard free_second = [&] { cuda_mgr.freeDeviceMem(second); };
  auto other_pattern = pattern;
  std::reverse(other_pattern.begin(), other_pattern.end());

  // Hold the first slot while a second thread requests a pinned producer.
  EXPECT_TRUE(cuda_mgr.copyHostToDeviceFromPinnedProducer(
      first, pattern.size(), 0, "first", [&](int8_t* p, size_t n, size_t off) {
        fill_pattern(p, n, off);
        auto other = std::async(std::launch::async, [&] {
          return cuda_mgr.copyHostToDeviceFromPinnedProducer(
              second,
              other_pattern.size(),
              0,
              "second",
              [&](int8_t* dest, size_t len, size_t offset) {
                std::copy_n(other_pattern.data() + offset, len, dest);
              });
        });
        EXPECT_TRUE(other.get());
      }));
  for (auto ptr : {first, second}) {
    std::vector<int8_t> result(pattern.size());
    cuda_mgr.copyDeviceToHost(result.data(), ptr, result.size(), "verify");
    EXPECT_EQ(result, ptr == first ? pattern : other_pattern);
  }
}

TEST_F(TransferSubstrateTest, MappedHostMemoryRegistrationIsReferenceCounted) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(2);
  constexpr size_t num_bytes{1 << 20};
  void* host_memory = std::aligned_alloc(4096, num_bytes);
  ASSERT_NE(host_memory, nullptr);
  ScopeGuard free_host_memory = [&] {
    cuda_mgr.setContext(device_id_);
    unsigned flags{};
    if (cuMemHostGetFlags(&flags, host_memory) == CUDA_SUCCESS) {
      // Never free a still-registered allocation after a failed assertion.
      ASSERT_EQ(cuMemHostUnregister(host_memory), CUDA_SUCCESS);
    }
    std::free(host_memory);
  };
  const auto host_ptr = static_cast<const int8_t*>(host_memory);
  ScopeGuard release_registrations = [&] {
    // Also release registrations left by an early assertion.
    for (int i = 0; i < 3; ++i) {
      cuda_mgr.unregisterMappedHostMemory(host_ptr, num_bytes);
    }
  };

  const auto first = cuda_mgr.registerMappedHostMemory(host_ptr, num_bytes, device_id_);
  const auto second = cuda_mgr.registerMappedHostMemory(host_ptr, num_bytes, device_id_);
  ASSERT_TRUE(first.has_value());
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(*first, *second);
  const auto is_registered = [&] {
    cuda_mgr.setContext(device_id_);
    unsigned flags{};
    return cuMemHostGetFlags(&flags, host_memory) == CUDA_SUCCESS;
  };
  // Two registrations were taken, so one unregister must leave the range mapped.
  cuda_mgr.unregisterMappedHostMemory(host_ptr, num_bytes);
  EXPECT_TRUE(is_registered());
  EXPECT_TRUE(cuda_mgr.registerMappedHostMemory(host_ptr, num_bytes, device_id_));
  cuda_mgr.unregisterMappedHostMemory(host_ptr, num_bytes);
  EXPECT_TRUE(is_registered());
  // Creating two contexts can leave another context below the current one.
  // A fresh worker starts without either context on its stack.
  std::async(std::launch::async, [&] {
    CUcontext current{};
    ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
    ASSERT_EQ(current, nullptr);
    cuda_mgr.unregisterMappedHostMemory(host_ptr, num_bytes);
    ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
    EXPECT_EQ(current, nullptr);
  }).get();
  EXPECT_FALSE(is_registered());
  // Unregistering an unknown range is harmless.
  EXPECT_NO_THROW(cuda_mgr.unregisterMappedHostMemory(host_ptr, num_bytes));
  if (cuda_mgr.getDeviceCount() > 1) {
    cuda_mgr.setContext(1);
    CUcontext other{};
    ASSERT_EQ(cuCtxGetCurrent(&other), CUDA_SUCCESS);
    ASSERT_TRUE(cuda_mgr.registerMappedHostMemory(host_ptr, num_bytes, device_id_));
    cuda_mgr.unregisterMappedHostMemory(host_ptr, num_bytes);
    CUcontext current{};
    ASSERT_EQ(cuCtxGetCurrent(&current), CUDA_SUCCESS);
    EXPECT_EQ(current, other);
    EXPECT_FALSE(is_registered());
  }
}

TEST_F(TransferSubstrateTest, PeerCopyableAllocationRoundTripOnOneDevice) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  const auto host_src = make_pattern(4096);
  std::vector<int8_t> host_dest(host_src.size());
  auto device_buffer =
      cuda_mgr.allocatePeerCopyableDeviceMem(host_src.size(), device_id_);
  ScopeGuard free_device = [&] {
    cuda_mgr.freePeerCopyableDeviceMem(device_buffer, device_id_);
  };
  cuda_mgr.copyHostToDevice(
      device_buffer, host_src.data(), host_src.size(), device_id_, "CudaMgrTest");
  cuda_mgr.copyDeviceToHost(
      host_dest.data(), device_buffer, host_src.size(), device_id_, "CudaMgrTest");
  EXPECT_EQ(host_dest, host_src);
}

TEST_F(TransferSubstrateTest, DeviceMemoryPointerLookupHonorsAllocationBounds) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  constexpr size_t num_bytes{4096};
  auto device_buffer = cuda_mgr.allocateDeviceMem(num_bytes, device_id_);
  ScopeGuard free_device_buffer = [&] { cuda_mgr.freeDeviceMem(device_buffer); };
  // Allocations are padded to the driver granularity.
  const auto allocated_bytes =
      cuda_mgr.computePaddedBufferSize(num_bytes, cuda_mgr.getGranularity(device_id_));
  const auto base = reinterpret_cast<CUdeviceptr>(device_buffer);
  EXPECT_TRUE(cuda_mgr.isDeviceMemoryPointer(base, num_bytes));
  EXPECT_TRUE(cuda_mgr.isDeviceMemoryPointer(base, allocated_bytes));
  EXPECT_TRUE(cuda_mgr.isDeviceMemoryPointer(base + 100, allocated_bytes - 100));
  EXPECT_FALSE(cuda_mgr.isDeviceMemoryPointer(base, allocated_bytes + 1));
  EXPECT_FALSE(cuda_mgr.isDeviceMemoryPointer(base + 100, allocated_bytes));
  EXPECT_FALSE(cuda_mgr.isDeviceMemoryPointer(base - 1, 1));
}

TEST_F(TransferSubstrateTest, FreeingDeviceMemoryAfterSynchronizeWithoutCurrentContext) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  auto device_buffer = cuda_mgr.allocateDeviceMem(4096, device_id_);
  // GpuCudaBufferMgr synchronizes all devices and then frees its slabs.
  ASSERT_EQ(cuCtxSetCurrent(nullptr), CUDA_SUCCESS);
  cuda_mgr.synchronizeDevices();
  EXPECT_NO_THROW(cuda_mgr.freeDeviceMem(device_buffer));
}

TEST_F(TransferSubstrateTest, MappedHostMemoryDevicePointerAliasesTheHostRange) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  constexpr size_t num_bytes{1 << 20};
  auto* host_memory = static_cast<int8_t*>(std::aligned_alloc(4096, num_bytes));
  ASSERT_NE(host_memory, nullptr);
  ScopeGuard free_host_memory = [&] { std::free(host_memory); };
  fill_pattern(host_memory, num_bytes, 0);

  const auto device_ptr = cuda_mgr.registerMappedHostMemory(host_memory, num_bytes, 0);
  ASSERT_TRUE(device_ptr.has_value());
  ScopeGuard unregister = [&] {
    cuda_mgr.unregisterMappedHostMemory(host_memory, num_bytes);
  };

  // Reading through the device address must see the host bytes, including later writes.
  auto read_back = [&] {
    std::vector<int8_t> copy(num_bytes);
    cuda_mgr.setContext(0);
    EXPECT_EQ(
        cuMemcpyDtoH(copy.data(), reinterpret_cast<CUdeviceptr>(*device_ptr), num_bytes),
        CUDA_SUCCESS);
    return copy;
  };
  EXPECT_EQ(read_back(), make_pattern(num_bytes));
  host_memory[123] = static_cast<int8_t>(host_memory[123] + 1);
  EXPECT_EQ(read_back()[123], host_memory[123]);
}

TEST_F(TransferSubstrateTest, PeerCopyableAllocationsAreDistinctAndReturnMemory) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  constexpr size_t num_bytes{4096};

  auto first = cuda_mgr.allocatePeerCopyableDeviceMem(num_bytes, 0);
  auto second = cuda_mgr.allocatePeerCopyableDeviceMem(num_bytes, 0);
  EXPECT_NE(first, second);
  // Freeing out of allocation order is fine.
  cuda_mgr.freePeerCopyableDeviceMem(first, 0);
  cuda_mgr.freePeerCopyableDeviceMem(second, 0);
  EXPECT_NO_THROW(cuda_mgr.freePeerCopyableDeviceMem(nullptr, 0));

  for (int i = 0; i < 20; ++i) {
    auto buffer = cuda_mgr.allocatePeerCopyableDeviceMem(num_bytes, 0);
    cuda_mgr.freePeerCopyableDeviceMem(buffer, 0);
  }
  // Check the lifetime of this allocation, not free memory shared with other users.
  unsigned long long id{};
  EXPECT_EQ(
      cuPointerGetAttribute(
          &id, CU_POINTER_ATTRIBUTE_BUFFER_ID, reinterpret_cast<CUdeviceptr>(second)),
      CUDA_ERROR_INVALID_VALUE);
}

TEST_F(TransferSubstrateTest, PeerAccessQueriesOnOneDevice) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  auto device_buffer = cuda_mgr.allocateDeviceMem(4096, 0);
  ScopeGuard free_device_buffer = [&] { cuda_mgr.freeDeviceMem(device_buffer); };
  EXPECT_TRUE(cuda_mgr.canAccessPeer(0, 0));
  EXPECT_TRUE(cuda_mgr.canAccessPeerMemoryFromKernel(0, 0));
  EXPECT_TRUE(cuda_mgr.ensurePeerAccessToDevicePtr(0, 0, device_buffer, 4096));
}

TEST_F(TransferSubstrateTest, PaddedBufferSizeRoundsUpAndRejectsOverflow) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  EXPECT_EQ(cuda_mgr.computePaddedBufferSize(1, 4096), size_t(4096));
  EXPECT_EQ(cuda_mgr.computePaddedBufferSize(4096, 4096), size_t(4096));
  EXPECT_EQ(cuda_mgr.computePaddedBufferSize(4097, 4096), size_t(8192));
  EXPECT_THROW(
      cuda_mgr.computePaddedBufferSize(std::numeric_limits<size_t>::max() - 1, 4096),
      std::overflow_error);
  EXPECT_THROW(cuda_mgr.computePaddedBufferSize(10, 0), std::overflow_error);
}

TEST_F(TransferSubstrateTest, SynchronizeHelpersRestoreTheCallersContext) {
  CudaMgr_Namespace::CudaMgr cuda_mgr(1);
  const auto current_context = [] {
    CUcontext context{nullptr};
    EXPECT_EQ(cuCtxGetCurrent(&context), CUDA_SUCCESS);
    return context;
  };

  ASSERT_EQ(cuCtxSetCurrent(nullptr), CUDA_SUCCESS);
  cuda_mgr.synchronizeDevice(0);
  EXPECT_EQ(current_context(), nullptr);
  cuda_mgr.synchronizeDevices();
  EXPECT_EQ(current_context(), nullptr);

  cuda_mgr.setContext(0);
  const auto device_context = current_context();
  EXPECT_NE(device_context, nullptr);
  cuda_mgr.synchronizeDevice(0);
  EXPECT_EQ(current_context(), device_context);

  // A null stream means "synchronize everything"; a real stream waits for that stream.
  EXPECT_NO_THROW(cuda_mgr.synchronizeStream(nullptr));
  EXPECT_NO_THROW(cuda_mgr.synchronizeStream(cuda_mgr.getDeviceTransferStream(0)));
}

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

  return RUN_ALL_TESTS();
}
