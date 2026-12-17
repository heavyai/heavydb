/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace heavydb::telemetry {

struct PoolUsage {
  int device;  // -1 for the host pool, CUDA ordinal otherwise
  uint64_t reserved;
  uint64_t used;
  uint64_t limit;
};

using PoolProbe = std::function<std::vector<PoolUsage>()>;

#ifdef HEAVYDB_ENABLE_QUENT
bool resourcesEnabled() noexcept;
void startResourceSampling(const std::vector<std::string>& gpu_uuids,
                           PoolProbe pools) noexcept;
void recordMovement(const char* kind,
                    const char* source,
                    const char* destination,
                    uint64_t bytes,
                    int source_device = -1,
                    int destination_device = -1) noexcept;
#else
inline bool resourcesEnabled() noexcept {
  return false;
}
inline void startResourceSampling(const std::vector<std::string>&, PoolProbe) noexcept {}
inline void recordMovement(const char*,
                           const char*,
                           const char*,
                           uint64_t,
                           int = -1,
                           int = -1) noexcept {}
#endif

}  // namespace heavydb::telemetry
