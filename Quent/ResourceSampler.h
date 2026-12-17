/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <dlfcn.h>
#include <sys/resource.h>

#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string_view>
#include <tuple>

#include "Resources.h"
#include "heavydb-quent/gen/quent.hpp"

namespace heavydb::telemetry::detail {

inline std::chrono::milliseconds resourcePeriod() {
  if (const auto* setting = std::getenv("HEAVYDB_QUENT_SAMPLE_MS")) {
    unsigned value = 0;
    const std::string_view text(setting);
    const auto parsed = std::from_chars(text.begin(), text.end(), value);
    if (parsed.ec == std::errc{} && parsed.ptr == text.end() &&
        (value == 0 || (value >= 100 && value <= 60000))) {
      return std::chrono::milliseconds(value);
    }
  }
  return std::chrono::milliseconds(250);
}

using Metrics = std::map<std::string, uint64_t, std::less<>>;

inline uint64_t resourceTimeNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

inline Metrics sampleProcess() {
  Metrics metrics;
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage) == 0) {
    const auto ns = [](const timeval& time) {
      return uint64_t(time.tv_sec) * 1000000000 + uint64_t(time.tv_usec) * 1000;
    };
    metrics.emplace("cpu_user_ns", ns(usage.ru_utime));
    metrics.emplace("cpu_system_ns", ns(usage.ru_stime));
    metrics.emplace("major_page_faults", uint64_t(usage.ru_majflt));
  }
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    const char* metric = nullptr;
    if (line.starts_with("VmRSS:")) {
      metric = "rss_bytes";
    } else if (line.starts_with("VmHWM:")) {
      metric = "rss_peak_bytes";
    } else if (line.starts_with("VmSwap:")) {
      metric = "swap_bytes";
    }
    if (metric) {
      uint64_t kib;
      if (std::istringstream(line.substr(line.find(':') + 1)) >> kib) {
        metrics.emplace(metric, kib * 1024);
      }
    }
  }
  std::ifstream io("/proc/self/io");
  std::string name;
  uint64_t bytes;
  while (io >> name >> bytes) {
    if (name == "read_bytes:") {
      metrics.emplace("disk_read_bytes", bytes);
    } else if (name == "write_bytes:") {
      metrics.emplace("disk_write_bytes", bytes);
    }
  }
  return metrics;
}

// The public NVML ABI is loaded at runtime so CPU builds and hosts without an
// NVIDIA driver can still capture host telemetry.
class Nvml {
  using Device = struct nvmlDevice_st*;

  struct Utilization {
    unsigned gpu;
    unsigned memory;
  };
  struct Memory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
  };
  struct Field {
    unsigned id;
    unsigned scope;
    long long timestamp;
    long long latency_usec;
    int type;
    int status;
    union {
      unsigned long long ull;
      unsigned long ul;
      unsigned ui;
      double d;
    } value;
  };
  static_assert(sizeof(Field) == 40);

 public:
  explicit Nvml(const std::vector<std::string>& uuids) {
    if (uuids.empty()) {
      return;
    }
    devices_.resize(uuids.size());
    lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_) {
      return;
    }
    const auto init = symbol<int (*)()>("nvmlInit_v2");
    const auto stop = symbol<int (*)()>("nvmlShutdown");
    if (!init || !stop || init() != 0) {
      return;
    }
    shutdown_ = stop;
    const auto handle =
        symbol<int (*)(const char*, Device*)>("nvmlDeviceGetHandleByUUID");
    if (handle) {
      for (size_t i = 0; i < uuids.size(); ++i) {
        Device device = nullptr;
        if (handle(uuids[i].c_str(), &device) == 0) {
          devices_[i] = device;
        }
      }
    }
    utilization_ = symbol<decltype(utilization_)>("nvmlDeviceGetUtilizationRates");
    memory_ = symbol<decltype(memory_)>("nvmlDeviceGetMemoryInfo");
    pcie_ = symbol<decltype(pcie_)>("nvmlDeviceGetPcieThroughput");
    fields_ = symbol<decltype(fields_)>("nvmlDeviceGetFieldValues");
  }

  ~Nvml() {
    if (shutdown_) {
      shutdown_();
    }
    if (lib_) {
      dlclose(lib_);
    }
  }

  Nvml(const Nvml&) = delete;
  Nvml& operator=(const Nvml&) = delete;

  Metrics sample(size_t index) const {
    Metrics metrics;
    const auto device = devices_[index];
    if (!device) {
      return metrics;
    }
    Utilization utilization{};
    if (utilization_ && utilization_(device, &utilization) == 0) {
      metrics.emplace("gpu_busy_percent", uint64_t(utilization.gpu));
      metrics.emplace("gpu_memory_busy_percent", uint64_t(utilization.memory));
    }
    Memory memory{};
    if (memory_ && memory_(device, &memory) == 0) {
      metrics.emplace("gpu_memory_used_bytes", uint64_t(memory.used));
      metrics.emplace("gpu_memory_total_bytes", uint64_t(memory.total));
    }
    unsigned value;
    if (pcie_ && pcie_(device, 0, &value) == 0) {  // NVML_PCIE_UTIL_TX_BYTES
      metrics.emplace("pcie_tx_kb_per_s", uint64_t(value));
    }
    if (pcie_ && pcie_(device, 1, &value) == 0) {  // NVML_PCIE_UTIL_RX_BYTES
      metrics.emplace("pcie_rx_kb_per_s", uint64_t(value));
    }
    // NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX/RX, summed across all links.
    constexpr unsigned all_links = std::numeric_limits<unsigned>::max();
    Field counters[2]{};
    counters[0].id = 138;
    counters[1].id = 139;
    for (auto& counter : counters) {
      counter.scope = all_links;
    }
    if (fields_ && fields_(device, 2, counters) == 0) {
      for (const auto& counter : counters) {
        if (counter.status == 0 &&
            counter.type == 3) {  // NVML_VALUE_TYPE_UNSIGNED_LONG_LONG
          metrics.emplace(counter.id == 138 ? "nvlink_tx_bytes" : "nvlink_rx_bytes",
                          uint64_t(counter.value.ull) * 1024);
        }
      }
    }
    return metrics;
  }

 private:
  template <typename T>
  T symbol(const char* name) const {
    return reinterpret_cast<T>(dlsym(lib_, name));
  }

  void* lib_{nullptr};
  int (*shutdown_)(){nullptr};
  int (*utilization_)(Device, Utilization*){nullptr};
  int (*memory_)(Device, Memory*){nullptr};
  int (*pcie_)(Device, int, unsigned*){nullptr};
  int (*fields_)(Device, int, Field*){nullptr};
  std::vector<Device> devices_;
};

}  // namespace heavydb::telemetry::detail
