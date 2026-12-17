/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "ResourceSampler.h"
#include "heavydb-quent/gen/quent.hpp"

namespace heavydb::telemetry::detail {

enum class SampleKind { Memory, Cpu, Gpu, Bytes, Faults, Pcie };

struct MetricSpec {
  const char* key;
  const char* label;
  SampleKind kind;
};

constexpr MetricSpec kMetrics[]{
    {"cpu_user_ns", "User CPU", SampleKind::Cpu},
    {"cpu_system_ns", "System CPU", SampleKind::Cpu},
    {"rss_bytes", "Resident memory", SampleKind::Memory},
    {"rss_peak_bytes", "Peak resident memory", SampleKind::Memory},
    {"swap_bytes", "Swapped memory", SampleKind::Memory},
    {"major_page_faults", "Major page faults", SampleKind::Faults},
    {"disk_read_bytes", "Storage read I/O", SampleKind::Bytes},
    {"disk_write_bytes", "Storage write I/O", SampleKind::Bytes},
    {"gpu_busy_percent", "GPU compute activity", SampleKind::Gpu},
    {"gpu_memory_busy_percent", "GPU memory activity", SampleKind::Gpu},
    {"gpu_memory_used_bytes", "Framebuffer used", SampleKind::Memory},
    {"gpu_memory_total_bytes", "Framebuffer capacity", SampleKind::Memory},
    {"pcie_tx_kb_per_s", "PCIe transmit", SampleKind::Pcie},
    {"pcie_rx_kb_per_s", "PCIe receive", SampleKind::Pcie},
    {"nvlink_tx_bytes", "NVLink transmit", SampleKind::Bytes},
    {"nvlink_rx_bytes", "NVLink receive", SampleKind::Bytes},
    {"pool_reserved_bytes", "Buffer pool reserved", SampleKind::Memory},
    {"pool_used_bytes", "Buffer pool used", SampleKind::Memory},
    {"pool_limit_bytes", "Buffer pool limit", SampleKind::Memory},
};

template <typename Resource>
using SeriesIds = std::map<std::string, quent::EntityId<Resource>, std::less<>>;

struct SampledDevice {
  quent::EntityId<quent::ObservedDevice> id;
  struct Previous {
    uint64_t timestamp;
    uint64_t value;
  };
  std::map<std::string, Previous, std::less<>> previous;
  SeriesIds<quent::MemoryGauge> memory;
  SeriesIds<quent::CpuActivity> cpu;
  SeriesIds<quent::GpuActivity> gpu;
  SeriesIds<quent::ByteChannel> traffic;
  SeriesIds<quent::PageFaultCounter> faults;
};

class ResourceCapture {
 public:
  ResourceCapture(quent::Context& context, quent::EntityId<quent::Worker> worker)
      : context_(context), worker_(worker) {}

  SampledDevice device(std::string name,
                       std::optional<uint32_t> gpu = {},
                       std::optional<std::string> uuid = {}) {
    auto handle = context_.observed_device_observer()->handle();
    handle.declaration({.worker_id = worker_,
                        .instance_name = std::move(name),
                        .gpu_index = gpu,
                        .gpu_uuid = std::move(uuid)});
    return SampledDevice{.id = handle.id(),
                         .previous = {},
                         .memory = {},
                         .cpu = {},
                         .gpu = {},
                         .traffic = {},
                         .faults = {}};
  }

  void observe(SampledDevice& owner, const Metrics& metrics) {
    const auto timestamp = resourceTimeNs();
    for (const auto& spec : kMetrics) {
      if (const auto found = metrics.find(spec.key); found != metrics.end()) {
        sample(owner, spec, timestamp, found->second);
      }
    }
  }

  void observePool(SampledDevice& owner, const PoolUsage& pool) {
    observe(owner,
            {{"pool_reserved_bytes", pool.reserved},
             {"pool_used_bytes", pool.used},
             {"pool_limit_bytes", pool.limit}});
  }

  void movement(const char* kind,
                const char* source,
                const char* destination,
                uint64_t bytes,
                int source_device,
                int destination_device,
                std::optional<quent::EntityId<quent::Query>> query,
                std::optional<quent::EntityId<quent::Operator>> op) {
    const std::string target = destination ? destination : "";
    const Route key{kind, source, target, source_device, destination_device};
    std::lock_guard lock(movement_mutex_);
    auto found = routes_.find(key);
    if (found == routes_.end()) {
      if (!movement_group_) {
        movement_group_ = device("Data movement").id;
      }
      const auto endpoint = [](std::string name, int gpu) {
        return gpu < 0 ? name : name + " " + std::to_string(gpu);
      };
      std::string name = std::string(kind) + " · " + endpoint(source, source_device);
      if (destination) {
        name += " → " + endpoint(target, destination_device);
      }
      const auto gpu_index = [](int device) -> std::optional<uint32_t> {
        return device < 0 ? std::nullopt : std::optional<uint32_t>(device);
      };
      auto channel = context_.byte_channel_observer()->handle();
      channel.declaration(
          {.device_id = *movement_group_,
           .instance_name = std::move(name),
           .series_type = kind,
           .source = std::string(source),
           .destination = destination ? std::optional(target) : std::nullopt,
           .source_gpu = gpu_index(source_device),
           .destination_gpu = gpu_index(destination_device)});
      found = routes_.emplace(key, channel.id()).first;
    }
    context_.byte_channel_observer()
        ->handle(found->second)
        .transferred({.bytes = bytes, .query_id = query, .operator_id = op});
  }

 private:
  template <typename Resource, typename Observer>
  auto series(SampledDevice& owner,
              const MetricSpec& spec,
              SeriesIds<Resource>& ids,
              const Observer& observer) {
    auto found = ids.find(spec.key);
    if (found == ids.end()) {
      auto handle = observer->handle();
      if constexpr (std::is_same_v<Resource, quent::ByteChannel>) {
        handle.declaration({.device_id = owner.id,
                            .instance_name = spec.label,
                            .series_type = spec.key,
                            .source = {},
                            .destination = {},
                            .source_gpu = {},
                            .destination_gpu = {}});
      } else {
        handle.declaration({.device_id = owner.id,
                            .instance_name = spec.label,
                            .series_type = spec.key});
      }
      found = ids.emplace(spec.key, handle.id()).first;
    }
    return found->second;
  }

  void sample(SampledDevice& owner,
              const MetricSpec& spec,
              uint64_t end,
              uint64_t value) {
    if (spec.kind == SampleKind::Pcie) {
      // NVML PCIe throughput is measured over a 20 ms window in KB/s.
      const auto id =
          series(owner, spec, owner.traffic, context_.byte_channel_observer());
      context_.byte_channel_observer()->handle(id).observed(
          {.bytes = value * 20, .start_ns = end - 20000000, .end_ns = end});
      return;
    }
    auto [it, first] =
        owner.previous.try_emplace(spec.key, SampledDevice::Previous{end, value});
    if (first) {
      return;
    }
    const auto old = std::exchange(it->second, SampledDevice::Previous{end, value});
    const auto start = old.timestamp;
    if (start >= end) {
      return;
    }
    switch (spec.kind) {
      case SampleKind::Memory: {
        const auto id =
            series(owner, spec, owner.memory, context_.memory_gauge_observer());
        context_.memory_gauge_observer()->handle(id).observed(
            {.bytes = old.value, .start_ns = start, .end_ns = end});
        break;
      }
      case SampleKind::Gpu: {
        const auto id = series(owner, spec, owner.gpu, context_.gpu_activity_observer());
        context_.gpu_activity_observer()->handle(id).observed(
            {.percent = value, .start_ns = start, .end_ns = end});
        break;
      }
      case SampleKind::Cpu:
      case SampleKind::Faults:
      case SampleKind::Bytes: {
        if (old.value > value) {
          break;
        }
        const auto delta = value - old.value;
        if (spec.kind == SampleKind::Cpu) {
          const auto id =
              series(owner, spec, owner.cpu, context_.cpu_activity_observer());
          const auto millicores = static_cast<uint64_t>(delta * 1000.0L / (end - start));
          context_.cpu_activity_observer()->handle(id).observed(
              {.millicores = millicores, .start_ns = start, .end_ns = end});
        } else if (spec.kind == SampleKind::Faults) {
          const auto id =
              series(owner, spec, owner.faults, context_.page_fault_counter_observer());
          context_.page_fault_counter_observer()->handle(id).observed(
              {.faults = delta, .start_ns = start, .end_ns = end});
        } else {
          const auto id =
              series(owner, spec, owner.traffic, context_.byte_channel_observer());
          context_.byte_channel_observer()->handle(id).observed(
              {.bytes = delta, .start_ns = start, .end_ns = end});
        }
        break;
      }
      case SampleKind::Pcie:
        break;
    }
  }

  using Route = std::tuple<std::string, std::string, std::string, int, int>;
  quent::Context& context_;
  quent::EntityId<quent::Worker> worker_;
  std::mutex movement_mutex_;
  std::optional<quent::EntityId<quent::ObservedDevice>> movement_group_;
  std::map<Route, quent::EntityId<quent::ByteChannel>> routes_;
};

}  // namespace heavydb::telemetry::detail
